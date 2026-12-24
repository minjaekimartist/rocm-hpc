//! Heat that spreads through a silicon plate with glass in it, from three hot chips.
//!
//! ```bash
//! cargo run --release --features hipsparse --example heat
//! ```
//!
//! It draws the temperatures at the end to `target/heat.bmp`. The first argument is another
//! file for that, and the second is the number of cells along each side, 1024 by default.
//! The third is how to solve the systems: `multigrid` (the default) or `diagonal`.
//!
//! The plate is cooled from below. Silicon conducts heat worse the hotter it is, so the
//! matrix changes in every time step. A kernel computes its values on the GPU, and only
//! single numbers go to the CPU while it runs.
//!
//! For each cell, the heat that it stores in a time step is what flows in from its
//! neighbors and comes from the chips, less what the cooling takes away. The flows are
//! those for the temperatures at the end of the step, which are unknown (the implicit
//! Euler method). That is one equation per cell, and stays stable for long time steps.

use hpc::sparse::{Sparse, conjugate_gradient};
use hpc::{Buffer, Device, Error, Grid, Kernel, Module, Result, Stream};
use std::{path::Path, time::Instant};

const KERNELS: &str = r#"
#define MY_CELL(i)                                                                            \
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;                                       \
    if (i >= n * n) return

// The conductivity of a cell. Temperatures are above those of the surroundings, 300 K.
__device__ double conducts(unsigned i, const double* cold, const double* fades, const double* t) {
    return cold[i] * pow(300 / (300 + t[i]), fades[i]);
}

// What flows between two cells, per degree: half a cell of each, one after the other.
__device__ double flow(double a, double b) { return 2 * a * b / (a + b); }

// The values of the matrix, in the order of its columns: the cells above, to the left,
// itself, to the right and below. `keeps` is the heat per degree and time step.
extern "C" __global__ void matrix(double* values, const int* offsets, const double* cold, const double* fades,
                                  const double* keeps, const double* t, double thickness, double cooling,
                                  unsigned n) {
    MY_CELL(i);
    unsigned x = i % n, y = i / n;
    double own = conducts(i, cold, fades, t), sum = keeps[i] + cooling;
    int k = offsets[i], self;
    #define NEIGHBOR(exists, j)                                                               \
        if (exists) {                                                                         \
            double f = thickness * flow(own, conducts(j, cold, fades, t));                    \
            values[k++] = -f;                                                                 \
            sum += f;                                                                         \
        }
    NEIGHBOR(y > 0, i - n)
    NEIGHBOR(x > 0, i - 1)
    self = k++;
    NEIGHBOR(x + 1 < n, i + 1)
    NEIGHBOR(y + 1 < n, i + n)
    values[self] = sum;
}

extern "C" __global__ void right_side(double* b, const double* keeps, const double* heating, const double* t,
                                      unsigned n) {
    MY_CELL(i);
    b[i] = keeps[i] * t[i] + heating[i];
}
"#;

/// A square plate with `n` cells along each side.
struct Plate {
    n: usize,
    /// In meters.
    thickness: f64,
    /// What each cell loses to the cooling, in watts per degree.
    cooling: f64,
    /// Conductivity of each cell when cold, in W/(m K).
    cold: Vec<f64>,
    /// How strongly that falls with the temperature: 0 is not at all.
    fades: Vec<f64>,
    /// Heat that each cell stores, in joules per degree.
    stores: Vec<f64>,
    /// In watts.
    heating: Vec<f64>,
}

impl Plate {
    fn new(n: usize) -> Self {
        const SIDE: f64 = 0.05;
        const THICKNESS: f64 = 0.5e-3;
        const POWER: f64 = 250.0;
        let area = (SIDE / n as f64).powi(2);
        // Center and radius, for a side of 1.
        let inside = |c: &[f64; 3], i: usize| {
            let at = |i: usize| (i as f64 + 0.5) / n as f64;
            (at(i % n) - c[0]).hypot(at(i / n) - c[1]) < c[2]
        };
        let mut state = 5u32;
        let mut random = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(state) / f64::from(u32::MAX)
        };
        let chips = [[0.25, 0.3, 0.06], [0.7, 0.25, 0.04], [0.55, 0.75, 0.08]];
        // Not below the chips, since these would melt it.
        let apart = |g: &[f64; 3]| {
            let far = |c: &[f64; 3]| (g[0] - c[0]).hypot(g[1] - c[1]) > g[2] + c[2];
            chips.iter().all(far)
        };
        let glass: Vec<_> = (0..90)
            .map(|_| [random(), random(), 0.015 + 0.04 * random()])
            .filter(apart)
            .collect();
        let is_glass: Vec<bool> = (0..n * n)
            .map(|i| glass.iter().any(|g| inside(g, i)))
            .collect();
        let is_hot = |i: &usize| chips.iter().any(|c| inside(c, *i));
        let hot = (0..n * n).filter(is_hot).count().max(1) as f64;
        let pick = |glass: f64, silicon: f64| {
            let of = |&g: &bool| if g { glass } else { silicon };
            is_glass.iter().map(of).collect::<Vec<f64>>()
        };
        Plate {
            n,
            thickness: THICKNESS,
            cooling: 2000.0 * area,
            cold: pick(1.1, 150.0),
            fades: pick(0.0, 1.3),
            stores: pick(1.8e6 * THICKNESS * area, 1.66e6 * THICKNESS * area),
            heating: (0..n * n)
                .map(|i| if is_hot(&i) { POWER / hot } else { 0.0 })
                .collect(),
        }
    }

    /// Where the matrix has elements: `offsets` and `columns` for `Sparse::from_csr`.
    fn pattern(&self) -> (Vec<i32>, Vec<i32>) {
        let n = self.n;
        let (mut offsets, mut columns) = (vec![0], Vec::with_capacity(5 * n * n));
        for i in 0..n * n {
            let (x, y) = (i % n, i / n);
            let near = [
                (y > 0).then(|| i - n),
                (x > 0).then(|| i - 1),
                Some(i),
                (x + 1 < n).then(|| i + 1),
                (y + 1 < n).then(|| i + n),
            ];
            columns.extend(near.into_iter().flatten().map(|j| j as i32));
            offsets.push(columns.len() as i32);
        }
        (offsets, columns)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Method {
    Diagonal,
    Multigrid,
}

/// Multigrid is brought up to date after this many time steps. More often takes longer than it
/// saves, and with less, the solver needs more steps while the plate warms up.
const REFRESH_EVERY: usize = 10;

struct Simulation<'s> {
    stream: &'s Stream,
    matrix_kernel: Kernel,
    right_side_kernel: Kernel,
    n: u32,
    thickness: f64,
    cooling: f64,
    cold: Buffer<f64>,
    fades: Buffer<f64>,
    keeps: Buffer<f64>,
    heating: Buffer<f64>,
    offsets: Buffer<i32>,
    values: Buffer<f64>,
    a: Sparse<'s, f64>,
    b: Buffer<f64>,
    /// Above that of the surroundings.
    temperature: Buffer<f64>,
    method: Method,
    /// Steps of the solver just after the last preparation of multigrid, if there was one.
    fresh: Option<usize>,
    /// Time steps since then.
    age: usize,
    /// How often multigrid was prepared or refreshed.
    prepared: usize,
}

impl<'s> Simulation<'s> {
    /// `dt` is the time step in seconds.
    fn new(stream: &'s Stream, plate: &Plate, dt: f64, method: Method) -> Result<Self> {
        let module = Module::compile(stream.device(), KERNELS, &["-O3"])?;
        let (offsets, columns) = plate.pattern();
        let keeps: Vec<f64> = plate.stores.iter().map(|s| s / dt).collect();
        let zeros = vec![0.0; columns.len()];
        Ok(Simulation {
            stream,
            matrix_kernel: module.kernel("matrix")?,
            right_side_kernel: module.kernel("right_side")?,
            n: plate.n as u32,
            thickness: plate.thickness,
            cooling: plate.cooling,
            cold: Buffer::from_slice(stream, &plate.cold)?,
            fades: Buffer::from_slice(stream, &plate.fades)?,
            keeps: Buffer::from_slice(stream, &keeps)?,
            heating: Buffer::from_slice(stream, &plate.heating)?,
            offsets: Buffer::from_slice(stream, &offsets)?,
            values: Buffer::zeroed(stream, columns.len())?,
            a: Sparse::from_csr(stream, plate.n * plate.n, &offsets, &columns, &zeros)?,
            b: Buffer::zeroed(stream, plate.n * plate.n)?,
            temperature: Buffer::zeroed(stream, plate.n * plate.n)?,
            method,
            fresh: None,
            age: 0,
            prepared: 0,
        })
    }

    /// Goes on by one time step. Returns the number of steps of the solver.
    fn step(&mut self, tolerance: f64) -> Result<usize> {
        let grid = Grid::covering(self.n * self.n, 256);
        let t = &self.temperature;
        // SAFETY: the arguments match the kernels. `offsets` belongs to the pattern in which
        // `matrix` writes the values, and all other buffers have an element for each cell.
        unsafe {
            let args = (
                &mut self.values,
                &self.offsets,
                &self.cold,
                &self.fades,
                &self.keeps,
                t,
                self.thickness,
                self.cooling,
                self.n,
            );
            self.stream.launch(&self.matrix_kernel, grid, args)?;
            let args = (&mut self.b, &self.keeps, &self.heating, t, self.n);
            self.stream.launch(&self.right_side_kernel, grid, args)?;
        }
        self.a.set_values_from(&self.values)?;
        let first = self.method == Method::Multigrid && self.prepared == 0;
        if first {
            self.a.multigrid()?;
            self.prepared = 1;
        }
        // The old temperatures are a good first guess.
        let end = conjugate_gradient(&mut self.a, &self.b, &mut self.temperature, tolerance, 5000)?;
        if !end.converged {
            let why = format!("the solver stopped at a residual of {:e}", end.residual);
            return Err(Error::InvalidSystem(why));
        }
        // Multigrid for old values still works, but less and less well. Do not wait if it suddenly
        // becomes much worse.
        self.age += 1;
        let fresh = *self.fresh.get_or_insert(end.steps);
        let old = self.age >= REFRESH_EVERY || end.steps > fresh + 5;
        if self.method == Method::Multigrid && old {
            self.a.refresh()?;
            self.fresh = None;
            self.age = 0;
            self.prepared += 1;
        }
        Ok(end.steps)
    }
}

/// Draws a square of values from 0 to `most`, from black over red and yellow to white.
fn draw(path: &Path, n: usize, values: &[f64], most: f64) -> std::io::Result<()> {
    // A BMP file: two headers, and then rows of blue, green and red from the bottom up,
    // each filled up to a multiple of 4 bytes.
    let row = (3 * n).next_multiple_of(4);
    let mut file = Vec::with_capacity(54 + row * n);
    file.extend(b"BM");
    for v in [54 + row * n, 0, 54, 40, n, n] {
        file.extend((v as u32).to_le_bytes());
    }
    file.extend([1, 0, 24, 0]); // one plane, 24 bits
    for v in [0, row * n, 2835, 2835, 0, 0] {
        file.extend((v as u32).to_le_bytes());
    }
    for y in (0..n).rev() {
        for v in &values[y * n..(y + 1) * n] {
            let heat = 3.0 * v / most;
            let color = [2.0, 1.0, 0.0].map(|from| ((heat - from).clamp(0.0, 1.0) * 255.0) as u8);
            file.extend(color);
        }
        file.resize(54 + row * (n - y), 0);
    }
    std::fs::write(path, file)
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let picture = Path::new(args.first().map_or("target/heat.bmp", |a| a));
    let n: usize = args.get(1).map_or(Ok(1024), |a| a.parse())?;
    if !(2..=8192).contains(&n) {
        return Err("the number of cells along each side has to be from 2 to 8192".into());
    }
    let method = match args.get(2).map(|a| a.as_str()) {
        None | Some("multigrid") => Method::Multigrid,
        Some("diagonal") => Method::Diagonal,
        Some(other) => return Err(format!("unknown method {other:?}").into()),
    };
    const DT: f64 = 0.01;
    const STEPS: usize = 200;

    let stream = Stream::new(Device::first_discrete()?)?;
    let plate = Plate::new(n);
    let power: f64 = plate.heating.iter().sum();
    let mut simulation = Simulation::new(&stream, &plate, DT, method)?;
    println!("{} cells, {power:.0} W of heating, {method:?}", n * n);
    println!("  time   hottest   average   cooling   solver steps   time per step");
    let start = Instant::now();
    let (mut since, mut solver_steps) = (Instant::now(), 0);
    for step in 1..=STEPS {
        solver_steps += simulation.step(1e-8)?;
        if step % 20 == 0 {
            let took = since.elapsed().as_secs_f64() * 1e3 / 20.0;
            let t = stream.read(&simulation.temperature)?;
            let (hottest, sum) = t
                .iter()
                .fold((0.0, 0.0), |(m, s): (f64, f64), t| (m.max(*t), s + t));
            println!(
                "{:4.1} s {:7.1} K {:7.1} K {:7.1} W {:14.1} {took:12.1} ms",
                step as f64 * DT,
                300.0 + hottest,
                300.0 + sum / t.len() as f64,
                sum * plate.cooling,
                f64::from(solver_steps as u32) / 20.0,
            );
            (since, solver_steps) = (Instant::now(), 0);
        }
    }
    println!(
        "{STEPS} time steps in {:.2} s",
        start.elapsed().as_secs_f64()
    );
    if method == Method::Multigrid {
        println!("multigrid was prepared {} times", simulation.prepared);
    }
    let t = stream.read(&simulation.temperature)?;
    draw(picture, n, &t, t.iter().fold(0.0, |m, t| m.max(*t)))?;
    println!("The temperatures are in {}", picture.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream() -> Stream {
        Stream::new(Device::first_discrete().unwrap()).unwrap()
    }

    /// Nothing gets lost: what the plate stores is what comes in less what goes out.
    #[test]
    fn energy_is_conserved() {
        let s = stream();
        let (plate, dt) = (Plate::new(100), 0.02);
        let power: f64 = plate.heating.iter().sum();
        for method in [Method::Diagonal, Method::Multigrid] {
            let mut simulation = Simulation::new(&s, &plate, dt, method).unwrap();
            let mut old = vec![0.0; 100 * 100];
            for step in 0..60 {
                simulation.step(1e-12).unwrap();
                let new = s.read(&simulation.temperature).unwrap();
                let stored = plate.stores.iter().zip(new.iter().zip(&old));
                let stored: f64 = stored.map(|(c, (new, old))| c * (new - old) / dt).sum();
                let out = plate.cooling * new.iter().sum::<f64>();
                let error = (stored + out - power).abs() / power;
                assert!(error < 1e-9, "{method:?}, {step}: {error:e}");
                assert!(new.iter().all(|&t| t > 0.0), "{method:?}, {step}");
                old = new;
            }
            assert!(old.iter().sum::<f64>() * plate.cooling > 0.9 * power);
        }
    }

    /// In a uniform plate, a wave keeps its shape and fades at a known rate.
    #[test]
    fn waves_fade_as_they_should() {
        let s = stream();
        let (n, dt) = (64, 0.05);
        let all = |v: f64| vec![v; n * n];
        let plate = Plate {
            n,
            thickness: 1e-3,
            cooling: 1e-4,
            cold: all(150.0),
            fades: all(0.0),
            stores: all(3e-3),
            heating: all(0.0),
        };
        let angle = |waves: f64, i: usize| {
            (waves * std::f64::consts::PI * (i as f64 + 0.5) / n as f64).cos()
        };
        let wave: Vec<f64> = (0..n * n)
            .map(|i| angle(1.0, i % n) * angle(3.0, i / n))
            .collect();
        let bend = |waves: f64| 2.0 - 2.0 * (waves * std::f64::consts::PI / n as f64).cos();
        let loss = 1e-3 * 150.0 * (bend(1.0) + bend(3.0)) + 1e-4;
        let rate = 1.0 / (1.0 + dt * loss / 3e-3);
        for method in [Method::Diagonal, Method::Multigrid] {
            let mut simulation = Simulation::new(&s, &plate, dt, method).unwrap();
            s.write(&wave, &mut simulation.temperature).unwrap();
            for step in 1..=20 {
                simulation.step(1e-12).unwrap();
                let t = s.read(&simulation.temperature).unwrap();
                let size = rate.powi(step);
                let right = t
                    .iter()
                    .zip(&wave)
                    .all(|(t, w)| (t - w * size).abs() < 1e-9);
                assert!(right, "{method:?}, {step}");
            }
        }
    }

    /// With heat flowing in one direction only, through materials whose conductivity falls
    /// as it gets hotter, the end result follows from the flow through each cell.
    #[test]
    fn conductivity_falls_with_the_temperature() {
        let s = stream();
        let n = 16;
        let mut plate = Plate::new(n);
        plate.heating = (0..n * n)
            .map(|i| if i % n == 0 { 20.0 } else { 0.0 })
            .collect();
        let per_column = |i: usize| i % n % 3 == 1;
        plate.cold = (0..n * n)
            .map(|i| if per_column(i) { 20.0 } else { 150.0 })
            .collect();
        plate.fades = (0..n * n)
            .map(|i| if per_column(i) { 0.4 } else { 1.3 })
            .collect();
        let mut simulation = Simulation::new(&s, &plate, 10.0, Method::Diagonal).unwrap();
        for _ in 0..60 {
            simulation.step(1e-12).unwrap();
        }
        let t = s.read(&simulation.temperature).unwrap();
        let conducts = |x: usize| plate.cold[x] * (300.0 / (300.0 + t[x])).powf(plate.fades[x]);
        // Everything that the cells to the right lose flows through here.
        for x in 0..n - 1 {
            let passes = plate.cooling * t[x + 1..n].iter().sum::<f64>();
            let resists = 0.5 / conducts(x) + 0.5 / conducts(x + 1);
            let drop = passes * resists / plate.thickness;
            let got = t[x] - t[x + 1];
            assert!((got / drop - 1.0).abs() < 1e-6, "{x}: {got}, not {drop}");
        }
        assert!(t[0] > 100.0, "{}", t[0]); // hot enough to matter
        assert!((t[0] - t[n * (n - 1)]).abs() < 1e-6);
    }

    #[test]
    fn multigrid_is_refreshed_when_needed() {
        let s = stream();
        let mut plate = Plate::new(150);
        let silicon = std::mem::replace(&mut plate.cold, vec![1e-3; 150 * 150]);
        let mut simulation = Simulation::new(&s, &plate, 0.05, Method::Multigrid).unwrap();
        for _ in 0..5 {
            simulation.step(1e-10).unwrap();
        }
        assert_eq!(simulation.prepared, 1);
        s.write(&silicon, &mut simulation.cold).unwrap();
        let worse = simulation.step(1e-10).unwrap();
        assert_eq!(simulation.prepared, 2);
        let better = simulation.step(1e-10).unwrap();
        assert!(better < worse, "{better} and {worse}");
    }

    #[test]
    fn multigrid_is_refreshed_regularly() {
        let s = stream();
        let mut simulation = Simulation::new(&s, &Plate::new(50), 0.01, Method::Multigrid).unwrap();
        for _ in 0..3 * REFRESH_EVERY {
            simulation.step(1e-8).unwrap();
        }
        assert_eq!(simulation.prepared, 4); // with the first one
    }

    #[test]
    fn pictures_have_the_right_size() {
        let path = std::env::temp_dir().join(format!("heat-{}.bmp", std::process::id()));
        for n in 2..7 {
            let values: Vec<f64> = (0..n * n).map(|i| i as f64).collect();
            draw(&path, n, &values, (n * n - 1) as f64).unwrap();
            let file = std::fs::read(&path).unwrap();
            assert_eq!(file.len(), 54 + (3 * n).next_multiple_of(4) * n);
            // The hottest is at the end of the last row, which is the first in the file.
            assert_eq!(file[54 + 3 * (n - 1)..][..3], [255; 3], "{n}");
            assert_eq!(
                file[54 + (3 * n).next_multiple_of(4) * (n - 1)..][..3],
                [0; 3]
            );
        }
        std::fs::remove_file(&path).unwrap();
    }
}
