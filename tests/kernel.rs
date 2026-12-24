//! Needs a discrete AMD GPU.

use hpc::{Buffer, Device, Error, Grid, Module, Stream};

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

const SAXPY: &str = r#"
extern "C" __global__ void saxpy(float* y, const float* x, float a, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}
"#;

#[test]
fn saxpy() {
    let s = stream();
    let k = Module::compile(s.device(), SAXPY, &["-O3"])
        .unwrap()
        .kernel("saxpy")
        .unwrap();
    let n = 1_000_003u32; // not a multiple of the block size
    let x: Vec<f32> = (0..n).map(|i| (i % 1000) as f32).collect();
    let bx = Buffer::from_slice(&s, &x).unwrap();
    let mut by = Buffer::from_slice(&s, &vec![1.0f32; n as usize]).unwrap();
    // Two launches in a row: the stream must keep them in order.
    for _ in 0..2 {
        unsafe { s.launch(&k, Grid::covering(n, 256), (&mut by, &bx, 2.0f32, n)) }.unwrap();
    }
    let y = s.read(&by).unwrap();
    assert!(y.iter().zip(&x).all(|(y, x)| *y == 1.0 + 4.0 * x));
}

#[test]
fn argument_sizes_and_alignment() {
    let s = stream();
    let src = r#"
    struct P { int a; float b; };
    extern "C" __global__ void f(double* out, char c, double d, short h, P p, long long l) {
        out[0] = c; out[1] = d; out[2] = h; out[3] = p.a; out[4] = p.b; out[5] = (double)l;
    }"#;
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct P(i32, f32);
    // SAFETY: two 4-byte fields without padding.
    unsafe impl bytemuck::Zeroable for P {}
    unsafe impl bytemuck::Pod for P {}
    let k = Module::compile(s.device(), src, &[])
        .unwrap()
        .kernel("f")
        .unwrap();
    let mut out = Buffer::<f64>::zeroed(&s, 6).unwrap();
    let args = (&mut out, -3i8, 0.5f64, -300i16, P(7, 1.5), 1i64 << 40);
    unsafe { s.launch(&k, Grid::new(1, 1), args) }.unwrap();
    assert_eq!(
        s.read(&out).unwrap(),
        [-3.0, 0.5, -300.0, 7.0, 1.5, (1i64 << 40) as f64]
    );
}

#[test]
fn three_dimensional_grid_and_no_arguments() {
    let s = stream();
    let src = r#"
    extern "C" __global__ void idx(unsigned* out) {
        unsigned x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y,
                 z = blockIdx.z * blockDim.z + threadIdx.z;
        out[x + 8 * (y + 6 * z)] = x + 100 * y + 10000 * z;
    }
    extern "C" __global__ void nop() {}"#;
    let m = Module::compile(s.device(), src, &[]).unwrap();
    let mut out = Buffer::<u32>::zeroed(&s, 8 * 6 * 4).unwrap();
    let grid = Grid {
        blocks: [2, 3, 4],
        block_size: [4, 2, 1],
    };
    unsafe {
        s.launch(&m.kernel("idx").unwrap(), grid, (&mut out,))
            .unwrap();
        s.launch(&m.kernel("nop").unwrap(), Grid::new(1, 1), ())
            .unwrap();
    }
    for (i, v) in s.read(&out).unwrap().into_iter().enumerate() {
        let i = i as u32;
        assert_eq!(v, i % 8 + 100 * (i / 8 % 6) + 10000 * (i / 48));
    }
}

#[test]
fn inline_assembly() {
    let s = stream();
    let src = r#"
    extern "C" __global__ void f(float* x) {
        float v = x[threadIdx.x], r;
        asm volatile("v_add_f32 %0, %1, %1" : "=v"(r) : "v"(v));
        x[threadIdx.x] = r;
    }"#;
    let k = Module::compile(s.device(), src, &[])
        .unwrap()
        .kernel("f")
        .unwrap();
    let mut x = Buffer::from_slice(&s, &[1.0f32, 2.5, -3.0, 0.0]).unwrap();
    unsafe { s.launch(&k, Grid::new(1, 4), (&mut x,)) }.unwrap();
    assert_eq!(s.read(&x).unwrap(), [2.0, 5.0, -6.0, 0.0]);
}

/// Everything the kernel uses is dropped right after the launch.
#[test]
fn drops_wait_for_running_kernels() {
    let s = stream();
    let src = r#"
    extern "C" __global__ void slow(unsigned* out, const unsigned* in) {
        unsigned v = in[threadIdx.x];
        for (int i = 0; i < 50000000; i++) v = v * 1664525u + 1013904223u;
        out[threadIdx.x] = v | 1;
    }"#;
    let mut out = Buffer::<u32>::zeroed(&s, 64).unwrap();
    let input = Buffer::from_slice(&s, &[5u32; 64]).unwrap();
    let m = Module::compile(s.device(), src, &[]).unwrap();
    let k = m.kernel("slow").unwrap();
    drop(m); // the kernel keeps it loaded
    unsafe { s.launch(&k, Grid::new(1, 64), (&mut out, &input)) }.unwrap();
    assert!(!s.is_idle().unwrap(), "launch should not block");
    drop(k);
    drop(input);
    assert!(s.read(&out).unwrap().iter().all(|&v| v & 1 == 1));
}

#[test]
fn compiled_kernels_are_cached() {
    use std::{fs, os::unix::fs::MetadataExt, path::PathBuf};
    let s = stream();
    let dir = std::env::temp_dir().join(format!("hpc-test-cache-{}", std::process::id()));
    let run_in = |dir: &PathBuf, option: &str| {
        let source = r#"extern "C" __global__ void f(int* x) { *x = N; }"#;
        let module = Module::compile_cached(s.device(), source, &[option], dir).unwrap();
        let mut x = Buffer::<i32>::zeroed(&s, 1).unwrap();
        unsafe { s.launch(&module.kernel("f").unwrap(), Grid::new(1, 1), (&mut x,)) }.unwrap();
        s.read(&x).unwrap()[0]
    };
    let run = |option: &str| run_in(&dir, option);
    let files = || -> Vec<PathBuf> {
        let files = fs::read_dir(&dir).unwrap();
        files.map(|f| f.unwrap().path()).collect()
    };
    // Changes whenever a file is written, since that replaces it.
    let id = |file: &PathBuf| fs::metadata(file).unwrap().ino();

    assert_eq!(run("-DN=1"), 1);
    let [one] = &files()[..] else { panic!() };
    let first = id(one);
    assert_eq!((run("-DN=1"), id(one)), (1, first));

    // Another program gets its own file, and does not accept the first one's.
    assert_eq!(run("-DN=2"), 2);
    let all = files();
    assert_eq!(all.len(), 2);
    let two = all.iter().find(|f| *f != one).unwrap();
    fs::copy(one, two).unwrap();
    assert_eq!((run("-DN=2"), run("-DN=2"), run("-DN=1")), (2, 2, 1));

    // Damaged files are replaced.
    let good = fs::read(one).unwrap();
    let mut damaged = vec![vec![], good[..7].to_vec(), good[..good.len() / 2].to_vec()];
    for at in [0, 15, good.len() / 2, good.len() - 1] {
        damaged.push(good.clone());
        damaged.last_mut().unwrap()[at] ^= 1;
    }
    for bytes in damaged {
        fs::write(one, bytes).unwrap();
        assert_eq!(run("-DN=1"), 1);
        assert!(fs::read(one).unwrap() == good);
    }

    // Works without a usable directory, and errors are not cached.
    assert_eq!(run_in(&one.join("x"), "-DN=3"), 3);
    for _ in 0..2 {
        let e = Module::compile_cached(s.device(), "x", &[], &dir);
        assert!(matches!(e, Err(Error::Compile { .. })));
    }
    assert_eq!(files().len(), 2);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn misuse_is_an_error() {
    let s = stream();
    let d = s.device();
    let Err(Error::Compile { log }) = Module::compile(d, "void f() { oops; }", &[]) else {
        panic!("expected a compile error");
    };
    assert!(
        log.contains("oops") && log.contains("kernel.hip:1"),
        "{log}"
    );
    assert_eq!(
        Module::compile(d, "\0", &[]).unwrap_err(),
        Error::InteriorNul
    );

    let m = Module::compile(d, SAXPY, &[]).unwrap();
    assert_eq!(
        m.kernel("nope").unwrap_err(),
        Error::KernelNotFound("nope".into())
    );

    let k = m.kernel("saxpy").unwrap();
    let (x, mut y) = (
        Buffer::<f32>::zeroed(&s, 1).unwrap(),
        Buffer::<f32>::zeroed(&s, 1).unwrap(),
    );
    let mut launch = |s: &Stream, g| unsafe { s.launch(&k, g, (&mut y, &x, 1.0f32, 1u32)) };
    for g in [Grid::new(0, 1), Grid::new(1, 0), Grid::new(1 << 24, 256)] {
        assert_eq!(launch(&s, g), Err(Error::InvalidGrid(g)));
    }
    // Larger than any AMD GPU supports: HIP itself must refuse.
    assert!(matches!(
        launch(&s, Grid::new(1, 1 << 20)),
        Err(Error::Hip { .. })
    ));

    if let Some(other) = Device::all().unwrap().into_iter().find(|&o| o != d) {
        let s2 = Stream::new(other).unwrap();
        assert_eq!(
            launch(&s2, Grid::new(1, 1)),
            Err(Error::DeviceMismatch {
                stream: other,
                other: d
            })
        );
        // SAFETY: never read.
        let b = unsafe { Buffer::<f32>::uninit(other, 1) }.unwrap();
        let r = unsafe { s.launch(&k, Grid::new(1, 1), (&b, &b, 1.0f32, 0u32)) };
        assert_eq!(r, Err(Error::DeviceMismatch { stream: d, other }));
    } else {
        eprintln!("skipped device checks: only one GPU");
    }
}
