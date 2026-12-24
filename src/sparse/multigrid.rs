//! Sets up algebraic multigrid on the CPU (smoothed aggregation): from a matrix, a
//! hierarchy of ever smaller ones that act alike on smooth vectors. It only looks at the
//! elements, so it needs no grid.
//!
//! All results are the same for any number of threads.

use std::{ops::Range, thread};

/// How many threads to use at most.
pub(super) fn threads() -> usize {
    thread::available_parallelism().map_or(1, |n| n.get().min(16))
}

/// Calls `f` with each of these on its own thread, and returns the results in order.
pub(super) fn in_parallel<A: Send, R: Send>(
    all: impl IntoIterator<Item = A>,
    f: impl Fn(A) -> R + Sync,
) -> Vec<R> {
    thread::scope(|s| {
        let f = &f;
        let running: Vec<_> = all.into_iter().map(|a| s.spawn(move || f(a))).collect();
        let done = running.into_iter().map(|t| t.join());
        done.map(|r| r.unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    })
}

/// Matrices of at most this size are inverted.
const SMALL: usize = 400;
const MOST_LEVELS: usize = 20;

/// Like `Sparse`, on the CPU. The columns of a row can have any order.
#[derive(Debug, Clone)]
pub(super) struct Csr {
    pub cols: usize,
    pub offsets: Vec<usize>,
    pub columns: Vec<i32>,
    pub values: Vec<f64>,
}

/// One matrix of the hierarchy.
#[derive(Debug)]
pub(super) struct Level {
    pub a: Csr,
    /// A smoothing step is `x += weights * (b - a * x)`.
    pub weights: Vec<f64>,
    pub next: Next,
}

#[derive(Debug)]
pub(super) enum Next<M = Csr> {
    /// To the vectors of the next level, and back from there.
    Coarser { down: M, up: M },
    /// The inverse of `a`.
    Inverse(M),
    /// Only smoothing.
    Nothing,
}

impl Csr {
    pub fn rows(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Where the elements of each row are.
    pub fn parts(&self) -> Vec<Range<usize>> {
        self.offsets.windows(2).map(|r| r[0]..r[1]).collect()
    }

    pub fn row(&self, r: usize) -> impl Iterator<Item = (usize, f64)> {
        let row = self.offsets[r]..self.offsets[r + 1];
        let columns = self.columns[row.clone()].iter().map(|&c| c as usize);
        columns.zip(self.values[row].iter().copied())
    }

    /// Makes the rows on several threads. `part` adds the elements for a range of rows to
    /// the columns and values, and calls the last argument after each row.
    fn build<F>(rows: usize, cols: usize, part: F) -> Csr
    where
        F: Fn(Range<usize>, &mut Part) + Sync,
    {
        let each = rows.div_ceil(threads()).max(4096);
        let starts = (0..rows).step_by(each);
        let parts = in_parallel(starts, |start| {
            let mut to = Part::default();
            part(start..rows.min(start + each), &mut to);
            to
        });
        let len = parts.iter().map(|p| p.columns.len()).sum();
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        let (mut columns, mut values) = (vec![0; len], vec![0.0; len]);
        let mut places = Vec::new();
        let mut rest = (&mut columns[..], &mut values[..]);
        for part in parts {
            let before = offsets[offsets.len() - 1];
            offsets.extend(part.ends.iter().map(|end| before + end));
            let len = part.columns.len();
            let (c, v) = (rest.0.split_at_mut(len), rest.1.split_at_mut(len));
            rest = (c.1, v.1);
            places.push((part, c.0, v.0));
        }
        in_parallel(places, |(part, columns, values)| {
            columns.copy_from_slice(&part.columns);
            values.copy_from_slice(&part.values);
        });
        Csr {
            cols,
            offsets,
            columns,
            values,
        }
    }

    fn times(&self, other: &Csr) -> Csr {
        Csr::build(self.rows(), other.cols, |rows, to| {
            // Where the element of each column is, if that is in the current row.
            let mut at = vec![usize::MAX; other.cols];
            for r in rows {
                let start = to.columns.len();
                for (k, v) in self.row(r) {
                    for (c, w) in other.row(k) {
                        // Older places are before `start`.
                        if at[c] == usize::MAX || at[c] < start {
                            at[c] = to.columns.len();
                            to.push(c, v * w);
                        } else {
                            to.values[at[c]] += v * w;
                        }
                    }
                }
                to.end_row();
            }
        })
    }

    /// Computes the values of `down * a * up` again, where this has its elements in place.
    fn set_product(&mut self, down: &Csr, a: &Csr, up: &Csr) {
        let (rows, cols) = (self.rows(), self.cols);
        self.values = vec![0.0; self.columns.len()];
        let each = rows.div_ceil(threads()).max(64);
        let (offsets, columns) = (&self.offsets, &self.columns);
        let mut pieces = Vec::new();
        let mut rest = &mut self.values[..];
        for start in (0..rows).step_by(each) {
            let rows = start..rows.min(start + each);
            let (piece, others) = rest.split_at_mut(offsets[rows.end] - offsets[start]);
            pieces.push((rows, piece));
            rest = others;
        }
        in_parallel(pieces, |(rows, values)| {
            // Where the element of each column is in the current row.
            let mut at = vec![0; cols];
            let before = offsets[rows.start];
            for r in rows {
                for k in offsets[r]..offsets[r + 1] {
                    at[columns[k] as usize] = k - before;
                }
                for (i, d) in down.row(r) {
                    for (j, v) in a.row(i) {
                        for (c, u) in up.row(j) {
                            values[at[c]] += d * v * u;
                        }
                    }
                }
            }
        });
    }

    fn transposed(&self) -> Csr {
        let mut offsets = vec![0; self.cols + 1];
        for &c in &self.columns {
            offsets[c as usize + 1] += 1;
        }
        for c in 0..self.cols {
            offsets[c + 1] += offsets[c];
        }
        let mut next = offsets.clone();
        let mut columns = vec![0; self.columns.len()];
        let mut values = vec![0.0; self.columns.len()];
        for r in 0..self.rows() {
            for (c, v) in self.row(r) {
                columns[next[c]] = r as i32;
                values[next[c]] = v;
                next[c] += 1;
            }
        }
        Csr {
            cols: self.rows(),
            offsets,
            columns,
            values,
        }
    }

    fn diagonal(&self) -> Vec<f64> {
        let of = |r| self.row(r).filter(|e| e.0 == r).map(|e| e.1).sum();
        (0..self.rows()).map(of).collect()
    }

    /// Offsets, columns and values, with ascending columns in each row.
    pub fn sorted(&self) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
        let sorted = Csr::build(self.rows(), self.cols, |rows, to| {
            let mut row = Vec::new();
            for r in rows {
                row.clear();
                row.extend(self.row(r));
                row.sort_unstable_by_key(|e| e.0);
                row.iter().for_each(|&(c, v)| to.push(c, v));
                to.end_row();
            }
        });
        let offsets = sorted.offsets.iter().map(|&o| o as i32).collect();
        (offsets, sorted.columns, sorted.values)
    }

    /// `None` if it is singular, or nearly.
    pub fn inverse(&self) -> Option<Csr> {
        let n = self.rows();
        // The matrix, and next to it the identity, which becomes the inverse.
        let mut m = vec![vec![0.0; 2 * n]; n];
        for (r, row) in m.iter_mut().enumerate() {
            self.row(r).for_each(|(c, v)| row[c] += v);
            row[n + r] = 1.0;
        }
        let largest = m.iter().flatten().fold(0.0, |a: f64, v| a.max(v.abs()));
        for i in 0..n {
            let size = |r: &usize| m[*r][i].abs();
            let pivot = (i..n).max_by(|a, b| size(a).total_cmp(&size(b)))?;
            m.swap(i, pivot);
            let by = m[i][i];
            if by.is_nan() || by.abs() <= 1e-13 * largest {
                return None;
            }
            m[i].iter_mut().for_each(|v| *v /= by);
            let row = std::mem::take(&mut m[i]);
            for other in m.iter_mut().filter(|o| !o.is_empty() && o[i] != 0.0) {
                let by = other[i];
                for (o, v) in other[i..].iter_mut().zip(&row[i..]) {
                    *o -= by * v;
                }
            }
            m[i] = row;
        }
        Some(Csr {
            cols: n,
            offsets: (0..=n).map(|r| r * n).collect(),
            columns: (0..n * n).map(|i| (i % n) as i32).collect(),
            values: m.iter().flat_map(|row| row[n..].iter().copied()).collect(),
        })
    }
}

/// Some rows of a matrix.
#[derive(Default)]
struct Part {
    columns: Vec<i32>,
    values: Vec<f64>,
    ends: Vec<usize>,
}

impl Part {
    fn push(&mut self, column: usize, value: f64) {
        self.columns.push(column as i32);
        self.values.push(value);
    }

    fn end_row(&mut self) {
        self.ends.push(self.columns.len());
    }
}

impl Level {
    /// Frees the values that `refresh` computes again.
    pub fn forget(&mut self) {
        self.a.values = Vec::new();
        self.weights = Vec::new();
    }
}

/// The GPU uses `f32` here, so avoid extreme values. The solvers do not mind a factor.
fn without_extremes(values: &mut [f64]) {
    let largest = values.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    values.iter_mut().for_each(|v| *v /= largest);
}

/// Computes everything for new values of the first matrix, except for the way between
/// levels. Returns false if that does not work.
pub(super) fn refresh(levels: &mut [Level], mut values: Vec<f64>) -> bool {
    without_extremes(&mut values);
    levels[0].a.values = values;
    for i in 0..levels.len() {
        let (level, rest) = levels[i..].split_first_mut().expect("not empty");
        level.weights = weights(&level.a);
        match &mut level.next {
            Next::Coarser { down, up } => rest[0].a.set_product(down, &level.a, up),
            Next::Inverse(inverse) => match level.a.inverse() {
                Some(new) => *inverse = new,
                None => return false,
            },
            Next::Nothing => {}
        }
        if !level.weights.iter().all(|w| w.is_finite()) {
            return false;
        }
    }
    true
}

/// The hierarchy for a square matrix with a positive diagonal.
pub(super) fn levels(mut a: Csr) -> Vec<Level> {
    without_extremes(&mut a.values);
    let mut levels = Vec::new();
    loop {
        let weights = weights(&a);
        let inverse = (a.rows() <= SMALL).then(|| a.inverse()).flatten();
        let coarser = match inverse {
            Some(inverse) => Err(Next::Inverse(inverse)),
            None if levels.len() + 1 == MOST_LEVELS => Err(Next::Nothing),
            None => coarser(&a, levels.len()).ok_or(Next::Nothing),
        };
        let (next, smaller) = match coarser {
            Ok((down, up, smaller)) => (Next::Coarser { down, up }, Some(smaller)),
            Err(next) => (next, None),
        };
        levels.push(Level { a, weights, next });
        match smaller {
            Some(smaller) => a = smaller,
            None => return levels,
        }
    }
}

/// Dividing by the sum of absolute values makes smoothing converge for every symmetric
/// positive definite matrix, for factors up to 2. This one is good at removing the errors
/// that smaller matrices can not represent.
fn weights(a: &Csr) -> Vec<f64> {
    let sum = |r| a.row(r).map(|(_, v)| v.abs()).sum::<f64>();
    let weight = |s: f64| if s > 0.0 { 4.0 / 3.0 / s } else { 0.0 };
    (0..a.rows()).map(|r| weight(sum(r))).collect()
}

/// The matrices to and from the next level, and the one for it. `None` if that would not
/// be much smaller.
fn coarser(a: &Csr, level: usize) -> Option<(Csr, Csr, Csr)> {
    let n = a.rows();
    let diagonal = a.diagonal();
    // Weak connections say little about how values relate. Ignoring them keeps the next
    // matrix sparse, and the unknowns apart that have little to do with each other.
    let limit = (0.08 * 0.5f64.powi(level as i32)).powi(2);
    let strong =
        |r: usize, c: usize, v: f64| r != c && v * v > limit * (diagonal[r] * diagonal[c]).abs();
    let (group, count) = groups(a, &strong);
    if count == 0 || count * 10 > n * 8 {
        return None;
    }
    // Each group becomes one unknown. Smoothing how these spread out to their members is
    // what makes the number of steps almost independent of the size.
    let up = Csr::build(n, count, |rows, to| {
        for r in rows {
            let start = to.columns.len();
            let mut add = |c: usize, v: f64| {
                let g = group[c];
                if g == NONE {
                    return;
                }
                let at = to.columns[start..].iter().position(|&c| c == g as i32);
                match at {
                    Some(at) => to.values[start + at] += v,
                    None => to.push(g as usize, v),
                }
            };
            add(r, 1.0);
            let is_strong = |&(c, v): &(usize, f64)| strong(r, c, v);
            // Weak ones count for the diagonal, which keeps the sum of the row.
            let own: f64 = a.row(r).filter(|e| !is_strong(e)).map(|e| e.1).sum();
            let others: f64 = a.row(r).filter(is_strong).map(|e| e.1.abs()).sum();
            if others > 0.0 {
                let factor = -4.0 / 3.0 / (own.abs() + others);
                add(r, factor * own);
                a.row(r)
                    .filter(is_strong)
                    .for_each(|(c, v)| add(c, factor * v));
            }
            to.end_row();
        }
    });
    let down = up.transposed();
    let smaller = down.times(&a.times(&up));
    let fits = smaller.columns.len().max(up.columns.len()) < i32::MAX as usize;
    let finite = smaller.values.iter().all(|v| v.is_finite());
    (fits && finite).then_some((down, up, smaller))
}

/// Not in a group.
const NONE: u32 = u32::MAX;

/// Puts each row in a group with those it is strongly connected to, and counts the groups.
/// Rows without such connections are in none, since smoothing is enough for them.
fn groups(a: &Csr, strong: &impl Fn(usize, usize, f64) -> bool) -> (Vec<u32>, usize) {
    let n = a.rows();
    let near = |r: usize| {
        let row = a.row(r).filter(move |&(c, v)| strong(r, c, v));
        row.map(|e| e.0)
    };
    let mut group = vec![NONE; n];
    let mut count = 0;
    // Rows with all of their neighbors, where none of them has a group yet.
    for r in 0..n {
        let free = group[r] == NONE && near(r).all(|c| group[c] == NONE);
        if free && near(r).next().is_some() {
            group[r] = count;
            near(r).for_each(|c| group[c] = count);
            count += 1;
        }
    }
    // Most others are next to one of these.
    let first = group.clone();
    for (r, group) in group.iter_mut().enumerate() {
        if *group == NONE {
            let strength = |e: &(usize, f64)| e.1 * e.1;
            let next_to = a
                .row(r)
                .filter(|&(c, v)| strong(r, c, v) && first[c] != NONE);
            let best = next_to.max_by(|x, y| strength(x).total_cmp(&strength(y)));
            *group = best.map_or(NONE, |(c, _)| first[c]);
        }
    }
    for r in 0..n {
        if group[r] == NONE && near(r).next().is_some() {
            group[r] = count;
            for c in near(r) {
                if group[c] == NONE {
                    group[c] = count;
                }
            }
            count += 1;
        }
    }
    (group, count as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(a: &Csr) -> Vec<Vec<f64>> {
        let mut m = vec![vec![0.0; a.cols]; a.rows()];
        for (r, row) in m.iter_mut().enumerate() {
            a.row(r).for_each(|(c, v)| row[c] += v);
        }
        m
    }

    fn times(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let element = |row: &Vec<f64>, c| row.iter().zip(b).map(|(v, b)| v * b[c]).sum();
        let row = |row| (0..b[0].len()).map(|c| element(row, c)).collect();
        a.iter().map(row).collect()
    }

    fn same(a: &[Vec<f64>], b: &[Vec<f64>]) -> bool {
        let pairs = a.iter().flatten().zip(b.iter().flatten());
        a.len() == b.len() && pairs.into_iter().all(|(a, b)| (a - b).abs() < 1e-9)
    }

    /// A square grid with `n` rows and columns, where nothing leaves at the border.
    fn plate(n: usize, extra: f64) -> Csr {
        Csr::build(n * n, n * n, |rows, to| {
            for r in rows {
                let (x, y) = (r % n, r / n);
                let near = [
                    (y > 0).then(|| r - n),
                    (x > 0).then(|| r - 1),
                    (x + 1 < n).then(|| r + 1),
                    (y + 1 < n).then(|| r + n),
                ];
                let near = near.into_iter().flatten();
                to.push(r, near.clone().count() as f64 + extra);
                near.for_each(|c| to.push(c, -1.0));
                to.end_row();
            }
        })
    }

    #[test]
    fn hierarchy_is_consistent() {
        let levels = levels(plate(70, 0.0)); // more rows than one thread takes
        assert!(levels.len() >= 3, "{}", levels.len());
        for pair in levels.windows(2) {
            let Next::Coarser { down, up } = &pair[0].next else {
                panic!("not the last level");
            };
            let (a, n) = (&pair[0].a, pair[0].a.rows());
            assert!(pair[1].a.rows() * 3 < n);
            assert_eq!((up.rows(), up.cols), (n, pair[1].a.rows()));
            let (down, up) = (dense(down), dense(up));
            for (r, row) in up.iter().enumerate() {
                assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12, "row {r}");
                assert!((0..row.len()).all(|c| down[c][r] == row[c]), "row {r}");
            }
            if n < 1000 {
                assert!(same(
                    &times(&down, &times(&dense(a), &up)),
                    &dense(&pair[1].a)
                ));
            }
        }
    }

    #[test]
    fn refreshing_matches_a_new_hierarchy() {
        let mut old = levels(plate(70, 0.01));
        let new = levels(plate(70, 0.01));
        // Twice the values change nothing, since the largest becomes 1.
        old.iter_mut().for_each(Level::forget);
        let twice = plate(70, 0.01).values.iter().map(|v| 2.0 * v).collect();
        assert!(refresh(&mut old, twice));
        for (old, new) in old.iter().zip(&new) {
            let close = |a: &[f64], b: &[f64]| {
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12)
            };
            assert!(close(&old.a.values, &new.a.values) && close(&old.weights, &new.weights));
        }
        // Others give the product of the new matrix with the old way between levels.
        let other = plate(70, 0.3);
        assert!(refresh(&mut old, other.values));
        for pair in old.windows(2).filter(|p| p[0].a.rows() < 1000) {
            let Next::Coarser { down, up } = &pair[0].next else {
                panic!("not the last level");
            };
            let product = times(&dense(down), &times(&dense(&pair[0].a), &dense(up)));
            assert!(same(&product, &dense(&pair[1].a)));
        }
    }

    #[test]
    fn small_matrices_are_inverted() {
        let a = plate(9, 0.1);
        let product = times(&dense(&a), &dense(&a.inverse().unwrap()));
        let one = |r| (0..81).map(|c| f64::from(u8::from(c == r))).collect();
        assert!(same(&product, &(0..81).map(one).collect::<Vec<_>>()));
        assert!(plate(9, 0.0).inverse().is_none()); // singular
    }
}
