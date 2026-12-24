//! Eigenvalues of small non-symmetric matrices, on the CPU.
//!
//! This is the QR algorithm for matrices that are zero below the first subdiagonal
//! (Hessenberg). It chases several small bulges at once, and looks for eigenvalues that are
//! already done in a window at the end ("aggressive early deflation"), after K. Braman,
//! R. Byers and R. Mathias, "The multishift QR algorithm" I and II, 2002. LAPACK's `hseqr`
//! uses the same ideas.
//!
//! `general.rs` uses the parts of it for large matrices, where most of the work is on the GPU.
//!
//! A reflector is `h = 1 - tau * v * v^H`, where `v` starts with 1.

use num_complex::Complex;
use std::ops::{Add, AddAssign, Div, Index, IndexMut, Mul, Neg, Sub, SubAssign};

/// `f32` or `f64`.
pub trait Real:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The relative distance between two numbers.
    const EPSILON: Self;
    /// Numbers below are as good as zero, for matrices with elements around 1.
    const TINY: Self;
    fn new(x: f64) -> Self;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn max(self, other: Self) -> Self;
    fn min(self, other: Self) -> Self;
}

/// The elements of a matrix: real or complex.
pub trait Element:
    Copy
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
{
    type R: Real;
    const ZERO: Self;
    const ONE: Self;
    fn of(re: Self::R, im: Self::R) -> Self;
    fn re(self) -> Self::R;
    fn im(self) -> Self::R;
    fn conj(self) -> Self;
    fn times(self, x: Self::R) -> Self;
    /// `None` for negative real numbers.
    fn root(self) -> Option<Self>;
    /// Within a factor of 1.5 of the absolute value.
    fn measure(self) -> Self::R {
        self.re().abs() + self.im().abs()
    }
    fn complex(self) -> Complex<Self::R> {
        Complex::new(self.re(), self.im())
    }
}

macro_rules! numbers {
    ($($t:ident, $tiny:expr;)*) => {$(
        impl Real for $t {
            const EPSILON: Self = $t::EPSILON;
            const TINY: Self = $tiny;
            fn new(x: f64) -> Self { x as $t }
            fn abs(self) -> Self { $t::abs(self) }
            fn sqrt(self) -> Self { $t::sqrt(self) }
            fn max(self, other: Self) -> Self { $t::max(self, other) }
            fn min(self, other: Self) -> Self { $t::min(self, other) }
        }
        impl Element for $t {
            type R = $t;
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            fn of(re: $t, _: $t) -> Self { re }
            fn re(self) -> $t { self }
            fn im(self) -> $t { 0.0 }
            fn conj(self) -> Self { self }
            fn times(self, x: $t) -> Self { self * x }
            fn root(self) -> Option<Self> { (self >= 0.0).then(|| self.sqrt()) }
        }
        impl Element for Complex<$t> {
            type R = $t;
            const ZERO: Self = Complex::new(0.0, 0.0);
            const ONE: Self = Complex::new(1.0, 0.0);
            fn of(re: $t, im: $t) -> Self { Complex::new(re, im) }
            fn re(self) -> $t { self.re }
            fn im(self) -> $t { self.im }
            fn conj(self) -> Self { Complex::new(self.re, -self.im) }
            fn times(self, x: $t) -> Self { Complex::new(self.re * x, self.im * x) }
            fn root(self) -> Option<Self> { Some(self.sqrt()) }
        }
    )*};
}
// The smallest normal numbers, divided by the rounding error.
numbers! {
    f32, f32::MIN_POSITIVE / f32::EPSILON;
    f64, f64::MIN_POSITIVE / f64::EPSILON;
}

/// A square matrix, column by column.
#[derive(Clone, Debug)]
pub struct Square<T> {
    pub data: Vec<T>,
    pub n: usize,
    /// From one column to the next.
    pub ld: usize,
}

impl<T: Element> Square<T> {
    pub fn zero(n: usize) -> Self {
        // Distances that are multiples of large powers of two would put many elements of a row
        // into the same place of the cache.
        let ld = if n < 64 { n } else { ((n / 8 + 1) | 1) * 8 };
        Square {
            data: vec![T::ZERO; n * ld],
            n,
            ld,
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut one = Self::zero(n);
        for i in 0..n {
            one[(i, i)] = T::ONE;
        }
        one
    }

    /// The part with the same rows and columns.
    fn part(&self, from: usize, to: usize) -> Self {
        let mut part = Self::zero(to - from);
        let columns = self.data.chunks_exact(self.ld).skip(from);
        for (to_column, column) in part.data.chunks_exact_mut(part.ld).zip(columns) {
            to_column[..to - from].copy_from_slice(&column[from..to]);
        }
        part
    }

    fn set_part(&mut self, from: usize, part: &Self) {
        let columns = self.data.chunks_exact_mut(self.ld).skip(from);
        for (to, column) in columns.zip(part.data.chunks_exact(part.ld)) {
            to[from..from + part.n].copy_from_slice(&column[..part.n]);
        }
    }

    /// Multiplies `rows` of the columns from `at` on by `b`, from the right.
    fn multiply(&mut self, rows: std::ops::Range<usize>, at: usize, b: &Self) {
        let len = rows.len();
        if len == 0 {
            return;
        }
        let columns = &mut self.data[at * self.ld..][..b.n * self.ld];
        let mut old = Vec::with_capacity(len * b.n);
        for column in columns.chunks_exact(self.ld) {
            old.extend_from_slice(&column[rows.clone()]);
        }
        for (column, factors) in columns
            .chunks_exact_mut(self.ld)
            .zip(b.data.chunks_exact(b.ld))
        {
            let to = &mut column[rows.clone()];
            to.fill(T::ZERO);
            for (x, &f) in old.chunks_exact(len).zip(factors) {
                add_scaled(to, x, f);
            }
        }
    }
}

impl<T> Index<(usize, usize)> for Square<T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, (i, j): (usize, usize)) -> &T {
        &self.data[i + j * self.ld]
    }
}

impl<T> IndexMut<(usize, usize)> for Square<T> {
    #[inline(always)]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut T {
        &mut self.data[i + j * self.ld]
    }
}

#[inline(always)]
fn add_scaled<T: Element>(to: &mut [T], x: &[T], f: T) {
    for (to, &x) in to.iter_mut().zip(x) {
        *to += x * f;
    }
}

/// The sum of `conj(x) * y`. With several sums, so that the compiler can use vectors.
#[inline(always)]
fn inner<T: Element>(x: &[T], y: &[T]) -> T {
    const LANES: usize = 16;
    let mut sums = [T::ZERO; LANES];
    let ((xs, x_rest), (ys, y_rest)) = (x.as_chunks::<LANES>(), y.as_chunks::<LANES>());
    let rest = x_rest.iter().zip(y_rest);
    let rest = rest.fold(T::ZERO, |s, (&x, &y)| s + x.conj() * y);
    for (x, y) in xs.iter().zip(ys) {
        for i in 0..LANES {
            sums[i] += x[i].conj() * y[i];
        }
    }
    sums.into_iter().fold(rest, |s, x| s + x)
}

/// Makes a reflector with `h^H * x = (beta, 0, ...)`. Replaces `x` by `v`, and returns `beta`
/// and `tau`.
#[inline(always)]
fn reflector<T: Element>(x: &mut [T]) -> (T, T) {
    let largest = x.iter().fold(T::R::new(0.0), |m, x| m.max(x.measure()));
    let first = x[0];
    x[0] = T::ONE;
    let zero = T::R::new(0.0);
    if !(largest > T::R::TINY) || x.len() == 1 {
        x[1..].fill(T::ZERO);
        return (first, T::ZERO);
    }
    // Squares could be too small or too large otherwise.
    let scale = T::R::new(1.0) / largest;
    let alpha = first.times(scale);
    let mut squares = zero;
    for x in &mut x[1..] {
        *x = x.times(scale);
        squares = squares + x.re() * x.re() + x.im() * x.im();
    }
    if squares == zero && alpha.im() == zero {
        return (first, T::ZERO);
    }
    let length = (alpha.re() * alpha.re() + alpha.im() * alpha.im() + squares).sqrt();
    let beta = if alpha.re() > zero { -length } else { length };
    let tau = T::of((beta - alpha.re()) / beta, -alpha.im() / beta);
    // 1 / (alpha - beta)
    let d = alpha - T::of(beta, zero);
    let inverse = d
        .conj()
        .times(T::R::new(1.0) / (d.re() * d.re() + d.im() * d.im()));
    for x in &mut x[1..] {
        *x = *x * inverse;
    }
    (T::of(beta * largest, zero), tau)
}

/// `h^H * a` for the rows from `at` on, and these columns.
#[inline(always)]
fn from_left<T: Element>(
    a: &mut Square<T>,
    at: usize,
    columns: std::ops::Range<usize>,
    v: &[T],
    tau: T,
) {
    if columns.is_empty() {
        return;
    }
    let (n, tau) = (a.ld, tau.conj());
    let all = &mut a.data[columns.start * n..columns.end * n];
    if let [_, v1, v2] = *v {
        let (c1, c2) = (v1.conj(), v2.conj());
        for column in all.chunks_exact_mut(n) {
            let x: &mut [T; 3] = (&mut column[at..at + 3]).try_into().unwrap();
            let s = (x[0] + c1 * x[1] + c2 * x[2]) * tau;
            x[0] -= s;
            x[1] -= s * v1;
            x[2] -= s * v2;
        }
        return;
    }
    for column in all.chunks_exact_mut(n) {
        let x = &mut column[at..at + v.len()];
        let s = inner(v, x) * tau;
        add_scaled(x, v, -s);
    }
}

/// `a * h` for the columns from `at` on, and these rows.
#[inline(always)]
fn from_right<T: Element>(
    a: &mut Square<T>,
    at: usize,
    rows: std::ops::Range<usize>,
    v: &[T],
    tau: T,
) {
    let n = a.ld;
    let all = &mut a.data[at * n..(at + v.len()) * n];
    if let [_, v1, v2] = *v {
        let (c0, rest) = all.split_at_mut(n);
        let (c1, c2) = rest.split_at_mut(n);
        let (c0, c1, c2) = (&mut c0[rows.clone()], &mut c1[rows.clone()], &mut c2[rows]);
        let (t1, t2) = (tau * v1.conj(), tau * v2.conj());
        for ((x0, x1), x2) in c0.iter_mut().zip(c1).zip(c2) {
            let s = *x0 + *x1 * v1 + *x2 * v2;
            *x0 -= s * tau;
            *x1 -= s * t1;
            *x2 -= s * t2;
        }
        return;
    }
    let mut sums = vec![T::ZERO; rows.len()];
    for (column, &v) in all.chunks_exact(n).zip(v) {
        add_scaled(&mut sums, &column[rows.clone()], v);
    }
    for (column, &v) in all.chunks_exact_mut(n).zip(v) {
        add_scaled(&mut column[rows.clone()], &sums, -(tau * v.conj()));
    }
}

/// Brings the first `m` rows and columns into Hessenberg form, and multiplies `z` by the same
/// reflectors. Other columns of `a` belong to the same matrix.
#[inline(always)]
fn reduce<T: Element>(a: &mut Square<T>, m: usize, mut z: Option<&mut Square<T>>) {
    for k in 0..m.saturating_sub(2) {
        let mut v = a.data[k * a.ld + k + 1..k * a.ld + m].to_vec();
        let (beta, tau) = reflector(&mut v);
        a.data[k * a.ld + k + 1..k * a.ld + m].fill(T::ZERO);
        a[(k + 1, k)] = beta;
        if tau == T::ZERO {
            continue;
        }
        from_left(a, k + 1, k + 1..a.n, &v, tau);
        from_right(a, k + 1, 0..m, &v, tau);
        if let Some(z) = &mut z {
            from_right(z, k + 1, 0..z.n, &v, tau);
        }
    }
}

/// Half the difference of the diagonal, and how far the eigenvalues are from its mean. `None`
/// if these are a pair of complex numbers, and the matrix is real.
#[inline(always)]
fn halves<T: Element>([a, b, c, d]: [T; 4]) -> (T, Option<T>, T::R) {
    let p = (a - d).times(T::R::new(0.5));
    let scale = p.measure().max(b.measure()).max(c.measure());
    if !(scale > T::R::new(0.0)) {
        return (p, Some(T::ZERO), scale);
    }
    let down = T::R::new(1.0) / scale;
    let (q, b, c) = (p.times(down), b.times(down), c.times(down));
    let square = q * q + b * c;
    match square.root() {
        Some(root) => (p, Some(root.times(scale)), scale),
        None => (p, None, (-square.re()).sqrt() * scale),
    }
}

/// The eigenvalues of a matrix of size 2. For a pair of complex numbers, the one with the
/// positive imaginary part comes first.
pub fn pair<T: Element>([a, b, c, d]: [T; 4]) -> [Complex<T::R>; 2] {
    let half = T::R::new(0.5);
    let middle = a.times(half) + d.times(half);
    match halves([a, b, c, d]) {
        (p, Some(root), _) => {
            // The larger one first, and the other from the product, without cancellation.
            let same = p.re() * root.re() + p.im() * root.im() >= T::R::new(0.0);
            let z = if same { p + root } else { p - root };
            let other = if z == T::ZERO {
                T::ZERO
            } else {
                -divide(b * c, z)
            };
            [(d + z).complex(), (d + other).complex()]
        }
        (_, None, im) => [
            Complex::new(middle.re(), im),
            Complex::new(middle.re(), -im),
        ],
    }
}

#[inline(always)]
fn divide<T: Element>(a: T, b: T) -> T {
    let scale = T::R::new(1.0) / b.measure();
    let b = b.times(scale);
    let square = b.re() * b.re() + b.im() * b.im();
    (a.times(scale) * b.conj()).times(T::R::new(1.0) / square)
}

/// How far a change of rows and columns reaches: from the first row, and to the last column.
#[derive(Clone, Copy)]
struct Reach {
    first: usize,
    end: usize,
}

/// Makes the 2x2 block at `k` triangular, if its eigenvalues are of the same type as the
/// elements.
fn split<T: Element>(h: &mut Square<T>, z: Option<&mut Square<T>>, k: usize, reach: Reach) {
    let block = [h[(k, k)], h[(k, k + 1)], h[(k + 1, k)], h[(k + 1, k + 1)]];
    if block[2] == T::ZERO {
        return;
    }
    let (p, Some(root), _) = halves(block) else {
        return;
    };
    let same = p.re() * root.re() + p.im() * root.im() >= T::R::new(0.0);
    let mut v = [if same { p + root } else { p - root }, block[2]];
    let (_, tau) = reflector(&mut v);
    from_left(h, k, k..reach.end, &v, tau);
    from_right(h, k, reach.first..k + 2, &v, tau);
    if let Some(z) = z {
        from_right(z, k, 0..z.n, &v, tau);
    }
    h[(k + 1, k)] = T::ZERO;
}

/// Exchanges neighbouring diagonal blocks of a triangular matrix: `p` rows at `k`, and the
/// next `q`. Returns whether that was accurate enough. If not, nothing changes.
fn exchange<T: Element>(
    t: &mut Square<T>,
    z: &mut Square<T>,
    k: usize,
    p: usize,
    q: usize,
) -> bool {
    let m = p + q;
    let mut block = t.part(k, k + m);
    // The columns of (x, scale) span what belongs to the second block: a * x - x * b = -c.
    let mut span = [[T::ZERO; 4]; 2];
    if m == 2 {
        span[0][0] = block[(0, 1)];
        span[0][1] = block[(1, 1)] - block[(0, 0)];
    } else {
        // One equation for each element of x.
        let mut rows = [[T::ZERO; 5]; 4];
        let count = p * q;
        for j in 0..q {
            for i in 0..p {
                let row = &mut rows[i + j * p];
                for l in 0..p {
                    row[l + j * p] += block[(i, l)];
                }
                for l in 0..q {
                    row[i + l * p] -= block[(p + l, p + j)];
                }
                row[4] = -block[(i, p + j)];
            }
        }
        let x = solve(&mut rows, count);
        let largest = x.iter().fold(T::R::new(1.0), |m, x| m.max(x.measure()));
        let scale = T::R::new(1.0) / largest;
        for (j, column) in span.iter_mut().enumerate().take(q) {
            for i in 0..p {
                column[i] = x[i + j * p].times(scale);
            }
            column[p + j] = T::of(scale, T::R::new(0.0));
        }
    }
    let norm = block
        .data
        .iter()
        .fold(T::R::new(0.0), |m, x| m.max(x.measure()));
    let mut reflectors = [([T::ZERO; 4], T::ZERO); 2];
    for j in 0..q {
        let mut v = span[j];
        let (_, tau) = reflector(&mut v[j..m]);
        if j == 0 && q == 2 {
            let s = inner(&v[..m], &span[1][..m]) * tau.conj();
            add_scaled(&mut span[1][..m], &v[..m], -s);
        }
        from_left(&mut block, j, 0..m, &v[j..m], tau);
        from_right(&mut block, j, 0..m, &v[j..m], tau);
        reflectors[j] = (v, tau);
    }
    let limit = T::R::new(20.0) * T::R::EPSILON * norm;
    let below = (0..q).flat_map(|j| (q..m).map(move |i| (i, j)));
    if !below.clone().all(|at| block[at].measure() <= limit) {
        return false;
    }
    let n = t.n;
    for (j, (v, tau)) in reflectors.iter().enumerate().take(q) {
        from_left(t, k + j, k..n, &v[j..m], *tau);
        from_right(t, k + j, 0..k + m, &v[j..m], *tau);
        from_right(z, k + j, 0..z.n, &v[j..m], *tau);
    }
    for (i, j) in below {
        t[(k + i, k + j)] = T::ZERO;
    }
    // Rounding can turn a complex pair into real numbers.
    let reach = Reach { first: 0, end: n };
    if q == 2 {
        split(t, Some(z), k, reach);
    }
    if p == 2 {
        split(t, Some(z), k + q, reach);
    }
    true
}

/// Solves up to four equations. The last element of each row is its right-hand side.
fn solve<T: Element>(rows: &mut [[T; 5]; 4], n: usize) -> [T; 4] {
    let all = rows[..n].iter().flat_map(|r| &r[..n]);
    let norm = all.fold(T::R::new(0.0), |m, x| m.max(x.measure()));
    let smallest = (T::R::EPSILON * norm).max(T::R::TINY);
    let mut order = [0, 1, 2, 3];
    for k in 0..n {
        let (mut best, mut size) = ((k, k), T::R::new(-1.0));
        for (i, row) in rows.iter().enumerate().take(n).skip(k) {
            for (j, x) in row.iter().enumerate().take(n).skip(k) {
                if x.measure() > size {
                    (best, size) = ((i, j), x.measure());
                }
            }
        }
        rows.swap(k, best.0);
        order.swap(k, best.1);
        for row in rows.iter_mut() {
            row.swap(k, best.1);
        }
        if size < smallest {
            rows[k][k] = T::of(smallest, T::R::new(0.0));
        }
        let pivot = rows[k];
        for row in rows.iter_mut().take(n).skip(k + 1) {
            let f = divide(row[k], pivot[k]);
            for j in k..5 {
                row[j] -= f * pivot[j];
            }
        }
    }
    let mut x = [T::ZERO; 4];
    for k in (0..n).rev() {
        let mut s = rows[k][4];
        for j in k + 1..n {
            s -= rows[k][j] * x[order[j]];
        }
        x[order[k]] = divide(s, rows[k][k]);
    }
    x
}

/// Whether the element below the diagonal can be zero, given the 2x2 block around it. The
/// second test is after M. Ahues and F. Tisseur, 1997.
pub fn negligible<T: Element>([a, b, c, d]: [T; 4]) -> bool {
    let (sub, sup) = (c.measure(), b.measure());
    if sub <= T::R::TINY {
        return true;
    }
    if !(sub <= T::R::EPSILON * (a.measure() + d.measure())) {
        return false;
    }
    let (ab, ba) = (sub.max(sup), sub.min(sup));
    let (one, other) = (d.measure(), (a - d).measure());
    let (aa, bb) = (one.max(other), one.min(other));
    let s = aa + ab;
    ba * (ab / s) <= T::R::TINY.max(T::R::EPSILON * (bb * (aa / s)))
}

/// The two shifts of a bulge.
pub type Shifts<T> = [Complex<<T as Element>::R>; 2];

/// The start of a bulge: the direction of `(h - s0) * (h - s1) * e`, for the 3x3 block at `k`
/// and the first unit vector `e`.
#[inline(always)]
fn start<T: Element>(h: &Square<T>, k: usize, rows: usize, [s0, s1]: Shifts<T>) -> [T; 3] {
    let at = |i: usize, j: usize| h[(k + i, k + j)];
    let zero = T::R::new(0.0);
    let (a, b, c, d) = (at(0, 0), at(0, 1), at(1, 0), at(1, 1));
    let first = a.complex();
    let to0 = T::of(first.re - s0.re, first.im - s0.im);
    let scale = to0.measure() + s1.im.abs() + c.measure();
    if scale == zero {
        return [T::ZERO; 3];
    }
    let c = c.times(T::R::new(1.0) / scale);
    let to1 = T::of(first.re - s1.re, first.im - s1.im).times(T::R::new(1.0) / scale);
    // For real elements, the shifts are both real or a pair, and `of` ignores this part.
    let mut x = to0 * to1 + b * c;
    if T::of(zero, T::R::new(1.0)) == T::ZERO {
        x -= T::of(s0.im * (s1.im / scale), zero);
    }
    let sum = T::of(s0.re + s1.re, s0.im + s1.im);
    let y = c * (a + d - sum);
    if rows == 2 {
        return [x, y, T::ZERO];
    }
    [x, y, c * at(2, 1)]
}

/// A part of the diagonal that bulges move through, and what they do to it.
pub struct Window<'a, T> {
    pub h: &'a mut Square<T>,
    /// Is multiplied by all reflectors.
    pub z: Option<&'a mut Square<T>>,
    /// Bulges move within these rows and columns.
    pub from: usize,
    pub to: usize,
    /// The matrix goes on after `to`.
    pub more: bool,
    /// What else of `h` changes with them.
    pub first: usize,
    pub end: usize,
}

impl<T: Element> Window<'_, T> {
    /// Reflects the three rows and columns after `k`.
    #[inline(always)]
    fn reflect(&mut self, k: usize, v: &[T], tau: T) {
        from_left(self.h, k, k..self.end, v, tau);
        from_right(
            self.h,
            k,
            self.first..(k + v.len() + 1).min(self.to),
            v,
            tau,
        );
        if let Some(z) = &mut self.z {
            from_right(z, k, 0..z.n, v, tau);
        }
    }

    /// The columns where the first bulge has to stop.
    fn stop(&self) -> usize {
        if self.more { self.to - 4 } else { self.to }
    }

    /// Moves a bulge from column `k` to column `stop`, or out of the matrix.
    #[inline(always)]
    fn chase(&mut self, k: usize, stop: usize) {
        for k in k..stop.min(self.to.saturating_sub(2)) {
            let len = (self.to - 1 - k).min(3);
            let at = k + 1 + k * self.h.ld;
            let mut v = [T::ZERO; 3];
            v[..len].copy_from_slice(&self.h.data[at..at + len]);
            let (beta, tau) = reflector(&mut v[..len]);
            self.h.data[at..at + len].fill(T::ZERO);
            self.h.data[at] = beta;
            self.reflect(k + 1, &v[..len], tau);
        }
    }

    /// Starts a bulge for each pair of shifts, and moves all as far as they get. The last one
    /// is then in the column that this returns, and the others are 3 apart.
    pub fn start(&mut self, shifts: &[Shifts<T>]) -> usize {
        with_vectors(|| {
            let mut stop = self.stop();
            for &shifts in shifts {
                let rows = (self.to - self.from).min(3);
                let mut v = start(self.h, self.from, rows, shifts);
                let (_, tau) = reflector(&mut v[..rows]);
                self.reflect(self.from, &v[..rows], tau);
                self.chase(self.from, stop);
                if self.more {
                    stop -= 3;
                }
            }
            stop + 3
        })
    }

    /// Moves `count` bulges. The last one is in column `from`, and the others are 3 apart.
    /// Returns where the last one is then.
    pub fn go_on(&mut self, count: usize) -> usize {
        with_vectors(|| {
            let mut stop = self.stop();
            for i in (0..count).rev() {
                self.chase(self.from + 3 * i, stop);
                if self.more {
                    stop -= 3;
                }
            }
            stop + 3
        })
    }
}

/// Compiles `f` for the vectors of newer CPUs too, and uses these if possible.
#[inline(always)]
fn with_vectors<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn newer<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: this CPU has both.
            return unsafe { newer(f) };
        }
    }
    f()
}

/// How many shifts to use for a matrix of this size, and the size of the window where finished
/// eigenvalues are looked for. For large matrices, LAPACK takes more. Here the GPU does the rest, and
/// with fewer, the CPU has less to do.
pub fn plan(n: usize) -> (usize, usize) {
    let shifts = match n {
        0..150 => 10,
        150..300 => 16,
        300..2000 => 32,
        2000..4000 => 48,
        _ => 64,
    };
    let window = shifts * 3 / 2;
    (shifts, window)
}

/// Up to here, a single bulge is enough.
const SMALL: usize = 60;
/// Of the window's eigenvalues, so many percent have to be done to look again right away.
pub const NIBBLE: usize = 14;

/// There was no progress for too long.
#[derive(Debug)]
pub struct Stuck;

/// How finding eigenvalues at the end went.
pub struct Found<T: Element> {
    /// So many are done.
    pub done: usize,
    /// The others, as far as they are known, in pairs.
    pub shifts: Vec<Shifts<T>>,
    /// If some are done: what the window has to be multiplied by, and the element to its left.
    pub change: Option<(Square<T>, T)>,
}

/// Looks for finished eigenvalues in the window `t` at the end of a matrix. `side` is the element
/// to the left of it. Changes `t` only if some are done.
pub fn deflate<T: Element>(window: &mut Square<T>, side: T) -> Found<T> {
    let n = window.n;
    let nothing = Found {
        done: 0,
        shifts: Vec::new(),
        change: None,
    };
    let mut t = window.clone();
    let mut z = Square::identity(n);
    if iterate(&mut t, Some(&mut z)).is_err() {
        return nothing;
    }
    // In triangular form, only the first row of `z` connects the window with the rest. Those
    // with a small enough element there are done. The others move to the start.
    let (mut left, mut kept) = (n, 0);
    while kept < left {
        let two = left > 1 && t[(left - 1, left - 2)] != T::ZERO;
        let size = 1 + usize::from(two);
        let at = left - size;
        let mut value = t[(left - 1, left - 1)].measure();
        let mut spike = (side * z[(0, at)]).measure();
        if two {
            value = value + t[(left - 1, at)].measure().sqrt() * t[(at, left - 1)].measure().sqrt();
            spike = spike.max((side * z[(0, left - 1)]).measure());
        }
        if value == T::R::new(0.0) {
            value = side.measure();
        }
        if spike <= T::R::TINY.max(T::R::EPSILON * value) {
            left = at;
            continue;
        }
        let mut k = at;
        while k > kept {
            let two = k > kept + 1 && t[(k - 1, k - 2)] != T::ZERO;
            let before = 1 + usize::from(two);
            if !exchange(&mut t, &mut z, k - before, before, size) {
                break;
            }
            k -= before;
        }
        if k > kept {
            break;
        }
        kept += size;
    }
    let mut values = Vec::with_capacity(left);
    diagonal(&t, 0, left, &mut values);
    let shifts = pairs::<T>(&values);
    if left == n {
        return Found { shifts, ..nothing };
    }
    let mut side = side;
    if left == 0 {
        side = T::ZERO;
    } else if side != T::ZERO {
        // Bring what is left back into Hessenberg form.
        let mut v: Vec<T> = (0..left).map(|i| side * z[(0, i)].conj()).collect();
        let (beta, tau) = reflector(&mut v);
        from_left(&mut t, 0, 0..n, &v, tau);
        from_right(&mut t, 0, 0..left, &v, tau);
        from_right(&mut z, 0, 0..n, &v, tau);
        reduce(&mut t, left, Some(&mut z));
        side = beta;
    }
    *window = t;
    Found {
        done: n - left,
        shifts,
        change: Some((z, side)),
    }
}

/// The eigenvalues of the triangular matrix from row `from` to `to`.
pub fn diagonal<T: Element>(
    t: &Square<T>,
    from: usize,
    to: usize,
    values: &mut Vec<Complex<T::R>>,
) {
    let mut k = from;
    while k < to {
        if k + 1 < to && t[(k + 1, k)] != T::ZERO {
            values.extend(pair([
                t[(k, k)],
                t[(k, k + 1)],
                t[(k + 1, k)],
                t[(k + 1, k + 1)],
            ]));
            k += 2;
        } else {
            values.push(t[(k, k)].complex());
            k += 1;
        }
    }
}

/// After so many rounds without any progress, others than the usual shifts are tried.
pub const PATIENCE: usize = 6;

/// Shifts that have little to do with the eigenvalues of the window. Some matrices, such as those that
/// only reorder elements, never change with the usual ones. `h` returns an element from the
/// diagonal or below it.
pub fn other_shifts<T: Element>(
    from: usize,
    to: usize,
    count: usize,
    h: impl Fn(usize, usize) -> T,
) -> Vec<Shifts<T>> {
    let rows = (from + 2..to).rev().step_by(2).take(count / 2);
    let shifts = rows.map(|i| {
        let size = h(i, i - 1).measure() + h(i - 1, i - 2).measure();
        let d = h(i, i).complex();
        let (re, im) = (T::R::new(0.75) * size, T::R::new(0.66) * size);
        [
            Complex::new(d.re + re, d.im + im),
            Complex::new(d.re + re, d.im - im),
        ]
    });
    shifts.collect()
}

/// Puts shifts together: complex pairs of real matrices, and any two others.
pub fn pairs<T: Element>(values: &[Complex<T::R>]) -> Vec<Shifts<T>> {
    let zero = T::R::new(0.0);
    let real = T::of(zero, T::R::new(1.0)) == T::ZERO;
    let mut all = Vec::with_capacity(values.len() / 2 + 1);
    let mut single: Option<Complex<T::R>> = None;
    let mut i = 0;
    while i < values.len() {
        let value = values[i];
        i += 1;
        if real && value.im != zero {
            all.push([value, values[i]]);
            i += 1;
        } else if let Some(other) = single.take() {
            all.push([other, value]);
        } else {
            single = Some(value);
        }
    }
    all
}

/// Makes the Hessenberg matrix `h` triangular, except for 2x2 blocks with a pair of complex
/// eigenvalues if it is real. With `z`, all of `h` is right then, and `z` is multiplied by the
/// same reflectors. Without, only these blocks are.
pub fn iterate<T: Element>(h: &mut Square<T>, mut z: Option<&mut Square<T>>) -> Result<(), Stuck> {
    let n = h.n;
    let all = z.is_some();
    let (mut to, mut tries) = (n, 0);
    while to > 0 {
        let mut from = to - 1;
        while from > 0 {
            let k = from - 1;
            if negligible([h[(k, k)], h[(k, from)], h[(from, k)], h[(from, from)]]) {
                h[(from, k)] = T::ZERO;
                break;
            }
            from -= 1;
        }
        let size = to - from;
        let reach = Reach {
            first: if all { 0 } else { from },
            end: if all { n } else { to },
        };
        if size <= 2 {
            if size == 2 {
                split(h, z.as_deref_mut(), from, reach);
            }
            (to, tries) = (from, 0);
            continue;
        }
        tries += 1;
        if tries > 300 {
            return Err(Stuck);
        }
        let mut shifts = Vec::new();
        let (count, window) = plan(size);
        if size > SMALL {
            let window = (window + tries / 6 * 8).min(size - 1);
            let at = to - window;
            let mut t = h.part(at, to);
            let found = deflate(&mut t, h[(at, at - 1)]);
            if let Some((v, side)) = found.change {
                h.set_part(at, &t);
                h[(at, at - 1)] = side;
                with_vectors(|| {
                    h.multiply(reach.first..at, at, &v);
                    if all {
                        multiply_left(h, at, to..n, &v);
                    }
                    if let Some(z) = &mut z {
                        z.multiply(0..z.n, at, &v);
                    }
                });
                to -= found.done;
                tries = 0;
            }
            if found.done * 100 > window * NIBBLE {
                continue;
            }
            shifts = found.shifts;
            // Those at the end are closest to being done.
            shifts.drain(..shifts.len().saturating_sub(count / 2));
        }
        // The end can have changed.
        let end = [
            h[(to - 2, to - 2)],
            h[(to - 2, to - 1)],
            h[(to - 1, to - 2)],
            h[(to - 1, to - 1)],
        ];
        if tries % PATIENCE == 0 {
            shifts = other_shifts(from, to, count, |i, j| h[(i, j)]);
        } else if shifts.is_empty() {
            shifts = pairs::<T>(&pair(end));
        }
        let mut window = Window {
            h: &mut *h,
            z: z.as_deref_mut(),
            from,
            to,
            more: false,
            first: reach.first,
            end: if all { n } else { to },
        };
        window.start(&shifts);
    }
    Ok(())
}

/// Multiplies the rows from `at` on of these columns by `v^H`, from the left.
#[inline(always)]
fn multiply_left<T: Element>(
    h: &mut Square<T>,
    at: usize,
    columns: std::ops::Range<usize>,
    v: &Square<T>,
) {
    let n = h.ld;
    for column in h.data[columns.start * n..columns.end * n].chunks_exact_mut(n) {
        let x = &mut column[at..at + v.n];
        let old = x.to_vec();
        for (x, v) in x.iter_mut().zip(v.data.chunks_exact(v.ld)) {
            *x = inner(v, &old);
        }
    }
}

/// The eigenvalues of any matrix, which is overwritten. Real matrices have complex ones in
/// pairs, one after the other, and first the one with the positive imaginary part.
pub fn eigenvalues<T: Element>(a: &mut Square<T>) -> Result<Vec<Complex<T::R>>, Stuck> {
    with_vectors(|| reduce(a, a.n, None));
    values(a)
}

/// Like `eigenvalues`, for a matrix in Hessenberg form.
pub fn values<T: Element>(h: &mut Square<T>) -> Result<Vec<Complex<T::R>>, Stuck> {
    iterate(h, None)?;
    let mut values = Vec::with_capacity(h.n);
    diagonal(h, 0, h.n, &mut values);
    Ok(values)
}

/// Makes any matrix triangular, in the same way as [`iterate`]. Also returns what it is
/// multiplied by: with `z`, the original is `z * a * z^H`.
pub fn triangular<T: Element>(a: &mut Square<T>) -> Result<Square<T>, Stuck> {
    let mut z = Square::identity(a.n);
    with_vectors(|| reduce(a, a.n, Some(&mut z)));
    iterate(a, Some(&mut z))?;
    Ok(z)
}

/// Balances a matrix: multiplying column `i` by 2 to the power of `x[i]`, and dividing row `i` by
/// it, keeps the eigenvalues, and makes both similar in size. That loses fewer digits if they
/// were very different. Takes the sums of the sizes of all elements that are not on the diagonal,
/// for each row and column. `None` if they are similar already.
///
/// This changes all of them at once, so each only goes half of the way.
pub fn balance(rows: &[f64], columns: &[f64]) -> Option<Vec<i32>> {
    let power = |(&r, &c): (&f64, &f64)| {
        let known = r > 0.0 && c > 0.0;
        if known {
            ((r.log2() - c.log2()) / 4.0).round() as i32
        } else {
            0
        }
    };
    let powers: Vec<i32> = rows.iter().zip(columns).map(power).collect();
    powers.iter().any(|&x| x != 0).then_some(powers)
}
