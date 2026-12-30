//! Matrix products for small nets, on any vector instructions the machine has.

use super::dense::Layer;
use crate::simd::{Vector, dispatch};
use std::cell::RefCell;

#[cfg(target_arch = "x86_64")]
mod bytes;

/// Rows of outputs are padded to a multiple of this, so that they are whole vectors everywhere.
pub const PAD: usize = 16;

pub const fn padded(n: usize) -> usize {
    n.next_multiple_of(PAD)
}

/// A cache line of numbers.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
struct Line([f32; PAD]);

/// Working memory on cache line boundaries. Buffers are recycled per thread, so taking one is
/// cheap, and what is in it at first is left over from earlier use.
#[derive(Debug)]
pub struct Buffer {
    lines: Vec<Line>,
    len: usize,
}

thread_local! {
    static FREE: RefCell<Vec<Vec<Line>>> = const { RefCell::new(Vec::new()) };
}

impl Buffer {
    pub fn new(len: usize) -> Buffer {
        let mut lines = FREE.try_with(|f| f.borrow_mut().pop()).ok().flatten().unwrap_or_default();
        if lines.len() < len.div_ceil(PAD) {
            lines.resize(len.div_ceil(PAD), Line([0.0; PAD]));
        }
        Buffer { lines, len }
    }

    pub fn zeros(len: usize) -> Buffer {
        let mut b = Buffer::new(len);
        b.fill(0.0);
        b
    }
}

/// Buffers a thread keeps for later. A net needs about ten at a time.
const KEPT: usize = 32;

impl Drop for Buffer {
    fn drop(&mut self) {
        let lines = std::mem::take(&mut self.lines);
        // Fails only when the thread is ending.
        let _ = FREE.try_with(|f| {
            let mut free = f.borrow_mut();
            if free.len() < KEPT {
                free.push(lines);
            }
        });
    }
}

impl Clone for Buffer {
    fn clone(&self) -> Buffer {
        let mut b = Buffer::new(self.len);
        b.copy_from_slice(self);
        b
    }
}

impl std::ops::Deref for Buffer {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        // SAFETY: `lines` holds at least `len` numbers, one after the other.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.len) }
    }
}

impl std::ops::DerefMut for Buffer {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }
}

/// How a product is written to its output.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Write {
    /// Add to what is there instead of replacing it.
    pub add: bool,
    /// Then replace negative numbers by 0.
    pub relu: bool,
}

/// A layer `y = W x + b` prepared for fast products.
#[derive(Clone, Debug)]
pub struct Matrix {
    n_in: usize,
    /// Padded.
    n_out: usize,
    /// The outputs are cut into panels of a few vectors. A panel holds, input by input, the
    /// weights of its outputs side by side.
    panels: Buffer,
    bias: Option<Buffer>,
    #[cfg(target_arch = "x86_64")]
    bytes: Option<bytes::ByteMatrix>,
}

impl Matrix {
    pub fn new(l: &Layer) -> Matrix {
        Matrix::of_inputs(l, (0..l.n_in).map(Some)).with_bias(&l.b)
    }

    /// The part of the layer that reads these of its inputs, without the bias. `None` stands
    /// for an input the layer does not have, whose weights are 0.
    pub fn of_inputs(l: &Layer, inputs: impl Iterator<Item = Option<usize>>) -> Matrix {
        let inputs: Vec<Option<usize>> = inputs.collect();
        let n_out = padded(l.n_out);
        let mut panels = Buffer::zeros(inputs.len() * n_out);
        let size = panel_len();
        for (p, panel) in panels.chunks_mut(inputs.len().max(1) * size).enumerate() {
            let outputs = panel.len() / inputs.len();
            for (weights, i) in panel.chunks_exact_mut(outputs).zip(&inputs) {
                let Some(i) = i else { continue };
                for (w, o) in weights.iter_mut().zip(p * size..l.n_out) {
                    *w = l.w[o * l.n_in + i];
                }
            }
        }
        Matrix {
            n_in: inputs.len(),
            n_out,
            panels,
            bias: None,
            #[cfg(target_arch = "x86_64")]
            bytes: None,
        }
    }

    /// From now on multiplies bytes, if the machine has instructions for that: faster, but a
    /// little off. `signed` says whether inputs can be negative.
    pub fn round(&mut self, signed: bool) {
        #[cfg(target_arch = "x86_64")]
        {
            self.bytes = bytes::ByteMatrix::new(self, signed);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = signed;
    }

    pub fn with_bias(self, b: &[f32]) -> Matrix {
        Matrix { bias: Some(padded_copy(b)), ..self }
    }

    pub fn n_in(&self) -> usize {
        self.n_in
    }

    /// Length of a row of outputs, padding included.
    pub fn n_out(&self) -> usize {
        self.n_out
    }

    /// The products with rows of `x` that start `stride` apart, one after the other in `out`.
    pub fn apply(&self, x: &[f32], stride: usize, out: &mut [f32], write: Write) {
        let n = out.len() / self.n_out;
        assert!(
            out.len() == n * self.n_out && (n == 0 || x.len() >= (n - 1) * stride + self.n_in),
            "a product with buffers of the wrong size"
        );
        #[cfg(target_arch = "x86_64")]
        if let Some(b) = &self.bytes {
            return b.apply(self, n, x, stride, out, write);
        }
        products(self, n, x, stride, out, write);
    }

    /// The product with a single row.
    pub fn row(&self, x: &[f32], out: &mut [f32], write: Write) {
        self.apply(x, 0, &mut out[..self.n_out], write);
    }
}

/// A copy with zeros up to a multiple of [`PAD`].
pub fn padded_copy(x: &[f32]) -> Buffer {
    let mut b = Buffer::zeros(padded(x.len()));
    b[..x.len()].copy_from_slice(x);
    b
}

/// `R` rows of inputs, a panel of `Z` vectors of outputs.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn block<V: Vector, const R: usize, const Z: usize>(
    n_in: usize,
    w: *const f32,
    b: *const f32,
    x: *const f32,
    stride: usize,
    out: *mut f32,
    n_out: usize,
    write: Write,
) {
    unsafe {
        let mut sum = [[V::splat(0.0); Z]; R];
        for r in 0..R {
            for z in 0..Z {
                if write.add {
                    sum[r][z] = V::load(out.add(r * n_out + z * V::LANES));
                }
                if !b.is_null() {
                    sum[r][z] = sum[r][z].add(V::load(b.add(z * V::LANES)));
                }
            }
        }
        for i in 0..n_in {
            let mut w_i = [V::splat(0.0); Z];
            for z in 0..Z {
                w_i[z] = V::load(w.add((i * Z + z) * V::LANES));
            }
            for r in 0..R {
                let x = V::splat(*x.add(r * stride + i));
                for z in 0..Z {
                    sum[r][z] = w_i[z].mul_add(x, sum[r][z]);
                }
            }
        }
        for r in 0..R {
            for z in 0..Z {
                let y = if write.relu { sum[r][z].max(V::splat(0.0)) } else { sum[r][z] };
                y.store(out.add(r * n_out + z * V::LANES));
            }
        }
    }
}

#[inline(always)]
unsafe fn products_with<V: Vector>(m: &Matrix, n: usize, x: &[f32], stride: usize, out: &mut [f32], write: Write) {
    let (n_in, n_out) = (m.n_in, m.n_out);
    let mut o = 0;
    while o < n_out {
        let z = ((n_out - o) / V::LANES).min(V::PANEL);
        let mut r = 0;
        while r < n {
            let rows = (n - r).min(V::ROWS);
            // SAFETY: `Matrix::apply` has checked the sizes.
            unsafe {
                let w = m.panels.as_ptr().add(o * n_in);
                let b = m.bias.as_ref().map_or(std::ptr::null(), |b| b.as_ptr().add(o));
                let (x, out) = (x.as_ptr().add(r * stride), out.as_mut_ptr().add(r * n_out + o));
                macro_rules! pick {
                    ($($r:literal)*) => { match (rows, z) { $(
                        ($r, 4) if V::PANEL >= 4 && V::ROWS >= $r => block::<V, $r, 4>(n_in, w, b, x, stride, out, n_out, write),
                        ($r, 3) if V::PANEL >= 4 && V::ROWS >= $r => block::<V, $r, 3>(n_in, w, b, x, stride, out, n_out, write),
                        ($r, 2) if V::ROWS >= $r => block::<V, $r, 2>(n_in, w, b, x, stride, out, n_out, write),
                        ($r, 1) if V::PANEL >= 4 && V::ROWS >= $r => block::<V, $r, 1>(n_in, w, b, x, stride, out, n_out, write),
                    )* _ => unreachable!() } };
                }
                pick!(1 2 3 4 5 6);
            }
            r += rows;
        }
        o += z * V::LANES;
    }
}

dispatch! {
    fn products(m: &Matrix, n: usize, x: &[f32], stride: usize, out: &mut [f32], write: Write) = products_with
}

#[inline(always)]
unsafe fn panel_len_with<V: Vector>() -> usize {
    V::PANEL * V::LANES
}

dispatch! {
    /// Outputs in a panel on this machine.
    fn panel_len() -> usize = panel_len_with
}

/// Fully connected layers with a ReLU between them.
#[derive(Clone, Debug)]
pub struct Mlp {
    layers: Vec<Matrix>,
    relu_last: bool,
}

impl Mlp {
    /// `relu_last`: also after the last layer.
    pub fn new(layers: &[Layer], relu_last: bool) -> Mlp {
        Mlp { layers: layers.iter().map(Matrix::new).collect(), relu_last }
    }

    pub fn n_in(&self) -> usize {
        self.layers[0].n_in
    }

    /// Length of a row of outputs, padding included.
    pub fn n_out(&self) -> usize {
        self.layers.last().unwrap().n_out
    }

    /// The outputs for `n` rows of `x` that start `stride` apart.
    pub fn run(&self, n: usize, x: &[f32], stride: usize) -> Buffer {
        let mut h: Option<(Buffer, usize)> = None;
        for (k, l) in self.layers.iter().enumerate() {
            let write = Write { add: false, relu: self.relu_last || k + 1 < self.layers.len() };
            let mut y = Buffer::new(n * l.n_out);
            match &h {
                None => l.apply(x, stride, &mut y, write),
                Some((h, stride)) => l.apply(h, *stride, &mut y, write),
            }
            h = Some((y, l.n_out));
        }
        h.expect("an mlp has layers").0
    }
}

/// A layer whose inputs are mostly 0, stored input by input.
#[derive(Clone, Debug)]
pub struct Sparse {
    /// For every input the weights of all outputs, padded.
    columns: Buffer,
    n_out: usize,
}

/// The inputs that are not 0, row by row.
#[derive(Clone, Debug, Default)]
pub struct Terms {
    /// Input and value.
    terms: Vec<(u32, f32)>,
    /// Where each row ends.
    ends: Vec<u32>,
}

impl Terms {
    pub fn push(&mut self, input: usize, value: f32) {
        self.terms.push((input as u32, value));
    }

    pub fn end_row(&mut self) {
        self.ends.push(self.terms.len() as u32);
    }
}

impl Sparse {
    /// `scale` multiplies the weights of an input.
    pub fn new(l: &Layer, inputs: std::ops::Range<usize>, scale: impl Fn(usize) -> f32) -> Sparse {
        let n_out = padded(l.n_out);
        let mut columns = Buffer::zeros(inputs.len() * n_out);
        for (column, i) in columns.chunks_exact_mut(n_out).zip(inputs.clone()) {
            for (o, w) in column[..l.n_out].iter_mut().enumerate() {
                *w = l.w[o * l.n_in + i] * scale(i - inputs.start);
            }
        }
        Sparse { columns, n_out }
    }

    /// [`Sparse::add`] for rows with equally many terms: `x` has the first term of every row,
    /// then the second of every row, and so on.
    pub fn add_all(&self, x: &[(u32, f32)], out: &mut [f32]) {
        let last = x.iter().fold(0, |last, t| t.0.max(last)) as usize;
        let n = out.len() / self.n_out;
        assert!(
            out.len() == n * self.n_out
                && n > 0
                && !x.is_empty()
                && x.len().is_multiple_of(n)
                && last < self.columns.len() / self.n_out,
            "a sparse product with the wrong sizes"
        );
        add_all(self, x, out);
    }

    /// Adds the products to the rows of `out`.
    pub fn add(&self, x: &Terms, out: &mut [f32]) {
        let n_in = self.columns.len() / self.n_out;
        assert!(
            out.len() == x.ends.len() * self.n_out && x.terms.iter().all(|t| (t.0 as usize) < n_in),
            "a sparse product with the wrong sizes"
        );
        add_sparse(self, x, out);
    }
}

/// Adds the terms' share of `Z` vectors of outputs.
#[inline(always)]
unsafe fn add_terms<'a, V: Vector, const Z: usize>(
    w: *const f32,
    n_out: usize,
    terms: impl Iterator<Item = &'a (u32, f32)>,
    out: *mut f32,
) {
    unsafe {
        let mut sum = [V::splat(0.0); Z];
        for z in 0..Z {
            sum[z] = V::load(out.add(z * V::LANES));
        }
        for &(i, value) in terms {
            let (w, value) = (w.add(i as usize * n_out), V::splat(value));
            for z in 0..Z {
                sum[z] = V::load(w.add(z * V::LANES)).mul_add(value, sum[z]);
            }
        }
        for z in 0..Z {
            sum[z].store(out.add(z * V::LANES));
        }
    }
}

/// Adds the terms to a row of outputs.
#[inline(always)]
unsafe fn add_row<'a, V: Vector>(m: &Sparse, terms: impl Iterator<Item = &'a (u32, f32)> + Clone, row: &mut [f32]) {
    let mut o = 0;
    while o < m.n_out {
        let z = ((m.n_out - o) / V::LANES).min(4);
        // SAFETY: the callers have checked the inputs, and rows are whole vectors.
        unsafe {
            let (w, out) = (m.columns.as_ptr().add(o), row.as_mut_ptr().add(o));
            match z {
                4 => add_terms::<V, 4>(w, m.n_out, terms.clone(), out),
                3 => add_terms::<V, 3>(w, m.n_out, terms.clone(), out),
                2 => add_terms::<V, 2>(w, m.n_out, terms.clone(), out),
                _ => add_terms::<V, 1>(w, m.n_out, terms.clone(), out),
            }
        }
        o += z * V::LANES;
    }
}

#[inline(always)]
unsafe fn add_sparse_with<V: Vector>(m: &Sparse, x: &Terms, out: &mut [f32]) {
    let mut from = 0;
    for (row, &end) in out.chunks_exact_mut(m.n_out).zip(&x.ends) {
        // SAFETY: `Sparse::add` has checked the inputs.
        unsafe { add_row::<V>(m, x.terms[from..end as usize].iter(), row) };
        from = end as usize;
    }
}

dispatch! {
    fn add_sparse(m: &Sparse, x: &Terms, out: &mut [f32]) = add_sparse_with
}

#[inline(always)]
unsafe fn add_all_with<V: Vector>(m: &Sparse, x: &[(u32, f32)], out: &mut [f32]) {
    let n = out.len() / m.n_out;
    for (r, row) in out.chunks_exact_mut(m.n_out).enumerate() {
        // SAFETY: `Sparse::add_all` has checked the inputs.
        unsafe { add_row::<V>(m, x[r..].iter().step_by(n), row) };
    }
}

dispatch! {
    fn add_all(m: &Sparse, x: &[(u32, f32)], out: &mut [f32]) = add_all_with
}

/// For every node, the rows of another table whose mean it takes.
#[derive(Clone, Debug)]
pub struct Neighbours {
    lists: Vec<([u8; 6], u8)>,
    /// Rows the other table must have.
    rows: usize,
}

impl Neighbours {
    /// `none` marks unused entries.
    pub fn new<const K: usize>(lists: &[[u8; K]], none: u8) -> Neighbours {
        let list = |l: &[u8; K]| {
            let mut out = ([0u8; 6], 0u8);
            for &x in l.iter().filter(|&&x| x != none) {
                out.0[out.1 as usize] = x;
                out.1 += 1;
            }
            out
        };
        let rows = lists.iter().flatten().filter(|&&x| x != none).max().map_or(0, |&x| x as usize + 1);
        Neighbours { lists: lists.iter().map(list).collect(), rows }
    }

    /// For every node `base` plus the mean of its rows of `y`, at `out[node * stride + offset]`.
    /// Rows have `width` numbers, a multiple of [`PAD`]. An empty `base` counts as 0.
    pub fn means(&self, y: &[f32], width: usize, base: &[f32], out: &mut [f32], stride: usize, offset: usize) {
        let n = self.lists.len();
        assert!(
            width.is_multiple_of(PAD) && y.len() >= self.rows * width && (base.is_empty() || base.len() >= width),
            "means over the wrong sizes"
        );
        assert!(out.len() >= (n - 1) * stride + offset + width && stride >= width, "means into the wrong size");
        means(self, y, width, base, out, stride, offset);
    }
}

#[inline(always)]
unsafe fn means_with<V: Vector>(
    list: &Neighbours,
    y: &[f32],
    width: usize,
    base: &[f32],
    out: &mut [f32],
    stride: usize,
    offset: usize,
) {
    for (i, (rows, n)) in list.lists.iter().enumerate() {
        let part = 1.0 / (*n).max(1) as f32;
        // SAFETY: `Neighbours::means` has checked the sizes.
        unsafe {
            let part = V::splat(part);
            let out = out.as_mut_ptr().add(i * stride + offset);
            let mut o = 0;
            while o < width {
                let mut sum = V::splat(0.0);
                for &r in &rows[..*n as usize] {
                    sum = sum.add(V::load(y.as_ptr().add(r as usize * width + o)));
                }
                let base = if base.is_empty() { V::splat(0.0) } else { V::load(base.as_ptr().add(o)) };
                sum.mul_add(part, base).store(out.add(o));
                o += V::LANES;
            }
        }
    }
}

dispatch! {
    fn means(list: &Neighbours, y: &[f32], width: usize, base: &[f32], out: &mut [f32], stride: usize, offset: usize) = means_with
}

#[inline(always)]
unsafe fn mean_rows_with<V: Vector>(y: &[f32], out: &mut [f32]) {
    let width = out.len();
    // SAFETY: `y` is cut into rows of `width` numbers, a multiple of the vectors' size.
    unsafe {
        let part = V::splat(1.0 / (y.len() / width) as f32);
        let mut o = 0;
        while o < width {
            let mut sum = V::splat(0.0);
            for row in y.chunks_exact(width) {
                sum = sum.add(V::load(row.as_ptr().add(o)));
            }
            sum.mul(part).store(out.as_mut_ptr().add(o));
            o += V::LANES;
        }
    }
}

dispatch! {
    fn mean_rows_of(y: &[f32], out: &mut [f32]) = mean_rows_with
}

/// The mean of the rows of `y`, which are as long as `out`: a multiple of [`PAD`].
pub fn mean_rows(y: &[f32], out: &mut [f32]) {
    assert!(out.len().is_multiple_of(PAD) && y.len() >= out.len());
    mean_rows_of(y, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::Rng;

    fn random_layer(rng: &mut Rng, n_in: usize, n_out: usize) -> Layer {
        let mut x = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.f64() as f32 * 2.0 - 1.0).collect() };
        Layer { w: x(n_in * n_out), b: x(n_out), n_in, n_out }
    }

    /// The same by definition.
    fn plain(l: &Layer, x: &[f32], start: f32, relu: bool) -> Vec<f32> {
        let y = |o: usize| start + l.b[o] + (0..l.n_in).map(|i| l.w[o * l.n_in + i] * x[i]).sum::<f32>();
        (0..l.n_out).map(|o| if relu { y(o).max(0.0) } else { y(o) }).collect()
    }

    fn close(a: &[f32], b: &[f32]) {
        assert!(a.len() >= b.len());
        a.iter().zip(b).for_each(|(a, b)| assert!((a - b).abs() < 1e-4, "{a} and {b}"));
    }

    #[test]
    fn products_of_every_shape() {
        let mut rng = Rng::new(1);
        for (n_in, n_out) in [(1, 1), (5, 16), (17, 44), (80, 128), (64, 100), (3, 65)] {
            let l = random_layer(&mut rng, n_in, n_out);
            let m = Matrix::new(&l);
            for n in 0..14 {
                let stride = n_in + 3;
                let x: Vec<f32> = (0..n * stride).map(|_| rng.f64() as f32 - 0.5).collect();
                for write in [Write { add: false, relu: false }, Write { add: true, relu: true }] {
                    let mut out = Buffer::new(n * m.n_out());
                    out.fill(0.25);
                    m.apply(&x, stride, &mut out, write);
                    for r in 0..n {
                        let start = if write.add { 0.25 } else { 0.0 };
                        close(&out[r * m.n_out()..][..n_out], &plain(&l, &x[r * stride..], start, write.relu));
                    }
                }
            }
        }
    }

    /// How far a product may be off: half a step for every input and every weight.
    #[test]
    fn products_in_bytes() {
        let mut rng = Rng::new(4);
        for (n_in, n_out) in [(16, 1), (16, 16), (48, 44), (128, 128), (256, 100)] {
            let l = random_layer(&mut rng, n_in, n_out);
            let exact = Matrix::new(&l);
            let mut rounded = exact.clone();
            for (n, signed) in (1..14).flat_map(|n| [(n, true), (n, false)]) {
                rounded.round(signed);
                let stride = n_in + 3;
                let low = if signed { 1.0 } else { 0.0 };
                let mut x: Vec<f32> = (0..n * stride).map(|_| rng.f64() as f32 * 2.0 - low).collect();
                // The last row is empty.
                x[(n - 1) * stride..].fill(0.0);
                for write in [Write { add: false, relu: false }, Write { add: true, relu: true }] {
                    let [a, b] = [&exact, &rounded].map(|m| {
                        let mut out = Buffer::new(n * m.n_out());
                        out.fill(0.25);
                        m.apply(&x, stride, &mut out, write);
                        out
                    });
                    let most = n_in as f32 * (0.5 / 127.0) * (1.0 + 2.0 + 0.01);
                    let off = a.iter().zip(b.iter()).map(|(a, b)| (a - b).abs());
                    assert!(off.clone().all(|x| x <= most), "{} of {most}", off.fold(0.0, f32::max));
                    let last = (n - 1) * exact.n_out();
                    close(&a[last..], &b[last..]);
                }
            }
        }
    }

    #[test]
    fn parts_of_a_layer_add_up() {
        let mut rng = Rng::new(2);
        let l = random_layer(&mut rng, 30, 40);
        let x: Vec<f32> = (0..30).map(|i| if i % 3 == 0 { i as f32 * 0.1 } else { 0.0 }).collect();
        let want = plain(&l, &x, 0.0, false);
        // Inputs 0 to 9 with two empty places between them, then 10 to 29 as a sparse layer.
        let front = Matrix::of_inputs(&l, (0..5).map(Some).chain([None, None]).chain((5..10).map(Some)));
        let spread: Vec<f32> = x[..5].iter().chain(&[7.0, 8.0]).chain(&x[5..10]).copied().collect();
        let rest = Sparse::new(&l, 10..30, |_| 2.0);
        let mut terms = Terms::default();
        (10..30).filter(|&i| x[i] != 0.0).for_each(|i| terms.push(i - 10, x[i] / 2.0));
        terms.end_row();
        let mut y = padded_copy(&l.b);
        front.row(&spread, &mut y, Write { add: true, relu: false });
        let mut same = Buffer::zeros(2 * y.len());
        same.chunks_exact_mut(y.len()).for_each(|row| row.copy_from_slice(&y));
        rest.add(&terms, &mut y);
        close(&y, &want);
        // Two rows with the same terms, once with another one that is worth nothing.
        let all: Vec<_> = terms.terms.iter().flat_map(|&t| [t, t]).chain([(3, 0.0), (0, 1.0)]).collect();
        rest.add_all(&all, &mut same);
        close(&same, &want);
        let more = plain(&l, &std::array::from_fn::<f32, 30, _>(|i| x[i] + (i == 10) as u8 as f32 * 2.0), 0.0, false);
        close(&same[y.len()..], &more);
    }

    #[test]
    fn mlps_and_means() {
        let mut rng = Rng::new(3);
        let layers = [random_layer(&mut rng, 7, 20), random_layer(&mut rng, 20, 3)];
        let x: Vec<f32> = (0..14).map(|_| rng.f64() as f32).collect();
        let out = Mlp::new(&layers, false).run(2, &x, 7);
        for r in 0..2 {
            close(&out[r * 16..], &plain(&layers[1], &plain(&layers[0], &x[7 * r..], 0.0, true), 0.0, false));
        }
        let y: Vec<f32> = (0..3 * 32).map(|i| i as f32).collect();
        let mut out = vec![0f32; 2 * 40];
        Neighbours::new(&[[0, 2], [1, 9]], 9).means(&y, 32, &[1.0; 32], &mut out, 40, 8);
        close(&out[8..], &(0..32).map(|i| 1.0 + i as f32 + 32.0).collect::<Vec<_>>());
        close(&out[48..], &(0..32).map(|i| 1.0 + i as f32 + 32.0).collect::<Vec<_>>());
        let mut mean = [0f32; 32];
        mean_rows(&y, &mut mean);
        close(&mean, &(0..32).map(|i| i as f32 + 32.0).collect::<Vec<_>>());
    }
}
