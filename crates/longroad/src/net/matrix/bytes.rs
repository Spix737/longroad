//! Products in bytes, for processors with instructions for them (AVX-512 VNNI or AVX-VNNI):
//! faster than with whole numbers, and a little off.
//!
//! The weights of an output are rounded to multiples of a step of their own, -127 to 127 of
//! them. So are the inputs of a row, or to 0 to 255 steps if none can be negative. The
//! instructions multiply bytes without a sign by bytes with one. So inputs with a sign are stored
//! 128 steps too high, and what that adds is taken off again.

use super::{Buffer, Matrix, PAD, Write, panel_len};
use crate::simd::{Avx2, Avx512, Level, Vector, level};
use std::arch::x86_64::*;

/// How many steps too high inputs with a sign are stored.
const ABOVE: f32 = 128.0;

/// Vectors with four bytes in every lane.
///
/// # Safety
/// As for [`Vector`], and the machine must have what [`available`] looks for.
trait Bytes: Vector {
    type Ints: Copy;

    unsafe fn none() -> Self::Ints;
    /// The same four bytes in every lane.
    unsafe fn four(x: i32) -> Self::Ints;
    unsafe fn load_bytes(p: *const i32) -> Self::Ints;
    /// Adds in every lane the products of the four bytes of `x`, which have no sign, and of `w`,
    /// which have one.
    unsafe fn dot(sum: Self::Ints, x: Self::Ints, w: Self::Ints) -> Self::Ints;
    unsafe fn floats(x: Self::Ints) -> Self;
    /// Numbers from 0 to 255, one byte for each.
    unsafe fn store_bytes(self, p: *mut u8);
    unsafe fn abs(self) -> Self;
    /// The largest of the numbers.
    unsafe fn largest(self) -> f32;
}

impl Bytes for Avx512 {
    type Ints = __m512i;

    #[inline(always)]
    unsafe fn none() -> __m512i {
        unsafe { _mm512_setzero_si512() }
    }
    #[inline(always)]
    unsafe fn four(x: i32) -> __m512i {
        unsafe { _mm512_set1_epi32(x) }
    }
    #[inline(always)]
    unsafe fn load_bytes(p: *const i32) -> __m512i {
        unsafe { _mm512_loadu_si512(p.cast()) }
    }
    #[inline(always)]
    unsafe fn dot(sum: __m512i, x: __m512i, w: __m512i) -> __m512i {
        unsafe { _mm512_dpbusd_epi32(sum, x, w) }
    }
    #[inline(always)]
    unsafe fn floats(x: __m512i) -> __m512 {
        unsafe { _mm512_cvtepi32_ps(x) }
    }
    #[inline(always)]
    unsafe fn store_bytes(self, p: *mut u8) {
        unsafe { _mm_storeu_si128(p.cast(), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(self))) }
    }
    #[inline(always)]
    unsafe fn abs(self) -> __m512 {
        unsafe { _mm512_abs_ps(self) }
    }
    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        unsafe { _mm512_reduce_max_ps(self) }
    }
}

impl Bytes for Avx2 {
    type Ints = __m256i;

    #[inline(always)]
    unsafe fn none() -> __m256i {
        unsafe { _mm256_setzero_si256() }
    }
    #[inline(always)]
    unsafe fn four(x: i32) -> __m256i {
        unsafe { _mm256_set1_epi32(x) }
    }
    #[inline(always)]
    unsafe fn load_bytes(p: *const i32) -> __m256i {
        unsafe { _mm256_loadu_si256(p.cast()) }
    }
    #[inline(always)]
    unsafe fn dot(sum: __m256i, x: __m256i, w: __m256i) -> __m256i {
        unsafe { _mm256_dpbusd_avx_epi32(sum, x, w) }
    }
    #[inline(always)]
    unsafe fn floats(x: __m256i) -> __m256 {
        unsafe { _mm256_cvtepi32_ps(x) }
    }
    #[inline(always)]
    unsafe fn store_bytes(self, p: *mut u8) {
        unsafe {
            let x = _mm256_cvtps_epi32(self);
            let x = _mm_packs_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
            _mm_storel_epi64(p.cast(), _mm_packus_epi16(x, x));
        }
    }
    #[inline(always)]
    unsafe fn abs(self) -> __m256 {
        unsafe { _mm256_andnot_ps(_mm256_set1_ps(-0.0), self) }
    }
    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        unsafe {
            let x = _mm_max_ps(_mm256_castps256_ps128(self), _mm256_extractf128_ps::<1>(self));
            let x = _mm_max_ps(x, _mm_movehl_ps(x, x));
            _mm_cvtss_f32(_mm_max_ss(x, _mm_movehdup_ps(x)))
        }
    }
}

/// Whether this machine has the instructions for the vectors in use.
pub fn available() -> bool {
    match level() {
        Level::Avx512 => is_x86_feature_detected!("avx512vnni"),
        Level::Avx2 => is_x86_feature_detected!("avxvnni"),
        Level::Base => false,
    }
}

/// The weights of a [`Matrix`] in bytes.
#[derive(Clone, Debug)]
pub struct ByteMatrix {
    /// Panels as in the matrix, but with four inputs at a time: the four weights of an output are
    /// side by side, in the place of one number.
    panels: Buffer,
    /// The step of each output's weights.
    step: Buffer,
    /// Where the sum of each output starts, an `i32` in the place of a number: at minus what
    /// inputs that are stored too high will add.
    start: Buffer,
    /// Zeros if the matrix has none.
    bias: Buffer,
    signed: bool,
}

impl ByteMatrix {
    /// Nothing if the machine lacks the instructions, or if the inputs are not whole vectors.
    pub fn new(m: &Matrix, signed: bool) -> Option<ByteMatrix> {
        let (n_in, n_out) = (m.n_in, m.n_out);
        if !available() || !n_in.is_multiple_of(PAD) {
            return None;
        }
        let mut panels = Buffer::new(n_in * n_out / 4);
        let (mut step, mut start) = (Buffer::new(n_out), Buffer::new(n_out));
        // SAFETY: a number has room for four bytes, and any four bytes are a number.
        let bytes = unsafe { std::slice::from_raw_parts_mut(panels.as_mut_ptr().cast::<i8>(), n_in * n_out) };
        for o in 0..n_out {
            let first = o - o % panel_len();
            let (k, wide) = (o - first, (n_out - first).min(panel_len()));
            let weight = |i: usize| m.panels[first * n_in + i * wide + k];
            let largest = (0..n_in).fold(0f32, |x, i| x.max(weight(i).abs()));
            step[o] = if largest > 0.0 { largest / 127.0 } else { 1.0 };
            let mut sum = 0.0;
            for i in 0..n_in {
                let steps = (weight(i) / step[o]).round();
                bytes[first * n_in + 4 * (i / 4 * wide + k) + i % 4] = steps as i8;
                sum += steps;
            }
            let above = if signed { ABOVE } else { 0.0 };
            start[o] = f32::from_bits((-above * sum) as i32 as u32);
        }
        let bias = m.bias.clone().unwrap_or_else(|| Buffer::zeros(n_out));
        Some(ByteMatrix { panels, step, start, bias, signed })
    }

    /// [`Matrix::apply`] with the sizes checked.
    pub fn apply(&self, m: &Matrix, n: usize, x: &[f32], stride: usize, out: &mut [f32], write: Write) {
        #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512vnni,avx2,fma")]
        fn avx512(b: &ByteMatrix, m: &Matrix, n: usize, x: &[f32], stride: usize, out: &mut [f32], write: Write) {
            // SAFETY: this function's own features cover the vectors.
            unsafe { products::<Avx512>(b, m, n, x, stride, out, write) }
        }
        #[target_feature(enable = "avxvnni,avx2,fma")]
        fn avx2(b: &ByteMatrix, m: &Matrix, n: usize, x: &[f32], stride: usize, out: &mut [f32], write: Write) {
            // SAFETY: as above.
            unsafe { products::<Avx2>(b, m, n, x, stride, out, write) }
        }
        // SAFETY: there would be no `self` if `new` had not found the instructions.
        unsafe {
            match level() {
                Level::Avx512 => avx512(self, m, n, x, stride, out, write),
                _ => avx2(self, m, n, x, stride, out, write),
            }
        }
    }
}

/// Rounds a row and returns its step.
#[inline(always)]
unsafe fn round<V: Bytes>(x: &[f32], out: &mut [u8], signed: bool) -> f32 {
    // SAFETY: both rows are whole vectors.
    unsafe {
        let mut largest = V::splat(0.0);
        for x in x.chunks_exact(V::LANES) {
            let x = V::load(x.as_ptr());
            largest = largest.max(if signed { x.abs() } else { x });
        }
        let largest = largest.largest().max(1e-30);
        let (steps, above) = if signed { (127.0, ABOVE) } else { (255.0, 0.0) };
        let (scale, above) = (V::splat(steps / largest), V::splat(above));
        for (x, out) in x.chunks_exact(V::LANES).zip(out.chunks_exact_mut(V::LANES)) {
            V::load(x.as_ptr()).mul_add(scale, above).store_bytes(out.as_mut_ptr());
        }
        largest * (1.0 / steps)
    }
}

#[inline(always)]
unsafe fn products<V: Bytes>(
    b: &ByteMatrix,
    m: &Matrix,
    n: usize,
    x: &[f32],
    stride: usize,
    out: &mut [f32],
    write: Write,
) {
    let (n_in, n_out) = (m.n_in, m.n_out);
    let (mut rows, mut steps) = (Buffer::new(n * n_in / 4), Buffer::new(n));
    // SAFETY: a number has room for four bytes, and any four bytes are a number.
    let bytes = unsafe { std::slice::from_raw_parts_mut(rows.as_mut_ptr().cast::<u8>(), n * n_in) };
    for (r, (row, step)) in bytes.chunks_exact_mut(n_in).zip(steps.iter_mut()).enumerate() {
        // SAFETY: the caller has the instructions.
        *step = unsafe { round::<V>(&x[r * stride..][..n_in], row, b.signed) };
    }
    // The blocks have no branches: they always add, and `relu` is a matter of the floor.
    if !write.add {
        out.fill(0.0);
    }
    let floor = if write.relu { 0.0 } else { f32::NEG_INFINITY };
    let mut o = 0;
    while o < n_out {
        let z = ((n_out - o) / V::LANES).min(V::PANEL);
        let mut r = 0;
        while r < n {
            let height = (n - r).min(V::ROWS);
            // SAFETY: `Matrix::apply` has checked the sizes.
            unsafe {
                let part = Part {
                    fours: n_in / 4,
                    w: b.panels.as_ptr().add(o * n_in / 4).cast(),
                    step: b.step.as_ptr().add(o),
                    start: b.start.as_ptr().add(o).cast(),
                    bias: b.bias.as_ptr().add(o),
                    x: rows.as_ptr().add(r * n_in / 4).cast(),
                    steps: steps.as_ptr().add(r),
                    out: out.as_mut_ptr().add(r * n_out + o),
                    n_out,
                    floor,
                };
                macro_rules! pick {
                    ($($r:literal)*) => { match (height, z) { $(
                        ($r, 4) if V::PANEL >= 4 => block::<V, $r, 4>(part),
                        ($r, 3) if V::PANEL >= 4 => block::<V, $r, 3>(part),
                        ($r, 2) => block::<V, $r, 2>(part),
                        ($r, 1) if V::PANEL >= 4 => block::<V, $r, 1>(part),
                    )* _ => unreachable!() } };
                }
                pick!(1 2 3 4 5 6);
            }
            r += height;
        }
        o += z * V::LANES;
    }
}

/// Some rows of inputs and a panel of outputs.
struct Part {
    /// A quarter of the inputs.
    fours: usize,
    w: *const i32,
    step: *const f32,
    start: *const i32,
    bias: *const f32,
    x: *const i32,
    /// The step of every row.
    steps: *const f32,
    out: *mut f32,
    n_out: usize,
    floor: f32,
}

/// `R` rows of inputs, a panel of `Z` vectors of outputs.
#[inline(always)]
unsafe fn block<V: Bytes, const R: usize, const Z: usize>(p: Part) {
    unsafe {
        let mut sum = [[V::none(); Z]; R];
        for z in 0..Z {
            let start = V::load_bytes(p.start.add(z * V::LANES));
            (0..R).for_each(|r| sum[r][z] = start);
        }
        for i in 0..p.fours {
            let mut w = [V::none(); Z];
            for z in 0..Z {
                w[z] = V::load_bytes(p.w.add((i * Z + z) * V::LANES));
            }
            for r in 0..R {
                let x = V::four(*p.x.add(r * p.fours + i));
                for z in 0..Z {
                    sum[r][z] = V::dot(sum[r][z], x, w[z]);
                }
            }
        }
        for r in 0..R {
            let step = V::splat(*p.steps.add(r));
            for z in 0..Z {
                let (at, out) = (z * V::LANES, p.out.add(r * p.n_out + z * V::LANES));
                let before = V::load(out).add(V::load(p.bias.add(at)));
                let y = V::floats(sum[r][z]).mul_add(step.mul(V::load(p.step.add(at))), before);
                y.max(V::splat(p.floor)).store(out);
            }
        }
    }
}
