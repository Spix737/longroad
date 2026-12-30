//! Vector instructions behind one small trait.
//!
//! Hot loops are written once, generic over a [`Vector`], and compiled for every instruction
//! set the target may have. On x86-64 the best one is picked at run time, so one binary runs
//! everywhere and is fast everywhere. ARM (NEON) and WebAssembly (`simd128`) have one set each.

/// Instruction sets of x86-64 that are told apart at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// What every machine of this target has.
    Base,
    /// AVX2 with fused multiply-add.
    Avx2,
    /// AVX-512 (F, VL, BW and DQ).
    Avx512,
}

/// The best level this machine supports. `LONGROAD_SIMD=base` or `avx2` lowers it, for tests
/// and measurements.
pub fn level() -> Level {
    use std::sync::OnceLock;
    static LEVEL: OnceLock<Level> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let best = detect();
        match std::env::var("LONGROAD_SIMD").as_deref() {
            Ok("base") => Level::Base,
            Ok("avx2") => best.min(Level::Avx2),
            Ok("avx512") | Err(_) => best,
            Ok(other) => panic!("LONGROAD_SIMD is base, avx2 or avx512, not {other:?}"),
        }
    })
}

/// The instructions in use, in words.
pub fn name() -> &'static str {
    match level() {
        _ if cfg!(target_arch = "aarch64") => "NEON",
        _ if cfg!(target_arch = "wasm32") => "wasm simd128",
        Level::Avx512 => "AVX-512",
        Level::Avx2 => "AVX2",
        Level::Base if cfg!(target_arch = "x86_64") => "SSE2",
        Level::Base => "none",
    }
}

#[cfg(target_arch = "x86_64")]
fn detect() -> Level {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        Level::Base
    } else if is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
    {
        Level::Avx512
    } else {
        Level::Avx2
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn detect() -> Level {
    Level::Base
}

/// A few `f32` handled by one instruction.
///
/// # Safety
/// Every method may only be called where the instruction set of the type is available, and
/// pointers must be valid for [`Vector::LANES`] numbers.
#[allow(clippy::missing_safety_doc)]
pub(crate) trait Vector: Copy {
    const LANES: usize;
    /// A matrix product handles this many rows of inputs and this many vectors of outputs at a
    /// time: as many as leave room in the registers for a column of weights and an input.
    const ROWS: usize;
    const PANEL: usize;
    /// One truth value per lane.
    type Mask: Copy;

    unsafe fn splat(x: f32) -> Self;
    unsafe fn load(p: *const f32) -> Self;
    unsafe fn store(self, p: *mut f32);
    unsafe fn add(self, o: Self) -> Self;
    unsafe fn sub(self, o: Self) -> Self;
    unsafe fn mul(self, o: Self) -> Self;
    unsafe fn div(self, o: Self) -> Self;
    /// `self * a + b`, rounded once where the machine can do that.
    unsafe fn mul_add(self, a: Self, b: Self) -> Self;
    /// The larger number of each lane. The numbers must not be NaN.
    unsafe fn max(self, o: Self) -> Self;
    unsafe fn lt(self, o: Self) -> Self::Mask;
    unsafe fn le(self, o: Self) -> Self::Mask;
    unsafe fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// `a` where the mask is set, `b` elsewhere.
    unsafe fn select(m: Self::Mask, a: Self, b: Self) -> Self;
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Vector;
    use std::arch::x86_64::*;

    impl Vector for __m128 {
        const LANES: usize = 4;
        const ROWS: usize = 4;
        const PANEL: usize = 2;
        type Mask = __m128;

        #[inline(always)]
        unsafe fn splat(x: f32) -> Self {
            unsafe { _mm_set1_ps(x) }
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { _mm_loadu_ps(p) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            unsafe { _mm_storeu_ps(p, self) }
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            unsafe { _mm_add_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            unsafe { _mm_sub_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            unsafe { _mm_mul_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn div(self, o: Self) -> Self {
            unsafe { _mm_div_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn mul_add(self, a: Self, b: Self) -> Self {
            unsafe { _mm_add_ps(_mm_mul_ps(self, a), b) }
        }
        #[inline(always)]
        unsafe fn max(self, o: Self) -> Self {
            unsafe { _mm_max_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn lt(self, o: Self) -> Self::Mask {
            unsafe { _mm_cmplt_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn le(self, o: Self) -> Self::Mask {
            unsafe { _mm_cmple_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
            unsafe { _mm_and_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn select(m: Self::Mask, a: Self, b: Self) -> Self {
            unsafe { _mm_or_ps(_mm_and_ps(m, a), _mm_andnot_ps(m, b)) }
        }
    }

    impl Vector for __m256 {
        const LANES: usize = 8;
        const ROWS: usize = 6;
        const PANEL: usize = 2;
        type Mask = __m256;

        #[inline(always)]
        unsafe fn splat(x: f32) -> Self {
            unsafe { _mm256_set1_ps(x) }
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { _mm256_loadu_ps(p) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            unsafe { _mm256_storeu_ps(p, self) }
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            unsafe { _mm256_add_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            unsafe { _mm256_sub_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            unsafe { _mm256_mul_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn div(self, o: Self) -> Self {
            unsafe { _mm256_div_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn mul_add(self, a: Self, b: Self) -> Self {
            unsafe { _mm256_fmadd_ps(self, a, b) }
        }
        #[inline(always)]
        unsafe fn max(self, o: Self) -> Self {
            unsafe { _mm256_max_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn lt(self, o: Self) -> Self::Mask {
            unsafe { _mm256_cmp_ps::<_CMP_LT_OQ>(self, o) }
        }
        #[inline(always)]
        unsafe fn le(self, o: Self) -> Self::Mask {
            unsafe { _mm256_cmp_ps::<_CMP_LE_OQ>(self, o) }
        }
        #[inline(always)]
        unsafe fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
            unsafe { _mm256_and_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn select(m: Self::Mask, a: Self, b: Self) -> Self {
            unsafe { _mm256_blendv_ps(b, a, m) }
        }
    }

    impl Vector for __m512 {
        const LANES: usize = 16;
        const ROWS: usize = 6;
        const PANEL: usize = 4;
        type Mask = __mmask16;

        #[inline(always)]
        unsafe fn splat(x: f32) -> Self {
            unsafe { _mm512_set1_ps(x) }
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { _mm512_loadu_ps(p) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            unsafe { _mm512_storeu_ps(p, self) }
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            unsafe { _mm512_add_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            unsafe { _mm512_sub_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            unsafe { _mm512_mul_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn div(self, o: Self) -> Self {
            unsafe { _mm512_div_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn mul_add(self, a: Self, b: Self) -> Self {
            unsafe { _mm512_fmadd_ps(self, a, b) }
        }
        #[inline(always)]
        unsafe fn max(self, o: Self) -> Self {
            unsafe { _mm512_max_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn lt(self, o: Self) -> Self::Mask {
            unsafe { _mm512_cmp_ps_mask::<_CMP_LT_OQ>(self, o) }
        }
        #[inline(always)]
        unsafe fn le(self, o: Self) -> Self::Mask {
            unsafe { _mm512_cmp_ps_mask::<_CMP_LE_OQ>(self, o) }
        }
        #[inline(always)]
        unsafe fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
            a & b
        }
        #[inline(always)]
        unsafe fn select(m: Self::Mask, a: Self, b: Self) -> Self {
            unsafe { _mm512_mask_blend_ps(m, b, a) }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::Vector;
    use std::arch::aarch64::*;

    impl Vector for float32x4_t {
        const LANES: usize = 4;
        const ROWS: usize = 6;
        const PANEL: usize = 4;
        type Mask = uint32x4_t;

        #[inline(always)]
        unsafe fn splat(x: f32) -> Self {
            unsafe { vdupq_n_f32(x) }
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { vld1q_f32(p) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            unsafe { vst1q_f32(p, self) }
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            unsafe { vaddq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            unsafe { vsubq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            unsafe { vmulq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn div(self, o: Self) -> Self {
            unsafe { vdivq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn mul_add(self, a: Self, b: Self) -> Self {
            unsafe { vfmaq_f32(b, self, a) }
        }
        #[inline(always)]
        unsafe fn max(self, o: Self) -> Self {
            unsafe { vmaxq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn lt(self, o: Self) -> Self::Mask {
            unsafe { vcltq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn le(self, o: Self) -> Self::Mask {
            unsafe { vcleq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
            unsafe { vandq_u32(a, b) }
        }
        #[inline(always)]
        unsafe fn select(m: Self::Mask, a: Self, b: Self) -> Self {
            unsafe { vbslq_f32(m, a, b) }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use super::Vector;
    use std::arch::wasm32::*;

    impl Vector for v128 {
        const LANES: usize = 4;
        const ROWS: usize = 4;
        const PANEL: usize = 2;
        type Mask = v128;

        #[inline(always)]
        unsafe fn splat(x: f32) -> Self {
            f32x4_splat(x)
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { v128_load(p as *const v128) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            unsafe { v128_store(p as *mut v128, self) }
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            f32x4_add(self, o)
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            f32x4_sub(self, o)
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            f32x4_mul(self, o)
        }
        #[inline(always)]
        unsafe fn div(self, o: Self) -> Self {
            f32x4_div(self, o)
        }
        #[inline(always)]
        unsafe fn mul_add(self, a: Self, b: Self) -> Self {
            f32x4_add(f32x4_mul(self, a), b)
        }
        #[inline(always)]
        unsafe fn max(self, o: Self) -> Self {
            f32x4_pmax(self, o)
        }
        #[inline(always)]
        unsafe fn lt(self, o: Self) -> Self::Mask {
            f32x4_lt(self, o)
        }
        #[inline(always)]
        unsafe fn le(self, o: Self) -> Self::Mask {
            f32x4_le(self, o)
        }
        #[inline(always)]
        unsafe fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
            v128_and(a, b)
        }
        #[inline(always)]
        unsafe fn select(m: Self::Mask, a: Self, b: Self) -> Self {
            v128_bitselect(a, b, m)
        }
    }
}

/// Four plain numbers, for targets without vector code of their own.
#[allow(dead_code)]
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct Plain([f32; 4]);

impl Vector for Plain {
    const LANES: usize = 4;
    const ROWS: usize = 4;
    const PANEL: usize = 2;
    type Mask = [bool; 4];

    #[inline(always)]
    unsafe fn splat(x: f32) -> Self {
        Plain([x; 4])
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        Plain(unsafe { p.cast::<[f32; 4]>().read_unaligned() })
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { p.cast::<[f32; 4]>().write_unaligned(self.0) }
    }
    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        Plain(std::array::from_fn(|i| self.0[i] + o.0[i]))
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        Plain(std::array::from_fn(|i| self.0[i] - o.0[i]))
    }
    #[inline(always)]
    unsafe fn mul(self, o: Self) -> Self {
        Plain(std::array::from_fn(|i| self.0[i] * o.0[i]))
    }
    #[inline(always)]
    unsafe fn div(self, o: Self) -> Self {
        Plain(std::array::from_fn(|i| self.0[i] / o.0[i]))
    }
    #[inline(always)]
    unsafe fn mul_add(self, a: Self, b: Self) -> Self {
        Plain(std::array::from_fn(|i| self.0[i] * a.0[i] + b.0[i]))
    }
    #[inline(always)]
    unsafe fn max(self, o: Self) -> Self {
        Plain(std::array::from_fn(|i| if self.0[i] > o.0[i] { self.0[i] } else { o.0[i] }))
    }
    #[inline(always)]
    unsafe fn lt(self, o: Self) -> Self::Mask {
        std::array::from_fn(|i| self.0[i] < o.0[i])
    }
    #[inline(always)]
    unsafe fn le(self, o: Self) -> Self::Mask {
        std::array::from_fn(|i| self.0[i] <= o.0[i])
    }
    #[inline(always)]
    unsafe fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        std::array::from_fn(|i| a[i] & b[i])
    }
    #[inline(always)]
    unsafe fn select(m: Self::Mask, a: Self, b: Self) -> Self {
        Plain(std::array::from_fn(|i| if m[i] { a.0[i] } else { b.0[i] }))
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) type Avx512 = std::arch::x86_64::__m512;
#[cfg(target_arch = "x86_64")]
pub(crate) type Avx2 = std::arch::x86_64::__m256;

/// The vectors every machine of this target has.
#[cfg(target_arch = "x86_64")]
pub(crate) type Base = std::arch::x86_64::__m128;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) type Base = std::arch::aarch64::float32x4_t;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) type Base = std::arch::wasm32::v128;
#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub(crate) type Base = Plain;

/// Defines `fn name(args)` that calls the generic function `kernel::<V>(args)` with the widest
/// vectors `V` of this machine. The kernel must be `#[inline(always)] unsafe fn` and may rely on
/// `V`'s instructions, nothing more.
macro_rules! dispatch {
    ($(#[$meta:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $kernel:ident) => {
        $(#[$meta])*
        #[inline]
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx2,fma")]
                fn avx512($($arg: $ty),*) $(-> $ret)? {
                    // SAFETY: this function's own features cover the vectors.
                    unsafe { $kernel::<$crate::simd::Avx512>($($arg),*) }
                }
                #[target_feature(enable = "avx2,fma")]
                fn avx2($($arg: $ty),*) $(-> $ret)? {
                    // SAFETY: as above.
                    unsafe { $kernel::<$crate::simd::Avx2>($($arg),*) }
                }
                match $crate::simd::level() {
                    // SAFETY: `level` found these features on this machine.
                    $crate::simd::Level::Avx512 => return unsafe { avx512($($arg),*) },
                    $crate::simd::Level::Avx2 => return unsafe { avx2($($arg),*) },
                    $crate::simd::Level::Base => {}
                }
            }
            // SAFETY: every machine of this target has these.
            unsafe { $kernel::<$crate::simd::Base>($($arg),*) }
        }
    };
}
pub(crate) use dispatch;

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn check<V: Vector>() {
        let a: Vec<f32> = (0..16).map(|i| i as f32 * 1.5 - 7.0).collect();
        let b: Vec<f32> = (0..16).map(|i| ((i * 7) % 5) as f32 - 1.75).collect();
        let c: Vec<f32> = (0..16).map(|i| 0.25 * i as f32).collect();
        let mut out = [0f32; 16];
        let mut each = |f: &dyn Fn(V, V, V) -> V, want: &dyn Fn(f32, f32, f32) -> f32| unsafe {
            for i in (0..16).step_by(V::LANES) {
                f(V::load(&a[i]), V::load(&b[i]), V::load(&c[i])).store(&mut out[i]);
            }
            for i in 0..16 {
                assert!((out[i] - want(a[i], b[i], c[i])).abs() < 1e-5, "{} and {}", out[i], want(a[i], b[i], c[i]));
            }
        };
        unsafe {
            each(&|a, b, _| a.add(b), &|a, b, _| a + b);
            each(&|a, b, _| a.sub(b), &|a, b, _| a - b);
            each(&|a, b, _| a.mul(b), &|a, b, _| a * b);
            each(&|a, b, _| a.div(b), &|a, b, _| a / b);
            each(&|a, b, c| a.mul_add(b, c), &|a, b, c| a * b + c);
            each(&|a, b, _| a.max(b), &|a, b, _| a.max(b));
            each(&|_, _, _| V::splat(3.5), &|_, _, _| 3.5);
            each(&|a, b, c| V::select(a.lt(b), a, c), &|a, b, c| if a < b { a } else { c });
            each(&|a, b, c| V::select(V::and(a.le(b), b.le(c)), a, c), &|a, b, c| if a <= b && b <= c { a } else { c });
        }
    }

    #[test]
    fn vectors_do_what_numbers_do() {
        unsafe {
            check::<Plain>();
            check::<Base>();
        }
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,fma")]
            fn avx2() {
                unsafe { check::<Avx2>() }
            }
            #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq")]
            fn avx512() {
                unsafe { check::<Avx512>() }
            }
            if detect() >= Level::Avx2 {
                unsafe { avx2() }
            }
            if detect() == Level::Avx512 {
                unsafe { avx512() }
            }
        }
    }
}
