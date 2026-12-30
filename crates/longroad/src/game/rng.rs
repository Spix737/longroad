/// SplitMix64: small, fast, and every stream is a pure function of (seed, stream id).
/// Two games on the same seed therefore meet the same board, dice and deck however
/// the players differ, which is what duplicate evaluation relies on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rng {
    s: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut r = Rng { s: seed ^ 0x9E37_79B9_7F4A_7C15 };
        r.next_u64();
        r
    }

    /// Independent stream `stream` of game `seed`.
    pub fn derive(seed: u64, stream: u64) -> Self {
        Rng::new(seed.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ stream.wrapping_mul(0xA076_1D64_78BD_642F) ^ stream)
    }

    /// The generator's raw state, for saving a position.
    pub fn to_bits(self) -> u64 {
        self.s
    }

    pub fn from_bits(s: u64) -> Self {
        Rng { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, n)`.
    #[inline]
    pub fn below(&mut self, n: u32) -> u32 {
        (((self.next_u64() >> 32) * n as u64) >> 32) as u32
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i as u32 + 1) as usize;
            v.swap(i, j);
        }
    }

    /// The sum of two dice.
    #[inline]
    pub fn dice(&mut self) -> u8 {
        (self.below(6) + self.below(6) + 2) as u8
    }
}
