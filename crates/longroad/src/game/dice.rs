//! The deck behind "balanced dice", the way online tables usually deal rolls in 1v1 games.
//!
//! Rolls come from a deck of the 36 two-dice combinations, reshuffled before it runs out.
//! Sums that came up in the last few rolls are less likely, and a seat that has rolled more
//! than its share of sevens rolls fewer. Every draw is public, so the odds of the next roll
//! are public too: [`DiceDeck::odds`].

use super::rng::Rng;
use super::topology::NONE;

/// Cards of each sum 2..=12 in a full deck.
pub const FULL_DECK: [u8; 11] = [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1];
/// The deck is made whole again when this many cards remain.
const RESHUFFLE_AT: u8 = 12;
/// How many of the latest rolls make a sum less likely, and by how much each.
const RECENT: usize = 5;
const RECENT_DISCOUNT: f64 = 0.34;
/// How much each seven of the current run moves a seven's weight.
const SEVEN_RUN_STEP: f64 = 0.4;
const SEVEN_SCALE_MAX: f64 = 2.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiceDeck {
    /// Off means two fair dice.
    pub on: bool,
    /// Cards left of each sum 2..=12.
    pub left: [u8; 11],
    pub n_left: u8,
    /// The latest sums, newest first; 0 where there was none yet.
    pub recent: [u8; RECENT],
    /// Sevens rolled by each seat so far.
    pub sevens: [u8; 4],
    /// How many of the latest sevens one seat rolled in a row, other sums aside, and which seat.
    pub run: u8,
    pub run_owner: u8,
}

impl Default for DiceDeck {
    fn default() -> Self {
        DiceDeck {
            on: false,
            left: FULL_DECK,
            n_left: 36,
            recent: [0; RECENT],
            sevens: [0; 4],
            run: 0,
            run_owner: NONE,
        }
    }
}

impl DiceDeck {
    /// Whether the deck is made whole again before the next roll.
    pub fn is_due(&self) -> bool {
        self.n_left <= RESHUFFLE_AT
    }

    /// The factor on a seven's weight when seat `roller` of `n` rolls.
    pub fn seven_scale(&self, roller: u8, n: u8) -> f64 {
        let total: u32 = self.sevens[..n as usize].iter().map(|&x| x as u32).sum();
        // From the first seven per seat on: 1 at an even share of the sevens, 2 with none of
        // them, 0 with twice the even share or more.
        let mut s = if total >= n as u32 {
            2.0 - n as f64 * self.sevens[roller as usize] as f64 / total.max(1) as f64
        } else {
            1.0
        };
        let d = SEVEN_RUN_STEP * self.run as f64;
        s += if self.run_owner == roller { -d } else { d };
        s.clamp(0.0, SEVEN_SCALE_MAX)
    }

    /// Weight of each sum 2..=12 for the next roll of seat `roller`.
    pub fn weights(&self, roller: u8, n: u8) -> [f64; 11] {
        let left = if self.is_due() { FULL_DECK } else { self.left };
        let mut w = [0f64; 11];
        for i in 0..11 {
            let sum = (i + 2) as u8;
            let k = self.recent.iter().filter(|&&r| r == sum).count() as f64;
            let mut x = left[i] as f64 * (1.0 - RECENT_DISCOUNT * k).max(0.0);
            if sum == 7 {
                x *= self.seven_scale(roller, n);
            }
            w[i] = x;
        }
        if w.iter().sum::<f64>() <= 0.0 {
            w = left.map(|x| x as f64);
        }
        w
    }

    /// Probability of each sum 2..=12 for the next roll of seat `roller`, also when the deck
    /// is off (then the odds of two fair dice).
    pub fn odds(&self, roller: u8, n: u8) -> [f64; 11] {
        let w = if self.on { self.weights(roller, n) } else { FULL_DECK.map(|x| x as f64) };
        let total: f64 = w.iter().sum();
        w.map(|x| x / total)
    }

    /// Takes note of a roll.
    pub fn record(&mut self, sum: u8, roller: u8) {
        if self.is_due() {
            self.left = FULL_DECK;
            self.n_left = 36;
        }
        let i = (sum - 2) as usize;
        if self.left[i] > 0 {
            self.left[i] -= 1;
            self.n_left -= 1;
        }
        self.recent.copy_within(0..RECENT - 1, 1);
        self.recent[0] = sum;
        if sum == 7 {
            self.sevens[roller as usize] = self.sevens[roller as usize].saturating_add(1);
            self.run = if self.run_owner == roller { self.run.saturating_add(1) } else { 1 };
            self.run_owner = roller;
        }
    }

    /// Draws the next roll of seat `roller` and takes note of it.
    pub fn draw(&mut self, rng: &mut Rng, roller: u8, n: u8) -> u8 {
        let w = self.weights(roller, n);
        let total: f64 = w.iter().sum();
        let mut u = rng.f64() * total;
        let mut pick = 10;
        for (i, &x) in w.iter().enumerate() {
            if u < x {
                pick = i;
                break;
            }
            u -= x;
        }
        let sum = (pick + 2) as u8;
        self.record(sum, roller);
        sum
    }
}
