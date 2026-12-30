//! How sure a match is about who is stronger.
//!
//! Games of one duplicate set share their board and dice, so they are not independent. All
//! errors here come from the spread between sets.

use crate::arena::Duplicate;
use serde::{Deserialize, Serialize};

/// Numbers seen so far.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sample {
    pub n: f64,
    sum: f64,
    squares: f64,
}

impl Sample {
    pub fn add(&mut self, x: f64) {
        self.n += 1.0;
        self.sum += x;
        self.squares += x * x;
    }

    pub fn mean(&self) -> f64 {
        self.sum / self.n.max(1.0)
    }

    /// Variance of a single number, infinite with fewer than two of them.
    pub fn variance(&self) -> f64 {
        if self.n < 2.0 {
            return f64::INFINITY;
        }
        ((self.squares - self.n * self.mean() * self.mean()) / (self.n - 1.0)).max(0.0)
    }

    pub fn estimate(&self) -> Estimate {
        Estimate { value: self.mean(), error: (self.variance() / self.n.max(1.0)).sqrt() }
    }
}

/// A value and its standard error.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    pub value: f64,
    pub error: f64,
}

impl Estimate {
    /// Holds the true value 95 times out of 100.
    pub fn interval(&self) -> (f64, f64) {
        (self.value - 1.96 * self.error, self.value + 1.96 * self.error)
    }

    /// Standard errors between the value and `x`.
    pub fn distance(&self, x: f64) -> f64 {
        (self.value - x) / self.error.max(1e-12)
    }
}

/// The rating difference that wins this share of games for one seat against equal opponents in
/// the others: a seat of strength g wins with probability g / (g + players - 1), and Elo is
/// 400 log10 g. With two players this is the usual Elo.
pub fn elo(win_rate: f64, players: usize) -> f64 {
    let p = win_rate.clamp(1e-6, 1.0 - 1e-6);
    400.0 * ((players - 1) as f64 * p / (1.0 - p)).log10()
}

/// The reverse of [`elo`].
pub fn win_rate(elo: f64, players: usize) -> f64 {
    let g = 10f64.powf(elo / 400.0);
    g / (g + (players - 1) as f64)
}

/// The result of a duplicate match.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Score {
    pub players: usize,
    pub sets: usize,
    pub games: usize,
    pub wins: u32,
    pub draws: u32,
    /// The candidate's share of the wins. A draw counts as an even share.
    pub win_rate: Estimate,
    /// The same with the luck taken out: the same strength, with a smaller error.
    pub adjusted: Option<Estimate>,
}

impl Score {
    pub fn of(sets: &[Duplicate]) -> Score {
        let players = sets.first().map_or(2, |d| d.games.len());
        let (mut plain, mut adjusted) = (Sample::default(), Sample::default());
        for d in sets {
            let share = d.points() / players as f64;
            plain.add(share);
            if let Some(luck) = d.luck {
                adjusted.add(share - luck / players as f64);
            }
        }
        Score {
            players,
            sets: sets.len(),
            games: sets.iter().map(|d| d.games.len()).sum(),
            wins: sets.iter().map(|d| d.wins).sum(),
            draws: sets.iter().map(|d| d.draws).sum(),
            win_rate: plain.estimate(),
            adjusted: (!sets.is_empty() && adjusted.n == plain.n).then(|| adjusted.estimate()),
        }
    }

    /// The surer one of the two rates. That is mostly the adjusted one, but the winner of a very
    /// uneven match owes little to luck, and judging it adds more error than it takes away.
    pub fn best(&self) -> Estimate {
        // Whoever won everything has a win rate without any spread, which says nothing about its error.
        let surer = |a: &Estimate| a.error < self.win_rate.error || self.win_rate.error == 0.0;
        self.adjusted.filter(surer).unwrap_or(self.win_rate)
    }

    /// The candidate's Elo over the opponents, with the ends of its 95% interval.
    pub fn elo(&self) -> (f64, f64, f64) {
        let (low, high) = self.best().interval();
        (elo(low, self.players), elo(self.best().value, self.players), elo(high, self.players))
    }
}

/// Decides between two hypotheses about the candidate's Elo while the match is running, with as
/// few games as it can: a sequential probability ratio test on the points of every set, in the
/// normal approximation.
#[derive(Clone, Debug)]
pub struct Sprt {
    /// Points per game under both hypotheses.
    low: f64,
    high: f64,
    /// The log likelihood ratio stops the test below `accept_low` or above `accept_high`.
    accept_low: f64,
    accept_high: f64,
    sample: Sample,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Undecided,
    /// The candidate is no better than the lower Elo.
    Low,
    /// The candidate is at least as good as the higher one.
    High,
}

impl Sprt {
    /// Fewer sets say too little about the spread.
    const LEAST_SETS: f64 = 16.0;

    /// `error` is the probability of a wrong verdict, if one of the two is true.
    pub fn new(elo_low: f64, elo_high: f64, error: f64, players: usize) -> Sprt {
        let bound = ((1.0 - error) / error).ln();
        Sprt {
            low: win_rate(elo_low, players),
            high: win_rate(elo_high, players),
            accept_low: -bound,
            accept_high: bound,
            sample: Sample::default(),
        }
    }

    pub fn add(&mut self, set: &Duplicate) {
        let n = set.games.len() as f64;
        self.add_share((set.points() - set.luck.unwrap_or(0.0)) / n);
    }

    /// Adds the share of a set's games that the candidate won.
    pub fn add_share(&mut self, share: f64) {
        self.sample.add(share);
    }

    /// The log likelihood ratio of the higher Elo against the lower one.
    pub fn ratio(&self) -> f64 {
        if self.sample.n < 2.0 {
            return 0.0;
        }
        let v = self.sample.variance().max(1e-4);
        self.sample.n * (self.high - self.low) / v * (self.sample.mean() - (self.low + self.high) / 2.0)
    }

    /// Where the ratio must get to.
    pub fn bounds(&self) -> (f64, f64) {
        (self.accept_low, self.accept_high)
    }

    pub fn verdict(&self) -> Verdict {
        match self.ratio() {
            _ if self.sample.n < Self::LEAST_SETS => Verdict::Undecided,
            r if r >= self.accept_high => Verdict::High,
            r if r <= self.accept_low => Verdict::Low,
            _ => Verdict::Undecided,
        }
    }
}

/// Elo ratings from games of any size, by who sat in and who won, with `anchor` at 0. The model
/// is that of [`elo`]; Hunter's method fits it. Half a win against a player of strength 1 is
/// added for everyone, so that nobody's rating is infinite.
pub fn ratings(players: usize, games: &[(Vec<usize>, usize)], anchor: usize) -> Vec<f64> {
    let mut wins = vec![0.5; players];
    games.iter().for_each(|(_, w)| wins[*w] += 1.0);
    let mut g = vec![1.0; players];
    for _ in 0..500 {
        let mut chances: Vec<f64> = g.iter().map(|g| 1.0 / (g + 1.0)).collect();
        for (seats, _) in games {
            let total: f64 = seats.iter().map(|&i| g[i]).sum();
            seats.iter().for_each(|&i| chances[i] += 1.0 / total);
        }
        (0..players).for_each(|i| g[i] = wins[i] / chances[i]);
        let a = g[anchor];
        g.iter_mut().for_each(|x| *x /= a);
    }
    g.iter().map(|x| 400.0 * x.log10()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::Rng;

    #[test]
    fn elo_and_back() {
        for e in [-200.0, 0.0, 50.0, 300.0] {
            assert!((elo(win_rate(e, 4), 4) - e).abs() < 1e-6);
        }
        assert!((win_rate(0.0, 4) - 0.25).abs() < 1e-12);
        assert!((win_rate(400.0, 2) - 10.0 / 11.0).abs() < 1e-12);
    }

    #[test]
    fn the_surer_rate_counts() {
        let rate = |value, error| Estimate { value, error };
        let best = |win_rate, adjusted| {
            Score { players: 2, sets: 9, games: 18, wins: 0, draws: 0, win_rate, adjusted }.best().value
        };
        assert_eq!(best(rate(0.6, 0.03), None), 0.6);
        assert_eq!(best(rate(0.6, 0.03), Some(rate(0.55, 0.02))), 0.55);
        assert_eq!(best(rate(0.95, 0.01), Some(rate(0.93, 0.02))), 0.95);
        assert_eq!(best(rate(1.0, 0.0), Some(rate(0.97, 0.01))), 0.97);
    }

    #[test]
    fn sprt_finds_the_truth() {
        for (truth, want) in [(0.0, Verdict::Low), (60.0, Verdict::High)] {
            let mut right = 0;
            for seed in 0..100 {
                let mut rng = Rng::new(seed);
                let mut t = Sprt::new(0.0, 60.0, 0.05, 4);
                while t.verdict() == Verdict::Undecided {
                    let wins = (0..4).filter(|_| rng.f64() < win_rate(truth, 4)).count();
                    t.add_share(wins as f64 / 4.0);
                }
                right += (t.verdict() == want) as u32;
            }
            assert!(right >= 88, "{truth}: right {right} times out of 100");
        }
    }

    #[test]
    fn ratings_find_the_order() {
        let truth = [1.0, 2.0, 4.0, 0.5, 1.5];
        let mut rng = Rng::new(3);
        let games: Vec<(Vec<usize>, usize)> = (0..4000)
            .map(|_| {
                let mut seats: Vec<usize> = (0..5).collect();
                rng.shuffle(&mut seats);
                seats.truncate(4);
                let mut x = rng.f64() * seats.iter().map(|&i| truth[i]).sum::<f64>();
                let winner = seats.iter().copied().find(|&i| {
                    x -= truth[i];
                    x <= 0.0
                });
                let last = seats[3];
                (seats, winner.unwrap_or(last))
            })
            .collect();
        for (found, g) in ratings(5, &games, 0).iter().zip(truth) {
            assert!((found - 400.0 * f64::log10(g)).abs() < 40.0);
        }
    }
}
