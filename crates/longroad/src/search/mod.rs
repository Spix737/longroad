//! A search that lets the moves of a decision race.
//!
//! The policy's favourite moves are tried in the same dealt worlds with the same dice. In every
//! world the policy plays on for both sides, a critic judges the game a few turns later, and
//! what the dice did on the way is taken out again ([`crate::eval::luck`]). Moves that are
//! clearly behind drop out, and the race goes on until one move is left or all worlds are used.
//!
//! A [`Search`] can be stopped after any step. Its playouts are independent of each other, so
//! they can be shared among threads, or among workers in a browser: see [`Search::jobs`].

mod deal;

pub use deal::{deal_game, deal_world};

use crate::arena::parallel_map;
use crate::eval::luck::{LuckNet, score};
use crate::game::*;
use crate::net::choice::{argmax, probabilities};
use crate::net::{GraphNet, MoveCode, encode};
use crate::stats::{Estimate, Sample};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The nets a search needs.
#[derive(Clone, Debug)]
pub struct SearchNets {
    /// Proposes the moves and plays the playouts.
    pub policy: Arc<GraphNet>,
    /// Judges them.
    pub critic: Arc<GraphNet>,
    /// Takes the luck out of them.
    pub luck: Option<Arc<LuckNet>>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct SearchParams {
    /// Moves that are tried.
    pub moves: usize,
    /// Worlds at most.
    pub worlds: usize,
    /// The critic judges a playout this many turns after the decision. With several, the mean
    /// counts. Empty: every playout goes to the end of the game.
    pub turns: Vec<u16>,
    /// A move drops out when it cannot be this much better than the best one. A win is 1 and a
    /// loss -1.
    pub least: f32,
    /// The policy's favourite stands unless another move is better by this many standard errors.
    pub margin: f32,
}

impl SearchParams {
    /// For the setup.
    pub fn opening() -> SearchParams {
        SearchParams { moves: 12, worlds: 256, turns: vec![16, 24, 32], least: 0.01, margin: 0.0 }
    }

    /// For all other decisions.
    pub fn main() -> SearchParams {
        SearchParams { moves: 12, worlds: 256, turns: vec![4, 8, 12], least: 0.01, margin: 0.25 }
    }
}

impl Default for SearchParams {
    fn default() -> Self {
        SearchParams::main()
    }
}

/// Worlds between two looks at who is still in the race.
const BLOCK: usize = 8;
/// A move drops out this many standard errors behind.
const DROP: f64 = 2.0;

/// A move that is tried.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub action: Action,
    /// The policy's probability for it.
    pub probability: f64,
    /// It wins the game at once. Such a move is always the best: playouts of others can look
    /// even better than a win, because the luck taken out of them was bad luck.
    pub wins: bool,
    /// How the playouts went, world by world, from -1 to 1.
    pub results: Vec<f64>,
    /// False once it has dropped out.
    pub racing: bool,
}

impl Candidate {
    /// The mean result, 0 before the first one.
    pub fn mean(&self) -> f64 {
        self.results.iter().sum::<f64>() / self.results.len().max(1) as f64
    }

    /// The mean result and its standard error, infinite with fewer than two results.
    pub fn estimate(&self) -> Estimate {
        let mut all = Sample::default();
        self.results.iter().for_each(|&x| all.add(x));
        all.estimate()
    }
}

/// The playout of a candidate in a world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    pub world: usize,
    pub candidate: usize,
}

/// The search of one decision.
#[derive(Clone, Debug)]
pub struct Search {
    nets: SearchNets,
    params: SearchParams,
    obs: Observation,
    seed: u64,
    /// The policy's favourite comes first.
    pub candidates: Vec<Candidate>,
    /// Worlds played so far.
    pub worlds: usize,
}

impl Search {
    pub fn new(nets: &SearchNets, params: &SearchParams, obs: &Observation, legal: &[Action], seed: u64) -> Search {
        let s = &obs.state;
        let moves: Vec<MoveCode> = legal.iter().map(|a| MoveCode::new(s, obs.me, a)).collect();
        let logits = nets.policy.policy(&nets.policy.view(s, obs.me, &obs.unseen_dev), &moves);
        let p = probabilities(&logits);
        let mut order: Vec<usize> = (0..legal.len()).collect();
        order.sort_by(|&i, &j| logits[j].partial_cmp(&logits[i]).unwrap_or(std::cmp::Ordering::Equal));
        let candidate = |i: usize| Candidate {
            action: legal[i],
            probability: p[i],
            wins: wins(s, legal[i]),
            results: Vec::new(),
            racing: true,
        };
        let (first, rest) = order.split_at(params.moves.clamp(1, order.len()));
        let mut candidates: Vec<Candidate> = first.iter().map(|&i| candidate(i)).collect();
        if !candidates.iter().any(|c| c.wins) {
            candidates.extend(rest.iter().map(|&i| candidate(i)).find(|c| c.wins));
        }
        Search { nets: nets.clone(), params: params.clone(), obs: *obs, seed, candidates, worlds: 0 }
    }

    /// Makes sure that a legal move is tried. Before the first step only.
    pub fn include(&mut self, action: Action) {
        assert!(self.worlds == 0, "the race is on");
        if self.candidates.iter().all(|c| c.action != action) {
            self.candidates.push(Candidate {
                action,
                probability: 0.0,
                wins: wins(&self.obs.state, action),
                results: Vec::new(),
                racing: true,
            });
        }
    }

    /// What the critic thinks of the position. Before the first playout nothing more is known of
    /// any move, and a single move is never played out.
    pub fn outlook(&self) -> f64 {
        outlook(&self.nets.critic, &self.obs)
    }

    /// Worlds at most.
    pub fn most_worlds(&self) -> usize {
        self.params.worlds
    }

    /// Whether there is nothing left to find out. If a move wins, one step is enough to see what
    /// the others are worth.
    pub fn is_over(&self) -> bool {
        self.worlds >= self.params.worlds
            || self.candidates.iter().filter(|c| c.racing).count() < 2
            || self.worlds > 0 && self.candidates.iter().any(|c| c.wins)
    }

    /// The playouts of the next step.
    pub fn jobs(&self) -> Vec<Job> {
        let end = if self.is_over() { self.worlds } else { (self.worlds + BLOCK).min(self.params.worlds) };
        let racing = || (0..self.candidates.len()).filter(|&i| self.candidates[i].racing);
        (self.worlds..end).flat_map(|world| racing().map(move |candidate| Job { world, candidate })).collect()
    }

    /// Runs one of them. The result depends on nothing but the search's position, moves,
    /// parameters and seed.
    pub fn play(&self, job: Job) -> f64 {
        let seed = Rng::derive(self.seed, 0x0A11_0000 + job.world as u64).next_u64();
        let mut s = deal_world(&self.obs, seed);
        // Every move meets the same dice and steals.
        s.dice_rng = Rng::derive(seed, 1);
        s.steal_rng = Rng::derive(seed, 2);
        let a = self.candidates[job.candidate].action;
        let before = s;
        s.apply(a);
        let luck = self.luck(&before, a, &s);
        let mut turns: Vec<u16> =
            self.params.turns.iter().map(|&t| self.obs.state.turns.saturating_add(t).max(s.turns + 1)).collect();
        turns.dedup();
        (self.playout(s, &turns) - luck) as f64
    }

    /// Takes the results of [`Search::jobs`], in their order.
    pub fn take(&mut self, results: &[f64]) {
        let jobs = self.jobs();
        assert_eq!(jobs.len(), results.len(), "a result for every job");
        for (job, &x) in jobs.iter().zip(results) {
            self.candidates[job.candidate].results.push(x);
            self.worlds = job.world + 1;
        }
        if self.worlds < self.params.worlds {
            self.drop_out();
        }
    }

    /// Plays the next few worlds.
    pub fn step(&mut self, threads: usize) {
        let jobs = self.jobs();
        let results = if threads > 1 {
            parallel_map(jobs.len(), threads.min(jobs.len()), |i| self.play(jobs[i]))
        } else {
            jobs.iter().map(|&j| self.play(j)).collect()
        };
        self.take(&results);
    }

    fn drop_out(&mut self) {
        let best = self.leader();
        for i in 0..self.candidates.len() {
            if i != best && self.candidates[i].racing && !self.candidates[i].wins {
                let (lead, error) = difference(&self.candidates[i].results, &self.candidates[best].results);
                self.candidates[i].racing = lead + DROP * error > self.params.least as f64;
            }
        }
    }

    /// The first of the best means among those still racing.
    fn leader(&self) -> usize {
        let racing = (0..self.candidates.len()).filter(|&i| self.candidates[i].racing);
        racing
            .fold(None, |best: Option<(usize, f64)>, i| {
                let mean = self.candidates[i].mean();
                if best.is_some_and(|b| b.1 >= mean) { best } else { Some((i, mean)) }
            })
            .unwrap()
            .0
    }

    /// The candidate to play, by what is known so far.
    pub fn best(&self) -> usize {
        if let Some(i) = self.candidates.iter().position(|c| c.wins) {
            return i;
        }
        if self.worlds == 0 {
            return 0;
        }
        if !self.candidates[0].racing {
            return self.leader();
        }
        let mut best = (0, 0.0);
        for i in (1..self.candidates.len()).filter(|&i| self.candidates[i].racing) {
            let (lead, error) = difference(&self.candidates[i].results, &self.candidates[0].results);
            let lead = lead - self.params.margin as f64 * error;
            if lead > best.1 {
                best = (i, lead);
            }
        }
        best.0
    }

    fn luck(&self, before: &State, a: Action, after: &State) -> f32 {
        let luck = self.nets.luck.as_ref().map_or(0.0, |l| l.luck(before, &a, after) as f32);
        if self.obs.me == 0 { luck } else { -luck }
    }

    /// Plays on from `s`, and returns the mean of the critic's judgements less the luck before
    /// each. The first comes when the seat has its first choice from turn `turns[0]` on, and so
    /// forth. If the game ends before, its result stands for the rest.
    fn playout(&self, mut s: State, turns: &[u16]) -> f32 {
        let (policy, critic, me) = (&self.nets.policy, &self.nets.critic, self.obs.me);
        let (mut judged, mut sum, mut luck) = (0, 0f32, 0f32);
        let mut legal = Vec::with_capacity(64);
        while !s.is_over() {
            s.legal(&mut legal);
            let mut a = legal[0];
            if legal.len() > 1 {
                let judge = judged < turns.len() && s.cur == me && s.turns >= turns[judged];
                let detail = if judge { policy.detail().max(critic.detail()) } else { policy.detail() };
                let view = encode::view(&s, s.cur, &unseen_dev(&s, s.cur as usize), detail);
                if judge {
                    let value = critic.value(&view);
                    while judged < turns.len() && s.turns >= turns[judged] {
                        sum += value - luck;
                        judged += 1;
                    }
                    if judged == turns.len() {
                        return sum / judged as f32;
                    }
                }
                let moves: Vec<MoveCode> = legal.iter().map(|a| MoveCode::new(&s, s.cur, a)).collect();
                a = legal[argmax(&policy.policy(&view, &moves))];
            }
            let before = s;
            s.apply(a);
            luck += self.luck(&before, a, &s);
        }
        let end = score(&s, me) - luck;
        (sum + (turns.len().max(1) - judged) as f32 * end) / turns.len().max(1) as f32
    }
}

/// What a critic thinks of the seat's position, from -1 to 1: the mean over some worlds, since the
/// seat cannot tell which one is real.
pub fn outlook(critic: &GraphNet, obs: &Observation) -> f64 {
    const WORLDS: u64 = 24;
    let read = |w| critic.value(&critic.view(&deal_world(obs, w), obs.me, &obs.unseen_dev)) as f64;
    (0..WORLDS).map(read).sum::<f64>() / WORLDS as f64
}

/// The move wins the game, whatever chance does.
fn wins(s: &State, a: Action) -> bool {
    let mut after = *s;
    !matches!(a, Action::Roll | Action::BuyDev) && {
        after.apply(a);
        after.winner == s.cur
    }
}

/// Mean and standard error of `x - y` over the worlds both have played.
fn difference(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len().min(y.len());
    let d = || x[..n].iter().zip(y).map(|(a, b)| a - b);
    let mean = d().sum::<f64>() / n as f64;
    let var = d().map(|d| (d - mean) * (d - mean)).sum::<f64>() / (n as f64 - 1.0).max(1.0);
    (mean, (var / n as f64).sqrt())
}

/// The end of the time for a decision. In a browser there is no clock and it never comes: the
/// page steps the search and stops it.
#[derive(Clone, Copy)]
pub struct Deadline {
    #[cfg(not(target_arch = "wasm32"))]
    end: Option<std::time::Instant>,
}

impl Deadline {
    /// `None`: no limit.
    pub fn after(_time: Option<std::time::Duration>) -> Deadline {
        Deadline {
            #[cfg(not(target_arch = "wasm32"))]
            end: _time.map(|t| std::time::Instant::now() + t),
        }
    }

    pub fn is_over(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        return self.end.is_some_and(|end| std::time::Instant::now() >= end);
        #[cfg(target_arch = "wasm32")]
        false
    }
}
