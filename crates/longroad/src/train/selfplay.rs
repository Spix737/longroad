//! Games of a policy against itself and others, for policy gradients.

use super::{Decisions, Positions, Step, seen};
use crate::agents::{Agent, AgentFactory};
use crate::arena::{ask, parallel_map};
use crate::eval::luck::{LuckJudge, score};
use crate::game::*;
use crate::net::choice::{choose, probabilities};
use crate::net::encode::view;
use crate::net::{GraphNet, MoveCode};
use serde::{Deserialize, Serialize};

pub struct SelfPlay<'a> {
    /// Draws its moves by their probabilities.
    pub policy: &'a GraphNet,
    /// Judges its decisions.
    pub critic: &'a GraphNet,
    /// The share of games in which the policy has all seats. In the others it has one, and one
    /// of the rivals has the rest.
    pub self_share: f64,
    /// Drawn by weight.
    pub rivals: Vec<(AgentFactory, f64)>,
    pub setup: Setup,
    /// Game `i` has the seed `first_seed + i`.
    pub first_seed: u64,
    pub games: usize,
    pub threads: usize,
    /// How far ahead the advantages and the critic's targets look: the lambda of generalised
    /// advantage estimation, per kept decision.
    pub lambda: f32,
    pub critic_lambda: f32,
    /// Takes the luck out of advantages and targets.
    pub luck: Option<&'a LuckJudge>,
    pub keep: Keep,
}

/// Which decisions are kept.
///
/// Playing a game is cheap, learning from it is not, and most decisions are clear and teach
/// nothing. So they are drawn twice, and a decision that was kept with probability `q` counts
/// `1 / q`: what the policy learns is the same on average, from far fewer rows.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Keep {
    /// The first draw knows the policy only. With move probabilities `p`, a decision is kept
    /// with probability `least + scale * sqrt(1 - sum of p^2)`.
    pub least: f64,
    pub scale: f64,
    /// The second draw keeps about this share of the first, by how hard each decision would push
    /// the policy: `weight * (|advantage| / spread * (1 - p of the move) + entropy * its entropy)`.
    /// 1 keeps all.
    pub share: f64,
    /// The smallest probability in the second draw.
    pub share_least: f64,
    /// The weight of the entropy bonus in training.
    pub entropy: f64,
    /// Rows for the critic, drawn evenly from the first draw.
    pub critic_rows: usize,
}

impl Default for Keep {
    fn default() -> Self {
        Keep { least: 0.1, scale: 3.0, share: 0.5, share_least: 0.025, entropy: 0.003, critic_rows: 200_000 }
    }
}

pub struct Batch {
    pub policy: Decisions,
    pub critic: Positions,
    pub stats: Stats,
}

/// What the games were like.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Stats {
    pub games: usize,
    /// Turns of a game, on average.
    pub turns: f64,
    /// Decisions with more than one move, and how many the first draw kept.
    pub decisions: usize,
    pub kept: usize,
    /// Of the policy, on average.
    pub entropy: f64,
    /// The share of decisions in which the policy did not play its favourite.
    pub not_first: f64,
    /// The root mean square of the advantages.
    pub spread: f64,
    /// The share of the outcomes' variance that the critic explains.
    pub explained: f64,
    /// Wins and games against each rival.
    pub rivals: Vec<(u32, u32)>,
}

struct Played {
    rival: Option<usize>,
    won: bool,
    turns: u16,
    steps: Vec<Step>,
    decisions: usize,
    entropy: f64,
    not_first: usize,
}

impl SelfPlay<'_> {
    pub fn play(&self) -> Batch {
        assert!(self.keep.least > 0.0, "every decision needs a chance to be kept, or its weight has no bound");
        let games = parallel_map(self.games, self.threads, |i| self.game(i));
        let mut stats = Stats { games: self.games, rivals: vec![(0, 0); self.rivals.len()], ..Default::default() };
        for g in &games {
            stats.turns += g.turns as f64;
            stats.decisions += g.decisions;
            stats.entropy += g.entropy;
            stats.not_first += g.not_first as f64;
            if let Some(k) = g.rival {
                stats.rivals[k].0 += g.won as u32;
                stats.rivals[k].1 += 1;
            }
        }
        stats.turns /= self.games.max(1) as f64;
        stats.entropy /= stats.decisions.max(1) as f64;
        stats.not_first /= stats.decisions.max(1) as f64;
        let mut steps: Vec<Step> = games.into_iter().flat_map(|g| g.steps).collect();
        stats.kept = steps.len();
        let mean = |f: &dyn Fn(&Step) -> f32| {
            let (sum, all) =
                steps.iter().fold((0.0, 0.0), |(s, w), x| (s + (x.weight * f(x)) as f64, w + x.weight as f64));
            sum / f64::max(all, 1e-12)
        };
        stats.spread = mean(&|x| x.advantage * x.advantage).sqrt();
        let variance = mean(&|x| x.outcome * x.outcome) - mean(&|x| x.outcome).powi(2);
        stats.explained = 1.0 - mean(&|x| (x.value - x.outcome).powi(2)) / variance.max(1e-12);

        let mut rng = Rng::derive(self.first_seed, 0x5A3E);
        let share = self.keep.critic_rows as f64 / steps.len().max(1) as f64;
        let judged: Vec<Step> = steps.iter().filter(|_| rng.f64() < share).cloned().collect();
        let critic = Positions::of(&judged, self.threads);
        drop(judged);
        if self.keep.share < 1.0 {
            let push = |x: &Step| {
                x.weight as f64
                    * (x.advantage.abs() as f64 / stats.spread.max(1e-12) * (1.0 - (x.log_prob as f64).exp())
                        + self.keep.entropy * x.entropy as f64)
            };
            let mean = steps.iter().map(push).sum::<f64>() / steps.len().max(1) as f64;
            steps.retain_mut(|x| {
                let q = (self.keep.share * push(x) / mean.max(1e-12)).clamp(self.keep.share_least, 1.0);
                x.weight = (x.weight as f64 / q) as f32;
                rng.f64() < q
            });
        }
        Batch { policy: Decisions::of(&steps, self.policy.detail(), self.threads), critic, stats }
    }

    fn rival(&self, seed: u64) -> Option<usize> {
        let mut rng = Rng::derive(seed, 0x0BB);
        let total: f64 = self.rivals.iter().map(|r| r.1).sum();
        if total <= 0.0 || rng.f64() < self.self_share {
            return None;
        }
        let mut x = rng.f64() * total;
        let found = self.rivals.iter().position(|r| {
            x -= r.1;
            x < 0.0
        });
        Some(found.unwrap_or(self.rivals.len() - 1))
    }

    fn game(&self, i: usize) -> Played {
        let seed = self.first_seed + i as u64;
        let n = self.setup.players as usize;
        let rival = self.rival(seed);
        let me = i % n;
        let mut others: Vec<Option<Box<dyn Agent>>> =
            (0..n).map(|s| rival.filter(|_| s != me).map(|k| self.rivals[k].0())).collect();
        for (s, a) in others.iter_mut().enumerate() {
            a.iter_mut().for_each(|a| a.new_game(s as u8, seed));
        }
        let mut moves = (0..n as u64).map(|s| Rng::derive(seed, 0x9011 + s)).collect::<Vec<_>>();
        let mut keep = Rng::derive(seed, 0x5A3B);
        let mut game = Game::new(seed, &self.setup);
        let mut out = Played {
            rival,
            won: false,
            turns: 0,
            steps: Vec::with_capacity(128),
            decisions: 0,
            entropy: 0.0,
            not_first: 0,
        };
        let mut luck = [0f64; 4];
        let mut legal = Vec::with_capacity(128);
        while !game.state.is_over() {
            let seat = game.state.cur as usize;
            let a = match &mut others[seat] {
                Some(agent) => {
                    game.state.legal(&mut legal);
                    ask(agent.as_mut(), &mut game, &legal).0
                }
                None => {
                    game.state.choices(&mut legal);
                    if legal.len() == 1 {
                        legal[0]
                    } else {
                        legal[self.decide(&game, &legal, luck, &mut moves[seat], &mut keep, &mut out)]
                    }
                }
            };
            let before = game.state;
            game.apply(a);
            if let Some(judge) = self.luck {
                // Outcomes go from -1 to 1, so a win counts twice.
                let new = judge.everybodys(&before, &a, &game.state);
                luck.iter_mut().zip(new).for_each(|(luck, x)| *luck += 2.0 * x);
            }
        }
        out.won = game.state.winner as usize == me;
        out.turns = game.state.turns;
        self.judge(&game.state, luck, &mut out.steps);
        out
    }

    /// Draws a move, and keeps the decision or not.
    fn decide(
        &self,
        game: &Game,
        moves: &[Action],
        luck: [f64; 4],
        rng: &mut Rng,
        keep: &mut Rng,
        out: &mut Played,
    ) -> usize {
        let me = game.state.cur;
        let s = seen(game, me);
        let unseen = unseen_dev(&s, me as usize);
        let codes: Vec<MoveCode> = moves.iter().map(|a| MoveCode::new(&s, me, a)).collect();
        // The critic looks at the true position, which in a duel is also what the policy sees. So
        // one view with enough detail for both saves a second one.
        let both = (s.n == 2).then(|| view(&s, me, &unseen, self.policy.detail().max(self.critic.detail())));
        let logits = match &both {
            Some(view) => self.policy.policy(view, &codes),
            None => self.policy.policy(&self.policy.view(&s, me, &unseen), &codes),
        };
        let chosen = choose(&logits, 1.0, rng);
        let p = probabilities(&logits);
        let entropy = -p.iter().filter(|&&p| p > 0.0).map(|p| p * p.ln()).sum::<f64>();
        out.decisions += 1;
        out.entropy += entropy;
        out.not_first += p.iter().any(|&q| q > p[chosen]) as usize;
        let undecided = (1.0 - p.iter().map(|p| p * p).sum::<f64>()).max(0.0);
        let q = (self.keep.least + self.keep.scale * undecided.sqrt()).min(1.0);
        if keep.f64() < q {
            out.steps.push(Step {
                hands: s.p.map(|p| p.res),
                chosen: chosen as u16,
                log_prob: p[chosen].max(1e-30).ln() as f32,
                entropy: entropy as f32,
                weight: (1.0 / q) as f32,
                value: self.critic.value(&both.unwrap_or_else(|| self.critic.view(&game.state, me, &unseen))),
                luck: luck[me as usize] as f32,
                ..Step::blank(game.state, me)
            });
        }
        chosen
    }

    /// Looks back from the end of the game at every kept decision. There is no reward but the
    /// outcome. `luck` is every seat's in the whole game.
    fn judge(&self, end: &State, luck: [f64; 4], steps: &mut [Step]) {
        for seat in 0..end.n {
            let outcome = score(end, seat);
            let (mut value, mut luck) = (outcome, luck[seat as usize] as f32);
            let mut later = [0f32; 2];
            for x in steps.iter_mut().rev().filter(|x| x.me == seat) {
                let better = value - x.value - (luck - x.luck);
                later = [better + self.lambda * later[0], better + self.critic_lambda * later[1]];
                (value, luck) = (x.value, x.luck);
                (x.advantage, x.target, x.outcome) = (later[0], x.value + later[1], outcome);
            }
        }
    }
}
