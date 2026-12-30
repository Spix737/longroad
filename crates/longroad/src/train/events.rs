//! Chance events, and how good each outcome would have been.

use super::in_chunks;
use crate::arena::parallel_map;
use crate::eval::luck::{OUTCOME_LEN, describe, outcomes, prospects};
use crate::game::*;
use crate::net::choice::choose;
use crate::net::{Detail, GraphNet, MoveCode, encode};

/// The most outcomes an event can have: the sums of two dice.
pub const MAX_OUTCOMES: usize = 11;

/// Duels of a policy against itself, in which a critic reads every outcome of some of the chance
/// events. A luck net learns to say the same from a single look at the position before.
pub struct Events<'a> {
    pub policy: &'a GraphNet,
    pub critic: &'a GraphNet,
    pub setup: Setup,
    pub first_seed: u64,
    pub games: usize,
    pub threads: usize,
    /// The share of events that are kept.
    pub rate: f64,
}

/// One row an event, each with room for [`MAX_OUTCOMES`] outcomes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EventRows {
    pub width: usize,
    /// The position before, up to [`Detail::Odds`], seen by the seat that acts.
    pub context: Vec<f32>,
    /// [`OUTCOME_LEN`] numbers an outcome, see [`describe`].
    pub outcomes: Vec<i8>,
    /// 0 for outcomes that cannot come.
    pub odds: Vec<f32>,
    /// The critic's reading of each, for the seat that acts.
    pub values: Vec<f32>,
    /// 0 a roll, 1 a card bought, 2 a card stolen.
    pub kinds: Vec<u8>,
}

impl EventRows {
    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }
}

impl Events<'_> {
    pub fn play(&self) -> EventRows {
        let events: Vec<(State, Action)> =
            parallel_map(self.games, self.threads, |i| self.game(self.first_seed + i as u64))
                .into_iter()
                .flatten()
                .collect();
        in_chunks(
            &events,
            self.threads,
            |out: &mut EventRows, (s, a)| {
                let me = s.cur;
                let context = encode::context(s, me, &unseen_dev(s, me as usize), Detail::Odds);
                out.width = context.len();
                out.context.extend(context);
                let end = (out.len() + 1) * MAX_OUTCOMES;
                for (outcome, p) in outcomes(s, a) {
                    let mut after = *s;
                    after.apply_forced(*a, outcome);
                    let value = prospects(self.critic, &after) as f32;
                    out.outcomes.extend(describe(s, a, &after));
                    out.odds.push(p as f32);
                    out.values.push(if me == 0 { value } else { -value });
                }
                out.outcomes.resize(end * OUTCOME_LEN, 0);
                out.odds.resize(end, 0.0);
                out.values.resize(end, 0.0);
                out.kinds.push(match a {
                    Action::Roll => 0,
                    Action::BuyDev => 1,
                    _ => 2,
                });
            },
            |all, x| {
                all.width = x.width;
                all.context.extend(x.context);
                all.outcomes.extend(x.outcomes);
                all.odds.extend(x.odds);
                all.values.extend(x.values);
                all.kinds.extend(x.kinds);
            },
        )
    }

    fn game(&self, seed: u64) -> Vec<(State, Action)> {
        let mut moves = [0, 1].map(|s| Rng::derive(seed, 0x9011 + s));
        let mut keep = Rng::derive(seed, 0x10CC);
        let mut s = State::new(seed, self.setup.board, self.setup.players, self.setup.rules);
        let mut legal = Vec::with_capacity(64);
        let mut out = Vec::new();
        while !s.is_over() {
            s.legal(&mut legal);
            let mut a = legal[0];
            if legal.len() > 1 {
                let codes: Vec<MoveCode> = legal.iter().map(|a| MoveCode::new(&s, s.cur, a)).collect();
                let logits = self.policy.policy(&self.policy.view(&s, s.cur, &unseen_dev(&s, s.cur as usize)), &codes);
                a = legal[choose(&logits, 1.0, &mut moves[s.cur as usize])];
            }
            if outcomes(&s, &a).len() > 1 && keep.f64() < self.rate {
                out.push((s, a));
            }
            s.apply(a);
        }
        out
    }
}
