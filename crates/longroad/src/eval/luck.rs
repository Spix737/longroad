//! How lucky a duel was.
//!
//! At a chance event (a roll, a stolen card, a development card drawn) the position that came
//! is compared with the mean over all that could have come, weighted by their odds. The
//! difference has mean zero, however well or badly the positions are judged. So a result less
//! the luck of its game estimates the same strength with less noise, and the better the judge,
//! the less noise is left. Decisions are never judged.
//!
//! In duels a critic can judge, which reads every outcome from both seats, or a [`LuckNet`],
//! which reads the position once and gives a number to every outcome: far quicker and nearly as
//! good. In larger games [`Apex`] judges.

use super::value::FEATURES;
use crate::agents::Apex;
use crate::game::*;
use crate::net::dense::Layer;
use crate::net::matrix::{Buffer, Matrix, Mlp, Sparse, Terms, Write};
use crate::net::{Detail, GraphNet, Tensors, encode};
use std::sync::Arc;

/// What the move leaves to chance: every outcome as [`State::apply_forced`] takes it, and its
/// probability. Empty if nothing.
pub fn outcomes(s: &State, a: &Action) -> Vec<(u8, f64)> {
    let shares = |count: [u32; 5]| -> Vec<(u8, f64)> {
        let total: u32 = count.iter().sum();
        (0..5).filter(|&k| count[k] > 0).map(|k| (k as u8, count[k] as f64 / total as f64)).collect()
    };
    match a {
        Action::Roll => {
            let p = s.dice_deck.odds(s.turn_player, s.n);
            (0..11).filter(|&i| p[i] > 0.0).map(|i| (i as u8 + 2, p[i])).collect()
        }
        Action::BuyDev => {
            let mut count = [0; 5];
            s.deck[..s.deck_len as usize].iter().for_each(|&d| count[d as usize] += 1);
            shares(count)
        }
        Action::MoveRobber(_, victim) if *victim != NONE => shares(s.p[*victim as usize].res.map(|x| x as u32)),
        _ => Vec::new(),
    }
}

/// Seat 0's prospects in a duel, from -1 (lost) to 1 (won): the mean of what a critic says of
/// both seats, each seeing what it may.
pub fn prospects(critic: &GraphNet, s: &State) -> f64 {
    assert!(s.n == 2, "luck is measured in duels");
    if s.is_over() {
        return score(s, 0) as f64;
    }
    let one = |me: u8| critic.value(&critic.view(s, me, &unseen_dev(s, me as usize))) as f64;
    (one(0) - one(1)) / 2.0
}

/// The result for a seat: 1 a win, -1 a loss, 0 a draw.
pub fn score(s: &State, seat: u8) -> f32 {
    match s.winner {
        NONE => 0.0,
        w if w == seat => 1.0,
        _ => -1.0,
    }
}

/// Who judges the luck of games.
#[derive(Clone)]
pub enum LuckJudge {
    /// Duels only.
    Critic(Arc<GraphNet>),
    Net(Arc<LuckNet>),
    Apex(Box<Apex>),
}

impl LuckJudge {
    /// How much the seat's chance to win rose or fell by what came when `a` took `before` to
    /// `after`: 1 would be a whole win.
    pub fn luck(&self, before: &State, a: &Action, after: &State, seat: u8) -> f64 {
        let all = outcomes(before, a);
        if all.len() < 2 {
            return 0.0;
        }
        // In a duel one side's luck is the other's misfortune.
        let halved = |luck: f64| if seat == 0 { luck / 2.0 } else { -luck / 2.0 };
        let against_mean = |judge: &dyn Fn(&State) -> f64| {
            judge(after) - all.iter().map(|&(x, p)| p * judge(&forced(before, a, x))).sum::<f64>()
        };
        match self {
            LuckJudge::Net(net) => halved(net.luck(before, a, after)),
            LuckJudge::Critic(critic) => halved(against_mean(&|s| prospects(critic, s))),
            LuckJudge::Apex(apex) => against_mean(&|s| {
                if s.is_over() {
                    return (s.winner == seat) as u8 as f64;
                }
                apex.chances(s, seat, &unseen_dev(s, seat as usize), false)[seat as usize] as f64
            }),
        }
    }

    /// [`LuckJudge::luck`] of every seat.
    pub fn everybodys(&self, before: &State, a: &Action, after: &State) -> [f64; 4] {
        let mut luck = [0.0; 4];
        if before.n == 2 && !matches!(self, LuckJudge::Apex(_)) {
            let first = self.luck(before, a, after, 0);
            luck[..2].copy_from_slice(&[first, -first]);
        } else {
            (0..before.n).for_each(|seat| luck[seat as usize] = self.luck(before, a, after, seat));
        }
        luck
    }
}

fn forced(before: &State, a: &Action, outcome: u8) -> State {
    let mut s = *before;
    s.apply_forced(*a, outcome);
    s
}

/// Numbers that describe an outcome.
pub const OUTCOME_LEN: usize = 49;

/// An outcome of the event `a` as a [`LuckNet`] sees it. The acting seat comes first.
///
/// | numbers | what |
/// |---|---|
/// | 0-9 | cards of each resource both seats gain or lose |
/// | 10-19 | both hands after it |
/// | 20-27 | whether each hand pays for a road, settlement, city, development card |
/// | 28-29 | the size of both hands |
/// | 30-40 | the sum rolled, 2 to 12 |
/// | 41-45 | the development card drawn |
/// | 46-48 | a roll, a card bought, a card stolen |
pub fn describe(before: &State, a: &Action, after: &State) -> [i8; OUTCOME_LEN] {
    let me = before.cur as usize;
    let mut d = [0i8; OUTCOME_LEN];
    for (k, q) in [me, 1 - me].into_iter().enumerate() {
        let (had, has) = (&before.p[q].res, &after.p[q].res);
        for r in 0..5 {
            d[5 * k + r] = has[r] as i8 - had[r] as i8;
            d[10 + 5 * k + r] = has[r] as i8;
        }
        for (j, cost) in [COST_ROAD, COST_SETTLE, COST_CITY, COST_DEV].iter().enumerate() {
            d[20 + 4 * k + j] = after.p[q].has(cost) as i8;
        }
        d[28 + k] = after.p[q].n_res() as i8;
    }
    match a {
        Action::Roll => {
            d[30 + after.last_roll as usize - 2] = 1;
            d[46] = 1;
        }
        Action::BuyDev => {
            let card = (0..5).find(|&c| after.p[me].dev[c] > before.p[me].dev[c]).expect("a card was drawn");
            d[41 + card] = 1;
            d[47] = 1;
        }
        _ => d[48] = 1,
    }
    d
}

/// Says how good each outcome of a chance event is for the seat that acts:
/// `head(relu(A relu(context(normalised context)) + B outcome + b))`, up to a constant.
#[derive(Clone, Debug)]
pub struct LuckNet {
    mean: Vec<f32>,
    scale: Vec<f32>,
    context: Mlp,
    from_context: Matrix,
    from_outcome: Sparse,
    head: Mlp,
}

impl LuckNet {
    pub fn load(path: &str) -> Result<Arc<LuckNet>, String> {
        LuckNet::from_tensors(&Tensors::load(path)?).map(Arc::new).map_err(|e| format!("{path}: {e}"))
    }

    pub fn from_tensors(t: &Tensors) -> Result<LuckNet, String> {
        if t.note("kind")? != "luck" {
            return Err(format!("this is a {:?} net, not a luck net", t.note("kind")?));
        }
        const LEN: usize = Detail::Odds.context_len(2);
        const { assert!(LEN == 2 * FEATURES + 68) };
        let context = Layer::read_all(t, "context")?;
        let (from_context, from_outcome) = (Layer::read(t, "from_context")?, Layer::read(t, "from_outcome")?);
        let head = Layer::read_all(t, "head")?;
        let fits = context[0].n_in == LEN
            && context.last().unwrap().n_out == from_context.n_in
            && from_context.n_out == head[0].n_in
            && from_outcome.n_out == head[0].n_in;
        if !fits || from_outcome.n_in != OUTCOME_LEN || head.last().unwrap().n_out != 1 {
            return Err("the layers do not fit a luck net".into());
        }
        let bias: Vec<f32> = from_context.b.iter().zip(&from_outcome.b).map(|(a, b)| a + b).collect();
        Ok(LuckNet {
            mean: t.expect("context_mean", &[LEN])?.to_vec(),
            scale: t.expect("context_std", &[LEN])?.iter().map(|&x| if x > 0.0 { 1.0 / x } else { 1.0 }).collect(),
            context: Mlp::new(&context, true),
            from_context: Matrix::new(&from_context).with_bias(&bias),
            from_outcome: Sparse::new(&from_outcome, 0..OUTCOME_LEN, |_| 1.0),
            head: Mlp::new(&head, false),
        })
    }

    /// How good each outcome is, given the context of the position before it.
    pub fn read(&self, context: &[f32], outcomes: &[[i8; OUTCOME_LEN]]) -> Vec<f32> {
        let x: Vec<f32> = (0..self.mean.len()).map(|i| (context[i] - self.mean[i]) * self.scale[i]).collect();
        let x = self.context.run(1, &x, 0);
        let width = self.from_context.n_out();
        let mut shared = Buffer::new(width);
        self.from_context.row(&x, &mut shared, Write::default());
        let mut y = Buffer::new(outcomes.len() * width);
        let mut terms = Terms::default();
        for (d, row) in outcomes.iter().zip(y.chunks_exact_mut(width)) {
            row.copy_from_slice(&shared);
            (0..OUTCOME_LEN).filter(|&i| d[i] != 0).for_each(|i| terms.push(i, d[i] as f32));
            terms.end_row();
        }
        self.from_outcome.add(&terms, &mut y);
        y.iter_mut().for_each(|x| *x = x.max(0.0));
        self.head.run(outcomes.len(), &y, width).iter().step_by(self.head.n_out()).copied().collect()
    }

    /// Seat 0's luck when `a` took `before` to `after`.
    pub fn luck(&self, before: &State, a: &Action, after: &State) -> f64 {
        let all = outcomes(before, a);
        if all.len() < 2 {
            return 0.0;
        }
        let me = before.cur;
        let context = encode::context(before, me, &unseen_dev(before, me as usize), Detail::Odds);
        let described: Vec<_> = std::iter::once(describe(before, a, after))
            .chain(all.iter().map(|&(x, _)| describe(before, a, &forced(before, a, x))))
            .collect();
        let good = self.read(&context, &described);
        let mean: f64 = all.iter().zip(&good[1..]).map(|(&(_, p), &x)| p * x as f64).sum();
        let luck = good[0] as f64 - mean;
        if me == 0 { luck } else { -luck }
    }
}
