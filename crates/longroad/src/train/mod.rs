//! Data for training nets.
//!
//! - [`SelfPlay`]: a policy plays itself and others. Its decisions come back with advantages,
//!   for policy gradients, and with targets for its critic.
//! - [`Demos`]: the decisions of any agent, to learn from by imitation.
//! - [`Labels`]: positions and everybody's chance of winning them, found by playing on, for the
//!   value nets of [`crate::eval::value`].
//! - [`Events`]: chance events with a critic's reading of every outcome, for the luck nets of
//!   [`crate::eval::luck`].
//! - [`VecEnv`]: many games that wait for decisions, for learners that bring their own nets.
//!
//! Everything comes back as flat arrays, row by row. The Python package turns them into NumPy
//! arrays without copying.
//!
//! A policy never sees more in training than in play: where the public record leaves open what
//! the others hold, its rows have the hands that the record suggests. Critics see all cards.

mod demos;
mod env;
mod events;
mod labels;
mod selfplay;

pub use demos::Demos;
pub use env::{Moved, VecEnv};
pub use events::{EventRows, Events, MAX_OUTCOMES};
pub use labels::{LabelRows, Labels, Rates, Table};
pub use selfplay::{Batch, Keep, SelfPlay, Stats};

use crate::arena::parallel_map;
use crate::game::*;
use crate::net::encode::{self, Detail, MoveCode};

/// Decisions: positions with all their moves, and which one was played.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Decisions {
    /// Numbers of context in a row.
    pub width: usize,
    pub context: Vec<f32>,
    /// [`encode::BOARD_LEN`] bytes a row.
    pub board: Vec<u8>,
    /// Row `i` has the moves `offsets[i]..offsets[i + 1]`. One longer than there are rows.
    pub offsets: Vec<i64>,
    /// [`encode::MOVE_LEN`] numbers a move.
    pub moves: Vec<f32>,
    /// Where each move acts, -1 for nowhere: see [`MoveCode::place`].
    pub places: Vec<i16>,
    /// Which of its moves was played.
    pub chosen: Vec<i64>,
    /// The log of its probability.
    pub log_prob: Vec<f32>,
    /// How many decisions the row stands for.
    pub weight: Vec<f32>,
    /// How much better the game went on than the critic expected.
    pub advantage: Vec<f32>,
    /// How the game ended for the seat: 1 won, -1 lost, 0 drawn.
    pub outcome: Vec<f32>,
}

/// Positions, each seen by one seat, with all development cards face up ([`Detail::Hidden`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Positions {
    pub width: usize,
    pub context: Vec<f32>,
    pub board: Vec<u8>,
    /// What a critic should say.
    pub target: Vec<f32>,
    pub outcome: Vec<f32>,
}

/// A decision of a game, before it is written down as a net reads it.
#[derive(Clone)]
struct Step {
    state: State,
    me: u8,
    /// Everybody's resource cards, as far as `me` can tell.
    hands: [[u8; 5]; 4],
    /// Among [`State::choices`].
    chosen: u16,
    log_prob: f32,
    entropy: f32,
    weight: f32,
    value: f32,
    /// The seat's luck in the game so far.
    luck: f32,
    advantage: f32,
    target: f32,
    outcome: f32,
}

/// The position as `me` sees it. In a duel both players know all resource cards.
fn seen(game: &Game, me: u8) -> State {
    if game.state.n == 2 { game.state } else { observe(&game.state, &game.ledger, me, &mut Rng::new(0)).state }
}

impl Step {
    /// A decision of `me`, still to be made or judged.
    fn open(game: &Game, me: u8) -> Step {
        Step { hands: seen(game, me).p.map(|p| p.res), ..Step::blank(game.state, me) }
    }

    fn blank(state: State, me: u8) -> Step {
        Step {
            state,
            me,
            hands: [[0; 5]; 4],
            chosen: 0,
            log_prob: 0.0,
            entropy: 0.0,
            weight: 1.0,
            value: 0.0,
            luck: 0.0,
            advantage: 0.0,
            target: 0.0,
            outcome: 0.0,
        }
    }
}

impl Decisions {
    /// Rows for positions, each seen by a seat, with the moves of the one that must decide.
    /// `chosen` and what follows it say nothing.
    pub fn open(positions: &[(Game, u8)], detail: Detail, threads: usize) -> Decisions {
        Decisions::of(&positions.iter().map(|(game, me)| Step::open(game, *me)).collect::<Vec<_>>(), detail, threads)
    }

    fn of(steps: &[Step], detail: Detail, threads: usize) -> Decisions {
        let mut all = in_chunks(
            steps,
            threads,
            |out: &mut Decisions, x| {
                let mut s = x.state;
                s.p.iter_mut().zip(x.hands).for_each(|(p, hand)| p.res = hand);
                let view = encode::view(&s, x.me, &unseen_dev(&s, x.me as usize), detail);
                out.width = view.context.len();
                out.context.extend(view.context);
                out.board.extend(view.board.bytes());
                let mut moves = Vec::with_capacity(64);
                if x.me == s.cur && !s.is_over() {
                    s.choices(&mut moves);
                }
                for a in &moves {
                    let code = MoveCode::new(&s, x.me, a);
                    out.moves.extend(code.features);
                    out.places.push(code.place.map_or(-1, |p| p as i16));
                }
                // Counts for now.
                out.offsets.push(moves.len() as i64);
                out.chosen.push(x.chosen as i64);
                out.log_prob.push(x.log_prob);
                out.weight.push(x.weight);
                out.advantage.push(x.advantage);
                out.outcome.push(x.outcome);
            },
            |all, x| {
                all.width = x.width;
                all.context.extend(x.context);
                all.board.extend(x.board);
                all.offsets.extend(x.offsets);
                all.moves.extend(x.moves);
                all.places.extend(x.places);
                all.chosen.extend(x.chosen);
                all.log_prob.extend(x.log_prob);
                all.weight.extend(x.weight);
                all.advantage.extend(x.advantage);
                all.outcome.extend(x.outcome);
            },
        );
        let mut at = 0;
        all.offsets.iter_mut().for_each(|x| at += std::mem::replace(x, at));
        all.offsets.push(at);
        all
    }

    pub fn len(&self) -> usize {
        self.chosen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Positions {
    /// Rows for positions, each seen by a seat. `target` and `outcome` say nothing.
    pub fn open(positions: &[(Game, u8)], threads: usize) -> Positions {
        Positions::of(&positions.iter().map(|(game, me)| Step::open(game, *me)).collect::<Vec<_>>(), threads)
    }

    fn of(steps: &[Step], threads: usize) -> Positions {
        in_chunks(
            steps,
            threads,
            |out: &mut Positions, x| {
                let view = encode::view(&x.state, x.me, &unseen_dev(&x.state, x.me as usize), Detail::Hidden);
                out.width = view.context.len();
                out.context.extend(view.context);
                out.board.extend(view.board.bytes());
                out.target.push(x.target);
                out.outcome.push(x.outcome);
            },
            |all, x| {
                all.width = x.width;
                all.context.extend(x.context);
                all.board.extend(x.board);
                all.target.extend(x.target);
                all.outcome.extend(x.outcome);
            },
        )
    }

    pub fn len(&self) -> usize {
        self.target.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Works on `rows` in chunks, many at a time, and joins the chunks in order.
fn in_chunks<T: Sync, C: Default + Send>(
    rows: &[T],
    threads: usize,
    add: impl Fn(&mut C, &T) + Sync,
    join: impl Fn(&mut C, C),
) -> C {
    let chunks: Vec<&[T]> = rows.chunks(512).collect();
    let done = parallel_map(chunks.len(), threads, |i| {
        let mut c = C::default();
        chunks[i].iter().for_each(|x| add(&mut c, x));
        c
    });
    let mut all = C::default();
    done.into_iter().for_each(|c| join(&mut all, c));
    all
}
