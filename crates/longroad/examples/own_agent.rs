//! An agent of your own in Rust: it tries every legal move and keeps the one after which its
//! chance of winning looks best. Change `value`, or `act`, and see whether it gets better.
//!
//! ```sh
//! cargo run --release -p longroad --example own_agent
//! ```

use longroad::agents::{Agent, GreedyAgent, factory};
use longroad::arena::{Match, default_threads};
use longroad::eval::race::RaceParams;
use longroad::game::{Action, Observation, Phase, Setup, State};
use longroad::stats::Score;
use std::ops::ControlFlow;

#[derive(Clone, Default)]
struct OneMove {
    race: RaceParams,
}

impl OneMove {
    /// How good a position looks for the seat that `obs` belongs to.
    fn value(&self, s: &State, obs: &Observation) -> f32 {
        let me = obs.me as usize;
        // Who finishes first, going by everybody's income and cards.
        let chance = self.race.eval(s, obs.me, &obs.unseen_dev, false).p[me];
        // Cards above the limit are in danger while the others roll.
        let too_many = s.p[me].n_res().saturating_sub(s.rules.discard_limit.into()) as f32;
        chance - 0.01 * too_many
    }
}

impl Agent for OneMove {
    fn name(&self) -> String {
        "one-move".into()
    }

    /// `obs.state` is a position as this seat may know it: the hidden cards and the dice to come
    /// are dealt anew, so trying a move on it does not tell what is really going to happen.
    fn act(&mut self, obs: &Observation, legal: &[Action]) -> Action {
        let mut best = (f32::MIN, legal[0]);
        for &action in legal {
            let mut after = obs.state;
            after.apply(action);
            // Playing on beats ending the turn when both look the same.
            let more = if after.phase == Phase::PreRoll { 0.0 } else { 1e-4 };
            let value = self.value(&after, obs) + more;
            if value > best.0 {
                best = (value, action);
            }
        }
        best.1
    }
}

fn main() {
    let (mine, greedy) = (factory(OneMove::default()), factory(GreedyAgent::default()));
    let setup = Setup::CLASSIC;
    let (sets, threads) = (250, default_threads());
    let m = Match { candidate: &mine, opponent: &greedy, setup, first_seed: 1, sets, threads, judge: None };
    let score = Score::of(&m.play(|_| ControlFlow::Continue(())));
    let (low, high) = score.win_rate.interval();
    println!("{} wins in {} games against three greedy players:", score.wins, score.games);
    println!("{:.1}% to {:.1}%, and 25% would be equal", 100.0 * low, 100.0 * high);
}
