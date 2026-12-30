//! Decisions of any agent.

use super::{Decisions, Positions, Step};
use crate::agents::{Agent, AgentFactory};
use crate::arena::{ask, parallel_map};
use crate::eval::luck::score;
use crate::game::*;
use crate::net::Detail;

/// Games in which copies of an agent have all seats. A policy can learn to play like it, a critic
/// to judge its games, and a fresh net to normalise its inputs.
pub struct Demos<'a> {
    pub agent: &'a AgentFactory,
    pub setup: Setup,
    pub first_seed: u64,
    pub games: usize,
    pub threads: usize,
    /// The share of decisions that are kept.
    pub rate: f64,
    /// What the policy will read.
    pub detail: Detail,
}

impl Demos<'_> {
    /// Every kept decision for a policy, with weight and advantage 1, and for a critic, with the
    /// outcome as its target.
    pub fn play(&self) -> (Decisions, Positions) {
        let steps: Vec<Step> = parallel_map(self.games, self.threads, |i| self.game(self.first_seed + i as u64))
            .into_iter()
            .flatten()
            .collect();
        (Decisions::of(&steps, self.detail, self.threads), Positions::of(&steps, self.threads))
    }

    fn game(&self, seed: u64) -> Vec<Step> {
        let mut agents: Vec<Box<dyn Agent>> = (0..self.setup.players).map(|_| (self.agent)()).collect();
        agents.iter_mut().enumerate().for_each(|(s, a)| a.new_game(s as u8, seed));
        let mut keep = Rng::derive(seed, 0x5A3B);
        let mut game = Game::new(seed, &self.setup);
        let mut steps = Vec::new();
        let (mut legal, mut choices) = (Vec::with_capacity(128), Vec::with_capacity(128));
        while !game.state.is_over() {
            game.state.legal(&mut legal);
            let before = game;
            let me = before.state.cur;
            let a = ask(agents[me as usize].as_mut(), &mut game, &legal).0;
            before.state.choices(&mut choices);
            // Offers of several cards have no number, and are left out.
            if let Some(chosen) =
                choices.iter().position(|&x| x == a).filter(|_| choices.len() > 1 && keep.f64() < self.rate)
            {
                steps.push(Step { chosen: chosen as u16, advantage: 1.0, ..Step::open(&before, me) });
            }
            game.apply(a);
        }
        for x in &mut steps {
            x.outcome = score(&game.state, x.me);
            x.target = x.outcome;
        }
        steps
    }
}
