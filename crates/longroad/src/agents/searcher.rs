//! Lets the moves of every decision race: see [`crate::search`].

use super::Agent;
use crate::game::*;
use crate::search::{Deadline, Search, SearchNets, SearchParams};
use std::time::Duration;

#[derive(Clone)]
pub struct SearchAgent {
    nets: SearchNets,
    opening: SearchParams,
    main: SearchParams,
    /// Time for a decision. `None`: every search is run to its end.
    pub time: Option<Duration>,
    /// Threads for a decision. With more than one the choice stays the same.
    pub threads: usize,
    rng: Rng,
    name: String,
}

impl SearchAgent {
    pub fn new(nets: SearchNets, opening: SearchParams, main: SearchParams) -> SearchAgent {
        assert!(nets.policy.has_policy() && nets.critic.has_value(), "a search needs a policy and a critic");
        SearchAgent { nets, opening, main, time: None, threads: 1, rng: Rng::new(0), name: "search".into() }
    }

    /// Seats of the games it plays.
    pub fn players(&self) -> usize {
        self.nets.policy.players()
    }

    /// The search of a decision, before its first step.
    pub fn search(&self, obs: &Observation, legal: &[Action], seed: u64) -> Search {
        let params = if matches!(obs.state.phase, Phase::SetupSettlement | Phase::SetupRoad) {
            &self.opening
        } else {
            &self.main
        };
        Search::new(&self.nets, params, obs, legal, seed)
    }

    pub fn named(mut self, name: &str) -> Self {
        self.name = name.into();
        self
    }
}

impl Agent for SearchAgent {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn new_game(&mut self, seat: u8, seed: u64) {
        self.rng = Rng::derive(seed, 0x9011 + seat as u64);
    }

    fn act(&mut self, obs: &Observation, legal: &[Action]) -> Action {
        let deadline = Deadline::after(self.time);
        let seed = self.rng.next_u64();
        let mut search = self.search(obs, legal, seed);
        while !search.is_over() && !deadline.is_over() {
            search.step(self.threads);
        }
        search.candidates[search.best()].action
    }
}
