//! Plays the moves of a graph net, without search.

use super::Agent;
use crate::game::*;
use crate::net::choice::choose;
use crate::net::{GraphNet, MoveCode};
use std::sync::Arc;

#[derive(Clone)]
pub struct PolicyAgent {
    net: Arc<GraphNet>,
    /// 0 always plays the favourite move. At 1 moves are drawn by the policy's probabilities.
    temperature: f32,
    rng: Rng,
    name: String,
}

impl PolicyAgent {
    pub fn new(net: Arc<GraphNet>, temperature: f32) -> PolicyAgent {
        assert!(net.has_policy(), "a policy agent needs a net with a policy");
        PolicyAgent { net, temperature, rng: Rng::new(0), name: "policy".into() }
    }

    pub fn named(mut self, name: &str) -> Self {
        self.name = name.into();
        self
    }
}

impl Agent for PolicyAgent {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn new_game(&mut self, seat: u8, seed: u64) {
        self.rng = Rng::derive(seed, 0x9011 + seat as u64);
    }

    fn act(&mut self, obs: &Observation, _legal: &[Action]) -> Action {
        assert!(
            obs.state.n as usize == self.net.players(),
            "{} plays with {} seats, not {}",
            self.name,
            self.net.players(),
            obs.state.n
        );
        let view = self.net.view(&obs.state, obs.me, &obs.unseen_dev);
        let mut moves = Vec::with_capacity(64);
        obs.state.choices(&mut moves);
        let codes: Vec<MoveCode> = moves.iter().map(|a| MoveCode::new(&obs.state, obs.me, a)).collect();
        moves[choose(&self.net.policy(&view, &codes), self.temperature, &mut self.rng)]
    }
}
