use super::Agent;
use crate::game::*;

/// Plays any legal move, but mostly builds when it can: games of purely random players
/// hardly ever end.
#[derive(Clone)]
pub struct RandomAgent {
    rng: Rng,
}

impl RandomAgent {
    pub fn new() -> Self {
        RandomAgent { rng: Rng::new(0) }
    }
}

impl Default for RandomAgent {
    fn default() -> Self {
        RandomAgent::new()
    }
}

impl Agent for RandomAgent {
    fn name(&self) -> String {
        "random".into()
    }

    fn new_game(&mut self, seat: u8, seed: u64) {
        self.rng = Rng::derive(seed, 0x5EED + seat as u64);
    }

    fn act(&mut self, _obs: &Observation, legal: &[Action]) -> Action {
        let is_build = |a: &&Action| {
            matches!(a, Action::BuildCity(_) | Action::BuildSettlement(_) | Action::BuyDev | Action::BuildRoad(_))
        };
        let builds = legal.iter().filter(is_build).count();
        if builds > 0 && self.rng.f64() < 0.9 {
            return *legal.iter().filter(is_build).nth(self.rng.below(builds as u32) as usize).unwrap();
        }
        legal[self.rng.below(legal.len() as u32) as usize]
    }
}
