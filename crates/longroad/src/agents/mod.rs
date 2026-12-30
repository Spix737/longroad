//! Players.

pub mod apex;
#[cfg(not(target_arch = "wasm32"))]
pub mod external;
pub mod greedy;
pub mod library;
pub mod policy;
pub mod random;
pub mod searcher;
pub mod spec;

pub use apex::{Apex, ApexParams, Committee};
pub use greedy::GreedyAgent;
pub use library::{Library, Net};
pub use policy::PolicyAgent;
pub use random::RandomAgent;
pub use searcher::SearchAgent;

use crate::game::{Action, Observation};
use std::sync::Arc;

/// A player. One value plays one seat of one game at a time.
pub trait Agent: Send {
    fn name(&self) -> String;

    /// Called before the first move of every game. An agent that draws random numbers should
    /// derive them from `seed` and `seat`, so that games can be repeated exactly.
    fn new_game(&mut self, _seat: u8, _seed: u64) {}

    /// Chooses a move for seat `obs.me`. `legal` lists every legal move except offers to other
    /// players; an agent may return [`Action::Propose`] when `obs.state.offer_ok` allows it.
    fn act(&mut self, obs: &Observation, legal: &[Action]) -> Action;
}

/// Makes fresh copies of an agent, for matches on many threads.
pub type AgentFactory = Arc<dyn Fn() -> Box<dyn Agent> + Send + Sync>;

/// A factory that clones `agent`.
pub fn factory<A: Agent + Clone + Sync + 'static>(agent: A) -> AgentFactory {
    Arc::new(move || Box::new(agent.clone()) as Box<dyn Agent>)
}
