//! Many games side by side, for learners that bring their own nets.

use super::{Decisions, Positions};
use crate::agents::{Agent, AgentFactory};
use crate::arena::{ask, parallel_map};
use crate::eval::luck::{LuckJudge, score};
use crate::game::*;
use crate::net::Detail;
use std::sync::Mutex;

/// Games that all wait for a decision. [`VecEnv::step`] takes one for each, and every game goes
/// on to its next. Moves without a choice are played at once, and a game that ends is followed
/// by a new one. So there is always one decision a game.
pub struct VecEnv {
    setup: Setup,
    /// Has all seats but one, which goes round from game to game. Without it, all seats decide.
    opponent: Option<AgentFactory>,
    judge: Option<LuckJudge>,
    first_seed: u64,
    threads: usize,
    slots: Vec<Mutex<Slot>>,
}

struct Slot {
    game: Game,
    seed: u64,
    /// All moves of the game.
    moves: Vec<Action>,
    /// The opponent's seats.
    agents: Vec<Option<Box<dyn Agent>>>,
    choices: Vec<Action>,
}

/// What happened in one game between two decisions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moved {
    /// How much chance gave each seat, on the scale of `outcome`. 0 without a judge.
    pub luck: [f32; 4],
    /// If the game ended: 1 for the winner, -1 for the others, 0 for all after a draw.
    pub outcome: Option<[f32; 4]>,
    /// The turns of the game that ended.
    pub turns: u16,
}

impl VecEnv {
    /// The first game of slot `i` has the seed `first_seed + i`.
    pub fn new(
        setup: Setup,
        games: usize,
        first_seed: u64,
        opponent: Option<AgentFactory>,
        judge: Option<LuckJudge>,
        threads: usize,
    ) -> VecEnv {
        let mut env = VecEnv { setup, opponent, judge, first_seed, threads, slots: Vec::new() };
        env.slots = parallel_map(games, threads, |i| {
            let mut slot = env.start(first_seed + i as u64);
            // An opponent that wins before the first decision has no one to tell.
            while !env.go_on(&mut slot, &mut [0.0; 4]) {
                slot = env.start(slot.seed + games as u64);
            }
            Mutex::new(slot)
        });
        env
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    fn start(&self, seed: u64) -> Slot {
        let n = self.setup.players as usize;
        let mine = (seed - self.first_seed) as usize % n;
        let mut agents: Vec<Option<Box<dyn Agent>>> =
            (0..n).map(|s| self.opponent.as_ref().filter(|_| s != mine).map(|f| f())).collect();
        for (s, a) in agents.iter_mut().enumerate() {
            a.iter_mut().for_each(|a| a.new_game(s as u8, seed));
        }
        Slot {
            game: Game::new(seed, &self.setup),
            seed,
            moves: Vec::with_capacity(512),
            agents,
            choices: Vec::with_capacity(128),
        }
    }

    /// Plays to the next decision. False if the game ends first.
    fn go_on(&self, slot: &mut Slot, luck: &mut [f32; 4]) -> bool {
        while !slot.game.state.is_over() {
            let seat = slot.game.state.cur as usize;
            let a = match &mut slot.agents[seat] {
                Some(agent) => {
                    slot.game.state.legal(&mut slot.choices);
                    ask(agent.as_mut(), &mut slot.game, &slot.choices).0
                }
                None => {
                    slot.game.state.choices(&mut slot.choices);
                    if slot.choices.len() > 1 {
                        return true;
                    }
                    slot.choices[0]
                }
            };
            self.apply(slot, a, luck);
        }
        false
    }

    fn apply(&self, slot: &mut Slot, a: Action, luck: &mut [f32; 4]) {
        let before = slot.game.state;
        slot.game.apply(a);
        slot.moves.push(a);
        if let Some(judge) = &self.judge {
            // Outcomes go from -1 to 1, so a win counts twice.
            let new = judge.everybodys(&before, &a, &slot.game.state);
            luck.iter_mut().zip(new).for_each(|(luck, x)| *luck += 2.0 * x as f32);
        }
    }

    /// Plays choice `chosen[i]` in game `i`.
    pub fn step(&mut self, chosen: &[i64]) -> Result<Vec<Moved>, String> {
        if chosen.len() != self.len() {
            return Err(format!("{} choices for {} games", chosen.len(), self.len()));
        }
        for (i, (&c, slot)) in chosen.iter().zip(&mut self.slots).enumerate() {
            let most = slot.get_mut().unwrap().choices.len();
            if c < 0 || c as usize >= most {
                return Err(format!("choice {c} in game {i}, which has {most}"));
            }
        }
        Ok(parallel_map(self.len(), self.threads, |i| {
            let slot = &mut *self.slots[i].lock().unwrap();
            let mut moved = Moved { luck: [0.0; 4], outcome: None, turns: 0 };
            self.apply(slot, slot.choices[chosen[i] as usize], &mut moved.luck);
            while !self.go_on(slot, &mut moved.luck) {
                let end = slot.game.state;
                if moved.outcome.is_none() {
                    moved.outcome =
                        Some(std::array::from_fn(|s| if s < end.n as usize { score(&end, s as u8) } else { 0.0 }));
                    moved.turns = end.turns;
                }
                *slot = self.start(slot.seed + self.len() as u64);
                // What is lucky in the new game belongs to it, but nobody has decided yet.
                let kept = moved.luck;
                if self.go_on(slot, &mut [0.0; 4]) {
                    moved.luck = kept;
                    break;
                }
            }
            moved
        }))
    }

    /// Every game and the seat that must decide in it.
    fn open(&self) -> Vec<(Game, u8)> {
        let one = |slot: &Mutex<Slot>| {
            let game = slot.lock().unwrap().game;
            (game, game.state.cur)
        };
        self.slots.iter().map(one).collect()
    }

    /// The decisions to make, one a game.
    pub fn decisions(&self, detail: Detail) -> Decisions {
        Decisions::open(&self.open(), detail, self.threads)
    }

    /// The same positions with all cards face up, for a critic.
    pub fn positions(&self) -> Positions {
        Positions::open(&self.open(), self.threads)
    }

    /// The seats that must decide.
    pub fn seats(&self) -> Vec<u8> {
        self.open().iter().map(|x| x.1).collect()
    }

    pub fn setup(&self) -> &Setup {
        &self.setup
    }

    /// Game `i` as it stands, its seed and its moves.
    pub fn game(&self, i: usize) -> (Game, u64, Vec<Action>) {
        let slot = self.slots[i].lock().unwrap();
        (slot.game, slot.seed, slot.moves.clone())
    }

    /// The moves that can be chosen in game `i`, in order.
    pub fn choices(&self, i: usize) -> Vec<Action> {
        self.slots[i].lock().unwrap().choices.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::{GreedyAgent, factory};

    /// Random moves.
    fn run(threads: usize) -> (Vec<Moved>, Decisions) {
        let mut env = VecEnv::new(Setup::DUEL, 6, 9, None, None, threads);
        let mut rng = Rng::new(3);
        let mut all = Vec::new();
        for _ in 0..1500 {
            let chosen: Vec<i64> = (0..6).map(|i| rng.below(env.choices(i).len() as u32) as i64).collect();
            all.extend(env.step(&chosen).unwrap());
        }
        (all, env.decisions(Detail::Odds))
    }

    #[test]
    fn games_go_on_for_ever_and_do_not_depend_on_threads() {
        let (moved, decisions) = run(1);
        assert_eq!((moved.clone(), decisions.clone()), run(4));
        assert_eq!(decisions.len(), 6);
        assert!(decisions.offsets.windows(2).all(|w| w[1] - w[0] > 1), "every decision has a choice");
        let ends: Vec<_> = moved.iter().filter_map(|m| m.outcome).collect();
        assert!(!ends.is_empty());
        assert!(ends.iter().all(|o| o[0] == -o[1]));
    }

    #[test]
    fn an_opponent_has_the_other_seat() {
        let greedy = factory(GreedyAgent::new());
        let mut env = VecEnv::new(Setup::DUEL, 5, 1, Some(greedy), None, 2);
        for _ in 0..200 {
            for i in 0..5 {
                let (game, seed, _) = env.game(i);
                assert_eq!(game.state.cur as u64, (seed - 1) % 2);
            }
            env.step(&[0; 5]).unwrap();
        }
    }

    #[test]
    fn choices_that_are_not_there_are_refused() {
        let mut env = VecEnv::new(Setup::CLASSIC, 2, 1, None, None, 1);
        assert!(env.step(&[0]).is_err());
        assert!(env.step(&[0, 54]).is_err());
        assert!(env.step(&[0, -1]).is_err());
        assert!(env.step(&[0, 53]).is_ok());
    }
}
