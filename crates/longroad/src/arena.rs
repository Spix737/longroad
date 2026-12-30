//! Games between agents, and duplicate matches.
//!
//! In a duplicate match every seed is played once with the candidate in each seat, on the same
//! board, dice and development deck. Good and bad starting seats and boards cancel out, so far
//! fewer games are needed to tell two agents apart.

use crate::agents::{Agent, AgentFactory};
use crate::eval::luck::LuckJudge;
use crate::game::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;

/// The result of one game.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GameRecord {
    pub seed: u64,
    /// `None` for a draw.
    pub winner: Option<u8>,
    pub turns: u16,
    pub seats: Vec<SeatStats>,
}

/// Plays one game; `agents[i]` sits in seat i.
pub fn play_game(agents: &mut [Box<dyn Agent>], seed: u64, setup: &Setup) -> GameRecord {
    play_game_watched(agents, seed, setup, |_, _, _| {})
}

/// [`play_game`], calling `watch(position before, move, position after)` after every move,
/// forced moves included.
pub fn play_game_watched(
    agents: &mut [Box<dyn Agent>],
    seed: u64,
    setup: &Setup,
    mut watch: impl FnMut(&State, Action, &State),
) -> GameRecord {
    assert_eq!(agents.len(), setup.players as usize, "one agent per seat");
    let mut game = Game::new(seed, setup);
    let mut seats = vec![SeatStats::default(); agents.len()];
    for (i, a) in agents.iter_mut().enumerate() {
        a.new_game(i as u8, seed);
    }
    let mut legal: Vec<Action> = Vec::with_capacity(128);
    while !game.state.is_over() {
        game.state.legal(&mut legal);
        let me = game.state.cur as usize;
        let (a, was_legal) = ask(agents[me].as_mut(), &mut game, &legal);
        seats[me].illegal += !was_legal as u32;
        let before = game.state;
        let out = game.apply(a);
        note_move(&mut seats, &before, &a, &game.state, &out);
        watch(&before, a, &game.state);
    }
    note_end(&mut seats, &game.state);
    GameRecord {
        seed,
        winner: (game.state.winner != NONE).then_some(game.state.winner),
        turns: game.state.turns,
        seats,
    }
}

/// The move of the agent whose turn it is, and whether it was legal: if not, the first of the
/// legal moves takes its place. Agents are not asked when there is nothing to choose.
pub fn ask(agent: &mut dyn Agent, game: &mut Game, legal: &[Action]) -> (Action, bool) {
    if !game.has_choice(legal) {
        return (legal[0], true);
    }
    let a = agent.act(&game.observe(), legal);
    let ok = if let Action::Propose(o) = &a { game.state.offer_ok(o) } else { legal.contains(&a) };
    (if ok { a } else { legal[0] }, ok)
}

/// Plays on from where `game` stands, until it is over or `stop` says so.
pub fn play_on(game: &mut Game, agents: &mut [Box<dyn Agent>], stop: impl Fn(&Game) -> bool) {
    let mut legal = Vec::with_capacity(128);
    while !game.state.is_over() && !stop(game) {
        game.state.legal(&mut legal);
        let a = ask(agents[game.state.cur as usize].as_mut(), game, &legal).0;
        game.apply(a);
    }
}

/// The games of one seed, the candidate in seat i of game i.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Duplicate {
    pub seed: u64,
    pub wins: u32,
    pub draws: u32,
    /// The wins that the candidate owes to luck, if somebody judged it. See
    /// [`crate::eval::luck`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub luck: Option<f64>,
    pub games: Vec<GameRecord>,
}

impl Duplicate {
    /// Wins, with a draw as an even share of a win.
    pub fn points(&self) -> f64 {
        self.wins as f64 + self.draws as f64 / self.games.len() as f64
    }
}

/// Plays the games of one seed.
pub fn play_duplicate(
    candidate: &AgentFactory,
    opponent: &AgentFactory,
    seed: u64,
    setup: &Setup,
    judge: Option<&LuckJudge>,
) -> Duplicate {
    let n = setup.players as usize;
    let mut luck = 0.0;
    let games: Vec<GameRecord> = (0..n)
        .map(|seat| {
            let mut agents: Vec<Box<dyn Agent>> =
                (0..n).map(|i| if i == seat { candidate() } else { opponent() }).collect();
            play_game_watched(&mut agents, seed, setup, |before, a, after| {
                luck += judge.map_or(0.0, |j| j.luck(before, &a, after, seat as u8));
            })
        })
        .collect();
    let wins = games.iter().enumerate().filter(|(seat, g)| g.winner == Some(*seat as u8)).count() as u32;
    let draws = games.iter().filter(|g| g.winner.is_none()).count() as u32;
    Duplicate { seed, wins, draws, luck: judge.map(|_| luck), games }
}

/// One game per rotation of the table: agent `(s + k) % n` sits in seat s of game k. Returns the
/// wins of each agent and the games.
pub fn play_rotations(table: &[AgentFactory], seed: u64, setup: &Setup) -> (Vec<u32>, Vec<GameRecord>) {
    let n = table.len();
    let mut wins = vec![0u32; n];
    let games = (0..n)
        .map(|k| {
            let mut agents: Vec<Box<dyn Agent>> = (0..n).map(|s| table[(s + k) % n]()).collect();
            let g = play_game(&mut agents, seed, setup);
            if let Some(w) = g.winner {
                wins[(w as usize + k) % n] += 1;
            }
            g
        })
        .collect();
    (wins, games)
}

/// Runs `f(0)` to `f(jobs - 1)` on `threads` threads and hands the results to `take` in order,
/// until it says to stop. So what `take` sees does not depend on the number of threads. If a job
/// panics, this does too, with the same message.
pub fn parallel_each<T: Send, F: Fn(usize) -> T + Sync>(
    jobs: usize,
    threads: usize,
    f: F,
    mut take: impl FnMut(usize, T) -> ControlFlow<()>,
) {
    let (next, stop) = (AtomicUsize::new(0), AtomicBool::new(false));
    std::thread::scope(|scope| {
        let (send, receive) = mpsc::channel();
        let mut workers = Vec::new();
        for _ in 0..threads.clamp(1, jobs.max(1)) {
            let send = send.clone();
            let (f, next, stop) = (&f, &next, &stop);
            workers.push(scope.spawn(move || {
                let _guard = StopIfPanic(stop);
                while !stop.load(Ordering::Relaxed) {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= jobs || send.send((i, f(i))).is_err() {
                        break;
                    }
                }
            }));
        }
        drop(send);
        let mut early = BTreeMap::new();
        let mut due = 0;
        for (i, x) in receive {
            early.insert(i, x);
            while let Some(x) = early.remove(&due) {
                if take(due, x).is_break() {
                    stop.store(true, Ordering::Relaxed);
                    return;
                }
                due += 1;
            }
        }
        for worker in workers {
            if let Err(why) = worker.join() {
                std::panic::resume_unwind(why);
            }
        }
    });
}

/// If one thread fails, the others need not finish.
struct StopIfPanic<'a>(&'a AtomicBool);

impl Drop for StopIfPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

/// The results of `f(0)` to `f(jobs - 1)`, worked out on `threads` threads.
pub fn parallel_map<T: Send, F: Fn(usize) -> T + Sync>(jobs: usize, threads: usize, f: F) -> Vec<T> {
    let mut out = Vec::with_capacity(jobs);
    parallel_each(jobs, threads, f, |_, x| {
        out.push(x);
        ControlFlow::Continue(())
    });
    out
}

/// Plays duplicate sets on consecutive seeds, `take` gets them in order and may stop the match.
pub struct Match<'a> {
    pub candidate: &'a AgentFactory,
    pub opponent: &'a AgentFactory,
    pub setup: Setup,
    pub first_seed: u64,
    pub sets: usize,
    pub threads: usize,
    pub judge: Option<&'a LuckJudge>,
}

impl Match<'_> {
    pub fn play(&self, mut take: impl FnMut(&Duplicate) -> ControlFlow<()>) -> Vec<Duplicate> {
        let mut out = Vec::with_capacity(self.sets);
        let one = |i: usize| {
            play_duplicate(self.candidate, self.opponent, self.first_seed + i as u64, &self.setup, self.judge)
        };
        parallel_each(self.sets, self.threads, one, |_, d| {
            let go_on = take(&d);
            out.push(d);
            go_on
        });
        out
    }
}

/// As many as the processor has, 1 where there are no threads.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_come_in_order_and_can_stop() {
        assert_eq!(parallel_map(100, 7, |i| i * i), (0..100).map(|i| i * i).collect::<Vec<_>>());
        assert!(parallel_map(0, 3, |i| i).is_empty());
        let mut seen = Vec::new();
        parallel_each(
            1000,
            5,
            |i| i,
            |i, x| {
                seen.push((i, x));
                if x == 40 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
            },
        );
        assert_eq!(seen, (0..=40).map(|i| (i, i)).collect::<Vec<_>>());
    }

    #[test]
    fn a_failing_job_says_why() {
        let failed =
            std::panic::catch_unwind(|| parallel_map(50, 4, |i| if i == 7 { panic!("job {i} failed") } else { i }));
        assert_eq!(failed.unwrap_err().downcast_ref::<String>().unwrap(), "job 7 failed");
    }
}
