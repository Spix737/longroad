//! Agents and matches.

use crate::convert::{Raised, action, bad, json_to_py, to_py};
use crate::game::Game;
use crate::net::Net;
use longroad::agents::{Agent as Player, AgentFactory, Library, spec};
use longroad::arena::{Duplicate, Match};
use longroad::eval::luck::LuckJudge;
use longroad::game::{Action, Observation, Setup};
use longroad::protocol::Question;
use longroad::protocol::session::{bot_seed, seen};
use longroad::stats::Score;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::panic::resume_unwind;
use std::sync::{Arc, LazyLock, Mutex, RwLock, RwLockReadGuard};

pub static LIBRARY: LazyLock<RwLock<Library>> = LazyLock::new(|| RwLock::new(longroad_weights::library()));

pub fn library() -> RwLockReadGuard<'static, Library> {
    LIBRARY.read().unwrap_or_else(|e| e.into_inner())
}

/// A function in Python that chooses moves.
struct Bot {
    function: Arc<Py<PyAny>>,
    name: String,
    game: String,
    raised: Raised,
}

impl Player for Bot {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn new_game(&mut self, seat: u8, seed: u64) {
        self.game = format!("{seed}/{seat}");
    }

    fn act(&mut self, obs: &Observation, legal: &[Action]) -> Action {
        let question = serde_json::to_value(Question::new(&self.game, obs, legal)).unwrap();
        let answer = Python::attach(|py| action(&self.function.bind(py).call1((json_to_py(py, &question)?,))?, legal));
        answer.unwrap_or_else(|e| {
            self.raised.set(e);
            resume_unwind(Box::new("a bot has raised an exception"))
        })
    }
}

fn name(x: &Bound<'_, PyAny>) -> String {
    x.extract().or_else(|_| x.getattr("__name__")?.extract()).unwrap_or_else(|_| x.get_type().to_string())
}

/// An agent from its text form, or from a function that gets a question and answers with a move.
pub fn agent(x: &Bound<'_, PyAny>, players: u8, raised: &Raised) -> PyResult<AgentFactory> {
    if let Ok(text) = x.extract::<String>() {
        return spec::agent(&text, players, &library()).map_err(bad);
    }
    if !x.is_callable() {
        return Err(PyTypeError::new_err("an agent is a text like \"apex\", or a function that chooses a move"));
    }
    let (function, name, raised) = (Arc::new(x.clone().unbind()), name(x), raised.clone());
    Ok(Arc::new(move || {
        Box::new(Bot { function: function.clone(), name: name.clone(), game: String::new(), raised: raised.clone() })
    }))
}

/// Who judges luck: the name of a net or `apex`, `usual`, or a net.
pub fn judge(x: &Bound<'_, PyAny>, players: u8) -> PyResult<LuckJudge> {
    if let Ok(name) = x.extract::<String>() {
        return spec::judge(&name, players, &library()).map_err(bad);
    }
    use longroad::agents::Net as Kind;
    match &x.cast::<Net>().map_err(|_| PyTypeError::new_err("luck is judged by a net or its name"))?.get().net {
        Kind::Luck(net) if players == 2 => Ok(LuckJudge::Net(net.clone())),
        Kind::Graph(net) if players == 2 && net.players() == 2 && net.has_value() => Ok(LuckJudge::Critic(net.clone())),
        _ => Err(bad("this net cannot judge the luck of such games: a luck net or a critic for duels can judge duels")),
    }
}

/// A player that chooses moves in games.
///
/// `agent` is a text like "apex" or "search:seconds=0.5" (see `longroad.agents()`), or a
/// function that gets a dictionary with the position and the legal moves and returns one of them
/// or its place in the list: see docs/bots.md.
#[pyclass(module = "longroad", frozen)]
pub struct Agent {
    agent: Py<PyAny>,
    raised: Raised,
    /// By game and seat, because some plan ahead. With the moves that had been made at their last
    /// decision.
    live: Mutex<HashMap<(u64, u8, u8), (usize, Box<dyn Player>)>>,
}

impl Agent {
    /// The choice of the player with this key, who joins with `seed` if they are new. `at` is the
    /// number of moves made. If it does not grow, the game has begun again. Without it the game is
    /// still the same.
    fn act(
        &self,
        py: Python<'_>,
        key: (u64, u8, u8),
        at: Option<usize>,
        seed: u64,
        seen: Observation,
        legal: Vec<Action>,
    ) -> PyResult<String> {
        /// Games that were given up are forgotten in the end.
        const MOST: usize = 4096;
        if !seen.state.has_choice(&legal) {
            return Ok(legal[0].to_string());
        }
        let known = self.live.lock().unwrap().remove(&key);
        let mut player = match known {
            Some((last, player)) if at.is_none_or(|at| at > last) => player,
            _ => {
                let mut player = agent(self.agent.bind(py), key.2, &self.raised)?();
                player.new_game(key.1, seed);
                player
            }
        };
        let state = seen.state;
        let (player, a) = self.raised.run(py, move || {
            let a = player.act(&seen, &legal);
            (player, a)
        })?;
        let mut live = self.live.lock().unwrap();
        if live.len() >= MOST {
            live.clear();
        }
        live.insert(key, (at.unwrap_or(0), player));
        // A match would play another move instead, but here nobody would notice.
        if !state.is_legal(&a) {
            return Err(bad(format!("{} chose {a}, which is not legal", name(self.agent.bind(py)))));
        }
        Ok(a.to_string())
    }
}

#[pymethods]
impl Agent {
    #[new]
    fn new(agent: Py<PyAny>) -> Agent {
        Agent { agent, raised: Raised::default(), live: Mutex::default() }
    }

    /// The move for the seat to decide, as text. The agent sees only what that seat may see.
    /// Several games can be played in turns, as long as their seeds differ. The same game played
    /// again gets the same moves.
    fn choose(&self, py: Python<'_>, game: &Game) -> PyResult<String> {
        let (now, at) = (game.now, game.moves.len());
        if now.state.is_over() {
            return Err(bad("the game is over"));
        }
        let (legal, seat, n) = (game.legal_moves(), now.state.cur, game.setup.players);
        self.act(py, (game.seed, seat, n), Some(at), bot_seed(game.seed, at), seen(&now, game.seed, at), legal)
    }

    /// The move for a position from another program. `question` is what bots are asked, see
    /// docs/protocol.md. Whatever cannot be true of a game raises a ValueError.
    fn answer(&self, py: Python<'_>, question: &Bound<'_, PyAny>) -> PyResult<String> {
        let question: Question = crate::convert::from_py(question)?;
        let (seen, legal) = question.read().map_err(bad)?;
        self.act(py, (question.seed(), seen.me, seen.state.n), None, question.seed(), seen, legal)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!("<longroad.Agent {}>", name(self.agent.bind(py)))
    }
}

/// An argument that is the usual judge unless something is given.
pub struct Judge<'py>(Option<Bound<'py, PyAny>>);

impl<'py> FromPyObject<'_, 'py> for Judge<'py> {
    type Error = PyErr;

    fn extract(x: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        Ok(Judge(Some(x.to_owned())))
    }
}

/// The kinds of agents: what each of them is, and its options with their usual values.
#[pyfunction]
pub fn agents(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    for (name, about) in spec::AGENTS {
        let x = PyDict::new(py);
        x.set_item("about", about)?;
        x.set_item("options", spec::options(name).into_iter().collect::<HashMap<_, _>>())?;
        out.set_item(name, x)?;
    }
    Ok(out)
}

/// Measures an agent, the candidate, against copies of another one.
///
/// Every set is one seed, played once with the candidate in each seat: the same board, dice and
/// cards for all. Agents are given as for `Agent`. `judge` takes the luck out of the result, and
/// None leaves it in. `progress`, if given, is called after every set with the number of sets
/// played, the win rate and its standard error.
///
/// The result has the candidate's `win_rate`, the rate `adjusted` for luck, and the Elo
/// difference with the ends of its 95% interval. `illegal` counts moves that were not legal:
/// another one was played instead.
#[pyfunction]
#[pyo3(name = "match", signature = (candidate, opponent, setup=None, *, sets=100, seed=1, judge=Some(Judge(None)), threads=None, progress=None))]
#[allow(clippy::too_many_arguments)]
pub fn play_match<'py>(
    py: Python<'py>,
    candidate: &Bound<'py, PyAny>,
    opponent: &Bound<'py, PyAny>,
    setup: Option<&Bound<'py, PyAny>>,
    sets: usize,
    seed: u64,
    judge: Option<Judge<'py>>,
    threads: Option<usize>,
    progress: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let setup = setup.map_or(Ok(Setup::CLASSIC), crate::convert::setup)?;
    let raised = Raised::default();
    let (one, other) = (agent(candidate, setup.players, &raised)?, agent(opponent, setup.players, &raised)?);
    let judge = match judge {
        None => None,
        Some(Judge(Some(given))) => Some(self::judge(&given, setup.players)?),
        Some(Judge(None)) => Some(spec::judge("usual", setup.players, &library()).map_err(bad)?),
    };
    let m = Match {
        candidate: &one,
        opponent: &other,
        setup,
        first_seed: seed,
        sets,
        threads: crate::convert::threads(threads),
        judge: judge.as_ref(),
    };
    let mut so_far: Vec<Duplicate> = Vec::new();
    let played = raised.run(py, || {
        m.play(|set| {
            so_far.push(set.clone());
            let seen = Python::attach(|py| {
                if let Some(f) = &progress {
                    let best = Score::of(&so_far).best();
                    f.call1(py, (so_far.len(), best.value, best.error))?;
                }
                py.check_signals()
            });
            match seen {
                Ok(()) => ControlFlow::Continue(()),
                Err(e) => {
                    raised.set(e);
                    ControlFlow::Break(())
                }
            }
        })
    })?;
    let score = Score::of(&played);
    let (low, value, high) = score.elo();
    let illegal = |own: bool| {
        played
            .iter()
            .flat_map(|d| d.games.iter().enumerate())
            .flat_map(|(i, g)| g.seats.iter().enumerate().filter(move |(s, _)| (*s == i) == own))
            .map(|(_, s)| s.illegal)
            .sum::<u32>()
    };
    let out = to_py(py, &score)?.cast_into::<PyDict>()?;
    out.set_item("elo", to_py(py, &serde_json::json!({ "low": low, "value": value, "high": high }))?)?;
    out.set_item(
        "illegal",
        to_py(py, &serde_json::json!({ "candidate": illegal(true), "opponent": illegal(false) }))?,
    )?;
    Ok(out)
}
