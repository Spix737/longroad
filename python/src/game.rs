//! Single games.

use crate::convert::{Raised, action, bad, from_py, to_py};
use crate::data::{Dict, decisions, positions};
use crate::players::agent;
use longroad::agents::AgentFactory;
use longroad::arena::{parallel_map, play_on};
use longroad::eval::luck;
use longroad::game::{self as play, Action, NONE, Phase, Rng, Setup, observe};
use longroad::net::Detail;
use longroad::protocol::session::seen;
use longroad::protocol::{GameLog, Question, view};
use longroad::search::deal_game;
use longroad::train::{Decisions, Positions};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::{Arc, Mutex};

/// A game in progress.
///
/// `setup` is "classic", "duel" or a dictionary like `longroad.CLASSIC`. Setup and seed fix the
/// board, the dice and the cards: only the moves are left to the players. The same seed is the
/// same game in the browser and for `longroad play`.
#[pyclass(module = "longroad", from_py_object)]
#[derive(Clone)]
pub struct Game {
    pub setup: Setup,
    pub seed: u64,
    pub now: play::Game,
    pub moves: Vec<Action>,
    /// The seed and the moves lead here, so there is a code.
    pub exact: bool,
}

impl Game {
    pub fn legal_moves(&self) -> Vec<Action> {
        let mut out = Vec::new();
        self.now.state.legal(&mut out);
        out
    }

    fn check_seat(&self, seat: Option<u8>) -> PyResult<()> {
        if seat.is_some_and(|x| x >= self.setup.players) {
            Err(bad(format!("there is no seat {}", seat.unwrap())))
        } else {
            Ok(())
        }
    }

    /// The move, if it is legal.
    fn legal_action(&self, x: &Bound<'_, PyAny>) -> PyResult<Action> {
        if self.now.state.is_over() {
            return Err(bad("the game is over"));
        }
        let a = action(x, &self.legal_moves())?;
        if self.now.state.is_legal(&a) { Ok(a) } else { Err(bad(format!("{a} is not legal now"))) }
    }
}

fn texts(moves: &[Action]) -> Vec<String> {
    moves.iter().map(|a| a.to_string()).collect()
}

#[pymethods]
impl Game {
    #[new]
    #[pyo3(signature = (setup=None, seed=0))]
    fn new(setup: Option<&Bound<'_, PyAny>>, seed: u64) -> PyResult<Game> {
        let setup = setup.map_or(Ok(Setup::CLASSIC), crate::convert::setup)?;
        Ok(Game { setup, seed, now: play::Game::new(seed, &setup), moves: Vec::new(), exact: true })
    }

    /// A game from its code, or from a link that ends with one.
    #[staticmethod]
    fn from_code(code: &str) -> PyResult<Game> {
        let log = GameLog::from_code(code.rsplit('/').next().unwrap()).map_err(bad)?;
        let now = log.replay(|_, _, _, _| {}).map_err(bad)?;
        Ok(Game { setup: log.setup, seed: log.seed, now, moves: log.moves, exact: true })
    }

    /// A game to look ahead in, from the question that a bot gets. What the bot's seat knows is
    /// as it is, and all cards that are hidden from it are dealt by `seed`: one of the games
    /// that could be going on.
    #[staticmethod]
    #[pyo3(signature = (question, seed=0))]
    fn from_question(question: &Bound<'_, PyAny>, seed: u64) -> PyResult<Game> {
        let question: Question = from_py(question)?;
        let (seen, _) = question.read().map_err(bad)?;
        Ok(Game { setup: question.setup, seed, now: deal_game(&seen, seed), moves: Vec::new(), exact: false })
    }

    /// What a bot is asked in this position: see docs/protocol.md.
    fn question<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if self.over() {
            return Err(bad("the game is over"));
        }
        let name = format!("{}/{}", self.seed, self.now.state.cur);
        to_py(py, &Question::new(&name, &seen(&self.now, self.seed, self.moves.len()), &self.legal_moves()))
    }

    #[getter]
    fn setup<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_py(py, &self.setup)
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.seed
    }

    /// The seat that must decide now, None when the game is over. Others than the player whose
    /// turn it is discard cards and answer offers.
    #[getter]
    fn seat(&self) -> Option<u8> {
        let s = &self.now.state;
        (!s.is_over()).then_some(s.cur)
    }

    #[getter]
    fn over(&self) -> bool {
        self.now.state.is_over()
    }

    /// None while the game goes on, and after a draw.
    #[getter]
    fn winner(&self) -> Option<u8> {
        let w = self.now.state.winner;
        (w != NONE).then_some(w)
    }

    /// Turns finished.
    #[getter]
    fn turn(&self) -> u16 {
        self.now.state.turns
    }

    /// All moves so far.
    #[getter]
    fn moves(&self) -> Vec<String> {
        texts(&self.moves)
    }

    /// The legal moves, without offers to other players.
    #[getter]
    fn legal(&self) -> Vec<String> {
        texts(&self.legal_moves())
    }

    /// The moves that nets choose from: the legal ones, and offers of one kind of card for
    /// another. Rows of training data have them in this order.
    #[getter]
    fn choices(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.over() {
            self.now.state.choices(&mut out);
        }
        texts(&out)
    }

    /// Whether the seat to decide may offer a trade now, as in "offer 1wood+1brick for 1ore".
    #[getter]
    fn may_offer(&self) -> bool {
        let s = &self.now.state;
        s.phase == Phase::Main && s.proposals < s.rules.max_proposals
    }

    /// Resources, numbers and harbours. They stay the same for the whole game.
    #[getter]
    fn board<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_py(py, &view::board(&self.now.state.board))
    }

    /// The position as a seat sees it. Without a seat, all cards are open.
    #[pyo3(signature = (seat=None))]
    fn position<'py>(&self, py: Python<'py>, seat: Option<u8>) -> PyResult<Bound<'py, PyAny>> {
        self.check_seat(seat)?;
        to_py(py, &view::position(&self.now, seat))
    }

    /// Plays a move, given as text or as its place in `legal`, and says what happened. `chance`
    /// decides what is otherwise left to chance: one of `outcomes(move)`.
    #[pyo3(name = "play", signature = (r#move, chance=None))]
    fn play_move<'py>(
        &mut self,
        py: Python<'py>,
        r#move: &Bound<'py, PyAny>,
        chance: Option<u8>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let a = self.legal_action(r#move)?;
        let before = self.now.state;
        if let Some(x) = chance {
            if !luck::outcomes(&before, &a).iter().any(|o| o.0 == x) {
                return Err(bad(format!("{x} is no outcome of {a} here")));
            }
            self.exact = false;
        }
        self.now.apply_forced(a, chance.unwrap_or(NONE));
        self.moves.push(a);
        to_py(py, &view::event(&before, a, &self.now.state, None))
    }

    /// What a legal move leaves to chance, as pairs of an outcome and its probability: the sum of
    /// a roll, or the kind of the card stolen or bought. Empty if nothing.
    fn outcomes(&self, r#move: &Bound<'_, PyAny>) -> PyResult<Vec<(u8, f64)>> {
        Ok(luck::outcomes(&self.now.state, &self.legal_action(r#move)?))
    }

    fn copy(&self) -> Game {
        self.clone()
    }

    fn __copy__(&self) -> Game {
        self.clone()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Game {
        self.clone()
    }

    /// A game that could be this one, as far as `seat` knows: all cards that are hidden from it
    /// are dealt anew. For search without peeking.
    fn deal(&self, seat: u8, seed: u64) -> PyResult<Game> {
        self.check_seat(Some(seat))?;
        let seen = observe(&self.now.state, &self.now.ledger, seat, &mut Rng::derive(seed, 1));
        Ok(Game { now: deal_game(&seen, seed), exact: false, ..self.clone() })
    }

    /// Changes all dice and cards that are still to come.
    fn reseed(&mut self, seed: u64) {
        self.now.reseed(seed);
        self.exact = false;
    }

    /// Lets agents play from here to the end, `times` times, and returns the winners: an array
    /// of seats, with -1 for a draw. `agents` is one for all seats or a list of one for each.
    /// With `seat`, all cards that are hidden from it are dealt anew every time. The game itself
    /// does not move.
    #[pyo3(signature = (agents, times=1, *, seed=0, seat=None, threads=None))]
    fn play_out<'py>(
        &self,
        py: Python<'py>,
        agents: &Bound<'py, PyAny>,
        times: usize,
        seed: u64,
        seat: Option<u8>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.check_seat(seat)?;
        let n = self.setup.players as usize;
        let raised = Raised::default();
        let factories: Vec<AgentFactory> = if agents.is_instance_of::<pyo3::types::PyString>() || agents.is_callable() {
            vec![agent(agents, self.setup.players, &raised)?; n]
        } else {
            agents.try_iter()?.map(|a| agent(&a?, self.setup.players, &raised)).collect::<PyResult<_>>()?
        };
        if factories.len() != n {
            return Err(bad(format!("{} agents for {n} seats", factories.len())));
        }
        let (start, threads) = (&self.now, crate::convert::threads(threads));
        let seen = seat.map(|me| observe(&start.state, &start.ledger, me, &mut Rng::derive(seed, 1)));
        let winners = raised.run(py, || {
            parallel_map(times, threads, |i| {
                let seed = Rng::derive(seed, 2 + i as u64).next_u64();
                let mut game = seen.as_ref().map_or(*start, |seen| deal_game(seen, seed));
                game.reseed(seed);
                let mut agents: Vec<_> = factories.iter().map(|f| f()).collect();
                agents.iter_mut().enumerate().for_each(|(i, a)| a.new_game(i as u8, seed));
                play_on(&mut game, &mut agents, |_| false);
                if game.state.winner == NONE { -1 } else { game.state.winner as i8 }
            })
        })?;
        Ok(numpy::PyArray1::from_vec(py, winners).into_any())
    }

    /// The position as a row that nets read, seen by the seat to decide or another one: see
    /// `longroad.encoding`. With detail "hidden" all cards are open, for a critic.
    #[pyo3(signature = (seat=None, detail="full"))]
    fn encode<'py>(&self, py: Python<'py>, seat: Option<u8>, detail: &str) -> PyResult<Bound<'py, PyDict>> {
        self.check_seat(seat)?;
        let row = [(self.now, seat.unwrap_or(self.now.state.cur))];
        let mut out = Dict::new(py);
        match crate::convert::detail(detail)? {
            Detail::Hidden => positions(&mut out, Positions::open(&row, 1), false)?,
            detail => decisions(&mut out, Decisions::open(&row, detail, 1), false)?,
        }
        Ok(out.0)
    }

    /// The game as a short text, from which `Game.from_code`, `longroad replay` and the website
    /// make it again.
    fn code(&self) -> PyResult<String> {
        if !self.exact {
            return Err(bad(
                "this game was dealt anew, or its chance was decided: its seed and moves do not lead here",
            ));
        }
        GameLog { setup: self.setup, seed: self.seed, seats: Vec::new(), moves: self.moves.clone() }.code().map_err(bad)
    }

    /// Where the game can be watched and studied in the browser.
    fn link(&self) -> PyResult<String> {
        Ok(format!("{}#/replay/{}", env!("CARGO_PKG_HOMEPAGE"), self.code()?))
    }

    fn __repr__(&self) -> String {
        let s = &self.now.state;
        let now = match (s.is_over(), self.winner()) {
            (false, _) => format!("turn {}, seat {} to decide", s.turns + 1, s.cur),
            (true, Some(w)) => format!("won by seat {w} after {} turns", s.turns),
            (true, None) => format!("a draw after {} turns", s.turns),
        };
        format!("<longroad.Game of {}, seed {}: {now}>", self.setup.players, self.seed)
    }
}

/// Where everything is on the board, and what touches what. A hex has sides of length 1, x goes
/// right and y down.
#[pyfunction]
pub fn geometry(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    to_py(py, &view::geometry())
}

/// A game with its bots, driven by requests, as the website and `longroad serve` use it.
/// `docs/protocol.md` lists the requests.
#[pyclass(module = "longroad")]
pub struct Session(Mutex<longroad::protocol::Session>);

#[pymethods]
impl Session {
    #[new]
    fn new() -> Session {
        Session(Mutex::new(longroad::protocol::Session::new(Arc::new(longroad_weights::library()))))
    }

    /// Answers a request, a dictionary with the entry "do".
    fn ask<'py>(&self, py: Python<'py>, request: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let request = from_py(request)?;
        let answer = Raised::default().run(py, || self.0.lock().unwrap_or_else(|e| e.into_inner()).handle(request))?;
        crate::convert::json_to_py(py, &answer.map_err(bad)?)
    }
}
