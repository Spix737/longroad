//! Many games side by side.

use crate::convert::{Raised, bad};
use crate::data::{Dict, decisions, positions};
use crate::game::Game;
use crate::players::{agent, judge};
use longroad::game::Setup;
use longroad::train;
use numpy::{AllowTypeChange, PyArrayLike1};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Games that all wait for a decision, for learners with their own nets.
///
/// `step` takes one choice for each, and every game goes on to its next decision. Moves without
/// a choice are played at once, and a game that ends is followed by a new one. Without an
/// `opponent` all seats decide; with one, it has all seats but one, which goes round from game to
/// game. `luck` names a judge of luck, as "usual". The first game of slot i has the seed
/// `seed + i`.
#[pyclass(module = "longroad")]
pub struct VecEnv {
    env: train::VecEnv,
    raised: Raised,
}

impl VecEnv {
    fn check(&self, i: usize) -> PyResult<()> {
        if i < self.env.len() {
            Ok(())
        } else {
            Err(pyo3::exceptions::PyIndexError::new_err(format!("game {i} of {}", self.env.len())))
        }
    }
}

#[pymethods]
impl VecEnv {
    #[new]
    #[pyo3(signature = (setup=None, games=256, *, seed=1, opponent=None, luck=None, threads=None))]
    fn new(
        py: Python<'_>,
        setup: Option<&Bound<'_, PyAny>>,
        games: usize,
        seed: u64,
        opponent: Option<&Bound<'_, PyAny>>,
        luck: Option<&Bound<'_, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<VecEnv> {
        let setup = setup.map_or(Ok(Setup::CLASSIC), crate::convert::setup)?;
        if games == 0 {
            return Err(bad("there must be a game"));
        }
        let raised = Raised::default();
        let opponent = opponent.map(|x| agent(x, setup.players, &raised)).transpose()?;
        let luck = luck.map(|x| judge(x, setup.players)).transpose()?;
        let threads = crate::convert::threads(threads);
        let env = raised.run(py, || train::VecEnv::new(setup, games, seed, opponent, luck, threads))?;
        Ok(VecEnv { env, raised })
    }

    fn __len__(&self) -> usize {
        self.env.len()
    }

    /// The seats that must decide, one a game.
    #[getter]
    fn seats<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        numpy::PyArray1::from_vec(py, self.env.seats()).into_any()
    }

    /// The decisions to make as rows that nets read, one a game: see `longroad.encoding`. The
    /// moves of game i are the rows `offsets[i]` to `offsets[i + 1]` of `moves` and `places`.
    #[pyo3(signature = (detail="full"))]
    fn decisions<'py>(&self, py: Python<'py>, detail: &str) -> PyResult<Bound<'py, PyDict>> {
        let detail = crate::convert::detail(detail)?;
        let rows = self.raised.run(py, || self.env.decisions(detail))?;
        let mut out = Dict::new(py);
        decisions(&mut out, rows, false)?;
        Ok(out.0)
    }

    /// The same positions with all cards open, for a critic.
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let rows = self.raised.run(py, || self.env.positions())?;
        let mut out = Dict::new(py);
        positions(&mut out, rows, false)?;
        Ok(out.0)
    }

    /// Plays choice `chosen[i]` in game i. Returns, one row a game, whether it ended (`over`),
    /// how (`outcome`: 1 for the winner, -1 for the others, all 0 after a draw or without an
    /// end), its `turns`, and what chance gave each seat since the last decision (`luck`, on the
    /// scale of the outcome).
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        chosen: PyArrayLike1<'py, i64, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let chosen: Vec<i64> = chosen.as_array().iter().copied().collect();
        let raised = self.raised.clone();
        let moved = raised.run(py, || self.env.step(&chosen))?.map_err(bad)?;
        let (rows, n) = (moved.len(), self.env.setup().players as usize);
        let mut out = Dict::new(py);
        out.add("over", [rows], moved.iter().map(|m| m.outcome.is_some()).collect())?;
        out.add(
            "outcome",
            [rows, n],
            moved.iter().flat_map(|m| m.outcome.unwrap_or_default().into_iter().take(n)).collect(),
        )?;
        out.add("turns", [rows], moved.iter().map(|m| m.turns).collect())?;
        out.add("luck", [rows, n], moved.iter().flat_map(|m| m.luck.into_iter().take(n)).collect())?;
        Ok(out.0)
    }

    /// The moves of game i that can be chosen, in order.
    fn choices(&self, i: usize) -> PyResult<Vec<String>> {
        self.check(i)?;
        Ok(self.env.choices(i).iter().map(|a| a.to_string()).collect())
    }

    /// A copy of game i as it stands.
    fn game(&self, i: usize) -> PyResult<Game> {
        self.check(i)?;
        let (now, seed, moves) = self.env.game(i);
        Ok(Game { setup: *self.env.setup(), seed, now, moves, exact: true })
    }
}
