//! Data for training nets, as dictionaries of NumPy arrays.

use crate::convert::{Raised, bad, from_py, to_py};
use crate::net::graph;
use crate::players::{agent, judge, library};
use longroad::agents::{AgentFactory, spec};
use longroad::eval::luck::OUTCOME_LEN;
use longroad::eval::value::FEATURES;
use longroad::game::Setup;
use longroad::net::encode::{BOARD_LEN, MOVE_LEN};
use longroad::train::{Decisions, Demos, Events, Keep, Labels, MAX_OUTCOMES, Positions, Rates, SelfPlay, Table};
use numpy::{Element, PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Arrays by name.
pub struct Dict<'py>(pub Bound<'py, PyDict>);

impl<'py> Dict<'py> {
    pub fn new(py: Python<'py>) -> Self {
        Dict(PyDict::new(py))
    }

    pub fn add<T: Element, const N: usize>(&mut self, name: &str, shape: [usize; N], data: Vec<T>) -> PyResult<()> {
        self.0.set_item(name, PyArray1::from_vec(self.0.py(), data).reshape(shape.to_vec())?)
    }
}

/// `judged`: somebody has decided, and the game is over.
pub fn decisions(out: &mut Dict<'_>, x: Decisions, judged: bool) -> PyResult<()> {
    let (n, moves) = (x.len(), x.places.len());
    out.add("context", [n, x.width], x.context)?;
    out.add("board", [n, BOARD_LEN], x.board)?;
    out.add("offsets", [n + 1], x.offsets)?;
    out.add("moves", [moves, MOVE_LEN], x.moves)?;
    out.add("places", [moves], x.places)?;
    if judged {
        out.add("chosen", [n], x.chosen)?;
        out.add("log_prob", [n], x.log_prob)?;
        out.add("weight", [n], x.weight)?;
        out.add("advantage", [n], x.advantage)?;
        out.add("outcome", [n], x.outcome)?;
    }
    Ok(())
}

pub fn positions(out: &mut Dict<'_>, x: Positions, judged: bool) -> PyResult<()> {
    let n = x.len();
    out.add("context", [n, x.width], x.context)?;
    out.add("board", [n, BOARD_LEN], x.board)?;
    if judged {
        out.add("target", [n], x.target)?;
        out.add("outcome", [n], x.outcome)?;
    }
    Ok(())
}

fn duel(setup: Option<&Bound<'_, PyAny>>) -> PyResult<Setup> {
    setup.map_or(Ok(Setup::DUEL), crate::convert::setup)
}

/// Games in which copies of an agent have all seats: rows to learn its play from. Returns the
/// decisions, a share `rate` of them, and the same positions with all cards open, which have the
/// outcome of the game as their `target`.
#[pyfunction]
#[pyo3(signature = (agent, setup=None, *, games=100, seed=1, rate=1.0, detail="full", threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn demos<'py>(
    py: Python<'py>,
    agent: &Bound<'py, PyAny>,
    setup: Option<&Bound<'py, PyAny>>,
    games: usize,
    seed: u64,
    rate: f64,
    detail: &str,
    threads: Option<usize>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let setup = duel(setup)?;
    let raised = Raised::default();
    let agent = self::agent(agent, setup.players, &raised)?;
    let work = Demos {
        agent: &agent,
        setup,
        first_seed: seed,
        games,
        threads: crate::convert::threads(threads),
        rate,
        detail: crate::convert::detail(detail)?,
    };
    let (moves, all) = raised.run(py, || work.play())?;
    let (mut a, mut b) = (Dict::new(py), Dict::new(py));
    decisions(&mut a, moves, true)?;
    positions(&mut b, all, true)?;
    Ok((a.0, b.0))
}

/// Games of a policy against itself and others, for policy gradients.
///
/// The policy draws its moves by their probabilities. In a share `self_share` of the games it
/// has all seats; in the others one of the `rivals`, pairs of an agent and a weight, has all but
/// one. The critic judges the decisions: `lam` and `critic_lam` are the lambdas of the advantages
/// and of the critic's targets. `luck`, a net or its name, takes the luck out of both. `keep`
/// says which decisions come back: see docs/training.md. `rounded` computes with bytes inside the
/// two nets, on processors that are good at it (those with AVX-512 VNNI or AVX-VNNI): faster, and
/// the probabilities are a little off.
///
/// Returns a dictionary with rows for the `policy` and the `critic`, and `stats`.
#[pyfunction]
#[pyo3(signature = (policy, critic, setup=None, *, games=1024, seed=1, self_share=0.8, rivals=Vec::new(), lam=0.8, critic_lam=0.89, luck=None, keep=None, rounded=false, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn self_play<'py>(
    py: Python<'py>,
    policy: &Bound<'py, PyAny>,
    critic: &Bound<'py, PyAny>,
    setup: Option<&Bound<'py, PyAny>>,
    games: usize,
    seed: u64,
    self_share: f64,
    rivals: Vec<(Bound<'py, PyAny>, f64)>,
    lam: f32,
    critic_lam: f32,
    luck: Option<&Bound<'py, PyAny>>,
    keep: Option<&Bound<'py, PyAny>>,
    rounded: bool,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let setup = duel(setup)?;
    let (mut policy, mut critic) = (graph(policy, setup.players)?, graph(critic, setup.players)?);
    if !policy.has_policy() || !critic.has_value() {
        return Err(bad("the policy needs a net with a policy, and the critic one with a value"));
    }
    if rounded {
        (policy, critic) = (policy.rounded().into(), critic.rounded().into());
    }
    let keep: Keep = keep.map_or(Ok(Keep::default()), from_py)?;
    if keep.least <= 0.0 {
        return Err(bad("keep: least must be above 0, or the weight of a rare decision has no bound"));
    }
    let raised = Raised::default();
    let rivals = rivals
        .iter()
        .map(|(x, w)| Ok((agent(x, setup.players, &raised)?, *w)))
        .collect::<PyResult<Vec<(AgentFactory, f64)>>>()?;
    let luck = luck.map(|x| judge(x, setup.players)).transpose()?;
    let work = SelfPlay {
        policy: &policy,
        critic: &critic,
        self_share,
        rivals,
        setup,
        first_seed: seed,
        games,
        threads: crate::convert::threads(threads),
        lambda: lam,
        critic_lambda: critic_lam,
        luck: luck.as_ref(),
        keep,
    };
    let batch = raised.run(py, || work.play())?;
    let (mut a, mut b, out) = (Dict::new(py), Dict::new(py), PyDict::new(py));
    decisions(&mut a, batch.policy, true)?;
    positions(&mut b, batch.critic, true)?;
    out.set_item("policy", a.0)?;
    out.set_item("critic", b.0)?;
    out.set_item("stats", to_py(py, &batch.stats)?)?;
    Ok(out)
}

/// Positions and everybody's chance of winning them, found by playing on: data for the value
/// nets of Apex.
///
/// `tables` are lists of agents, one for each seat, and "learner" stands for `learner`, whose
/// decisions are looked at. `judge`, an `apex` or `race`, says who is ahead when a playout is
/// cut. `rates` says how much is looked at, and how: see docs/training.md.
#[pyfunction]
#[pyo3(signature = (learner, tables=None, setup=None, *, judge="race", games=100, seed=1, rates=None, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn labels<'py>(
    py: Python<'py>,
    learner: &Bound<'py, PyAny>,
    tables: Option<Vec<Vec<Bound<'py, PyAny>>>>,
    setup: Option<&Bound<'py, PyAny>>,
    judge: &str,
    games: usize,
    seed: u64,
    rates: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let setup = setup.map_or(Ok(Setup::CLASSIC), crate::convert::setup)?;
    let n = setup.players as usize;
    let raised = Raised::default();
    let own = agent(learner, setup.players, &raised)?;
    let is_learner = |x: &Bound<'py, PyAny>| x.extract::<String>().is_ok_and(|x| x == "learner");
    let tables = match tables {
        None => vec![Table { seats: vec![own; n], learners: vec![true; n] }],
        Some(tables) => tables
            .iter()
            .map(|t| {
                if t.len() != n {
                    return Err(bad(format!("a table for {n} players needs {n} seats, not {}", t.len())));
                }
                let seats = t
                    .iter()
                    .map(|x| if is_learner(x) { Ok(own.clone()) } else { agent(x, setup.players, &raised) })
                    .collect::<PyResult<_>>()?;
                Ok(Table { seats, learners: t.iter().map(is_learner).collect() })
            })
            .collect::<PyResult<Vec<_>>>()?,
    };
    if tables.is_empty() {
        return Err(bad("there is no table"));
    }
    let judge = spec::apex(judge, setup.players, &library()).map_err(bad)?;
    let rates: Rates = rates.map_or(Ok(Rates::default()), from_py)?;
    let work = Labels {
        tables,
        judge: &judge,
        setup,
        first_seed: seed,
        games,
        threads: crate::convert::threads(threads),
        rates,
    };
    let x = raised.run(py, || work.play())?;
    let (rows, mut out) = (x.len(), Dict::new(py));
    out.add("features", [rows, 4, FEATURES], x.features)?;
    out.add("race", [rows, 4], x.race)?;
    out.add("target", [rows, 4], x.target)?;
    out.add("players", [rows], x.players)?;
    out.add("game", [rows], x.game)?;
    out.add("decision", [rows], x.decision)?;
    out.add("kind", [rows], x.kind)?;
    out.add("me", [rows], x.me)?;
    Ok(out.0)
}

/// Chance events in duels of a policy against itself, with the critic's reading of every outcome:
/// data for a luck net. `rate` is the share of events that come back.
#[pyfunction]
#[pyo3(signature = (policy, critic, setup=None, *, games=100, seed=1, rate=1.0, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn events<'py>(
    py: Python<'py>,
    policy: &Bound<'py, PyAny>,
    critic: &Bound<'py, PyAny>,
    setup: Option<&Bound<'py, PyAny>>,
    games: usize,
    seed: u64,
    rate: f64,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let setup = duel(setup)?;
    if setup.players != 2 {
        return Err(bad("luck nets are for duels"));
    }
    let (policy, critic) = (graph(policy, 2)?, graph(critic, 2)?);
    if !policy.has_policy() || !critic.has_value() {
        return Err(bad("the policy needs a net with a policy, and the critic one with a value"));
    }
    let work = Events {
        policy: &policy,
        critic: &critic,
        setup,
        first_seed: seed,
        games,
        threads: crate::convert::threads(threads),
        rate,
    };
    let x = Raised::default().run(py, || work.play())?;
    let (rows, mut out) = (x.len(), Dict::new(py));
    out.add("context", [rows, x.width], x.context)?;
    out.add("outcomes", [rows, MAX_OUTCOMES, OUTCOME_LEN], x.outcomes)?;
    out.add("odds", [rows, MAX_OUTCOMES], x.odds)?;
    out.add("values", [rows, MAX_OUTCOMES], x.values)?;
    out.add("kinds", [rows], x.kinds)?;
    Ok(out.0)
}
