//! Nets, and what they read.

use crate::convert::{Raised, bad};
use crate::data::Dict;
use crate::players::{LIBRARY, library};
use longroad::agents::Net as Kind;
use longroad::arena::parallel_map;
use longroad::eval::luck::OUTCOME_LEN;
use longroad::eval::value::FEATURES;
use longroad::net::encode::{self, BOARD_LEN, BoardCodes, Detail, Field, MOVE_LEN, MoveCode, Rule, View};
use longroad::net::{GraphNet, Tensors};
use longroad::train::MAX_OUTCOMES;
use numpy::{AllowTypeChange, Element, PyArrayLikeDyn, PyArrayMethods};
use pyo3::exceptions::{PyKeyError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::collections::BTreeMap;
use std::sync::Arc;

/// A net of an agent, or a new one.
///
/// `source` is a name from `longroad.nets()`, a file that ends in ".safetensors", or the bytes of
/// one. `from_arrays` makes a net from the parameters of a PyTorch module.
#[pyclass(module = "longroad", frozen)]
pub struct Net {
    tensors: Tensors,
    pub net: Kind,
}

/// A graph net for this number of players, by name or as a `Net`.
pub fn graph(x: &Bound<'_, PyAny>, players: u8) -> PyResult<Arc<GraphNet>> {
    let net = match x.cast::<Net>() {
        Ok(net) => net.get().net.clone(),
        Err(_) => library()
            .net(
                &x.extract::<String>()
                    .map_err(|_| PyTypeError::new_err("a net is a longroad.Net or the name of one"))?,
            )
            .map_err(bad)?,
    };
    match net {
        Kind::Graph(net) if net.players() == players as usize => Ok(net),
        Kind::Graph(net) => Err(bad(format!("the net plays games of {}, not of {players}", net.players()))),
        _ => Err(bad("this is not a graph net")),
    }
}

/// An array of these rows, copied.
fn array<'py, T: Element + Copy + FromPyObjectOwned<'py> + 'py>(
    rows: &Bound<'py, PyDict>,
    name: &str,
    shape: &[usize],
) -> PyResult<Vec<T>> {
    let x = rows.get_item(name)?.ok_or_else(|| PyKeyError::new_err(name.to_string()))?;
    let x: PyArrayLikeDyn<'py, T, AllowTypeChange> = x.extract()?;
    let x = x.as_array();
    if x.shape() != shape {
        return Err(bad(format!("{name} has the shape {:?}, not {shape:?}", x.shape())));
    }
    Ok(x.iter().copied().collect())
}

/// Rows, and numbers in a row.
fn size(rows: &Bound<'_, PyDict>, name: &str) -> PyResult<(usize, usize)> {
    let x = rows.get_item(name)?.ok_or_else(|| PyKeyError::new_err(name.to_string()))?;
    let shape: Vec<usize> = x.getattr("shape")?.extract()?;
    if shape.len() < 2 { Err(bad(format!("{name} must have rows"))) } else { Ok((shape[0], shape[1])) }
}

impl Net {
    fn new_from(tensors: Tensors) -> PyResult<Net> {
        let net = Kind::from_tensors(&tensors).map_err(bad)?;
        Ok(Net { tensors, net })
    }
}

#[pymethods]
impl Net {
    #[new]
    fn new(source: &Bound<'_, PyAny>) -> PyResult<Net> {
        if let Ok(bytes) = source.cast::<PyBytes>() {
            return Net::new_from(Tensors::from_bytes(bytes.as_bytes()).map_err(bad)?);
        }
        let name: std::path::PathBuf =
            source.extract().map_err(|_| PyTypeError::new_err("a net comes from a name, a path or bytes"))?;
        Net::new_from(library().tensors(&name.to_string_lossy()).map_err(bad)?)
    }

    /// A net from arrays by name, as in the `state_dict` of a module, and notes about it: `kind`
    /// ("graph", "value" or "luck") and what else that kind needs.
    #[staticmethod]
    fn from_arrays(arrays: &Bound<'_, PyDict>, notes: BTreeMap<String, String>) -> PyResult<Net> {
        let mut tensors = Tensors { notes, ..Default::default() };
        for (name, x) in arrays {
            let x: PyArrayLikeDyn<'_, f32, AllowTypeChange> = x.extract()?;
            let x = x.as_array();
            tensors.insert(&name.extract::<String>()?, x.shape(), x.iter().copied().collect());
        }
        Net::new_from(tensors)
    }

    /// "graph", "value" or "luck".
    #[getter]
    fn kind(&self) -> &str {
        &self.tensors.notes["kind"]
    }

    #[getter]
    fn notes(&self) -> BTreeMap<String, String> {
        self.tensors.notes.clone()
    }

    /// The parameters by name.
    fn arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, x) in &self.tensors.arrays {
            out.set_item(name, numpy::PyArray1::from_slice(py, &x.data).reshape(x.shape.clone())?)?;
        }
        Ok(out)
    }

    /// The net as a safetensors file.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.tensors.to_bytes())
    }

    fn save(&self, path: std::path::PathBuf) -> PyResult<()> {
        Ok(std::fs::write(path, self.tensors.to_bytes())?)
    }

    /// What the net says of rows, as arrays:
    ///
    /// - a graph net: `logits`, one for each row of `moves`, and `value`, from -1 (lost) to 1
    ///   (won), as far as it has them. Rows as from `VecEnv.decisions`.
    /// - a value net: `chances` of every seat. Rows as from `longroad.labels`.
    /// - a luck net: `values` of every outcome. Rows as from `longroad.events`.
    #[pyo3(signature = (rows, *, threads=None))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'py, PyDict>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let threads = crate::convert::threads(threads);
        let mut out = Dict::new(py);
        match &self.net {
            Kind::Graph(net) => {
                let (n, width) = size(rows, "context")?;
                let least = net.detail().context_len(net.players());
                if width < least {
                    return Err(bad(format!(
                        "the net reads {least} numbers of context, not {width}: it needs the detail {:?}",
                        net.detail().name()
                    )));
                }
                let context = array::<f32>(rows, "context", &[n, width])?;
                let board = array::<u8>(rows, "board", &[n, BOARD_LEN])?;
                let with_moves = net.has_policy() && rows.contains("offsets")?;
                let (offsets, moves, places) = if with_moves {
                    let offsets = array::<i64>(rows, "offsets", &[n + 1])?;
                    let m = *offsets.last().unwrap() as usize;
                    if offsets[0] != 0 || offsets.windows(2).any(|w| w[0] > w[1]) {
                        return Err(bad("offsets must start at 0 and never fall"));
                    }
                    (offsets, array::<f32>(rows, "moves", &[m, MOVE_LEN])?, array::<i16>(rows, "places", &[m])?)
                } else {
                    Default::default()
                };
                if places.iter().any(|&p| p >= 145) {
                    return Err(bad("a place is not on the board"));
                }
                let read = Raised::default().run(py, || {
                    parallel_map(n, threads, |i| -> Option<(Vec<f32>, f32)> {
                        let view = View {
                            context: context[i * width..(i + 1) * width].to_vec(),
                            board: BoardCodes::from_bytes(&board[i * BOARD_LEN..(i + 1) * BOARD_LEN])?,
                        };
                        let codes: Vec<MoveCode> = if with_moves {
                            (offsets[i] as usize..offsets[i + 1] as usize)
                                .map(|k| MoveCode {
                                    features: std::array::from_fn(|j| moves[k * MOVE_LEN + j]),
                                    place: u8::try_from(places[k]).ok(),
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };
                        Some(match (with_moves, net.has_value()) {
                            (true, true) => net.policy_and_value(&view, &codes),
                            (true, false) => (net.policy(&view, &codes), 0.0),
                            (false, true) => (Vec::new(), net.value(&view)),
                            (false, false) => (Vec::new(), 0.0),
                        })
                    })
                })?;
                let read: Option<Vec<_>> = read.into_iter().collect();
                let read = read.ok_or_else(|| bad("a byte of the board says something that does not exist"))?;
                if with_moves {
                    let logits: Vec<f32> = read.iter().flat_map(|x| x.0.iter().copied()).collect();
                    out.add("logits", [logits.len()], logits)?;
                }
                if net.has_value() {
                    out.add("value", [n], read.iter().map(|x| x.1).collect())?;
                }
            }
            Kind::Value(net) => {
                let n = size(rows, "features")?.0;
                let features = array::<f32>(rows, "features", &[n, 4, FEATURES])?;
                let race = array::<f32>(rows, "race", &[n, 4])?;
                let players = array::<u8>(rows, "players", &[n])?;
                if players.iter().any(|p| !(2..=4).contains(p)) {
                    return Err(bad("there can be 2 to 4 players"));
                }
                let read = Raised::default().run(py, || {
                    parallel_map(n, threads, |i| {
                        let mut f = [[0f32; FEATURES]; 4];
                        f.as_flattened_mut().copy_from_slice(&features[i * 4 * FEATURES..(i + 1) * 4 * FEATURES]);
                        net.read(players[i] as usize, &f, &std::array::from_fn(|q| race[4 * i + q]))
                    })
                })?;
                out.add("chances", [n, 4], read.into_flattened())?;
            }
            Kind::Luck(net) => {
                let (n, width) = size(rows, "context")?;
                let context = array::<f32>(rows, "context", &[n, width])?;
                let outcomes = array::<i8>(rows, "outcomes", &[n, MAX_OUTCOMES, OUTCOME_LEN])?;
                let odds = array::<f32>(rows, "odds", &[n, MAX_OUTCOMES])?;
                let read = Raised::default().run(py, || {
                    parallel_map(n, threads, |i| {
                        let count = odds[i * MAX_OUTCOMES..(i + 1) * MAX_OUTCOMES].iter().filter(|&&p| p > 0.0).count();
                        let described: Vec<[i8; OUTCOME_LEN]> = (0..count)
                            .map(|k| std::array::from_fn(|j| outcomes[(i * MAX_OUTCOMES + k) * OUTCOME_LEN + j]))
                            .collect();
                        let mut x = net.read(&context[i * width..(i + 1) * width], &described);
                        x.resize(MAX_OUTCOMES, 0.0);
                        x
                    })
                })?;
                out.add("values", [n, MAX_OUTCOMES], read.concat())?;
            }
        }
        Ok(out.0)
    }

    fn __repr__(&self) -> String {
        let count: usize = self.tensors.arrays.values().map(|x| x.data.len()).sum();
        format!("<longroad.Net {}, {count} parameters>", self.kind())
    }
}

/// The names of the nets that come with the package, and of those that were added.
#[pyfunction]
pub fn nets() -> Vec<String> {
    library().names().map(String::from).collect()
}

/// Gives a net a name, under which agents find it: after `add_net("mine", net)` there is an agent
/// "policy:net=mine".
#[pyfunction]
pub fn add_net(name: &str, net: &Bound<'_, Net>) {
    LIBRARY.write().unwrap_or_else(|e| e.into_inner()).add(name, net.get().tensors.to_bytes());
}

/// How positions and moves become numbers, for nets that are built in Python.
///
/// `board` bytes are the fields of `hex_fields` for each of the 19 hexes, then those of
/// `vertex_fields` for the 54 vertices and of `edge_fields` for the 72 edges. Every field is a
/// name, a rule and a number: `one_of` n values, `one_or_none` of n (0 is none), `times` a
/// factor, or `number`, the number on a hex. `context_len` has the numbers of context for 2, 3
/// and 4 players, and `fields` how many fields are filled in, both by detail.
#[pyfunction]
pub fn encoding(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let fields = |x: &[Field]| -> Vec<(&str, &str, f32)> {
        let one = |&(name, rule): &Field| match rule {
            Rule::OneOf(n) => (name, "one_of", n as f32),
            Rule::OneOrNone(n) => (name, "one_or_none", n as f32),
            Rule::Times(k) => (name, "times", k),
            Rule::Number => (name, "number", encode::NUMBERS.len() as f32),
        };
        x.iter().map(one).collect::<Vec<_>>()
    };
    let out = PyDict::new(py);
    out.set_item("hex_fields", fields(&encode::HEX_FIELDS))?;
    out.set_item("vertex_fields", fields(&encode::VERTEX_FIELDS))?;
    out.set_item("edge_fields", fields(&encode::EDGE_FIELDS))?;
    out.set_item("numbers", encode::NUMBERS.map(u32::from).to_vec())?;
    out.set_item("board_len", BOARD_LEN)?;
    out.set_item("move_len", MOVE_LEN)?;
    out.set_item("outcome_len", OUTCOME_LEN)?;
    out.set_item("max_outcomes", MAX_OUTCOMES)?;
    out.set_item("features", FEATURES)?;
    out.set_item("odds_scale", encode::ODDS_SCALE)?;
    let by_detail =
        |f: &dyn Fn(Detail) -> Vec<usize>| Detail::ALL.iter().map(|d| (d.name(), f(*d))).collect::<BTreeMap<_, _>>();
    out.set_item("context_len", by_detail(&|d| (2..5).map(|n| d.context_len(n)).collect()))?;
    out.set_item("fields", by_detail(&|d| d.fields().to_vec()))?;
    out.set_item("odds_at", (2..5).map(|n| encode::odds_at(n).to_vec()).collect::<Vec<_>>())?;
    Ok(out)
}
