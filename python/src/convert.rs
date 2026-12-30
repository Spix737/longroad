//! Between Python and Rust.

use longroad::game::{Action, Setup};
use longroad::net::Detail;
use longroad::protocol::log::check;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyString};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

pub fn bad(why: impl ToString) -> PyErr {
    PyValueError::new_err(why.to_string())
}

/// Anything that has a JSON form, as Python objects.
pub fn to_py<'py>(py: Python<'py>, x: &impl Serialize) -> PyResult<Bound<'py, PyAny>> {
    json_to_py(py, &serde_json::to_value(x).map_err(bad)?)
}

pub fn json_to_py<'py>(py: Python<'py>, x: &Value) -> PyResult<Bound<'py, PyAny>> {
    match x {
        Value::Null => Ok(py.None().into_bound(py)),
        Value::Bool(x) => x.into_bound_py_any(py),
        Value::Number(x) => match (x.as_u64(), x.as_i64()) {
            (Some(x), _) => x.into_bound_py_any(py),
            (_, Some(x)) => x.into_bound_py_any(py),
            _ => x.as_f64().into_bound_py_any(py),
        },
        Value::String(x) => x.into_bound_py_any(py),
        Value::Array(x) => {
            let items = x.iter().map(|x| json_to_py(py, x)).collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, items)?.into_any())
        }
        Value::Object(x) => {
            let out = PyDict::new(py);
            for (k, v) in x {
                out.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(out.into_any())
        }
    }
}

/// The reverse of [`json_to_py`]. Any sequence is an array, NumPy's too.
fn json(x: &Bound<'_, PyAny>) -> PyResult<Value> {
    if x.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(x) = x.cast::<PyBool>() {
        return Ok(x.is_true().into());
    }
    if let Ok(x) = x.extract::<String>() {
        return Ok(x.into());
    }
    if let Ok(x) = x.extract::<u64>() {
        return Ok(x.into());
    }
    if let Ok(x) = x.extract::<i64>() {
        return Ok(x.into());
    }
    if let Ok(x) = x.extract::<f64>() {
        return serde_json::Number::from_f64(x).map(Value::Number).ok_or_else(|| bad("a number is not finite"));
    }
    if let Ok(x) = x.cast::<PyDict>() {
        return x
            .iter()
            .map(|(k, v)| Ok((k.extract::<String>()?, json(&v)?)))
            .collect::<PyResult<serde_json::Map<_, _>>>()
            .map(Value::Object);
    }
    let items = x.try_iter().map_err(|_| PyTypeError::new_err(format!("{} has no place in JSON", x.get_type())))?;
    items.map(|x| json(&x?)).collect::<PyResult<Vec<_>>>().map(Value::Array)
}

/// What a dictionary, a list or a number stands for.
pub fn from_py<T: DeserializeOwned>(x: &Bound<'_, PyAny>) -> PyResult<T> {
    serde_json::from_value(json(x)?).map_err(bad)
}

/// `"classic"`, `"duel"` or a dictionary like `CLASSIC` and `DUEL`.
pub fn setup(x: &Bound<'_, PyAny>) -> PyResult<Setup> {
    let setup = match x.cast::<PyString>() {
        Ok(name) => Setup::parse(name.to_str()?).map_err(bad)?,
        Err(_) => from_py(x)?,
    };
    check(&setup).map_err(bad)?;
    Ok(setup)
}

pub fn detail(name: &str) -> PyResult<Detail> {
    Detail::ALL
        .into_iter()
        .find(|d| d.name() == name)
        .ok_or_else(|| bad(format!("unknown detail {name:?}: use {}", Detail::ALL.map(|d| d.name()).join(", "))))
}

pub fn threads(n: Option<usize>) -> usize {
    n.unwrap_or_else(longroad::arena::default_threads).max(1)
}

/// A move as its text, or as its place in `list`.
pub fn action(x: &Bound<'_, PyAny>, list: &[Action]) -> PyResult<Action> {
    if let Ok(text) = x.extract::<String>() {
        return text.parse().map_err(bad);
    }
    let i: i64 = x.extract().map_err(|_| PyTypeError::new_err("a move is a text like \"road 12\", or a number"))?;
    usize::try_from(i)
        .ok()
        .and_then(|i| list.get(i))
        .copied()
        .ok_or_else(|| PyIndexError::new_err(format!("move {i} of {}", list.len())))
}

/// The exception that a bot in Python has raised, if any.
#[derive(Clone, Default)]
pub struct Raised(Arc<Mutex<Option<PyErr>>>);

impl Raised {
    pub fn set(&self, e: PyErr) {
        self.0.lock().unwrap().get_or_insert(e);
    }

    /// Works without holding Python's lock, so that other threads and bots in Python can go on.
    /// What a bot has raised comes back as it was.
    pub fn run<T: Send>(&self, py: Python<'_>, work: impl FnOnce() -> T + Send) -> PyResult<T> {
        let done = catch_unwind(AssertUnwindSafe(|| py.detach(work)));
        if let Some(e) = self.0.lock().unwrap().take() {
            return Err(e);
        }
        done.map_err(|why| {
            let text = why.downcast_ref::<String>().cloned().or(why.downcast_ref::<&str>().map(|x| x.to_string()));
            PyRuntimeError::new_err(text.unwrap_or_else(|| "the work has failed".into()))
        })
    }
}
