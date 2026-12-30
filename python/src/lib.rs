//! The Python module `longroad._core`. `../longroad/__init__.pyi` lists what is in it.
//!
//! Positions, setups and results are plain Python objects of the same shape as the JSON of
//! [`longroad::protocol`]. Training data comes back as dictionaries of NumPy arrays.

mod convert;
mod data;
mod env;
mod game;
mod net;
mod players;

use pyo3::prelude::*;

#[pymodule]
mod _core {
    use super::*;
    #[pymodule_export]
    use crate::data::{demos, events, labels, self_play};
    #[pymodule_export]
    use crate::env::VecEnv;
    #[pymodule_export]
    use crate::game::{Game, Session, geometry};
    #[pymodule_export]
    use crate::net::{Net, add_net, encoding, nets};
    #[pymodule_export]
    use crate::players::{Agent, agents, play_match};

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        // Failures become exceptions with the same message. RUST_BACKTRACE=1 shows where they are.
        if std::env::var_os("RUST_BACKTRACE").is_none() {
            std::panic::set_hook(Box::new(|_| {}));
        }
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        for (name, setup) in [("CLASSIC", longroad::game::Setup::CLASSIC), ("DUEL", longroad::game::Setup::DUEL)] {
            m.add(name, crate::convert::to_py(m.py(), &setup)?)?;
        }
        Ok(())
    }
}
