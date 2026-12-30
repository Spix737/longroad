//! Nets and agents by name.

use super::AgentFactory;
use crate::eval::luck::LuckNet;
use crate::eval::value::ValueNet;
use crate::net::{GraphNet, Tensors};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Weight files, and the nets that were made from them. A name that ends in `.safetensors` is a
/// file on disk; any other must have been added with [`Library::add`].
#[derive(Default)]
pub struct Library {
    files: BTreeMap<String, Cow<'static, [u8]>>,
    /// Made from `files`. Nets from the disk are read every time: training writes new ones.
    nets: Mutex<BTreeMap<String, Net>>,
    agents: BTreeMap<String, AgentFactory>,
    sealed: bool,
}

/// A net of any kind.
#[derive(Clone, Debug)]
pub enum Net {
    Graph(Arc<GraphNet>),
    Value(Arc<ValueNet>),
    Luck(Arc<LuckNet>),
}

impl Net {
    pub fn from_tensors(t: &Tensors) -> Result<Net, String> {
        Ok(match t.note("kind")? {
            "graph" => Net::Graph(Arc::new(GraphNet::from_tensors(t)?)),
            "value" => Net::Value(Arc::new(ValueNet::from_tensors(t)?)),
            "luck" => Net::Luck(Arc::new(LuckNet::from_tensors(t)?)),
            other => return Err(format!("unknown kind of net {other:?}")),
        })
    }
}

impl Library {
    pub fn new() -> Library {
        Library::default()
    }

    /// Adds a weight file. A net made from an older file of that name is forgotten.
    pub fn add(&mut self, name: &str, bytes: impl Into<Cow<'static, [u8]>>) {
        self.files.insert(name.into(), bytes.into());
        self.nets.get_mut().unwrap().remove(name);
    }

    /// Adds an agent, which [`super::spec::agent`] then finds under this name.
    pub fn add_agent(&mut self, name: &str, agent: AgentFactory) {
        self.agents.insert(name.into(), agent);
    }

    pub fn agent(&self, name: &str) -> Option<&AgentFactory> {
        self.agents.get(name)
    }

    /// From now on only what was added can be used: no file is read and no program started. For
    /// names that come from strangers.
    pub fn seal(&mut self) {
        self.sealed = true;
    }

    pub fn is_sealed(&self) -> bool {
        self.sealed
    }

    /// The weight files that were added.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.files.keys().map(|k| k.as_str())
    }

    pub fn tensors(&self, name: &str) -> Result<Tensors, String> {
        match self.files.get(name) {
            Some(bytes) => Tensors::from_bytes(bytes).map_err(|e| format!("{name}: {e}")),
            None if self.sealed => Err(format!("there is no net {name:?}")),
            None if name.ends_with(".safetensors") => Tensors::load(name),
            None => Err(format!("there is no net {name:?}; the name of a file must end in .safetensors")),
        }
    }

    pub fn net(&self, name: &str) -> Result<Net, String> {
        if let Some(net) = self.nets.lock().unwrap().get(name) {
            return Ok(net.clone());
        }
        let net = Net::from_tensors(&self.tensors(name)?).map_err(|e| format!("{name}: {e}"))?;
        if self.files.contains_key(name) {
            self.nets.lock().unwrap().insert(name.into(), net.clone());
        }
        Ok(net)
    }

    pub fn graph(&self, name: &str) -> Result<Arc<GraphNet>, String> {
        match self.net(name)? {
            Net::Graph(net) => Ok(net),
            _ => Err(format!("{name} is not a graph net")),
        }
    }

    pub fn value(&self, name: &str) -> Result<Arc<ValueNet>, String> {
        match self.net(name)? {
            Net::Value(net) => Ok(net),
            _ => Err(format!("{name} is not a value net")),
        }
    }

    pub fn luck(&self, name: &str) -> Result<Arc<LuckNet>, String> {
        match self.net(name)? {
            Net::Luck(net) => Ok(net),
            _ => Err(format!("{name} is not a luck net")),
        }
    }
}
