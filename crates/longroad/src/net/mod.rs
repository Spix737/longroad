//! Neural nets, evaluated on the CPU without any other library.

pub mod choice;
pub mod dense;
pub mod encode;
pub mod graph;
pub mod matrix;
pub mod tensors;

pub use encode::{Detail, MoveCode, View};
pub use graph::GraphNet;
pub use tensors::Tensors;
