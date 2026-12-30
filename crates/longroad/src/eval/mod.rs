//! Judging positions: who will win, and how likely.

pub mod luck;
pub mod race;
pub mod roads;
pub mod value;

pub use race::{Race, RaceParams};
pub use value::{ValueNet, load_value_net};
