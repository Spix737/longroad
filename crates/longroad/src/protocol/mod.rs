//! What crosses the border of the library, all of it as JSON: positions ([`view`]), questions to
//! agents ([`question`]), whole games ([`log`]), and games in progress with their bots
//! ([`session`]).
//!
//! `docs/protocol.md` describes the formats for readers who do not know Rust.
//!
//! Resources are always in the order wood, brick, sheep, wheat, ore. Development cards are in
//! the order knight, victory point, road building, year of plenty, monopoly. Hexes, vertices,
//! edges and seats are numbers from 0. [`view::geometry`] says where on the board they are.

pub mod log;
pub mod question;
pub mod session;
pub mod view;

pub use log::GameLog;
pub use question::Question;
pub use session::{Request, Session};
