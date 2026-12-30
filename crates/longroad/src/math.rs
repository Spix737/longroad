//! Arithmetic that decides between moves, and must come out the same on every machine: the same
//! seed is the same game.
//!
//! The standard library takes `exp`, `ln` and the like from the system, and their last bits
//! differ from one system to the next. `libm` is plain Rust. What is left is fused
//! multiply-add, which WebAssembly and very old processors lack: there, the last bits of the
//! nets differ, and once in many games a close decision.

pub use libm::{exp, expf, logf, powf, tanhf};

/// Relative differences up to this are rounding.
const NOISE: f32 = 1e-6;

/// Whether `a` is more than `b`, and not just by rounding.
pub fn exceeds(a: f32, b: f32) -> bool {
    a > b + NOISE * (1.0 + b.abs())
}
