//! The nets of the Longroad agents, built into the program. `README.md` says what each of them
//! is, how it was trained and under which licence it comes.

use longroad::agents::Library;

macro_rules! files {
    ($($name:literal),* $(,)?) => {
        /// Every file by name, without its ending.
        pub const FILES: &[(&str, &[u8])] = &[$(($name, include_bytes!(concat!("../", $name, ".safetensors")))),*];
    };
}

files!(
    "apex-four-1",
    "apex-four-2",
    "apex-four-3",
    "apex-four-4",
    "apex-two-1",
    "apex-two-2",
    "apex-two-3",
    "apex-two-4",
    "duel-critic",
    "duel-free",
    "duel-luck",
    "duel-policy",
);

/// A library that knows all of them.
pub fn library() -> Library {
    let mut library = Library::new();
    FILES.iter().for_each(|&(name, bytes)| library.add(name, bytes));
    library
}
