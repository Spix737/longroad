//! Whole games that must stay as they are: the same seed gives the same game on every machine,
//! at every level of vector instructions, and in the browser (web/tests/engine.test.ts plays
//! the same file).
//!
//! After a change that is meant to alter how an agent plays, record them again with
//! `LONGROAD_BLESS=1 cargo test --release -p longroad-cli --test golden`.

use serde::{Deserialize, Serialize};
use std::process::Command;

const FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden.jsonl");

#[derive(Serialize, Deserialize)]
struct Golden {
    /// The arguments of `longroad play`.
    play: String,
    /// The game that comes out, as a code.
    code: String,
}

fn play(arguments: &str, level: &str) -> String {
    let mut program = Command::new(env!("CARGO_BIN_EXE_longroad"));
    let out = program.arg("play").args(arguments.split(' ')).env("LONGROAD_SIMD", level).output().unwrap();
    assert!(out.status.success(), "play {arguments}: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    text.lines().find_map(|line| line.split_once("/replay/")).expect("a link to the game").1.trim().to_string()
}

#[test]
fn games_stay_the_same() {
    let text = std::fs::read_to_string(FILE).unwrap();
    let golden: Vec<Golden> = text.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    if std::env::var_os("LONGROAD_BLESS").is_some() {
        let new = golden.iter().map(|g| Golden { play: g.play.clone(), code: play(&g.play, "avx512") });
        let lines: String = new.map(|g| serde_json::to_string(&g).unwrap() + "\n").collect();
        return std::fs::write(FILE, lines).unwrap();
    }
    std::thread::scope(|scope| {
        for level in ["avx512", "avx2", "base"] {
            let golden = &golden;
            scope.spawn(move || {
                for g in golden {
                    assert_eq!(play(&g.play, level), g.code, "longroad play {} ({level})", g.play);
                }
            });
        }
    });
}
