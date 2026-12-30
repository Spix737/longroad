//! The program from outside.

use longroad::protocol::GameLog;
use serde_json::Value;
use std::env::consts::EXE_SUFFIX;
use std::process::{Command, Output};

const PROGRAM: &str = env!("CARGO_BIN_EXE_longroad");

fn run(args: &[&str]) -> Output {
    Command::new(PROGRAM).args(args).output().unwrap()
}

fn json(args: &[&str]) -> Value {
    let out = run(args);
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice(&out.stdout).unwrap()
}

/// The policy sees nothing but what is in a question, so asked through one it plays the same.
#[test]
fn an_agent_is_a_bot_too() {
    let bot = format!("bot:\"{PROGRAM}\" bot policy");
    let game = |second: &str| json(&["play", "policy", second, "--duel", "--seed", "3", "--json"])["moves"].clone();
    let moves = game("policy");
    assert!(moves.as_array().unwrap().len() > 100);
    assert_eq!(game(&bot), moves);
}

/// Whoever gets a link learns which bot played, and not where it lies on somebody's disk.
#[test]
fn a_link_does_not_show_folders() {
    let bot = format!("bot:\"{PROGRAM}\" bot greedy");
    let out = run(&["play", "greedy", &bot, "--duel", "--seed", "3"]);
    let text = String::from_utf8(out.stdout).unwrap();
    let code = text.lines().find_map(|line| line.split_once("/replay/")).expect("a link").1.trim();
    let seats = GameLog::from_code(code).unwrap().seats;
    assert_eq!(seats[1], format!("bot:\"longroad{EXE_SUFFIX}\" bot greedy"));
}

#[test]
fn says_its_name() {
    let out = run(&["--version"]).stdout;
    assert_eq!(String::from_utf8_lossy(&out).trim(), concat!("longroad ", env!("CARGO_PKG_VERSION")));
}

#[test]
fn a_match_as_json() {
    let x = json(&["match", "greedy", "random", "--sets", "4", "--json"]);
    assert_eq!(x["score"]["games"], 16);
    assert!(x["score"]["win_rate"]["value"].as_f64().unwrap() > 0.5);
}

/// Nobody can say how far away an agent is that never wins.
#[test]
fn a_ladder_as_json() {
    let x = json(&["ladder", "greedy", "random", "--duel", "--tables", "10", "--json"]);
    let agents: Vec<_> = x["agents"].as_array().unwrap().iter().map(|a| (&a["agent"], &a["elo"], &a["wins"])).collect();
    assert_eq!(agents, [(&"greedy".into(), &0.0.into(), &20.into()), (&"random".into(), &Value::Null, &0.into())]);
}

#[test]
fn the_board_as_json() {
    let x = json(&["geometry"]);
    let count = |key: &str| x[key].as_array().unwrap().len();
    assert_eq!((count("hexes"), count("vertices"), count("edges"), count("harbours")), (19, 54, 72, 9));
    let of_the_examples = include_str!("../../../examples/geometry.json");
    assert_eq!(x, serde_json::from_str::<Value>(of_the_examples).unwrap());
}

#[test]
fn faults_are_explained() {
    for (args, why) in [
        (&["match", "apexx", "greedy"][..], "there is no agent"),
        (&["match", "policy", "greedy"], "--duel"),
        (&["match", "bot:no_such_program", "greedy"], "cannot start"),
        (&["match", "apex:beam=x", "greedy"], "beam"),
        (&["play", "greedy", "greedy", "--players", "3"], "3"),
        (&["replay", "xyz"], "code"),
    ] {
        let out = run(args);
        let text = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{args:?}: {text}");
        assert!(text.starts_with("error: ") && text.contains(why), "{args:?}: {text}");
    }
}
