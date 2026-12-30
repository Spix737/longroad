//! The program `longroad`: play against the agents in the browser, and measure your own.

mod inspect;
mod matches;
mod serve;

use clap::{Args, Parser, Subcommand};
use longroad::agents::{AgentFactory, Library, spec};
use longroad::game::{BoardKind, Setup};
use std::sync::Mutex;

#[derive(Parser)]
#[command(name = "longroad", version, about = "Play against the Longroad agents, and measure your own.", after_help = AFTER)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

const AFTER: &str = "\
Without a command it does the same as `longroad serve`.

An AGENT is a name with options, as in `apex`, `apex:beam=12` or `search:seconds=0.5`.
`longroad agents` lists them. `bot:COMMAND` is a program of yours, in any language.

  longroad serve                                       play in the browser
  longroad match apex greedy                           four players: how strong is apex?
  longroad match search policy --duel --sets 200       two players
  longroad test 'bot:python my_bot.py' race            is my bot better? stops when it is clear";

#[derive(Subcommand)]
enum Command {
    /// Play in the browser, against the agents or your own bot
    Serve(serve::Serve),
    /// Measure an agent against another one
    Match(matches::MatchArgs),
    /// Test whether an agent is better, with as few games as possible
    Test(matches::TestArgs),
    /// Rate several agents against each other
    Ladder(matches::LadderArgs),
    /// Play one game and show it
    Play(inspect::PlayArgs),
    /// Show a saved game, move by move
    Replay(inspect::ReplayArgs),
    /// List the agents and their options
    Agents,
    /// List the nets, or write them to files
    Nets(inspect::NetsArgs),
    /// Check that an agent plays by the rules, and time it
    Check(inspect::CheckArgs),
    /// Measure the speed of the simulator
    Bench(inspect::BenchArgs),
    /// Let an agent answer questions, so that it can play in other programs
    ///
    /// It reads the questions that bots get, a line of JSON each, and writes its moves. See
    /// docs/protocol.md.
    Bot { agent: String },
    /// Print where everything is on the board, as JSON
    Geometry,
}

/// The game to be played.
#[derive(Args, Clone)]
struct Game {
    /// Two players by the 1v1 rules of online tables: 15 points, balanced dice, friendly robber
    #[arg(long)]
    duel: bool,
    /// Players, 2 to 4 [default: 4]
    #[arg(long, value_name = "N")]
    players: Option<u8>,
    /// How boards are dealt: standard, spiral, balanced, random or mixed
    #[arg(long, value_name = "KIND", value_parser = BoardKind::parse)]
    board: Option<BoardKind>,
    /// Victory points to win
    #[arg(long, value_name = "N")]
    points: Option<u8>,
    /// Dice from a deck that evens out luck: true or false
    #[arg(long, value_name = "BOOL")]
    balanced_dice: Option<bool>,
    /// Offers a player may make in a turn
    #[arg(long, value_name = "N")]
    offers: Option<u8>,
}

impl Game {
    fn setup(&self) -> Result<Setup, String> {
        let mut setup = if self.duel { Setup::DUEL } else { Setup::CLASSIC };
        setup.players = self.players.unwrap_or(setup.players);
        setup.board = self.board.unwrap_or(setup.board);
        setup.rules.vp_to_win = self.points.unwrap_or(setup.rules.vp_to_win);
        setup.rules.balanced_dice = self.balanced_dice.unwrap_or(setup.rules.balanced_dice);
        setup.rules.max_proposals = self.offers.unwrap_or(setup.rules.max_proposals);
        longroad::protocol::log::check(&setup)?;
        Ok(setup)
    }
}

/// The setup in words.
fn describe(setup: &Setup) -> String {
    let r = &setup.rules;
    let rules = if *setup == (Setup { board: setup.board, ..Setup::DUEL }) {
        "duel".to_string()
    } else {
        format!("{} players", setup.players)
    };
    let dice = if r.balanced_dice { "balanced dice" } else { "fair dice" };
    format!("{rules}, {} points, {dice}, {} boards", r.vp_to_win, setup.board.name())
}

fn agent(name: &str, setup: &Setup, library: &Library) -> Result<AgentFactory, String> {
    spec::agent(name, setup.players, library)
        .map_err(|e| if setup.players != 2 && e.contains("games of 2") { format!("{e} (add --duel)") } else { e })
}

/// An agent that fails stops the program, with its reason and without a backtrace. The server
/// goes on.
fn report_panics(go_on: bool) {
    static FIRST: Mutex<()> = Mutex::new(());
    if std::env::var_os("RUST_BACKTRACE").is_some() {
        return;
    }
    std::panic::set_hook(Box::new(move |info| {
        let one = FIRST.lock();
        let text = info
            .payload()
            .downcast_ref::<String>()
            .cloned()
            .or(info.payload().downcast_ref::<&str>().map(|x| x.to_string()));
        let text = text.unwrap_or_else(|| info.to_string());
        // Whoever read the output, like `head`, has seen enough.
        if text.starts_with("failed printing to stdout") {
            std::process::exit(0);
        }
        eprintln!("error: {text}");
        if !go_on {
            std::process::exit(1);
        }
        drop(one);
    }));
}

fn main() {
    // A double click starts it without a command.
    let command = Cli::parse().command.or_else(|| Cli::parse_from(["longroad", "serve"]).command).unwrap();
    report_panics(matches!(command, Command::Serve(_)));
    let library = longroad_weights::library();
    let done = match command {
        Command::Serve(x) => serve::serve(x, library),
        Command::Match(x) => matches::run(x, &library),
        Command::Test(x) => matches::test(x, &library),
        Command::Ladder(x) => matches::ladder(x, &library),
        Command::Play(x) => inspect::play(x, library),
        Command::Replay(x) => inspect::replay(x, &library),
        Command::Agents => inspect::agents(),
        Command::Nets(x) => inspect::nets(x),
        Command::Check(x) => inspect::check(x, &library),
        Command::Bench(x) => inspect::bench(x, &library),
        Command::Bot { agent } => inspect::bot(&agent, &library),
        Command::Geometry => inspect::geometry(),
    };
    if let Err(e) = done {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
