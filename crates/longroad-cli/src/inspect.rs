//! Single games, and what there is to play with.

use crate::matches::time;
use crate::{Game, agent, describe};
use clap::Args;
use longroad::agents::{Agent, Library, spec};
use longroad::arena::{default_threads, parallel_map, play_game};
use longroad::game::*;
use longroad::protocol::{GameLog, Question, Request, Session, view};
use std::collections::hash_map::{Entry, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Where the site opens a saved game.
const REPLAY: &str = concat!(env!("CARGO_PKG_HOMEPAGE"), "#/replay/");

#[derive(Args)]
pub struct PlayArgs {
    /// One for every seat
    #[arg(required = true)]
    agents: Vec<String>,
    #[command(flatten)]
    game: Game,
    /// The same seed is the same game
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Show every move
    #[arg(long)]
    moves: bool,
    /// Print the game as JSON
    #[arg(long)]
    json: bool,
}

pub fn play(args: PlayArgs, library: Library) -> Result<(), String> {
    let n = args.agents.len();
    let setup = Game { players: args.game.players.or((!args.game.duel).then_some(n as u8)), ..args.game }.setup()?;
    if n != setup.players as usize {
        return Err(format!("{n} agents for {} seats", setup.players));
    }
    // The browser plays with sessions too: there, the same seed is the same game.
    let mut session = Session::new(Arc::new(library));
    session.handle(Request::New { setup, seed: args.seed, seats: args.agents })?;
    let log = session.finish()?;
    if args.json {
        println!("{}", serde_json::to_string(log).unwrap());
        return Ok(());
    }
    show(log, args.moves, None)?;
    println!("watch it: {REPLAY}{}", log.for_sharing().code()?);
    Ok(())
}

#[derive(Args)]
pub struct ReplayArgs {
    /// The code of a game, a link that ends in one, or a file with a game in JSON
    game: String,
    /// Tell who had how much luck
    #[arg(long)]
    luck: bool,
    /// Print the game as JSON
    #[arg(long)]
    json: bool,
}

pub fn replay(args: ReplayArgs, library: &Library) -> Result<(), String> {
    let log = if args.game.ends_with(".json") {
        let text = std::fs::read_to_string(&args.game).map_err(|e| format!("cannot read {}: {e}", args.game))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", args.game))?
    } else {
        GameLog::from_code(args.game.rsplit('/').next().unwrap())?
    };
    if args.json {
        println!("{}", serde_json::to_string(&log).unwrap());
        return Ok(());
    }
    show(&log, true, args.luck.then_some(library))
}

fn show(log: &GameLog, moves: bool, luck: Option<&Library>) -> Result<(), String> {
    let judge = luck.map(|l| spec::judge("usual", log.setup.players, l)).transpose()?;
    let mut fortune = vec![0.0; log.setup.players as usize];
    let count = |n: usize, one: &str, more: &str| format!("{n} {}", if n == 1 { one } else { more });
    println!("{}, seed {}", describe(&log.setup), log.seed);
    let end = log.replay(|_, before, a, after| {
        let (b, s) = (&before.state, &after.state);
        let mut extra = String::new();
        if let Some(j) = &judge {
            for (q, (f, x)) in fortune.iter_mut().zip(j.everybodys(b, &a, s)).enumerate() {
                *f += x;
                if q == b.cur as usize && x.abs() >= 0.01 {
                    extra = format!("  luck {:+.0}%", 100.0 * x);
                }
            }
        }
        if moves {
            let what = match a {
                Action::Roll => format!("rolls {}", s.last_roll),
                Action::BuyDev => {
                    let e = view::event(b, a, s, None);
                    format!("buys a card: {}", e.bought.unwrap())
                }
                a => a.to_string(),
            };
            println!("{:>4}  seat {}  {what}{extra}", b.turns + 1, b.cur);
        }
    })?;
    let s = &end.state;
    for i in 0..s.n as usize {
        let name = log.seats.get(i).map_or("", |x| x.as_str());
        let owns = |level: u8| (0..N_VERT).filter(|&v| s.vowner[v] as usize == i && s.vlevel[v] == level).count();
        let mut more = String::new();
        if judge.is_some() {
            more = format!(", luck {:+.0}%", 100.0 * fortune[i]);
        }
        let settlements = count(owns(1), "settlement", "settlements");
        let cities = count(owns(2), "city", "cities");
        let knights = count(s.p[i].knights() as usize, "knight", "knights");
        println!(
            "seat {i}  {:>2} points  {name}: {settlements}, {cities}, {knights}, road of {}{more}",
            s.actual_vp(i),
            s.p[i].road_len
        );
    }
    match (s.is_over(), s.winner) {
        (false, _) => println!("not finished, turn {}", s.turns + 1),
        (true, NONE) => println!("a draw after {} turns", s.turns),
        (true, w) => println!("seat {w} wins after {} turns", s.turns),
    }
    Ok(())
}

pub fn agents() -> Result<(), String> {
    for (name, about) in spec::AGENTS {
        println!("{name:8}{about}");
    }
    for name in ["race", "apex", "policy", "search"] {
        println!("\noptions of {name}, as in {name}:option=value,option=value");
        for (path, value) in spec::options(name) {
            println!("  {path}={value}");
        }
    }
    Ok(())
}

#[derive(Args)]
pub struct NetsArgs {
    /// Write all of them into this folder
    #[arg(long, value_name = "FOLDER")]
    export: Option<PathBuf>,
}

pub fn nets(args: NetsArgs) -> Result<(), String> {
    for (name, bytes) in longroad_weights::FILES {
        let t = longroad::net::Tensors::from_bytes(bytes)?;
        println!("{name:12}  {:8}  {:>7} kB  {}", t.note("kind")?, bytes.len() / 1000, t.note("license")?);
        if let Some(folder) = &args.export {
            std::fs::create_dir_all(folder)
                .and_then(|_| std::fs::write(folder.join(format!("{name}.safetensors")), bytes))
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub fn geometry() -> Result<(), String> {
    println!("{}", serde_json::to_string(&view::geometry()).map_err(|e| e.to_string())?);
    Ok(())
}

pub fn bot(name: &str, library: &Library) -> Result<(), String> {
    let mut game = (String::new(), 0);
    let mut seats: HashMap<u8, Box<dyn Agent>> = HashMap::new();
    for line in std::io::stdin().lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let q: Question = serde_json::from_str(&line).map_err(|e| format!("this is not a question: {e}"))?;
        let (obs, legal) = q.read()?;
        let n = obs.state.n;
        if game != (q.game.clone(), n) {
            game = (q.game.clone(), n);
            seats.clear();
        }
        let player = match seats.entry(obs.me) {
            Entry::Occupied(known) => known.into_mut(),
            Entry::Vacant(place) => {
                let mut player = spec::agent(name, n, library)?();
                player.new_game(obs.me, q.seed());
                place.insert(player)
            }
        };
        println!("{}", if obs.state.has_choice(&legal) { player.act(&obs, &legal) } else { legal[0] });
    }
    Ok(())
}

#[derive(Args)]
pub struct CheckArgs {
    agent: String,
    #[command(flatten)]
    game: Game,
    #[arg(long, default_value_t = 20)]
    games: usize,
}

/// Notes the time of every decision of the agent inside.
struct Timed {
    inner: Box<dyn Agent>,
    times: Arc<Mutex<Vec<Duration>>>,
}

impl Agent for Timed {
    fn name(&self) -> String {
        self.inner.name()
    }

    fn new_game(&mut self, seat: u8, seed: u64) {
        self.inner.new_game(seat, seed);
    }

    fn act(&mut self, obs: &Observation, legal: &[Action]) -> Action {
        let start = Instant::now();
        let a = self.inner.act(obs, legal);
        self.times.lock().unwrap().push(start.elapsed());
        a
    }
}

pub fn check(args: CheckArgs, library: &Library) -> Result<(), String> {
    let setup = args.game.setup()?;
    let make = agent(&args.agent, &setup, library)?;
    let n = setup.players as usize;
    println!("{} plays {} games against greedy: {}", args.agent, args.games, describe(&setup));
    let times = Arc::new(Mutex::new(Vec::new()));
    let greedy = agent("greedy", &setup, library)?;
    let play = |i: usize| {
        let seat = i % n;
        let mut players: Vec<Box<dyn Agent>> = (0..n)
            .map(|s| if s == seat { Box::new(Timed { inner: make(), times: times.clone() }) } else { greedy() })
            .collect();
        play_game(&mut players, i as u64, &setup)
    };
    let games: Vec<_> = (0..args.games).map(play).collect();
    let illegal: u32 = games.iter().enumerate().map(|(i, g)| g.seats[i % n].illegal).sum();
    let wins = games.iter().enumerate().filter(|(i, g)| g.winner == Some((i % n) as u8)).count();
    let mut t = std::mem::take(&mut *times.lock().unwrap());
    t.sort();
    let ms = |d: Duration| 1000.0 * d.as_secs_f64();
    let sum: Duration = t.iter().sum();
    println!("wins      {wins} of {}", args.games);
    if !t.is_empty() {
        println!(
            "decisions {}, {:.2} ms each, half below {:.2} ms, the longest {:.1} ms",
            t.len(),
            ms(sum) / t.len() as f64,
            ms(t[t.len() / 2]),
            ms(t[t.len() - 1])
        );
    }
    // The same games must come out the same.
    let again = play(0);
    println!(
        "repeats   {}",
        if again == games[0] {
            "yes, the same seed gives the same game"
        } else {
            "no: it does not play the same game twice, so results cannot be reproduced"
        }
    );
    if illegal > 0 {
        return Err(format!("{illegal} moves were not legal"));
    }
    println!("legal     all moves");
    Ok(())
}

#[derive(Args)]
pub struct BenchArgs {
    /// Time decisions of these agents as well
    agents: Vec<String>,
    #[command(flatten)]
    game: Game,
    #[arg(long, value_name = "N", default_value_t = default_threads())]
    threads: usize,
    /// Seconds for each part
    #[arg(long, default_value_t = 2.0)]
    seconds: f64,
}

pub fn bench(args: BenchArgs, library: &Library) -> Result<(), String> {
    let setup = args.game.setup()?;
    println!("{}, vectors: {}", describe(&setup), longroad::simd::name());
    let limit = Duration::from_secs_f64(args.seconds);
    for threads in if args.threads > 1 { vec![1, args.threads] } else { vec![1] } {
        let start = Instant::now();
        let counts = parallel_map(threads, threads, |t| random_games(&setup, t as u64, limit));
        let (games, moves) = counts.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let s = start.elapsed().as_secs_f64();
        println!(
            "random play, {threads} thread{}: {} games/s, {:.1} million moves/s",
            if threads > 1 { "s" } else { "" },
            (games as f64 / s) as u64,
            moves as f64 / s / 1e6
        );
    }
    for name in &args.agents {
        let make = agent(name, &setup, library)?;
        let times = Arc::new(Mutex::new(Vec::new()));
        let start = Instant::now();
        let mut games = 0;
        while start.elapsed() < limit {
            let mut players: Vec<Box<dyn Agent>> = (0..setup.players)
                .map(|_| Box::new(Timed { inner: make(), times: times.clone() }) as Box<dyn Agent>)
                .collect();
            play_game(&mut players, games, &setup);
            games += 1;
        }
        let t = times.lock().unwrap();
        let sum: Duration = t.iter().sum();
        println!(
            "{name}, 1 thread: {games} games in {}, {:.3} ms a decision",
            time(start.elapsed()),
            1000.0 * sum.as_secs_f64() / t.len().max(1) as f64
        );
    }
    Ok(())
}

/// Games and moves of random play within a time.
fn random_games(setup: &Setup, stream: u64, limit: Duration) -> (u64, u64) {
    let mut rng = Rng::derive(stream, 5);
    let mut legal = Vec::with_capacity(128);
    let (mut games, mut moves) = (0, 0);
    let start = Instant::now();
    while start.elapsed() < limit {
        for _ in 0..50 {
            let mut s = State::new(rng.next_u64(), setup.board, setup.players, setup.rules);
            while !s.is_over() {
                s.legal(&mut legal);
                s.apply(legal[rng.below(legal.len() as u32) as usize]);
                moves += 1;
            }
            games += 1;
        }
    }
    (games, moves)
}
