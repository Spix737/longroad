//! Matches, tests and ladders.

use crate::{Game, agent, describe};
use clap::Args;
use longroad::agents::{AgentFactory, Library, spec};
use longroad::arena::{Duplicate, Match, default_threads, parallel_map, play_rotations};
use longroad::eval::luck::LuckJudge;
use longroad::game::{Rng, Setup};
use longroad::stats::{Estimate, Ratings, Sample, Score, Sprt, Verdict, elo};
use std::io::{IsTerminal, Write};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Args)]
pub struct MatchArgs {
    /// The agent to measure. It sits in one seat
    candidate: String,
    /// The agent in all the other seats
    opponent: String,
    #[command(flatten)]
    how: How,
    /// Seeds to play. Each is one game for every seat the candidate can have
    #[arg(long, default_value_t = 250)]
    sets: usize,
    /// Write every set of games to this file, as lines of JSON
    #[arg(long, value_name = "FILE")]
    games: Option<PathBuf>,
}

#[derive(Args)]
pub struct TestArgs {
    /// The agent that may be better. It sits in one seat
    candidate: String,
    /// The agent in all the other seats
    opponent: String,
    #[command(flatten)]
    how: How,
    /// Is the candidate better than this Elo difference...
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    low: f64,
    /// ... or at least as good as this one?
    #[arg(long, default_value_t = 15.0, allow_negative_numbers = true)]
    high: f64,
    /// How often the test may be wrong
    #[arg(long, default_value_t = 0.05)]
    error: f64,
    /// Give up after this many seeds
    #[arg(long, default_value_t = 100_000)]
    sets: usize,
}

#[derive(Args)]
pub struct LadderArgs {
    /// Two or more. The last one gets Elo 0
    #[arg(required = true, num_args = 2..)]
    agents: Vec<String>,
    #[command(flatten)]
    game: Game,
    /// Tables to seat. Each plays one game for every rotation of its players
    #[arg(long, default_value_t = 500)]
    tables: usize,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, value_name = "N", default_value_t = default_threads())]
    threads: usize,
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct How {
    #[command(flatten)]
    game: Game,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, value_name = "N", default_value_t = default_threads())]
    threads: usize,
    /// Who measures the luck that is taken out of the result: usual, apex, a net, or none
    #[arg(long, default_value = "usual")]
    judge: String,
    /// Print the result as JSON
    #[arg(long)]
    json: bool,
}

struct Prepared {
    setup: Setup,
    candidate: AgentFactory,
    opponent: AgentFactory,
    judge: Option<LuckJudge>,
}

impl How {
    fn prepare(&self, candidate: &str, opponent: &str, library: &Library) -> Result<Prepared, String> {
        let setup = self.game.setup()?;
        let judge = if self.judge == "none" { None } else { Some(spec::judge(&self.judge, setup.players, library)?) };
        Ok(Prepared {
            setup,
            candidate: agent(candidate, &setup, library)?,
            opponent: agent(opponent, &setup, library)?,
            judge,
        })
    }

    fn header(&self, candidate: &str, opponent: &str, setup: &Setup) {
        if !self.json {
            println!("{candidate} against {opponent}: {}", describe(setup));
        }
    }
}

pub fn run(args: MatchArgs, library: &Library) -> Result<(), String> {
    let p = args.how.prepare(&args.candidate, &args.opponent, library)?;
    args.how.header(&args.candidate, &args.opponent, &p.setup);
    let mut file = match &args.games {
        Some(path) => Some(std::io::BufWriter::new(
            std::fs::File::create(path).map_err(|e| format!("cannot write {}: {e}", path.display()))?,
        )),
        None => None,
    };
    let m = Match {
        candidate: &p.candidate,
        opponent: &p.opponent,
        setup: p.setup,
        first_seed: args.how.seed,
        sets: args.sets,
        threads: args.how.threads,
        judge: p.judge.as_ref(),
    };
    let mut line = Line::new();
    let mut so_far: Vec<Duplicate> = Vec::new();
    let mut failed = None;
    let sets = m.play(|d| {
        if let Some(f) = &mut file
            && let Err(e) = writeln!(f, "{}", serde_json::to_string(d).unwrap())
        {
            failed = Some(format!("cannot write the games: {e}"));
            return ControlFlow::Break(());
        }
        so_far.push(d.clone());
        line.show(|| format!("{}/{} sets  {}", so_far.len(), args.sets, summary(&Score::of(&so_far))));
        ControlFlow::Continue(())
    });
    line.clear();
    if let Some(e) = failed {
        return Err(e);
    }
    let score = Score::of(&sets);
    if args.how.json {
        println!(
            "{}",
            serde_json::json!({ "candidate": args.candidate, "opponent": args.opponent, "setup": p.setup, "seed": args.how.seed, "judge": args.how.judge, "score": score, "elo": triple(score.elo()) })
        );
    } else {
        report(&score, line.start.elapsed());
        warn_illegal(&sets);
    }
    Ok(())
}

pub fn test(args: TestArgs, library: &Library) -> Result<(), String> {
    if args.low >= args.high || !(args.error > 0.0 && args.error < 0.5) {
        return Err("--low must be below --high, and --error between 0 and 0.5".into());
    }
    let p = args.how.prepare(&args.candidate, &args.opponent, library)?;
    args.how.header(&args.candidate, &args.opponent, &p.setup);
    if !args.how.json {
        println!(
            "is it {:+} Elo or better, rather than {:+} or worse? (wrong {:.0} times in 100)",
            args.high,
            args.low,
            100.0 * args.error
        );
    }
    let mut sprt = Sprt::new(args.low, args.high, args.error, p.setup.players as usize);
    let m = Match {
        candidate: &p.candidate,
        opponent: &p.opponent,
        setup: p.setup,
        first_seed: args.how.seed,
        sets: args.sets,
        threads: args.how.threads,
        judge: p.judge.as_ref(),
    };
    let mut line = Line::new();
    let mut so_far: Vec<Duplicate> = Vec::new();
    m.play(|d| {
        sprt.add(d);
        so_far.push(d.clone());
        line.show(|| {
            format!(
                "{} sets  {}  evidence {:+.2} of ±{:.2}",
                so_far.len(),
                summary(&Score::of(&so_far)),
                sprt.ratio(),
                sprt.bounds().1
            )
        });
        if sprt.verdict() == Verdict::Undecided { ControlFlow::Continue(()) } else { ControlFlow::Break(()) }
    });
    line.clear();
    let score = Score::of(&so_far);
    let verdict = sprt.verdict();
    if args.how.json {
        println!(
            "{}",
            serde_json::json!({ "candidate": args.candidate, "opponent": args.opponent, "setup": p.setup, "seed": args.how.seed, "low": args.low, "high": args.high, "error": args.error, "verdict": verdict, "score": score, "elo": triple(score.elo()) })
        );
        return Ok(());
    }
    report(&score, line.start.elapsed());
    warn_illegal(&so_far);
    match verdict {
        Verdict::High => println!("yes: {} is better", args.candidate),
        Verdict::Low => println!("no: {} is not better", args.candidate),
        Verdict::Undecided => println!("undecided after {} sets", score.sets),
    }
    Ok(())
}

pub fn ladder(args: LadderArgs, library: &Library) -> Result<(), String> {
    let setup = args.game.setup()?;
    let agents = args.agents.iter().map(|a| agent(a, &setup, library)).collect::<Result<Vec<_>, _>>()?;
    let (k, n) = (agents.len(), setup.players as usize);
    if !args.json {
        println!("{k} agents: {}", describe(&setup));
    }
    // Everybody sits at about as many tables. With too few agents some sit twice.
    let table = |i: usize| -> Vec<usize> {
        let mut rng = Rng::derive(args.seed, i as u64);
        let mut seats: Vec<usize> = Vec::new();
        while seats.len() < n {
            let mut all: Vec<usize> = (0..k).collect();
            rng.shuffle(&mut all);
            seats.extend(all);
        }
        seats.truncate(n);
        seats
    };
    let start = Instant::now();
    let tables = parallel_map(args.tables, args.threads, |i| {
        let seats = table(i);
        let players: Vec<AgentFactory> = seats.iter().map(|&a| agents[a].clone()).collect();
        let wins = play_rotations(&players, args.seed + i as u64, &setup).0;
        let games: Vec<(Vec<usize>, usize)> = wins
            .iter()
            .enumerate()
            .flat_map(|(j, &w)| std::iter::repeat_n((seats.clone(), seats[j]), w as usize))
            .collect();
        games
    });
    let all: Vec<_> = tables.iter().flatten().cloned().collect();
    let ratings = Ratings::of(k, &all);
    // Errors from tables drawn again and again.
    let mut rng = Rng::new(args.seed);
    let mut spread = vec![Sample::default(); k];
    for _ in 0..100 {
        let games: Vec<_> =
            (0..tables.len()).flat_map(|_| tables[rng.below(tables.len() as u32) as usize].clone()).collect();
        ratings.redraw(&games).iter().zip(&mut spread).for_each(|(x, s)| s.add(*x));
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| ratings.elo[b].total_cmp(&ratings.elo[a]));
    let rows: Vec<_> = order
        .iter()
        .map(|&i| {
            let (played, won) = all
                .iter()
                .fold((0, 0), |(p, w), g| (p + g.0.iter().filter(|&&x| x == i).count(), w + (g.1 == i) as usize));
            // Who has won nothing against the rated ones, or everything, has no rating.
            let elo = Some(ratings.elo[i]).filter(|x| x.is_finite());
            (&args.agents[i], elo, elo.map(|_| spread[i].variance().sqrt()), played, won)
        })
        .collect();
    if args.json {
        let rows: Vec<_> = rows
            .iter()
            .map(|r| serde_json::json!({ "agent": r.0, "elo": r.1, "error": r.2, "seats": r.3, "wins": r.4 }))
            .collect();
        println!("{}", serde_json::json!({ "setup": setup, "tables": args.tables, "seed": args.seed, "agents": rows }));
        return Ok(());
    }
    let wide = args.agents.iter().map(|a| a.len()).max().unwrap().max(5);
    println!("{:wide$}  {:>6}  {:>5}  {:>7}  {:>6}", "agent", "Elo", "±", "seats", "wins");
    for (name, elo, error, played, won) in rows {
        println!(
            "{name:wide$}  {:>6}  {:>5}  {played:>7}  {:>5.1}%",
            elo.map_or("-".into(), |x| format!("{x:+.0}")),
            error.map_or("-".into(), |x| format!("{:.0}", 1.96 * x)),
            100.0 * won as f64 / played.max(1) as f64
        );
    }
    println!("{} games in {}. Elo 0 is {}.", args.tables * n, time(start.elapsed()), args.agents[ratings.anchor]);
    for (name, elo) in args.agents.iter().zip(&ratings.elo).filter(|(_, elo)| elo.is_infinite()) {
        let won = if *elo > 0.0 { "everything" } else { "nothing" };
        println!("{name} has won {won} against those with a rating, so it could be any distance away.");
    }
    Ok(())
}

fn triple(e: (f64, f64, f64)) -> serde_json::Value {
    serde_json::json!({ "low": e.0, "value": e.1, "high": e.2 })
}

fn percent(e: Estimate) -> String {
    // A single set of games does not say how far off it may be.
    let error = if e.error.is_finite() { format!("{:.1}", 196.0 * e.error) } else { "?".into() };
    format!("{:.1}% ± {error}", 100.0 * e.value)
}

fn summary(s: &Score) -> String {
    format!("wins {}", percent(s.best()))
}

fn report(s: &Score, took: Duration) {
    let fair = 100.0 / s.players as f64;
    println!("{} wins, {} draws in {} games, in {}", s.wins, s.draws, s.games, time(took));
    println!("win rate         {}  ({fair:.0}% would be equal)", percent(s.win_rate));
    if let Some(a) = s.adjusted {
        let more = (s.win_rate.error / a.error).powi(2);
        println!("without luck     {}  (as sure as {more:.1} times as many games)", percent(a));
    }
    let (low, value, high) = s.elo();
    println!("Elo difference   {value:+.0}  ({low:+.0} to {high:+.0})");
    debug_assert!((elo(s.best().value, s.players) - value).abs() < 1e-9);
}

fn warn_illegal(sets: &[Duplicate]) {
    let seats = |own: bool| {
        sets.iter()
            .flat_map(|d| d.games.iter().enumerate())
            .flat_map(|(i, g)| g.seats.iter().enumerate().filter(move |(s, _)| (*s == i) == own))
            .map(|(_, s)| s.illegal)
            .sum::<u32>()
    };
    for (who, illegal) in [("candidate", seats(true)), ("opponent", seats(false))] {
        if illegal > 0 {
            println!("warning: the {who} chose {illegal} illegal moves; the first legal one was played instead");
        }
    }
}

pub fn time(d: Duration) -> String {
    let s = d.as_secs_f64();
    if s < 100.0 { format!("{s:.1} s") } else { format!("{} min {:02.0} s", (s / 60.0) as u64, s % 60.0) }
}

/// A line on the terminal that is written again and again.
struct Line {
    start: Instant,
    last: Option<Instant>,
}

impl Line {
    fn new() -> Line {
        Line { start: Instant::now(), last: None }
    }

    fn show(&mut self, text: impl FnOnce() -> String) {
        if std::io::stderr().is_terminal() && self.last.is_none_or(|t| t.elapsed() > Duration::from_millis(250)) {
            eprint!("\r\x1b[K{}", text());
            self.last = Some(Instant::now());
        }
    }

    fn clear(&self) {
        if self.last.is_some() {
            eprint!("\r\x1b[K");
        }
    }
}
