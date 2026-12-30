//! A game in progress with its bots, driven by JSON requests. The website runs one in a web
//! worker, `longroad serve` runs one for every browser tab.
//!
//! A request is an object with the field `do`; [`Request`] lists them. The answer is
//! `{"ok": ..}` or `{"error": "what is wrong"}`. A seat is a number, and `null` stands for a
//! spectator who sees every card.

use super::log::{GameLog, check};
use super::view::{self, BoardView, Event, PositionView};
use crate::agents::spec::{self, agent};
use crate::agents::{Agent, Apex, Library};
use crate::eval::luck::{LuckJudge, prospects};
use crate::game::*;
use crate::net::GraphNet;
use crate::search::{Deadline, Job, Search, deal_world};
use serde::{Deserialize, Serialize};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::Duration;

/// What can be asked of a session. `at` is a number of moves: the question is about the position
/// after so many of them, and without it about the present one.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "do", rename_all = "snake_case", deny_unknown_fields)]
pub enum Request {
    /// Starts a game. `seats` has `human` or an agent's text form for every seat. Answers with
    /// [`Opened`].
    New { setup: Setup, seed: u64, seats: Vec<String> },
    /// Goes on with a game, given as its code or as a [`GameLog`]. `seats` replaces who sits
    /// where. Answers with [`Opened`].
    Open {
        game: Saved,
        #[serde(default)]
        seats: Option<Vec<String>>,
    },
    /// What a seat sees. Answers with [`Table`].
    View {
        seat: Option<u8>,
        #[serde(default)]
        at: Option<usize>,
    },
    /// Plays a move for the seat to decide. Answers with [`Played`].
    Play {
        #[serde(rename = "move")]
        action: Action,
        seat: Option<u8>,
    },
    /// The events of the moves from number `from` on, as `seat` saw them.
    Events { seat: Option<u8>, from: usize },
    /// Takes back all but the first `keep` moves. Answers with [`Table`].
    Undo { keep: usize, seat: Option<u8> },
    /// Lets the bot whose turn it is choose a move, which is not played yet.
    Think,
    /// Everybody's chance of winning by what `seat` knows. Answers `null` in the setup of games
    /// without a critic: Apex judges the race, and before the setup is over there is none.
    Chances {
        seat: Option<u8>,
        #[serde(default)]
        at: Option<usize>,
    },
    /// What the best agent thinks of the moves of the seat to decide, best first. `also` is a
    /// move it must judge. Answers with a list of [`Opinion`]s. Duels are searched for `seconds`.
    Advise {
        #[serde(default)]
        at: Option<usize>,
        #[serde(default)]
        also: Option<Action>,
        #[serde(default)]
        seconds: Option<f64>,
    },
    /// How much chance gave each seat with move number `at`, in chances of winning.
    Luck { at: usize },
    /// The game as a [`GameLog`] and as a code.
    Save,
    /// Where everything is on the board. Answers with a [`view::Geometry`].
    Geometry,

    // A search in small steps, for programs that must not block or that share the work among
    // several sessions with the same game.
    /// Begins the search of the present decision. `options` are those of the agent `search`.
    /// Answers with the [`Thinking`] so far.
    Search {
        #[serde(default)]
        options: String,
        #[serde(default)]
        also: Option<Action>,
        #[serde(default)]
        at: Option<usize>,
    },
    /// Goes on with the search for a time, and at least one step. In a browser it is always one
    /// step. Answers with the [`Thinking`].
    Step { seconds: f64 },
    /// The playouts of the next step, as pairs of a world and a candidate.
    Jobs,
    /// Plays some of them, here or in another session that began the same search. Answers with
    /// their results.
    Run { jobs: Vec<(usize, usize)> },
    /// Takes the results of all jobs of the step, in order. Answers with the [`Thinking`].
    Take { results: Vec<f64> },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Saved {
    Code(String),
    Log(GameLog),
}

#[derive(Clone, Debug, Serialize)]
pub struct Opened {
    pub setup: Setup,
    pub seed: u64,
    pub seats: Vec<String>,
    pub board: BoardView,
    /// Moves played so far.
    pub moves: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct Table {
    pub position: PositionView,
    /// Moves played so far.
    pub moves: usize,
    /// The legal moves, if the seat that looks is the one to decide or a spectator. Offers to
    /// other players are not listed.
    pub legal: Vec<Action>,
    /// Whether it may make an offer.
    pub may_offer: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Played {
    pub event: Event,
    #[serde(flatten)]
    pub table: Table,
}

#[derive(Clone, Debug, Serialize)]
pub struct Opinion {
    #[serde(rename = "move")]
    pub action: Action,
    /// The chance of winning after it, and the standard error of that if it is known.
    pub chance: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Thinking {
    /// Nothing is left to find out.
    pub done: bool,
    /// Worlds played so far, and at most.
    pub worlds: usize,
    pub of: usize,
    /// The best move by what is known.
    pub best: Action,
    pub candidates: Vec<Candidate>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Candidate {
    #[serde(flatten)]
    pub opinion: Opinion,
    /// What the policy gave it.
    pub probability: f64,
    /// Still in the race.
    pub racing: bool,
}

pub struct Session {
    library: Arc<Library>,
    log: GameLog,
    /// The game before every move, and as it stands now.
    games: Vec<Game>,
    bots: Vec<Option<Box<dyn Agent>>>,
    search: Option<Search>,
    apex: Option<Apex>,
}

/// Who the players are when nobody says.
const HUMAN: &str = "human";

/// What the seat to decide sees after `at` moves of the game with this seed. It depends on
/// nothing else, so a game goes the same way wherever it is played.
pub fn seen(game: &Game, seed: u64, at: usize) -> Observation {
    observe(&game.state, &game.ledger, game.state.cur, &mut stream(seed, at, 0x0B5))
}

/// The seed for a bot that joins the game with this seed after `at` moves.
pub fn bot_seed(seed: u64, at: usize) -> u64 {
    stream(seed, at, 0xB07).next_u64()
}

/// Random numbers for a purpose after `at` moves.
fn stream(seed: u64, at: usize, purpose: u64) -> Rng {
    Rng::derive(Rng::derive(seed, 0x5E55).next_u64(), purpose << 32 | at as u64)
}

impl Session {
    /// A session with a new game of two humans, until it is asked for another.
    pub fn new(library: Arc<Library>) -> Session {
        let log = GameLog { setup: Setup::DUEL, seed: 0, seats: vec![HUMAN.into(); 2], moves: Vec::new() };
        Session {
            library,
            games: vec![Game::new(0, &log.setup)],
            log,
            bots: vec![None, None],
            search: None,
            apex: None,
        }
    }

    /// Adds a net to the library, which must not be shared with others.
    pub fn add_net(&mut self, name: &str, bytes: Vec<u8>) -> Result<(), String> {
        Arc::get_mut(&mut self.library).ok_or("the library is shared")?.add(name, bytes);
        Ok(())
    }

    /// Answers a request in JSON.
    pub fn answer(&mut self, request: &str) -> String {
        let answer = serde_json::from_str(request).map_err(|e| e.to_string()).and_then(|r| self.handle(r));
        match answer {
            Ok(x) => serde_json::json!({ "ok": x }).to_string(),
            Err(e) => serde_json::json!({ "error": e }).to_string(),
        }
    }

    /// Lets the bots play the game to its end.
    pub fn finish(&mut self) -> Result<&GameLog, String> {
        while !self.games[self.games.len() - 1].state.is_over() {
            let action = self.think()?;
            self.play(action)?;
        }
        Ok(&self.log)
    }

    pub fn handle(&mut self, request: Request) -> Result<serde_json::Value, String> {
        fn json(x: impl Serialize) -> Result<serde_json::Value, String> {
            serde_json::to_value(x).map_err(|e| e.to_string())
        }
        match request {
            Request::New { setup, seed, seats } => {
                check(&setup)?;
                for name in seats.iter().filter(|x| *x != HUMAN) {
                    agent(name, setup.players, &self.library)?;
                }
                self.open(GameLog { setup, seed, seats, moves: Vec::new() })?;
                json(self.opened())
            }
            Request::Open { game, seats } => {
                let mut log = match game {
                    Saved::Code(code) => GameLog::from_code(&code)?,
                    Saved::Log(log) => log,
                };
                log.seats = seats.unwrap_or(log.seats);
                self.open(log)?;
                json(self.opened())
            }
            Request::View { seat, at } => json(self.table(seat, self.index(at)?)?),
            Request::Play { action, seat } => {
                self.seat(seat)?;
                self.play(action)?;
                let i = self.log.moves.len() - 1;
                json(Played { event: self.event(i, seat), table: self.table(seat, i + 1)? })
            }
            Request::Events { seat, from } => {
                self.seat(seat)?;
                json((from..self.log.moves.len()).map(|i| self.event(i, seat)).collect::<Vec<_>>())
            }
            Request::Undo { keep, seat } => {
                let keep = keep.min(self.log.moves.len());
                self.log.moves.truncate(keep);
                self.games.truncate(keep + 1);
                self.search = None;
                self.bots.iter_mut().for_each(|b| *b = None);
                json(self.table(seat, keep)?)
            }
            Request::Think => json(self.think()?),
            Request::Chances { seat, at } => json(self.chances(self.seat(seat)?, self.index(at)?)?),
            Request::Advise { at, also, seconds } => json(self.advise(self.index(at)?, also, seconds)?),
            Request::Luck { at } => json(self.luck(at)?),
            Request::Save => json(serde_json::json!({ "log": self.log, "code": self.log.code()? })),
            Request::Geometry => json(view::geometry()),
            Request::Search { options, also, at } => {
                self.search = Some(self.begin(&options, also, self.index(at)?)?);
                json(self.thinking()?)
            }
            Request::Step { seconds } => {
                let search = self.search.as_mut().ok_or("there is no search")?;
                let deadline = Deadline::after(Some(Duration::from_secs_f64(seconds.clamp(0.0, 600.0))));
                while !search.is_over() {
                    search.step(crate::arena::default_threads());
                    if deadline.is_over() || cfg!(target_arch = "wasm32") {
                        break;
                    }
                }
                json(self.thinking()?)
            }
            Request::Jobs => json(self.search()?.jobs().iter().map(|j| (j.world, j.candidate)).collect::<Vec<_>>()),
            Request::Run { jobs } => {
                let search = self.search()?;
                if jobs.iter().any(|j| j.1 >= search.candidates.len()) {
                    return Err("there is no such candidate".into());
                }
                json(jobs.iter().map(|&(world, candidate)| search.play(Job { world, candidate })).collect::<Vec<_>>())
            }
            Request::Take { results } => {
                let search = self.search.as_mut().ok_or("there is no search")?;
                if results.len() != search.jobs().len() {
                    return Err("there must be a result for every job".into());
                }
                search.take(&results);
                json(self.thinking()?)
            }
        }
    }

    fn open(&mut self, mut log: GameLog) -> Result<(), String> {
        check(&log.setup)?;
        let n = log.setup.players as usize;
        if log.seats.is_empty() {
            log.seats = vec![HUMAN.into(); n];
        }
        if log.seats.len() != n {
            return Err(format!("{} seats for {n} players", log.seats.len()));
        }
        let mut games = vec![Game::new(log.seed, &log.setup)];
        log.replay(|_, _, _, after| games.push(*after))?;
        self.bots = (0..n).map(|_| None).collect();
        (self.search, self.apex) = (None, None);
        (self.log, self.games) = (log, games);
        Ok(())
    }

    fn opened(&self) -> Opened {
        let GameLog { setup, seed, seats, moves } = &self.log;
        Opened {
            setup: *setup,
            seed: *seed,
            seats: seats.clone(),
            board: view::board(&self.games[0].state.board),
            moves: moves.len(),
        }
    }

    fn index(&self, at: Option<usize>) -> Result<usize, String> {
        let last = self.log.moves.len();
        at.filter(|&i| i > last).map_or(Ok(at.unwrap_or(last)), |i| Err(format!("the game has {last} moves, not {i}")))
    }

    fn seat(&self, seat: Option<u8>) -> Result<Option<u8>, String> {
        match seat {
            Some(s) if s >= self.log.setup.players => Err(format!("there is no seat {s}")),
            _ => Ok(seat),
        }
    }

    fn table(&self, seat: Option<u8>, at: usize) -> Result<Table, String> {
        let game = &self.games[at];
        let s = &game.state;
        let decides = self.seat(seat)?.is_none_or(|x| x == s.cur) && !s.is_over();
        let mut legal = Vec::new();
        if decides {
            s.legal(&mut legal);
        }
        Ok(Table {
            position: view::position(game, seat),
            moves: at,
            legal,
            may_offer: decides && s.phase == Phase::Main && s.proposals < s.rules.max_proposals,
        })
    }

    fn event(&self, i: usize, seat: Option<u8>) -> Event {
        view::event(&self.games[i].state, self.log.moves[i], &self.games[i + 1].state, seat)
    }

    fn play(&mut self, a: Action) -> Result<(), String> {
        let mut game = self.games[self.games.len() - 1];
        if game.state.is_over() {
            return Err("the game is over".into());
        }
        if !game.state.is_legal(&a) {
            return Err(format!("{a} is not legal now"));
        }
        game.apply(a);
        self.log.moves.push(a);
        self.games.push(game);
        self.search = None;
        Ok(())
    }

    /// What the seat to decide sees after `at` moves. Always the same, so that sessions with the
    /// same game agree.
    fn observe(&self, at: usize) -> Observation {
        seen(&self.games[at], self.log.seed, at)
    }

    fn stream(&self, at: usize, purpose: u64) -> Rng {
        stream(self.log.seed, at, purpose)
    }

    fn think(&mut self) -> Result<Action, String> {
        let at = self.log.moves.len();
        let s = self.games[at].state;
        if s.is_over() {
            return Err("the game is over".into());
        }
        let seat = s.cur as usize;
        if self.log.seats[seat] == HUMAN {
            return Err(format!("seat {seat} is a human's"));
        }
        let mut legal = Vec::new();
        s.legal(&mut legal);
        if !self.games[at].has_choice(&legal) {
            return Ok(legal[0]);
        }
        let obs = self.observe(at);
        if self.bots[seat].is_none() {
            let mut bot = agent(&self.log.seats[seat], s.n, &self.library)?();
            bot.new_game(seat as u8, bot_seed(self.log.seed, at));
            self.bots[seat] = Some(bot);
        }
        let mut bot = self.bots[seat].take().unwrap();
        // A program that fails must not take the session with it. It gets a new start.
        let a = catch_unwind(AssertUnwindSafe(|| bot.act(&obs, &legal))).map_err(|e| {
            let text = e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|x| x.to_string()));
            text.unwrap_or_else(|| "the bot failed".into())
        })?;
        self.bots[seat] = Some(bot);
        Ok(if s.is_legal(&a) { a } else { legal[0] })
    }

    fn apex(&mut self) -> Result<&Apex, String> {
        if self.apex.is_none() {
            self.apex = Some(spec::apex("apex", self.log.setup.players, &self.library)?);
        }
        Ok(self.apex.as_ref().unwrap())
    }

    /// The critic, if there is one for this game.
    fn critic(&self) -> Option<Arc<GraphNet>> {
        self.library.graph("duel-critic").ok().filter(|c| c.players() == self.log.setup.players as usize)
    }

    fn chances(&mut self, seat: Option<u8>, at: usize) -> Result<Option<Vec<f64>>, String> {
        /// Worlds a critic looks at, since the seat cannot tell which one is real.
        const WORLDS: u64 = 24;
        let game = self.games[at];
        let s = &game.state;
        let n = s.n as usize;
        if s.is_over() {
            let share = |q| if s.winner == NONE { 1.0 / n as f64 } else { (q == s.winner) as u8 as f64 };
            return Ok(Some((0..s.n).map(share).collect()));
        }
        if let Some(critic) = self.critic() {
            let mine = match seat {
                None => prospects(&critic, s),
                Some(me) => {
                    let obs = observe(s, &game.ledger, me, &mut self.stream(at, 0x0B6));
                    let read = |w: u64| critic.value(&critic.view(&deal_world(&obs, w), me, &obs.unseen_dev)) as f64;
                    let x = (0..WORLDS).map(read).sum::<f64>() / WORLDS as f64;
                    if me == 0 { x } else { -x }
                }
            };
            return Ok(Some(vec![(1.0 + mine) / 2.0, (1.0 - mine) / 2.0]));
        }
        if matches!(s.phase, Phase::SetupSettlement | Phase::SetupRoad) {
            return Ok(None);
        }
        let mut stream = self.stream(at, 0x0B6);
        let apex = self.apex()?;
        let p: Vec<f64> = match seat {
            Some(me) => {
                let obs = observe(s, &game.ledger, me, &mut stream);
                apex.chances(&obs.state, me, &obs.unseen_dev, false).iter().take(n).map(|&x| x as f64).collect()
            }
            None => {
                (0..s.n).map(|q| apex.chances(s, q, &unseen_dev(s, q as usize), false)[q as usize] as f64).collect()
            }
        };
        let total: f64 = p.iter().sum();
        Ok(Some(p.iter().map(|x| x / total).collect()))
    }

    fn begin(&self, options: &str, also: Option<Action>, at: usize) -> Result<Search, String> {
        let game = &self.games[at];
        if game.state.is_over() {
            return Err("the game is over".into());
        }
        let searcher = spec::search(options, &self.library)?;
        if searcher.players() != game.state.n as usize {
            return Err(format!("the search plays games of {}, not of {}", searcher.players(), game.state.n));
        }
        let mut legal = Vec::new();
        game.state.legal(&mut legal);
        let mut search = searcher.search(&self.observe(at), &legal, self.stream(at, 0x5EA).next_u64());
        if let Some(a) = also {
            if !legal.contains(&a) {
                return Err(format!("{a:?} is not legal there"));
            }
            search.include(a);
        }
        Ok(search)
    }

    fn search(&self) -> Result<&Search, String> {
        self.search.as_ref().ok_or_else(|| "there is no search".into())
    }

    fn thinking(&self) -> Result<Thinking, String> {
        let search = self.search()?;
        let candidates = opinions(search)
            .into_iter()
            .zip(&search.candidates)
            .map(|(opinion, c)| Candidate { opinion, probability: c.probability, racing: c.racing })
            .collect();
        Ok(Thinking {
            done: search.is_over(),
            worlds: search.worlds,
            of: search.most_worlds(),
            best: search.candidates[search.best()].action,
            candidates,
        })
    }

    fn advise(&mut self, at: usize, also: Option<Action>, seconds: Option<f64>) -> Result<Vec<Opinion>, String> {
        let game = self.games[at];
        if game.state.is_over() {
            return Err("the game is over".into());
        }
        if self.critic().is_none() {
            let obs = self.observe(at);
            return Ok(self
                .apex()?
                .rank(&obs, also)
                .into_iter()
                .map(|(action, p)| Opinion { action, chance: p as f64, error: None })
                .collect());
        }
        let mut search = self.begin("", also, at)?;
        let deadline = Deadline::after(Some(Duration::from_secs_f64(seconds.unwrap_or(1.0).clamp(0.0, 600.0))));
        while !search.is_over() && !deadline.is_over() {
            search.step(crate::arena::default_threads());
        }
        let best = search.candidates[search.best()].action;
        let mut out = opinions(&search);
        // The search's choice comes first, even if another move has the better mean.
        out.sort_by(|a, b| (b.action == best).cmp(&(a.action == best)).then(b.chance.total_cmp(&a.chance)));
        Ok(out)
    }

    fn luck(&mut self, at: usize) -> Result<Vec<f64>, String> {
        if at >= self.log.moves.len() {
            return Err(format!("the game has no move {at}"));
        }
        let (before, a, after) = (self.games[at].state, self.log.moves[at], self.games[at + 1].state);
        let judge: LuckJudge = spec::judge("usual", before.n, &self.library)?;
        Ok(judge.everybodys(&before, &a, &after)[..before.n as usize].to_vec())
    }
}

/// What the search thinks of its candidates, in their order. Before the first playout a critic
/// has not looked at any, and they all have even chances.
fn opinions(search: &Search) -> Vec<Opinion> {
    search
        .candidates
        .iter()
        .map(|c| {
            let e = c.estimate();
            Opinion {
                action: c.action,
                chance: ((1.0 + e.value) / 2.0).clamp(0.0, 1.0),
                error: e.error.is_finite().then_some(e.error / 2.0),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn ask(s: &mut Session, request: Value) -> Value {
        let answer: Value = serde_json::from_str(&s.answer(&request.to_string())).unwrap();
        assert!(answer.get("error").is_none(), "{request}: {answer}");
        answer["ok"].clone()
    }

    fn fails(s: &mut Session, request: Value) -> String {
        let answer: Value = serde_json::from_str(&s.answer(&request.to_string())).unwrap();
        answer["error"].as_str().unwrap_or_else(|| panic!("{request}: {answer}")).to_string()
    }

    fn setup(players: u8) -> Value {
        json!(Setup { players, ..Setup::CLASSIC })
    }

    #[test]
    fn a_game_of_bots_and_its_replay() {
        let mut s = Session::new(Arc::new(Library::new()));
        ask(&mut s, json!({"do": "new", "setup": setup(3), "seed": 11, "seats": ["greedy", "random", "race"]}));
        let mut table = ask(&mut s, json!({"do": "view", "seat": null}));
        let mut moves = 0;
        while table["position"]["over"] == false {
            let a = ask(&mut s, json!({"do": "think"}));
            table = ask(&mut s, json!({"do": "play", "move": a, "seat": null}));
            moves += 1;
            assert_eq!(table["moves"], moves);
        }
        let saved = ask(&mut s, json!({"do": "save"}));
        let mut t = Session::new(Arc::new(Library::new()));
        for game in [&saved["code"], &saved["log"]] {
            let opened = ask(&mut t, json!({"do": "open", "game": game}));
            assert_eq!(
                (opened["moves"].as_u64().unwrap(), &opened["seats"]),
                (moves, &json!(["greedy", "random", "race"]))
            );
            assert_eq!(
                ask(&mut t, json!({"do": "view", "seat": 1}))["position"],
                ask(&mut s, json!({"do": "view", "seat": 1}))["position"]
            );
        }
        assert_eq!(ask(&mut t, json!({"do": "events", "seat": 0, "from": 0})).as_array().unwrap().len() as u64, moves);
        // Back to the middle, and on to another end.
        let table = ask(&mut t, json!({"do": "undo", "keep": moves / 2, "seat": null}));
        assert_eq!(table, ask(&mut s, json!({"do": "view", "seat": null, "at": moves / 2})));
        assert!(fails(&mut t, json!({"do": "view", "seat": null, "at": moves})).contains("moves"));
    }

    #[test]
    fn wrong_requests_are_refused() {
        let mut s = Session::new(Arc::new(Library::new()));
        for bad in [
            json!({"do": "dance"}),
            json!({"do": "new", "setup": setup(5), "seed": 1, "seats": []}),
            json!({"do": "new", "setup": setup(3), "seed": 1, "seats": ["human"]}),
            json!({"do": "new", "setup": setup(2), "seed": 1, "seats": ["human", "stockfish"]}),
            json!({"do": "play", "move": "roll", "seat": 0}),
            json!({"do": "play", "move": "fly", "seat": 0}),
            json!({"do": "view", "seat": 7}),
            json!({"do": "think"}),
            json!({"do": "jobs"}),
            json!({"do": "luck", "at": 0}),
            json!({"do": "advise"}),
            json!({"do": "open", "game": "nonsense"}),
        ] {
            fails(&mut s, bad);
        }
        assert!(s.answer("not json").contains("error"));
        // It still works.
        let table = ask(&mut s, json!({"do": "view", "seat": 0}));
        assert_eq!(table["legal"].as_array().unwrap().len(), N_VERT);
        assert!(ask(&mut s, json!({"do": "view", "seat": 1}))["legal"].as_array().unwrap().is_empty());
        ask(&mut s, json!({"do": "play", "move": "settlement 10", "seat": 0}));
    }
}
