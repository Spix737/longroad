//! Positions with everybody's chance of winning, found by playing on.

use super::in_chunks;
use crate::agents::apex::useful_trade;
use crate::agents::{Agent, AgentFactory, Apex};
use crate::arena::{ask, parallel_map, play_on};
use crate::eval::race::RaceParams;
use crate::eval::value::features;
use crate::game::*;
use crate::math::logf;
use serde::{Deserialize, Serialize};

/// Who sits at a table.
#[derive(Clone)]
pub struct Table {
    pub seats: Vec<AgentFactory>,
    /// Whose decisions are looked at.
    pub learners: Vec<bool>,
}

/// Games in which some positions are played on from, several times over.
///
/// Now and then the moves of a learner's decision are compared: each is tried, and the game goes
/// on from there with the same dice and the same players. So the net sees what the difference
/// between two moves is worth, not only what a won position looks like. Such positions are the
/// ones that [`Apex`] judges:
///
/// - in the main phase, the move and then the end of the turn;
/// - in the setup, the settlement, the player's road, and a plain end of the setup;
/// - for the robber, the position after it.
pub struct Labels<'a> {
    /// Taken in turn. Their seats rotate from game to game.
    pub tables: Vec<Table>,
    /// Finishes setups, and says who is ahead when a playout is cut.
    pub judge: &'a Apex,
    pub setup: Setup,
    pub first_seed: u64,
    pub games: usize,
    pub threads: usize,
    pub rates: Rates,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Rates {
    /// Playouts of every position.
    pub playouts: u8,
    /// A playout is cut after this many turns, and the judge's opinion stands for the outcome.
    /// It is quicker and has less noise, but the judge's faults enter. 0: never.
    pub horizon: u16,
    /// The share of positions before a roll that are played on from.
    pub before_roll: f64,
    /// The shares of a learner's decisions whose moves are compared: in the main phase, the same
    /// from `late_points` public points of any player on, in the setup, and for the robber.
    pub main: f64,
    pub main_late: f64,
    pub late_points: u8,
    pub setup: f64,
    pub robber: f64,
    /// Moves compared at most: in the main phase, in the setup, for the robber.
    pub moves: [usize; 3],
}

impl Default for Rates {
    fn default() -> Self {
        Rates {
            playouts: 1,
            horizon: 16,
            before_roll: 0.1,
            main: 0.1,
            main_late: 0.25,
            late_points: 7,
            setup: 0.5,
            robber: 0.3,
            moves: [8, 8, 6],
        }
    }
}

/// One row for a position and a seat that looks at it. Everything about seats is by seat number,
/// with room for four.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LabelRows {
    /// `4 x 80` numbers a row, see [`features`].
    pub features: Vec<f32>,
    /// The log of each seat's chance by the race calculus.
    pub race: Vec<f32>,
    /// Each seat's share of the playouts.
    pub target: Vec<f32>,
    pub players: Vec<u8>,
    pub game: Vec<i64>,
    /// Rows of one decision have the same number. -1 for positions before a roll.
    pub decision: Vec<i64>,
    /// 0 before a roll, 1 main phase, 2 setup, 3 robber.
    pub kind: Vec<u8>,
    /// The seat that looks.
    pub me: Vec<u8>,
}

impl LabelRows {
    pub fn len(&self) -> usize {
        self.me.len()
    }

    pub fn is_empty(&self) -> bool {
        self.me.is_empty()
    }
}

struct Labelled {
    game: Game,
    seed: u64,
    decision: i64,
    kind: u8,
    lookers: Vec<u8>,
    target: [f32; 4],
}

impl Labels<'_> {
    pub fn play(&self) -> LabelRows {
        let found: Vec<Labelled> = parallel_map(self.games, self.threads, |i| self.game(self.first_seed + i as u64))
            .into_iter()
            .flatten()
            .collect();
        in_chunks(
            &found,
            self.threads,
            |out: &mut LabelRows, x| {
                let s = &x.game.state;
                for &me in &x.lookers {
                    let o = observe(s, &x.game.ledger, me, &mut Rng::derive(x.seed, 0xFEA7));
                    // As the agent does it for its nets, whoever is the judge.
                    let race = RaceParams::FITTED.eval(&o.state, me, &o.unseen_dev, false);
                    out.features.extend(features(&o.state, me, &race, &o.unseen_dev).as_flattened());
                    out.race.extend(race.p.map(|p| logf(p.max(1e-5))));
                    out.target.extend(x.target);
                    out.players.push(s.n);
                    out.game.push(x.seed as i64);
                    out.decision.push(x.decision);
                    out.kind.push(x.kind);
                    out.me.push(me);
                }
            },
            |all, x| {
                all.features.extend(x.features);
                all.race.extend(x.race);
                all.target.extend(x.target);
                all.players.extend(x.players);
                all.game.extend(x.game);
                all.decision.extend(x.decision);
                all.kind.extend(x.kind);
                all.me.extend(x.me);
            },
        )
    }

    fn game(&self, seed: u64) -> Vec<Labelled> {
        let n = self.setup.players as usize;
        let table = &self.tables[seed as usize % self.tables.len()];
        assert!(table.seats.len() == n && table.learners.len() == n, "a table for {n} players needs {n} seats");
        let at = |i: usize| (i + seed as usize / self.tables.len()) % n;
        let seats: Vec<AgentFactory> = (0..n).map(|i| table.seats[at(i)].clone()).collect();
        let learners: Vec<bool> = (0..n).map(|i| table.learners[at(i)]).collect();
        let mut agents: Vec<Box<dyn Agent>> = seats.iter().map(|f| f()).collect();
        agents.iter_mut().enumerate().for_each(|(i, a)| a.new_game(i as u8, seed));
        let mut game = Game::new(seed, &self.setup);
        let mut rng = Rng::derive(seed, 0xA9E7);
        let mut out = Vec::new();
        let mut legal = Vec::with_capacity(128);
        let mut decisions = 0u64;
        // The game itself never depends on what is looked at: all else has its own agents and
        // random numbers.
        while !game.state.is_over() {
            let s = game.state;
            s.legal(&mut legal);
            if s.phase == Phase::PreRoll && rng.f64() < self.rates.before_roll {
                let lookers = (0..n as u8).filter(|&q| learners[q as usize]).collect();
                out.extend(self.label(
                    &game,
                    &seats,
                    Rng::derive(seed, 0x7A0_0000 + s.turns as u64).next_u64(),
                    seed,
                    -1,
                    0,
                    lookers,
                ));
            }
            let me = s.cur as usize;
            let a = ask(agents[me].as_mut(), &mut game, &legal).0;
            if learners[me] && legal.len() > 1 && rng.f64() < self.rate(&s) {
                let same = Rng::derive(seed, 0x6000_0000 + decisions).next_u64();
                let (kind, moves) = self.compared(&s, &legal, a, &mut rng);
                for x in moves {
                    let mut after = game;
                    after.apply(x);
                    self.settle(&mut after, me, &seats[me], kind, same);
                    out.extend(self.label(
                        &after,
                        &seats,
                        same,
                        seed,
                        (seed as i64) << 16 | decisions as i64,
                        kind,
                        vec![me as u8],
                    ));
                }
                decisions += 1;
            }
            game.apply(a);
        }
        out
    }

    fn rate(&self, s: &State) -> f64 {
        let late = (0..s.n as usize).any(|q| s.public_vp(q) >= self.rates.late_points);
        match s.phase {
            Phase::Main if late => self.rates.main_late,
            Phase::Main => self.rates.main,
            Phase::SetupSettlement => self.rates.setup,
            Phase::MoveRobber => self.rates.robber,
            _ => 0.0,
        }
    }

    /// The moves to compare with `played`, which comes first.
    fn compared(&self, s: &State, legal: &[Action], played: Action, rng: &mut Rng) -> (u8, Vec<Action>) {
        let mut rest: Vec<Action> = legal.iter().copied().filter(|&x| x != played).collect();
        rng.shuffle(&mut rest);
        let mut out = vec![played];
        let kind = match s.phase {
            Phase::Main => {
                out.extend(rest.iter().filter(|&&x| x == Action::EndTurn));
                rest.retain(|x| match *x {
                    Action::EndTurn => false,
                    Action::MaritimeTrade(give, get) => useful_trade(s, s.cur, give, get),
                    _ => true,
                });
                1
            }
            Phase::SetupSettlement => {
                // The best-looking sites, and two others, so that the net sees bad ones too.
                let most = self.rates.moves[1].saturating_sub(3);
                let looks = |a: &Action| {
                    if let Action::BuildSettlement(v) = a {
                        self.judge.site_score(s, *v as usize, s.cur)
                    } else {
                        f32::MIN
                    }
                };
                let mut by_looks = rest.clone();
                by_looks.sort_by(|a, b| looks(b).total_cmp(&looks(a)));
                out.extend(by_looks.into_iter().take(most));
                rest.retain(|x| !out.contains(x));
                2
            }
            _ => 3,
        };
        let most = self.rates.moves[kind as usize - 1].max(1);
        out.extend(rest);
        out.truncate(most);
        (kind, out)
    }

    /// Goes on from a compared move to the position that [`Apex`] would judge.
    fn settle(&self, game: &mut Game, me: usize, agent: &AgentFactory, kind: u8, seed: u64) {
        let mut agent = agent();
        agent.new_game(me as u8, seed);
        game.deals = Rng::derive(seed, 0x5B);
        let mut legal = Vec::with_capacity(64);
        let mut act = |game: &mut Game| {
            game.state.legal(&mut legal);
            let a = ask(agent.as_mut(), game, &legal).0;
            game.apply(a);
        };
        if kind == 1 {
            while game.state.cur as usize == me && matches!(game.state.phase, Phase::MoveRobber | Phase::RoadBuilding) {
                act(game);
            }
            if game.state.phase == Phase::Main && game.state.cur as usize == me {
                game.apply(Action::EndTurn);
            }
        } else if kind == 2 {
            if game.state.phase == Phase::SetupRoad {
                act(game);
            }
            while matches!(game.state.phase, Phase::SetupSettlement | Phase::SetupRoad) {
                game.apply(self.judge.plain_placement(&game.state));
            }
        }
    }

    /// Plays on from `start`. Positions with the same `chance` meet the same dice. `None` if every
    /// playout is a draw.
    #[allow(clippy::too_many_arguments)]
    fn label(
        &self,
        start: &Game,
        seats: &[AgentFactory],
        chance: u64,
        seed: u64,
        decision: i64,
        kind: u8,
        lookers: Vec<u8>,
    ) -> Option<Labelled> {
        let mut target = [0f32; 4];
        for k in 0..self.rates.playouts {
            let chance = Rng::derive(chance, k as u64).next_u64();
            let mut game = *start;
            game.reseed(chance);
            let mut agents: Vec<Box<dyn Agent>> = seats.iter().map(|f| f()).collect();
            agents.iter_mut().enumerate().for_each(|(i, a)| a.new_game(i as u8, chance));
            let end =
                if self.rates.horizon == 0 { u16::MAX } else { game.state.turns.saturating_add(self.rates.horizon) };
            play_on(&mut game, &mut agents, |g| g.state.turns >= end && g.state.phase == Phase::PreRoll);
            let s = &game.state;
            if s.winner != NONE {
                target[s.winner as usize] += 1.0;
            } else if !s.is_over() {
                // Everybody's own opinion, of the true position.
                let p: Vec<f32> = (0..s.n)
                    .map(|q| self.judge.chances(s, q, &unseen_dev(s, q as usize), false)[q as usize].max(1e-6))
                    .collect();
                let total: f32 = p.iter().sum();
                p.iter().zip(&mut target).for_each(|(p, t)| *t += p / total);
            }
        }
        let total: f32 = target.iter().sum();
        (total > 0.0).then(|| Labelled {
            game: *start,
            seed,
            decision,
            kind,
            lookers,
            target: target.map(|x| x / total),
        })
    }
}
