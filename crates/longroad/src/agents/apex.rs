//! Apex, the strongest agent here for games with trading.
//!
//! Every decision is the one with the best chance of winning as judged by [`RaceParams::eval`]
//! and, when it has them, by a small committee of [`ValueNet`]s:
//!
//! - **Setup**: tries the best sites and roads, plays the rest of the draft out and judges the
//!   position after it.
//! - **Own turn**: a beam search over whole turns. The best few plans are then judged again after
//!   the next player's turn, over all eleven dice sums, with a quick stand-in playing that turn.
//! - **Trades**: offers a trade only if it helps itself and, by its estimate of the other hand,
//!   somebody has a reason to accept.
//!
//! It draws no random numbers and learns nothing during a game.

mod advice;

use super::Agent;
use crate::eval::race::RaceParams;
use crate::eval::value::{ValueNet, features};
use crate::game::*;
use crate::math::{exceeds, expf};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Gains are differences in win probability.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct TradeParams {
    /// Offers made per turn at most.
    pub offers: u8,
    /// Cards on one side of an offer at most.
    pub max_cards: u8,
    /// Smallest own gain worth an offer.
    pub offer_margin: f32,
    /// Smallest gain for which an offer is accepted.
    pub accept_margin: f32,
    /// How much the proposer's gain counts as our own when we answer: what two players gain
    /// comes from the others at the table.
    pub partner_share: f32,
    /// Gain at which another player is taken to accept in half the cases.
    pub partner_margin: f32,
    /// How much the chance of being accepted counts in the choice of an offer.
    pub acceptance_weight: f32,
}

impl Default for TradeParams {
    fn default() -> Self {
        TradeParams {
            offers: 2,
            max_cards: 1,
            offer_margin: 0.0,
            accept_margin: 0.0018470826,
            partner_share: 0.30506656,
            partner_margin: -0.004199419,
            acceptance_weight: 0.85854644,
        }
    }
}

/// What can be tuned. The defaults play best.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ApexParams {
    /// For agents without nets. Nets go with the numbers that they learned with.
    pub race: RaceParams,
    pub trade: TradeParams,
    /// Plans kept at each step of the turn search, and steps of a plan.
    pub beam: usize,
    pub depth: usize,
    /// Sites tried in the setup.
    pub setup_candidates: usize,
    /// A knight is considered before the roll when the robber costs us at least this many pips.
    pub knight_pips: f32,
    /// Plans judged again after the next player's turn. 0 turns that off.
    pub lookahead: usize,
    /// Builds and trades of the stand-in that plays the next turn.
    pub lookahead_steps: usize,
}

impl Default for ApexParams {
    fn default() -> Self {
        ApexParams {
            race: RaceParams::ALONE,
            trade: TradeParams::default(),
            beam: 8,
            depth: 5,
            setup_candidates: 7,
            knight_pips: 3.31309,
            lookahead: 4,
            lookahead_steps: 4,
        }
    }
}

/// The value nets, whose answers are averaged. Without any, the race calculus judges alone.
#[derive(Clone, Debug, Default)]
pub struct Committee {
    /// For tables of three and four.
    pub four: Vec<Arc<ValueNet>>,
    /// For tables of two. Empty: the others are used.
    pub two: Vec<Arc<ValueNet>>,
}

impl Committee {
    pub(crate) fn seats(&self, n: u8) -> &[Arc<ValueNet>] {
        if n == 2 && !self.two.is_empty() { &self.two } else { &self.four }
    }
}

#[derive(Clone)]
pub struct Apex {
    params: Arc<ApexParams>,
    nets: Arc<Committee>,
    name: String,
    /// The rest of the plan for turn `plan_turn`, and the position it was made for.
    plan: Vec<Action>,
    plan_turn: u16,
    plan_key: u64,
    /// Offers made in turn `offers_turn`.
    offered: Vec<Offer>,
    offers_turn: u16,
    /// The last position in which no offer was worth making.
    no_offer_key: u64,
}

/// A way to play the rest of the turn.
struct Plan {
    /// The position after `moves`. Before the purchase if the last move buys a development card,
    /// with the robber still to move if it plays a knight.
    state: State,
    moves: Vec<Action>,
    value: f32,
    /// Nothing is planned after it, because chance decides.
    last: bool,
}

/// The first item with the highest value. Rounding does not count.
fn best<T>(items: impl IntoIterator<Item = T>, mut value: impl FnMut(&T) -> f32) -> Option<(T, f32)> {
    let mut best: Option<(T, f32)> = None;
    for x in items {
        let v = value(&x);
        if best.as_ref().is_none_or(|b| exceeds(v, b.1)) {
            best = Some((x, v));
        }
    }
    best
}

fn descending(a: f32, b: f32) -> std::cmp::Ordering {
    b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal)
}

/// FNV-1a.
fn hash(bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// The parts of a position that a plan depends on, with the hands of `seats`.
fn position_key(s: &State, seats: std::ops::Range<usize>) -> u64 {
    let hands = s.p[seats].iter().flat_map(|p| p.res.into_iter().chain(p.dev));
    let board = s.vlevel.into_iter().chain(s.vowner).chain(s.eowner);
    hash(hands.chain(board).chain([s.phase as u8, s.robber, s.dev_played as u8]))
}

/// A bank trade that could complete something, or that saves cards from a seven.
pub(crate) fn useful_trade(s: &State, me: u8, give: u8, get: u8) -> bool {
    let pl = &s.p[me as usize];
    let (give, get) = (give as usize, get as usize);
    let rate = pl.rate(give);
    let goals = [
        (&COST_CITY, pl.cities_left > 0 && pl.n_settlements() > 0),
        (&COST_SETTLE, pl.settles_left > 0),
        (&COST_DEV, s.deck_len > 0),
        (&COST_ROAD, pl.roads_left > 0),
    ];
    goals.iter().any(|(cost, open)| *open && pl.res[get] < cost[get] && pl.res[give] >= rate + cost[give])
        || (pl.n_res() > s.rules.discard_limit as u32 && pl.res[give] > rate)
}

fn in_setup(s: &State) -> bool {
    matches!(s.phase, Phase::SetupSettlement | Phase::SetupRoad)
}

impl Apex {
    pub fn new(params: ApexParams, nets: Committee) -> Self {
        Apex {
            params: Arc::new(params),
            nets: Arc::new(nets),
            name: "apex".into(),
            plan: Vec::new(),
            plan_turn: u16::MAX,
            plan_key: 0,
            offered: Vec::new(),
            offers_turn: u16::MAX,
            no_offer_key: 0,
        }
    }

    pub fn named(mut self, name: &str) -> Self {
        self.name = name.into();
        self
    }

    // ---------------------------------------------------------------- judging positions

    fn race(&self, players: u8) -> &RaceParams {
        if self.nets.seats(players).is_empty() { &self.params.race } else { &RaceParams::FITTED }
    }

    /// Everybody's chance of winning as `me` sees it. `unseen` are the development cards `me` has
    /// not seen; with `turn_over`, what is left of the present turn does not count.
    pub fn chances(&self, s: &State, me: u8, unseen: &[u8; 5], turn_over: bool) -> [f32; 4] {
        let nets = self.nets.seats(s.n);
        if nets.is_empty() {
            return self.race(s.n).eval(s, me, unseen, turn_over).p;
        }
        // The nets learned from positions before a roll, so a finished turn is judged there.
        if turn_over && s.phase == Phase::Main && s.cur == s.turn_player {
            let mut next = *s;
            next.apply(Action::EndTurn);
            if !next.is_over() {
                return self.chances(&next, me, unseen, false);
            }
        }
        let race = self.race(s.n).eval(s, me, unseen, turn_over);
        if s.is_over() {
            return race.p;
        }
        let f = features(s, me, &race, unseen);
        let mut p = [0f32; 4];
        for net in nets {
            let q = net.eval(s.n as usize, &f, &race);
            for i in 0..4 {
                p[i] += q[i];
            }
        }
        p.map(|x| x / nets.len() as f32)
    }

    /// `me`'s own chance.
    fn value(&self, s: &State, me: u8, unseen: &[u8; 5], turn_over: bool) -> f32 {
        self.chances(s, me, unseen, turn_over)[me as usize]
    }

    /// `me`'s own chance by the race calculus alone, which is faster.
    fn quick_value(&self, s: &State, me: u8, unseen: &[u8; 5], turn_over: bool) -> f32 {
        self.race(s.n).eval(s, me, unseen, turn_over).p[me as usize]
    }

    /// The average of `value` over the card that buying one from `s` would draw.
    fn over_draws(&self, s: &State, unseen: &[u8; 5], value: impl Fn(&State, &[u8; 5]) -> f32) -> f32 {
        let total: u32 = unseen.iter().map(|&x| x as u32).sum();
        let mut sum = 0.0;
        for d in (0..5).filter(|&d| unseen[d] > 0) {
            let mut after = *s;
            after.apply_forced(Action::BuyDev, d as u8);
            let mut rest = *unseen;
            rest[d] -= 1;
            sum += unseen[d] as f32 / total as f32 * value(&after, &rest);
        }
        sum
    }

    /// The average of `value` over the card that the robber move `a` would steal.
    fn over_steals(&self, s: &State, a: Action, value: impl Fn(&State) -> f32) -> f32 {
        let after = |card: u8| {
            let mut c = *s;
            c.apply_forced(a, card);
            value(&c)
        };
        let Action::MoveRobber(_, victim) = a else { unreachable!("{a} does not move the robber") };
        if victim == NONE {
            return after(NONE);
        }
        let hand = s.p[victim as usize].res;
        let total: u32 = hand.iter().map(|&x| x as u32).sum();
        (0..5).filter(|&r| hand[r] > 0).fold(0.0, |sum, r| sum + hand[r] as f32 / total as f32 * after(r as u8))
    }

    /// The best robber move in `s`, and its value. If the knight has won the game already, no
    /// move and the value of that.
    fn best_robber(&self, s: &State, me: u8, unseen: &[u8; 5], turn_over: bool) -> (Option<Action>, f32) {
        if s.phase != Phase::MoveRobber {
            return (None, self.value(s, me, unseen, turn_over));
        }
        let mut legal = Vec::with_capacity(48);
        s.legal(&mut legal);
        let (a, v) = best(legal, |&a| self.over_steals(s, a, |c| self.value(c, me, unseen, turn_over))).unwrap();
        (Some(a), v)
    }

    // ---------------------------------------------------------------- the own turn

    fn turn(&mut self, obs: &Observation) -> Action {
        let s0 = obs.state;
        let me = obs.me;
        let mine = me as usize..me as usize + 1;
        if !self.plan.is_empty() && self.plan_turn == s0.turns && self.plan_key == position_key(&s0, mine.clone()) {
            let a = self.plan.remove(0);
            if s0.is_legal(&a) {
                let mut next = s0;
                next.apply(a);
                self.plan_key = position_key(&next, mine);
                return a;
            }
        }
        let moves = self.best_plan(&s0, me, &obs.unseen_dev);
        let first = moves[0];
        self.plan.clear();
        if moves.len() > 1 && !matches!(first, Action::BuyDev | Action::PlayKnight | Action::PlayRoadBuilding) {
            let mut next = s0;
            next.apply(first);
            self.plan.extend_from_slice(&moves[1..]);
            self.plan.push(Action::EndTurn);
            self.plan_turn = s0.turns;
            self.plan_key = position_key(&next, mine);
        }
        first
    }

    /// Every plan found for the rest of the turn, best first.
    fn plans(&self, s0: &State, me: u8, unseen: &[u8; 5]) -> Vec<Plan> {
        let all = 0..s0.n as usize;
        let now = self.value(s0, me, unseen, true);
        // Every plan found, the first one being to do nothing.
        let mut plans = vec![Plan { state: *s0, moves: vec![Action::EndTurn], value: now, last: true }];
        let mut frontier = vec![Plan { state: *s0, moves: Vec::new(), value: now, last: false }];
        let mut seen: Vec<u64> = Vec::new();
        let mut legal = Vec::with_capacity(128);
        for _ in 0..self.params.depth.max(1) {
            let mut next: Vec<Plan> = Vec::new();
            for plan in &frontier {
                plan.state.legal(&mut legal);
                next.extend(legal.iter().filter_map(|&a| self.extend(plan, a, me, unseen)));
            }
            next.sort_by(|a, b| descending(a.value, b.value));
            frontier.clear();
            for x in &next {
                if frontier.len() >= self.params.beam.max(1) {
                    break;
                }
                if x.last || x.state.phase != Phase::Main {
                    continue;
                }
                let key = position_key(&x.state, all.clone());
                if !seen.contains(&key) {
                    seen.push(key);
                    frontier.push(Plan { state: x.state, moves: x.moves.clone(), value: x.value, last: false });
                }
            }
            plans.extend(next);
            if frontier.is_empty() {
                break;
            }
        }
        plans.sort_by(|a, b| descending(a.value, b.value));
        plans
    }

    fn best_plan(&self, s0: &State, me: u8, unseen: &[u8; 5]) -> Vec<Action> {
        let all = 0..s0.n as usize;
        let mut plans = self.plans(s0, me, unseen);
        if self.params.lookahead == 0 || plans.len() == 1 {
            return plans.swap_remove(0).moves;
        }
        // Look at the best different plans once more, after the next player's turn.
        let mut keys: Vec<u64> = Vec::new();
        plans.retain(|x| {
            let kind = match x.moves.last() {
                Some(Action::BuyDev) => 1,
                Some(Action::PlayKnight) => 2,
                _ => 0,
            };
            let key = position_key(&x.state, all.clone()) ^ kind;
            let new = keys.len() < self.params.lookahead && !keys.contains(&key);
            if new {
                keys.push(key);
            }
            new
        });
        best(plans, |x| self.value_after_reply(x, me, unseen)).unwrap().0.moves
    }

    /// `plan` with one more move, or `None` for moves not worth a plan of their own.
    fn extend(&self, plan: &Plan, a: Action, me: u8, unseen: &[u8; 5]) -> Option<Plan> {
        match a {
            Action::EndTurn => return None,
            // Where the robber goes hardly depends on what was built first.
            Action::PlayKnight if !plan.moves.is_empty() => return None,
            Action::MaritimeTrade(give, get) if !useful_trade(&plan.state, me, give, get) => return None,
            _ => {}
        }
        let (state, value) = self.after(&plan.state, a, me, unseen, true);
        let mut moves = plan.moves.clone();
        moves.push(a);
        Some(Plan {
            state,
            moves,
            value,
            last: matches!(a, Action::BuyDev | Action::PlayKnight | Action::PlayRoadBuilding),
        })
    }

    /// The position after `a` and its value, which is an average where chance has a say. Roads of
    /// a road building card are placed at once. The position is the one before a purchase or a
    /// roll, and after a knight the robber is still to move.
    fn after(&self, s: &State, a: Action, me: u8, unseen: &[u8; 5], turn_over: bool) -> (State, f32) {
        let mut state = *s;
        let value = match a {
            // The value nets judge positions before a roll.
            Action::Roll => self.value(s, me, unseen, turn_over),
            Action::EndTurn => self.value(s, me, unseen, true),
            Action::BuyDev => self.over_draws(s, unseen, |c, rest| self.value(c, me, rest, turn_over)),
            Action::MoveRobber(..) => {
                state.apply(a);
                self.over_steals(s, a, |c| self.value(c, me, unseen, turn_over))
            }
            Action::PlayKnight => {
                state.apply(a);
                self.best_robber(&state, me, unseen, turn_over).1
            }
            _ => {
                state.apply(a);
                while state.phase == Phase::RoadBuilding {
                    let road = self.best_move(&state, me, unseen, turn_over);
                    state.apply(road);
                }
                self.value(&state, me, unseen, turn_over)
            }
        };
        (state, value)
    }

    /// The listed move after which `me` stands best.
    fn best_move(&self, s: &State, me: u8, unseen: &[u8; 5], turn_over: bool) -> Action {
        let mut legal = Vec::new();
        s.legal(&mut legal);
        let after = |a: &Action| {
            let mut c = *s;
            c.apply(*a);
            self.value(&c, me, unseen, turn_over)
        };
        best(legal, after).unwrap().0
    }

    /// The value of a plan once the next player has had a turn.
    fn value_after_reply(&self, plan: &Plan, me: u8, unseen: &[u8; 5]) -> f32 {
        let s = &plan.state;
        match plan.moves.last() {
            Some(Action::BuyDev) => self.over_draws(s, unseen, |c, rest| self.after_reply(c, me, rest)),
            Some(Action::PlayKnight) => match self.best_robber(s, me, unseen, true) {
                (Some(a), _) => self.over_steals(s, a, |c| self.after_reply(c, me, unseen)),
                (None, v) => v,
            },
            _ => self.after_reply(s, me, unseen),
        }
    }

    /// Ends the turn in `s` and averages over the next player's roll and quick reply.
    fn after_reply(&self, s: &State, me: u8, unseen: &[u8; 5]) -> f32 {
        let mut next = *s;
        if s.phase == Phase::Main && s.cur == me {
            next.apply(Action::EndTurn);
        }
        if next.phase != Phase::PreRoll {
            return self.value(s, me, unseen, true);
        }
        (2..=12).fold(0.0, |sum, roll| {
            let odds = pips_of_sum(roll) as f32 / 36.0;
            sum + odds * self.value(&self.reply(&next, roll, unseen), me, unseen, true)
        })
    }

    /// The next player's turn after rolling `roll`, up to its end, played by a quick stand-in that
    /// knows only what is public. Everybody discards what they have most of, the robber move and
    /// builds are the race calculus' choices, and development cards are left alone.
    fn reply(&self, before: &State, roll: u8, unseen: &[u8; 5]) -> State {
        let who = before.cur;
        let mut s = *before;
        s.apply_forced(Action::Roll, roll);
        let most = |hand: &[u8; 5]| (0..5usize).max_by_key(|&r| (hand[r], 4 - r)).unwrap() as u8;
        while s.phase == Phase::Discard {
            let card = most(&s.p[s.cur as usize].res);
            s.apply(Action::Discard(card));
        }
        let mut legal = Vec::with_capacity(64);
        if s.phase == Phase::MoveRobber {
            s.legal(&mut legal);
            let (a, _) =
                best(legal.iter().copied(), |&a| self.over_steals(&s, a, |c| self.quick_value(c, who, unseen, false)))
                    .unwrap();
            let card = match a {
                Action::MoveRobber(_, victim) if victim != NONE => most(&s.p[victim as usize].res),
                _ => NONE,
            };
            s.apply_forced(a, card);
        }
        for _ in 0..self.params.lookahead_steps {
            if s.phase != Phase::Main || s.cur != who {
                break;
            }
            s.legal(&mut legal);
            let after = legal.iter().filter_map(|&a| {
                let worth = match a {
                    Action::BuildRoad(_) | Action::BuildSettlement(_) | Action::BuildCity(_) => true,
                    Action::MaritimeTrade(give, get) => useful_trade(&s, who, give, get),
                    _ => false,
                };
                worth.then(|| {
                    let mut c = s;
                    c.apply(a);
                    c
                })
            });
            match best(after, |c| self.quick_value(c, who, unseen, true)) {
                Some((c, v)) if exceeds(v, self.quick_value(&s, who, unseen, true)) => s = c,
                _ => break,
            }
        }
        s
    }

    // ---------------------------------------------------------------- setup

    /// How good vertex `v` looks for `who`: its pips, new resources and harbours.
    pub(crate) fn site_score(&self, s: &State, v: usize, who: u8) -> f32 {
        let pips = s.board.vertex_pips(v);
        let mut have = [0u32; 5];
        for u in (0..N_VERT).filter(|&u| s.vowner[u] == who) {
            let q = s.board.vertex_pips(u);
            for r in 0..5 {
                have[r] += q[r] as u32;
            }
        }
        let basket = &self.race(s.n).basket;
        let mut score = 0.0;
        for r in 0..5 {
            score += pips[r] as f32 * basket[r];
            if pips[r] > 0 && have[r] == 0 {
                score += 1.5;
            }
        }
        if s.board.vertex_port[v] != NONE {
            score += 0.8;
        }
        score
    }

    /// The next setup placement by looks alone.
    pub(crate) fn plain_placement(&self, s: &State) -> Action {
        let who = s.cur;
        if s.phase == Phase::SetupSettlement {
            let sites = (0..N_VERT).filter(|&v| s.distance_ok(v));
            return Action::BuildSettlement(best(sites, |&v| self.site_score(s, v, who)).unwrap().0 as u8);
        }
        // The road towards the best site next to its end.
        let t = topo();
        let v = s.last_settle as usize;
        let roads =
            (0..t.vertex_deg[v] as usize).map(|k| t.vertex_edges[v][k]).filter(|&e| s.eowner[e as usize] == NONE);
        let promise = |e: &u8| {
            let end = t.other_end(*e as usize, v);
            let beyond = (0..t.vertex_deg[end] as usize)
                .map(|k| t.vertex_vertices[end][k] as usize)
                .filter(|&x| s.distance_ok(x));
            beyond.map(|x| self.site_score(s, x, who)).fold(0.0, f32::max)
        };
        Action::BuildRoad(best(roads, promise).unwrap().0)
    }

    /// Plays the setup to its end by looks alone.
    fn finish_plainly(&self, s: &mut State) {
        while in_setup(s) {
            let a = self.plain_placement(s);
            s.apply(a);
        }
    }

    /// `me`'s chance after the setup in `s` is played out. Every settlement still to come goes
    /// where it is best for its owner if the rest is placed by looks alone.
    fn setup_value(&self, mut s: State, me: u8, unseen: &[u8; 5]) -> f32 {
        let mut legal = Vec::with_capacity(54);
        while in_setup(&s) {
            let who = s.cur;
            let a = if s.phase == Phase::SetupSettlement {
                s.legal(&mut legal);
                let after = |a: &Action| {
                    let mut c = s;
                    c.apply(*a);
                    self.finish_plainly(&mut c);
                    self.value(&c, who, unseen, false)
                };
                best(legal.iter().copied(), after).unwrap().0
            } else {
                self.plain_placement(&s)
            };
            s.apply(a);
        }
        self.value(&s, me, unseen, false)
    }

    /// The best-looking sites, and `also`, with the chance of winning after each.
    fn site_values(&self, obs: &Observation, legal: &[Action], also: Option<Action>) -> Vec<(Action, f32)> {
        let s = &obs.state;
        let score = |a: &Action| {
            if let Action::BuildSettlement(v) = a { self.site_score(s, *v as usize, obs.me) } else { f32::MIN }
        };
        let mut sites: Vec<(f32, Action)> = legal.iter().map(|a| (score(a), *a)).collect();
        sites.sort_by(|a, b| descending(a.0, b.0));
        let mut sites: Vec<Action> = sites.into_iter().map(|x| x.1).collect();
        let rest = sites.split_off(self.params.setup_candidates.clamp(1, sites.len()));
        sites.extend(rest.into_iter().filter(|&a| also == Some(a)));
        let with_best_road = |a: Action| {
            let mut c = *s;
            c.apply(a);
            let mut roads = Vec::with_capacity(3);
            c.legal(&mut roads);
            (a, best(roads, |&road| self.setup_value_after(&c, road, obs)).unwrap().1)
        };
        sites.into_iter().map(with_best_road).collect()
    }

    fn setup_value_after(&self, s: &State, a: Action, obs: &Observation) -> f32 {
        let mut c = *s;
        c.apply(a);
        self.setup_value(c, obs.me, &obs.unseen_dev)
    }

    // ---------------------------------------------------------------- trades

    /// Our chance now, and what accepting the offer on the table is worth to us. We must hold
    /// what it asks for.
    fn gain_of_offer(&self, obs: &Observation) -> (f32, f32) {
        let s = &obs.state;
        let (me, proposer) = (obs.me as usize, s.turn_player as usize);
        let o = s.offer;
        let mut before = *s;
        before.phase = Phase::Main;
        before.cur = s.turn_player;
        for r in 0..5 {
            // They must hold what they offer, whatever we had estimated.
            before.p[proposer].res[r] = before.p[proposer].res[r].max(o.give[r]);
        }
        let p0 = self.chances(&before, obs.me, &obs.unseen_dev, false);
        if !s.p[me].has(&o.get) {
            return (p0[me], 0.0);
        }
        let mut after = before;
        for r in 0..5 {
            after.p[proposer].res[r] = after.p[proposer].res[r] + o.get[r] - o.give[r];
            after.p[me].res[r] = after.p[me].res[r] + o.give[r] - o.get[r];
        }
        let p1 = self.chances(&after, obs.me, &obs.unseen_dev, false);
        let (mine, theirs) = (p1[me] - p0[me], p1[proposer] - p0[proposer]);
        (p0[me], mine + self.params.trade.partner_share * theirs - self.params.trade.accept_margin)
    }

    /// The value of trading with one of those who accepted, or of withdrawing the offer.
    fn partner_value(&self, obs: &Observation, a: Action) -> f32 {
        let mut c = obs.state;
        c.apply(a);
        let margin = if a == Action::Cancel { self.params.trade.offer_margin * 0.5 } else { 0.0 };
        self.value(&c, obs.me, &obs.unseen_dev, false) + margin
    }

    /// The value of the own turn if at most one more thing is bought.
    fn value_with_one_build(&self, s: &State, me: u8, unseen: &[u8; 5]) -> f32 {
        let mut value = self.value(s, me, unseen, true);
        let mut legal = Vec::with_capacity(64);
        s.legal(&mut legal);
        for &a in &legal {
            match a {
                Action::BuildCity(_) | Action::BuildSettlement(_) => {
                    let mut c = *s;
                    c.apply(a);
                    value = value.max(self.value(&c, me, unseen, true));
                }
                Action::BuyDev => {
                    value = value.max(self.over_draws(s, unseen, |c, rest| self.value(c, me, rest, true)))
                }
                _ => {}
            }
        }
        value
    }

    /// An offer worth making now, if there is one.
    fn offer(&mut self, obs: &Observation) -> Option<Offer> {
        let prm = self.params.trade.clone();
        let s = &obs.state;
        let me = obs.me;
        let unseen = &obs.unseen_dev;
        if s.proposals >= prm.offers.min(s.rules.max_proposals) {
            return None;
        }
        if self.offers_turn != s.turns {
            self.offered.clear();
            self.offers_turn = s.turns;
        }
        let key = position_key(s, me as usize..me as usize + 1) ^ (s.proposals as u64) << 56;
        if key == self.no_offer_key {
            return None;
        }
        // The swaps of one card that would help most, by what one more card of each is worth.
        let now = self.value(s, me, unseen, true);
        let worth: [f32; 5] = std::array::from_fn(|r| {
            let mut c = *s;
            c.p[me as usize].res[r] += 1;
            self.value(&c, me, unseen, true) - now
        });
        let hand = s.p[me as usize].res;
        let mut swaps: Vec<(f32, usize, usize)> = Vec::new();
        for give in (0..5).filter(|&r| hand[r] > 0) {
            swaps.extend(
                (0..5)
                    .filter(|&get| get != give && exceeds(worth[get], worth[give]))
                    .map(|get| (worth[get] - worth[give], give, get)),
            );
        }
        swaps.sort_by(|a, b| descending(a.0, b.0));
        swaps.truncate(4);

        let base = self.value_with_one_build(s, me, unseen);
        let mut found: Option<(f32, Offer)> = None;
        for &(_, give, get) in &swaps {
            let most = prm.max_cards.clamp(1, 3);
            let amounts = (1..=most.min(hand[give]))
                .flat_map(|a| (1..=most).map(move |b| (a, b)))
                .filter(|&(a, b)| a == 1 || b == 1);
            for (n_give, n_get) in amounts {
                let mut o = Offer::default();
                o.give[give] = n_give;
                o.get[get] = n_get;
                if self.offered.contains(&o) || !s.offer_ok(&o) {
                    continue;
                }
                let mut after = *s;
                after.p[me as usize].res[give] -= n_give;
                after.p[me as usize].res[get] += n_get;
                let gain = self.value_with_one_build(&after, me, unseen) - base;
                if !exceeds(gain, prm.offer_margin) {
                    continue;
                }
                // Who seems to hold the cards, and would they gain too?
                let holders = (0..s.n).filter(|&j| j != me && obs.belief[j as usize][get] + 0.25 >= n_get as f32);
                let chance = holders.map(|j| self.acceptance(obs, &o, j)).fold(0.0, f32::max);
                let w = prm.acceptance_weight.clamp(0.0, 1.0);
                let score = gain * (w * chance + (1.0 - w));
                if found.is_none_or(|(b, _)| exceeds(score, b)) {
                    found = Some((score, o));
                }
            }
        }
        match found {
            Some((score, o)) if exceeds(score, prm.offer_margin * 0.5) => {
                self.offered.push(o);
                Some(o)
            }
            _ => {
                self.no_offer_key = key;
                None
            }
        }
    }

    /// How likely seat `j` is to accept `o`, from what it would gain in its own eyes.
    fn acceptance(&self, obs: &Observation, o: &Offer, j: u8) -> f32 {
        let (me, them) = (obs.me as usize, j as usize);
        let mut before = obs.state;
        for r in 0..5 {
            before.p[them].res[r] = before.p[them].res[r].max(o.get[r]);
        }
        let mut after = before;
        for r in 0..5 {
            after.p[me].res[r] = after.p[me].res[r] - o.give[r] + o.get[r];
            after.p[them].res[r] = after.p[them].res[r] - o.get[r] + o.give[r];
        }
        let gain = self.value(&after, j, &obs.unseen_dev, false) - self.value(&before, j, &obs.unseen_dev, false);
        1.0 / (1.0 + expf(-(gain - self.params.trade.partner_margin) * 400.0))
    }

    // ----------------------------------------------------------------

    /// Before the roll: a knight, if the robber costs us enough and moving it now helps.
    fn wants_knight(&self, obs: &Observation) -> bool {
        let s = &obs.state;
        let me = obs.me;
        let robbed: f32 = topo().hex_vertices[s.robber as usize]
            .iter()
            .filter(|&&v| s.vowner[v as usize] == me)
            .map(|&v| s.board.hex_pips[s.robber as usize] as f32 * s.vlevel[v as usize] as f32)
            .sum();
        let wins_army = s.p[me as usize].knights() + 1 >= 3 && s.la_owner != me;
        if robbed < self.params.knight_pips && !(wins_army && robbed > 0.0) {
            return false;
        }
        let mut c = *s;
        c.apply(Action::PlayKnight);
        exceeds(self.best_robber(&c, me, &obs.unseen_dev, false).1, self.value(s, me, &obs.unseen_dev, false))
    }
}

/// Ways out of 36 to roll `sum`.
fn pips_of_sum(sum: u8) -> u8 {
    6 - sum.abs_diff(7)
}

impl Agent for Apex {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn new_game(&mut self, _seat: u8, _seed: u64) {
        self.plan.clear();
        self.offered.clear();
        self.offers_turn = u16::MAX;
        self.no_offer_key = 0;
    }

    fn act(&mut self, obs: &Observation, legal: &[Action]) -> Action {
        let s = &obs.state;
        match s.phase {
            Phase::SetupSettlement => best(self.site_values(obs, legal, None), |x| x.1).unwrap().0.0,
            Phase::SetupRoad => best(legal.iter().copied(), |&a| self.setup_value_after(s, a, obs)).unwrap().0,
            Phase::PreRoll if legal.contains(&Action::PlayKnight) && self.wants_knight(obs) => Action::PlayKnight,
            Phase::PreRoll => Action::Roll,
            Phase::Main => self.offer(obs).map_or_else(|| self.turn(obs), Action::Propose),
            Phase::Discard | Phase::RoadBuilding => self.best_move(s, obs.me, &obs.unseen_dev, false),
            Phase::MoveRobber => self.best_robber(s, obs.me, &obs.unseen_dev, false).0.unwrap_or(legal[0]),
            Phase::TradeRespond => {
                Action::Respond(legal.contains(&Action::Respond(true)) && self.gain_of_offer(obs).1 > 0.0)
            }
            // Withdrawing comes first in the list, and stands unless a partner is better.
            Phase::TradeChoose => best(legal.iter().copied(), |&a| self.partner_value(obs, a)).unwrap().0,
            Phase::GameOver => legal[0],
        }
    }
}
