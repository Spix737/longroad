//! The rules. [`State`] is plain data without pointers, so copying one is a small memcpy and
//! search can copy positions freely.
//!
//! Chance (dice, the development deck, stolen cards) comes from random streams inside the
//! state, or from the caller through [`State::apply_forced`]. Agents never see those streams:
//! they get an [`super::Observation`], in which everything hidden has been dealt anew.

use super::action::{Action, Offer};
use super::board::*;
use super::dice::DiceDeck;
use super::rng::Rng;
use super::topology::*;
use serde::{Deserialize, Serialize};

pub const KNIGHT: usize = 0;
/// The victory point card.
pub const VPCARD: usize = 1;
pub const ROADB: usize = 2;
pub const YOP: usize = 3;
pub const MONO: usize = 4;
pub const DEV_NAMES: [&str; 5] = ["knight", "victory point", "road building", "year of plenty", "monopoly"];
/// Development cards of each type in a full deck of 25.
pub const DEV_COUNTS: [u8; 5] = [14, 5, 2, 2, 2];
/// Cards of each resource in the game.
pub const BANK_START: u8 = 19;

pub const COST_ROAD: [u8; 5] = [1, 1, 0, 0, 0];
pub const COST_SETTLE: [u8; 5] = [1, 1, 1, 1, 0];
pub const COST_CITY: [u8; 5] = [0, 0, 0, 2, 3];
pub const COST_DEV: [u8; 5] = [0, 0, 1, 1, 1];

/// What differs between ways of playing the game.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Rules {
    pub vp_to_win: u8,
    /// A seven halves hands of more than this many cards.
    pub discard_limit: u8,
    /// The robber may not go to a hex that touches a player with this many public points or
    /// fewer, unless no other hex is left. 0 turns the rule off.
    pub friendly_vp: u8,
    /// Rolls come from a [`DiceDeck`] instead of two dice.
    pub balanced_dice: bool,
    /// The game is a draw after this many turns.
    pub max_turns: u16,
    /// Trades a player may offer to the others in one turn.
    pub max_proposals: u8,
}

impl Rules {
    /// The board game's own rules: 10 points, for 2 to 4 players.
    pub const CLASSIC: Rules = Rules {
        vp_to_win: 10,
        discard_limit: 7,
        friendly_vp: 0,
        balanced_dice: false,
        max_turns: 600,
        max_proposals: 3,
    };
    /// 1v1 as online tables play it: 15 points, discards above 9 cards, a friendly robber and
    /// balanced dice. With only one other player, nobody would accept a good trade, so there are
    /// no offers.
    pub const DUEL: Rules = Rules {
        vp_to_win: 15,
        discard_limit: 9,
        friendly_vp: 2,
        balanced_dice: true,
        max_turns: 600,
        max_proposals: 0,
    };

    pub fn parse(name: &str) -> Result<Rules, String> {
        match name {
            "classic" => Ok(Rules::CLASSIC),
            "duel" => Ok(Rules::DUEL),
            _ => Err(format!("unknown rules {name:?}: use classic or duel")),
        }
    }
}

impl Default for Rules {
    fn default() -> Self {
        Rules::CLASSIC
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    SetupSettlement,
    SetupRoad,
    /// The turn has begun, the dice have not been rolled.
    PreRoll,
    Main,
    Discard,
    MoveRobber,
    /// Placing the free roads of a road building card.
    RoadBuilding,
    TradeRespond,
    TradeChoose,
    GameOver,
}

impl Phase {
    pub fn name(self) -> &'static str {
        match self {
            Phase::SetupSettlement => "setup settlement",
            Phase::SetupRoad => "setup road",
            Phase::PreRoll => "before the roll",
            Phase::Main => "main",
            Phase::Discard => "discard",
            Phase::MoveRobber => "robber",
            Phase::RoadBuilding => "road building",
            Phase::TradeRespond => "trade answers",
            Phase::TradeChoose => "trade choice",
            Phase::GameOver => "over",
        }
    }

    pub fn parse(name: &str) -> Result<Phase, String> {
        const ALL: [Phase; 10] = [
            Phase::SetupSettlement,
            Phase::SetupRoad,
            Phase::PreRoll,
            Phase::Main,
            Phase::Discard,
            Phase::MoveRobber,
            Phase::RoadBuilding,
            Phase::TradeRespond,
            Phase::TradeChoose,
            Phase::GameOver,
        ];
        ALL.into_iter().find(|p| p.name() == name).ok_or_else(|| {
            format!("unknown phase {name:?}: there are {}", ALL.map(|p| format!("{:?}", p.name())).join(", "))
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Player {
    pub res: [u8; 5],
    /// Unplayed development cards, those bought this turn included.
    pub dev: [u8; 5],
    /// Development cards bought this turn, which cannot be played yet.
    pub dev_new: [u8; 5],
    /// Development cards played so far.
    pub played: [u8; 5],
    pub roads_left: u8,
    pub settles_left: u8,
    pub cities_left: u8,
    /// Length of the player's longest road.
    pub road_len: u8,
    /// Bit r: the 2:1 harbour of resource r. Bit 5: a 3:1 harbour.
    pub ports: u8,
}

impl Default for Player {
    fn default() -> Self {
        Player {
            res: [0; 5],
            dev: [0; 5],
            dev_new: [0; 5],
            played: [0; 5],
            roads_left: 15,
            settles_left: 5,
            cities_left: 4,
            road_len: 0,
            ports: 0,
        }
    }
}

impl Player {
    /// Resource cards in hand.
    #[inline]
    pub fn n_res(&self) -> u32 {
        self.res.iter().map(|&x| x as u32).sum()
    }
    /// Unplayed development cards.
    #[inline]
    pub fn n_dev(&self) -> u32 {
        self.dev.iter().map(|&x| x as u32).sum()
    }
    /// Knights played.
    #[inline]
    pub fn knights(&self) -> u8 {
        self.played[KNIGHT]
    }
    #[inline]
    pub fn has(&self, cost: &[u8; 5]) -> bool {
        (0..5).all(|r| self.res[r] >= cost[r])
    }
    /// Cards of resource `r` the bank takes for one other card.
    #[inline]
    pub fn rate(&self, r: usize) -> u8 {
        if self.ports & (1 << r) != 0 {
            2
        } else if self.ports & (1 << GENERIC_PORT) != 0 {
            3
        } else {
            4
        }
    }
    /// Development cards of type `d` that may be played this turn.
    #[inline]
    pub fn playable(&self, d: usize) -> u8 {
        self.dev[d] - self.dev_new[d]
    }
    pub fn n_settlements(&self) -> u8 {
        5 - self.settles_left
    }
    pub fn n_cities(&self) -> u8 {
        4 - self.cities_left
    }
}

/// A position, with everything in it: hidden cards, the order of the development deck and the
/// random streams of the dice and of steals.
#[derive(Clone, Copy, Debug)]
pub struct State {
    pub board: Board,
    pub rules: Rules,
    /// Number of players, 2 to 4.
    pub n: u8,
    /// Owner of the building on each vertex, or [`NONE`].
    pub vowner: [u8; N_VERT],
    /// 0 empty, 1 settlement, 2 city.
    pub vlevel: [u8; N_VERT],
    /// Owner of the road on each edge, or [`NONE`].
    pub eowner: [u8; N_EDGE],
    pub robber: u8,
    pub p: [Player; 4],
    pub bank: [u8; 5],
    /// The next card is `deck[deck_len - 1]`.
    pub deck: [u8; 25],
    pub deck_len: u8,
    pub phase: Phase,
    /// The seat that must decide now. Not always the seat whose turn it is: others discard and
    /// answer offers.
    pub cur: u8,
    pub turn_player: u8,
    /// Setup placements done so far, 0 to 2n.
    pub setup_idx: u8,
    pub last_settle: u8,
    pub has_rolled: bool,
    /// A development card has been played this turn.
    pub dev_played: bool,
    /// Roads still to place for a road building card.
    pub free_roads: u8,
    /// Cards each seat still has to discard.
    pub discard: [u8; 4],
    /// Holder of the longest road, or [`NONE`].
    pub lr_owner: u8,
    /// Holder of the largest army, or [`NONE`].
    pub la_owner: u8,
    /// Turns finished.
    pub turns: u16,
    /// The offer on the table, and the seats that accepted it as a bit mask.
    pub offer: Offer,
    pub accepted: u8,
    /// Offers made this turn.
    pub proposals: u8,
    /// The winner, or [`NONE`].
    pub winner: u8,
    pub dice_rng: Rng,
    pub steal_rng: Rng,
    pub last_roll: u8,
    /// Rolls made so far.
    pub rolls: u32,
    pub dice_deck: DiceDeck,
}

/// What chance decided in one move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    /// Sum of the dice, or 0.
    pub roll: u8,
    /// Development card drawn, or [`NONE`].
    pub dev_card: u8,
    /// Resource stolen, or [`NONE`].
    pub stolen: u8,
}

impl Default for Outcome {
    fn default() -> Self {
        Outcome { roll: 0, dev_card: NONE, stolen: NONE }
    }
}

impl State {
    /// The start of game `seed`. Board, dice, development deck and steals depend only on the
    /// arguments, so the same seed is the same game whoever plays it.
    pub fn new(seed: u64, kind: BoardKind, n: u8, rules: Rules) -> State {
        State::with_board(Board::generate(seed, kind), seed, n, rules)
    }

    /// [`State::new`] on a given board.
    ///
    /// # Panics
    /// If `n` is not 2, 3 or 4.
    pub fn with_board(board: Board, seed: u64, n: u8, rules: Rules) -> State {
        assert!((2..=4).contains(&n), "2 to 4 players");
        let mut deck = [0u8; 25];
        let mut i = 0;
        for d in 0..5 {
            for _ in 0..DEV_COUNTS[d] {
                deck[i] = d as u8;
                i += 1;
            }
        }
        Rng::derive(seed, 3).shuffle(&mut deck);
        State {
            board,
            rules,
            n,
            vowner: [NONE; N_VERT],
            vlevel: [0; N_VERT],
            eowner: [NONE; N_EDGE],
            robber: board.desert,
            p: [Player::default(); 4],
            bank: [BANK_START; 5],
            deck,
            deck_len: 25,
            phase: Phase::SetupSettlement,
            cur: 0,
            turn_player: 0,
            setup_idx: 0,
            last_settle: NONE,
            has_rolled: false,
            dev_played: false,
            free_roads: 0,
            discard: [0; 4],
            lr_owner: NONE,
            la_owner: NONE,
            turns: 0,
            offer: Offer::default(),
            accepted: 0,
            proposals: 0,
            winner: NONE,
            dice_rng: Rng::derive(seed, 1),
            steal_rng: Rng::derive(seed, 2),
            last_roll: 0,
            rolls: 0,
            dice_deck: DiceDeck { on: rules.balanced_dice, ..DiceDeck::default() },
        }
    }

    // ---------------------------------------------------------------- queries

    #[inline]
    pub fn is_over(&self) -> bool {
        self.phase == Phase::GameOver
    }

    /// Points everybody can see: buildings, longest road, largest army.
    pub fn public_vp(&self, i: usize) -> u8 {
        let p = &self.p[i];
        let mut vp = p.n_settlements() + 2 * p.n_cities();
        if self.lr_owner as usize == i {
            vp += 2;
        }
        if self.la_owner as usize == i {
            vp += 2;
        }
        vp
    }

    /// Public points and victory point cards.
    pub fn actual_vp(&self, i: usize) -> u8 {
        self.public_vp(i) + self.p[i].dev[VPCARD]
    }

    /// The friendly robber keeps the robber off hex `h`.
    pub fn friendly_blocked(&self, h: usize) -> bool {
        if self.rules.friendly_vp == 0 {
            return false;
        }
        topo().hex_vertices[h].iter().any(|&v| {
            let o = self.vowner[v as usize];
            o != NONE && self.public_vp(o as usize) <= self.rules.friendly_vp
        })
    }

    /// The seat that makes setup placement `idx`: once around the table and back.
    pub(crate) fn setup_player(&self, idx: u8) -> u8 {
        if idx < self.n { idx } else { 2 * self.n - 1 - idx }
    }

    /// The vertex is empty and so are its neighbours.
    #[inline]
    pub fn distance_ok(&self, v: usize) -> bool {
        if self.vowner[v] != NONE {
            return false;
        }
        let t = topo();
        (0..t.vertex_deg[v] as usize).all(|k| self.vowner[t.vertex_vertices[v][k] as usize] == NONE)
    }

    #[inline]
    pub(crate) fn touches_own_road(&self, v: usize, pl: u8) -> bool {
        let t = topo();
        (0..t.vertex_deg[v] as usize).any(|k| self.eowner[t.vertex_edges[v][k] as usize] == pl)
    }

    /// Vertices where `pl` could build a settlement now if they could pay for it.
    pub fn settlement_spots(&self, pl: u8, out: &mut Vec<u8>) {
        for v in 0..N_VERT {
            if self.distance_ok(v) && self.touches_own_road(v, pl) {
                out.push(v as u8);
            }
        }
    }

    /// `pl` could build a road on edge `e` now if they could pay for it.
    #[inline]
    pub fn road_ok(&self, e: usize, pl: u8) -> bool {
        if self.eowner[e] != NONE {
            return false;
        }
        topo().edge_vertices[e].iter().any(|&v| {
            let o = self.vowner[v as usize];
            o == pl || (o == NONE && self.touches_own_road(v as usize, pl))
        })
    }

    /// Edges where `pl` could build a road now if they could pay for it.
    pub fn road_spots(&self, pl: u8, out: &mut Vec<u8>) {
        for e in 0..N_EDGE {
            if self.road_ok(e, pl) {
                out.push(e as u8);
            }
        }
    }

    /// Seats `me` could steal from at `hex`, padded with [`NONE`].
    pub fn victims(&self, hex: usize, me: u8) -> [u8; 3] {
        let mut out = [NONE; 3];
        let mut k = 0;
        for &v in topo().hex_vertices[hex].iter() {
            let o = self.vowner[v as usize];
            if o != NONE && o != me && self.p[o as usize].n_res() > 0 && !out.contains(&o) {
                out[k] = o;
                k += 1;
            }
        }
        out
    }

    // ---------------------------------------------------------------- legal moves

    /// Lists the moves of the seat to decide, always in the same order. Offers to other players
    /// are not listed: ask [`State::offer_ok`].
    pub fn legal(&self, out: &mut Vec<Action>) {
        out.clear();
        let me = self.cur;
        let pl = &self.p[me as usize];
        let t = topo();
        match self.phase {
            Phase::GameOver => {}
            Phase::SetupSettlement => {
                for v in 0..N_VERT {
                    if self.distance_ok(v) {
                        out.push(Action::BuildSettlement(v as u8));
                    }
                }
            }
            Phase::SetupRoad => {
                let v = self.last_settle as usize;
                for k in 0..t.vertex_deg[v] as usize {
                    let e = t.vertex_edges[v][k];
                    if self.eowner[e as usize] == NONE {
                        out.push(Action::BuildRoad(e));
                    }
                }
            }
            Phase::Discard => {
                for r in 0..5 {
                    if pl.res[r] > 0 {
                        out.push(Action::Discard(r as u8));
                    }
                }
            }
            Phase::MoveRobber => {
                let elsewhere = |h: &usize| *h != self.robber as usize;
                let friendly = (0..N_HEX).filter(elsewhere).any(|h| !self.friendly_blocked(h));
                for h in (0..N_HEX).filter(elsewhere) {
                    if friendly && self.friendly_blocked(h) {
                        continue;
                    }
                    let victims = self.victims(h, me);
                    if victims[0] == NONE {
                        out.push(Action::MoveRobber(h as u8, NONE));
                    } else {
                        out.extend(victims.iter().filter(|&&v| v != NONE).map(|&v| Action::MoveRobber(h as u8, v)));
                    }
                }
            }
            Phase::RoadBuilding => self.legal_roads(me, out),
            Phase::TradeRespond => {
                out.push(Action::Respond(false));
                if pl.has(&self.offer.get) {
                    out.push(Action::Respond(true));
                }
            }
            Phase::TradeChoose => {
                out.push(Action::Cancel);
                out.extend((0..self.n).filter(|j| self.accepted & (1 << j) != 0).map(Action::Confirm));
            }
            Phase::PreRoll => {
                self.legal_dev_plays(out);
                out.push(Action::Roll);
            }
            Phase::Main => {
                self.legal_dev_plays(out);
                out.push(Action::EndTurn);
                if pl.roads_left > 0 && pl.has(&COST_ROAD) {
                    self.legal_roads(me, out);
                }
                if pl.settles_left > 0 && pl.has(&COST_SETTLE) {
                    for v in 0..N_VERT {
                        if self.distance_ok(v) && self.touches_own_road(v, me) {
                            out.push(Action::BuildSettlement(v as u8));
                        }
                    }
                }
                if pl.cities_left > 0 && pl.has(&COST_CITY) {
                    for v in 0..N_VERT {
                        if self.vowner[v] == me && self.vlevel[v] == 1 {
                            out.push(Action::BuildCity(v as u8));
                        }
                    }
                }
                if self.deck_len > 0 && pl.has(&COST_DEV) {
                    out.push(Action::BuyDev);
                }
                for r in 0..5 {
                    if pl.res[r] >= pl.rate(r) {
                        for s in 0..5 {
                            if s != r && self.bank[s] > 0 {
                                out.push(Action::MaritimeTrade(r as u8, s as u8));
                            }
                        }
                    }
                }
            }
        }
    }

    fn legal_roads(&self, me: u8, out: &mut Vec<Action>) {
        for e in 0..N_EDGE {
            if self.road_ok(e, me) {
                out.push(Action::BuildRoad(e as u8));
            }
        }
    }

    fn legal_dev_plays(&self, out: &mut Vec<Action>) {
        if self.dev_played {
            return;
        }
        let me = self.cur;
        let pl = &self.p[me as usize];
        if pl.playable(KNIGHT) > 0 {
            out.push(Action::PlayKnight);
        }
        if pl.playable(ROADB) > 0 && pl.roads_left > 0 && (0..N_EDGE).any(|e| self.road_ok(e, me)) {
            out.push(Action::PlayRoadBuilding);
        }
        if pl.playable(MONO) > 0 {
            out.extend((0..5).map(Action::PlayMonopoly));
        }
        if pl.playable(YOP) > 0 {
            let first = out.len();
            for a in 0..5u8 {
                for b in a..5u8 {
                    let enough = if a == b {
                        self.bank[a as usize] >= 2
                    } else {
                        self.bank[a as usize] >= 1 && self.bank[b as usize] >= 1
                    };
                    if enough {
                        out.push(Action::PlayYearOfPlenty(a, b));
                    }
                }
            }
            // One card alone only when the bank holds nothing else.
            if out.len() == first {
                out.extend((0..5u8).filter(|&a| self.bank[a as usize] == 1).map(|a| Action::PlayYearOfPlenty(a, NONE)));
            }
        }
    }

    /// Every move that has a number ([`Action::index`]): the legal ones, and the possible offers of
    /// one card for another.
    pub fn choices(&self, out: &mut Vec<Action>) {
        self.legal(out);
        if self.phase != Phase::Main || self.proposals >= self.rules.max_proposals {
            return;
        }
        let hand = &self.p[self.cur as usize].res;
        for give in (0..5).filter(|&r| hand[r] > 0) {
            for get in (0..5).filter(|&r| r != give) {
                let mut o = Offer::default();
                (o.give[give], o.get[get]) = (1, 1);
                out.push(Action::Propose(o));
            }
        }
    }

    /// The seat to decide has a choice: more than one of these legal moves, or an offer to make.
    pub fn has_choice(&self, legal: &[Action]) -> bool {
        legal.len() > 1 || (self.phase == Phase::Main && self.proposals < self.rules.max_proposals)
    }

    /// The player whose turn it is may offer this trade now. An offer must give and ask for at
    /// least one card, and not the same resource on both sides.
    pub fn offer_ok(&self, o: &Offer) -> bool {
        if self.phase != Phase::Main || self.proposals >= self.rules.max_proposals {
            return false;
        }
        o.give.iter().any(|&x| x > 0)
            && o.get.iter().any(|&x| x > 0)
            && self.p[self.cur as usize].has(&o.give)
            && (0..5).all(|r| o.give[r] == 0 || o.get[r] == 0)
    }

    pub fn is_legal(&self, a: &Action) -> bool {
        if let Action::Propose(o) = a {
            return self.offer_ok(o);
        }
        let mut v = Vec::with_capacity(64);
        self.legal(&mut v);
        v.contains(a)
    }

    // ---------------------------------------------------------------- transitions

    /// Plays a move, which must be legal. Chance comes from the state's own streams.
    #[inline]
    pub fn apply(&mut self, a: Action) -> Outcome {
        self.apply_forced(a, NONE)
    }

    #[inline]
    fn pay(&mut self, i: usize, cost: &[u8; 5]) {
        for r in 0..5 {
            self.p[i].res[r] -= cost[r];
            self.bank[r] += cost[r];
        }
    }

    /// Plays a move, which must be legal, with `chance` as the outcome of its chance event: the
    /// sum of the dice, the development card drawn or the resource stolen. [`NONE`] draws it.
    pub fn apply_forced(&mut self, a: Action, chance: u8) -> Outcome {
        let me = self.cur as usize;
        let mut out = Outcome::default();
        match a {
            Action::BuildSettlement(v) => {
                if self.phase == Phase::SetupSettlement {
                    self.place_settlement(me, v as usize);
                    if self.setup_idx >= self.n {
                        self.pay_second_settlement(me, v as usize);
                    }
                    self.last_settle = v;
                    self.phase = Phase::SetupRoad;
                } else {
                    self.pay(me, &COST_SETTLE);
                    self.place_settlement(me, v as usize);
                }
            }
            Action::BuildRoad(e) => match self.phase {
                Phase::SetupRoad => {
                    self.place_road(me, e as usize);
                    self.setup_idx += 1;
                    if self.setup_idx == 2 * self.n {
                        self.phase = Phase::PreRoll;
                        self.cur = 0;
                    } else {
                        self.phase = Phase::SetupSettlement;
                        self.cur = self.setup_player(self.setup_idx);
                    }
                    self.turn_player = self.cur;
                }
                Phase::RoadBuilding => {
                    self.place_road(me, e as usize);
                    self.free_roads -= 1;
                    if self.free_roads == 0
                        || self.p[me].roads_left == 0
                        || !(0..N_EDGE).any(|x| self.road_ok(x, me as u8))
                    {
                        self.free_roads = 0;
                        self.phase = self.phase_of_turn();
                    }
                }
                _ => {
                    self.pay(me, &COST_ROAD);
                    self.place_road(me, e as usize);
                }
            },
            Action::BuildCity(v) => {
                self.pay(me, &COST_CITY);
                self.vlevel[v as usize] = 2;
                self.p[me].cities_left -= 1;
                self.p[me].settles_left += 1;
            }
            Action::BuyDev => {
                self.pay(me, &COST_DEV);
                let last = self.deck_len as usize - 1;
                if chance != NONE
                    && let Some(k) = (0..=last).rev().find(|&k| self.deck[k] == chance)
                {
                    self.deck.swap(k, last);
                }
                let card = if chance != NONE { chance } else { self.deck[last] };
                self.deck_len -= 1;
                self.p[me].dev[card as usize] += 1;
                self.p[me].dev_new[card as usize] += 1;
                out.dev_card = card;
            }
            Action::Roll => {
                out.roll = self.roll(me as u8, chance);
                self.last_roll = out.roll;
                self.rolls += 1;
                self.has_rolled = true;
                if out.roll == 7 {
                    self.seven();
                } else {
                    self.produce(out.roll);
                    self.phase = Phase::Main;
                }
            }
            Action::Discard(r) => {
                self.p[me].res[r as usize] -= 1;
                self.bank[r as usize] += 1;
                self.discard[me] -= 1;
                if self.discard[me] == 0 {
                    // The next seat in turn order that still has to discard, or on to the robber.
                    let next = (1..self.n)
                        .map(|k| (me as u8 + k) % self.n)
                        .take_while(|&i| i != self.turn_player)
                        .find(|&i| self.discard[i as usize] > 0);
                    self.cur = next.unwrap_or(self.turn_player);
                    if next.is_none() {
                        self.phase = Phase::MoveRobber;
                    }
                }
            }
            Action::MoveRobber(h, victim) => {
                self.robber = h;
                if victim != NONE {
                    out.stolen = self.steal(me, victim as usize, chance);
                }
                self.phase = self.phase_of_turn();
            }
            Action::PlayKnight => {
                self.play_dev(me, KNIGHT);
                let k = self.p[me].knights();
                if k >= 3
                    && (self.la_owner == NONE
                        || (self.la_owner as usize != me && k > self.p[self.la_owner as usize].knights()))
                {
                    self.la_owner = me as u8;
                }
                self.phase = Phase::MoveRobber;
            }
            Action::PlayRoadBuilding => {
                self.play_dev(me, ROADB);
                self.free_roads = 2.min(self.p[me].roads_left);
                self.phase = Phase::RoadBuilding;
            }
            Action::PlayYearOfPlenty(a, b) => {
                self.play_dev(me, YOP);
                for r in [a, b] {
                    if r != NONE && self.bank[r as usize] > 0 {
                        self.bank[r as usize] -= 1;
                        self.p[me].res[r as usize] += 1;
                    }
                }
            }
            Action::PlayMonopoly(r) => {
                self.play_dev(me, MONO);
                let r = r as usize;
                for j in (0..self.n as usize).filter(|&j| j != me) {
                    self.p[me].res[r] += std::mem::take(&mut self.p[j].res[r]);
                }
            }
            Action::MaritimeTrade(g, r) => {
                let rate = self.p[me].rate(g as usize);
                self.p[me].res[g as usize] -= rate;
                self.bank[g as usize] += rate;
                self.p[me].res[r as usize] += 1;
                self.bank[r as usize] -= 1;
            }
            Action::Propose(o) => {
                self.proposals += 1;
                self.offer = o;
                self.accepted = 0;
                self.phase = Phase::TradeRespond;
                self.cur = (self.turn_player + 1) % self.n;
            }
            Action::Respond(yes) => {
                if yes {
                    self.accepted |= 1 << me;
                }
                self.cur = (me as u8 + 1) % self.n;
                if self.cur == self.turn_player {
                    self.phase = if self.accepted != 0 { Phase::TradeChoose } else { Phase::Main };
                }
            }
            Action::Confirm(j) => {
                let o = self.offer;
                for r in 0..5 {
                    self.p[me].res[r] = self.p[me].res[r] - o.give[r] + o.get[r];
                    self.p[j as usize].res[r] = self.p[j as usize].res[r] + o.give[r] - o.get[r];
                }
                self.accepted = 0;
                self.phase = Phase::Main;
            }
            Action::Cancel => {
                self.accepted = 0;
                self.phase = Phase::Main;
            }
            Action::EndTurn => {
                self.p[me].dev_new = [0; 5];
                self.dev_played = false;
                self.has_rolled = false;
                self.proposals = 0;
                self.turns += 1;
                self.turn_player = (self.turn_player + 1) % self.n;
                self.cur = self.turn_player;
                self.phase = Phase::PreRoll;
                if self.turns >= self.rules.max_turns {
                    self.phase = Phase::GameOver;
                    return out;
                }
            }
        }
        self.check_win();
        out
    }

    /// Where a turn goes on after the robber or free roads, which may come before the roll.
    fn phase_of_turn(&self) -> Phase {
        if self.has_rolled { Phase::Main } else { Phase::PreRoll }
    }

    fn pay_second_settlement(&mut self, me: usize, v: usize) {
        for &h in topo().vertex_hexes[v].iter().filter(|&&h| h != NONE) {
            let r = self.board.hex_res[h as usize];
            if r != DESERT && self.bank[r as usize] > 0 {
                self.p[me].res[r as usize] += 1;
                self.bank[r as usize] -= 1;
            }
        }
    }

    fn roll(&mut self, me: u8, chance: u8) -> u8 {
        if self.dice_deck.on {
            if chance != NONE {
                self.dice_deck.record(chance, me);
                return chance;
            }
            return self.dice_deck.draw(&mut self.dice_rng, me, self.n);
        }
        if chance != NONE { chance } else { self.dice_rng.dice() }
    }

    /// Sets what everybody has to discard and who starts.
    fn seven(&mut self) {
        self.phase = Phase::MoveRobber;
        for k in (0..self.n).rev() {
            let i = (self.turn_player + k) % self.n;
            let cards = self.p[i as usize].n_res();
            let over = cards > self.rules.discard_limit as u32;
            self.discard[i as usize] = if over { (cards / 2) as u8 } else { 0 };
            if over {
                self.phase = Phase::Discard;
                self.cur = i;
            }
        }
    }

    fn play_dev(&mut self, me: usize, d: usize) {
        self.p[me].dev[d] -= 1;
        self.p[me].played[d] += 1;
        self.dev_played = true;
    }

    fn steal(&mut self, me: usize, victim: usize, chance: u8) -> u8 {
        let total = self.p[victim].n_res();
        if total == 0 {
            return NONE;
        }
        let r = if chance != NONE && self.p[victim].res[chance as usize] > 0 {
            chance as usize
        } else {
            let mut k = self.steal_rng.below(total) as i32;
            let mut r = 0;
            for x in 0..5 {
                k -= self.p[victim].res[x] as i32;
                if k < 0 {
                    r = x;
                    break;
                }
            }
            r
        };
        self.p[victim].res[r] -= 1;
        self.p[me].res[r] += 1;
        r as u8
    }

    /// A player wins only in their own turn, but at any moment of it. Called after every move,
    /// so points gained in another player's turn count as soon as the own turn begins.
    fn check_win(&mut self) {
        if self.actual_vp(self.turn_player as usize) >= self.rules.vp_to_win {
            self.winner = self.turn_player;
            self.phase = Phase::GameOver;
        }
    }

    fn place_settlement(&mut self, me: usize, v: usize) {
        self.vowner[v] = me as u8;
        self.vlevel[v] = 1;
        self.p[me].settles_left -= 1;
        let pt = self.board.vertex_port[v];
        if pt != NONE {
            self.p[me].ports |= 1 << pt;
        }
        // A new settlement can cut another player's road through this vertex.
        let t = topo();
        let mut cut = false;
        for k in 0..t.vertex_deg[v] as usize {
            let o = self.eowner[t.vertex_edges[v][k] as usize];
            if o != NONE && o as usize != me {
                self.p[o as usize].road_len = self.longest_road(o);
                cut = true;
            }
        }
        if cut {
            self.update_longest_road();
        }
    }

    fn place_road(&mut self, me: usize, e: usize) {
        self.eowner[e] = me as u8;
        self.p[me].roads_left -= 1;
        self.p[me].road_len = self.longest_road(me as u8);
        self.update_longest_road();
    }

    /// The holder keeps the card while nobody has a longer road. When the holder's road was cut
    /// and several players share the longest, nobody holds it.
    fn update_longest_road(&mut self) {
        let lens = || self.p[..self.n as usize].iter().map(|p| p.road_len);
        let best = lens().max().unwrap();
        if self.lr_owner != NONE {
            let held = self.p[self.lr_owner as usize].road_len;
            if held >= 5 && held >= best {
                return;
            }
        }
        let alone = best >= 5 && lens().filter(|&l| l == best).count() == 1;
        self.lr_owner = if alone { lens().position(|l| l == best).unwrap() as u8 } else { NONE };
    }

    /// Length of `pl`'s longest road: no road counted twice, none past another player's building.
    pub fn longest_road(&self, pl: u8) -> u8 {
        let t = topo();
        let mut best = 0u8;
        for e in 0..N_EDGE {
            if self.eowner[e] != pl {
                continue;
            }
            for &v in t.edge_vertices[e].iter() {
                best = best.max(self.trail(pl, v as usize, 0, true));
            }
        }
        best
    }

    fn trail(&self, pl: u8, v: usize, used: u128, start: bool) -> u8 {
        let t = topo();
        if !start {
            let o = self.vowner[v];
            if o != NONE && o != pl {
                return 0;
            }
        }
        let mut best = 0u8;
        for k in 0..t.vertex_deg[v] as usize {
            let e = t.vertex_edges[v][k] as usize;
            if self.eowner[e] != pl || used & (1 << e) != 0 {
                continue;
            }
            best = best.max(1 + self.trail(pl, t.other_end(e, v), used | (1 << e), false));
        }
        best
    }

    fn produce(&mut self, roll: u8) {
        let t = topo();
        let n = self.n as usize;
        let mut gain = [[0u8; 5]; 4];
        let mut demand = [0u8; 5];
        for &h in self.board.num_hexes[roll as usize].iter() {
            if h == NONE || h == self.robber {
                continue;
            }
            let r = self.board.hex_res[h as usize] as usize;
            for &v in t.hex_vertices[h as usize].iter() {
                let o = self.vowner[v as usize];
                if o != NONE {
                    gain[o as usize][r] += self.vlevel[v as usize];
                    demand[r] += self.vlevel[v as usize];
                }
            }
        }
        for r in (0..5).filter(|&r| demand[r] > 0) {
            if demand[r] <= self.bank[r] {
                for i in 0..n {
                    self.p[i].res[r] += gain[i][r];
                }
                self.bank[r] -= demand[r];
            } else if let Some(i) = (0..n).find(|&i| gain[i][r] == demand[r]) {
                // The bank cannot pay in full: nobody is paid, except that a player who is alone
                // in the claim takes what is left.
                self.p[i].res[r] += std::mem::take(&mut self.bank[r]);
            }
        }
    }

    /// Checks that no card or piece was lost or made up. For tests.
    pub fn check_invariants(&self) -> Result<(), String> {
        let n = self.n as usize;
        for r in 0..5 {
            let s: u32 = self.bank[r] as u32 + self.p[..n].iter().map(|p| p.res[r] as u32).sum::<u32>();
            if s != BANK_START as u32 {
                return Err(format!("{} cards of {}", s, RES_NAMES[r]));
            }
        }
        let mut dev = [0u8; 5];
        for &c in &self.deck[..self.deck_len as usize] {
            dev[c as usize] += 1;
        }
        for p in &self.p[..n] {
            for d in 0..5 {
                dev[d] += p.dev[d] + p.played[d];
            }
        }
        if dev != DEV_COUNTS {
            return Err(format!("development cards {dev:?}"));
        }
        for i in 0..n {
            let built = |level: u8| {
                self.vowner.iter().zip(self.vlevel.iter()).filter(|(o, l)| **o as usize == i && **l == level).count()
            };
            let roads = self.eowner.iter().filter(|o| **o as usize == i).count();
            let p = &self.p[i];
            if built(1) != p.n_settlements() as usize
                || built(2) != p.n_cities() as usize
                || roads != 15 - p.roads_left as usize
            {
                return Err(format!("pieces of seat {i}"));
            }
        }
        Ok(())
    }
}
