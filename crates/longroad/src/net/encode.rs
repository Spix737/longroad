//! What a [`GraphNet`](super::GraphNet) sees of a position, and of each legal move.
//!
//! A position is seen from one seat, "me". It becomes
//!
//! - a **context**: numbers about the whole table, for every seat first me and then the others
//!   in turn order;
//! - **board codes**: a few bytes for every hex, vertex and edge. [`HEX_FIELDS`],
//!   [`VERTEX_FIELDS`] and [`EDGE_FIELDS`] say how each byte becomes inputs of the net.
//!
//! Only what `me` may know enters, so all deals of one observation look alike. The exception is
//! [`Detail::Hidden`].
//!
//! Both parts may grow, but only at their end, and a net reads as much from the front as it was
//! trained on. So old nets keep working: see [`Detail`].
//!
//! The context for `n` seats:
//!
//! | numbers | what | |
//! |---|---|---|
//! | 80n | the inputs of the value nets ([`crate::eval::value::features`]) for every seat | |
//! | 4 | points to win / 15, discard limit / 9, friendly robber, balanced dice | `Basic` ends |
//! | 8 | the phase, one of 8 | |
//! | 5 | dice rolled, development card played this turn, free roads / 2, I am the first seat, I roll next | |
//! | n | cards each seat still has to discard / 8 | |
//! | 11 | odds of the next roll's sums 2 to 12, x 6 | |
//! | n | odds of a seven if that seat rolled now, x 6 | |
//! | 11 | share of each sum among the cards left in the dice deck, x 6 | |
//! | 1 | cards left in the dice deck / 36 | |
//! | 5n | cards of each resource the next roll is expected to pay each seat, x 5 | |
//! | 5n | the same by the cards left in the dice deck | |
//! | 4 | knights, road buildings, years of plenty, monopolies I can play / 2 | `Odds` ends |
//! | n | the most a single road lengthens that seat's longest road, / 3 | |
//! | n | whether a single road wins that seat the longest road award | `Full` ends |
//! | 5(n-1) | the others' unplayed development cards of each kind / 2 | `Hidden` ends |

use crate::eval::race::{RaceParams, road_distances};
use crate::eval::roads::{RoadChange, road_cut, road_gains};
use crate::eval::value;
use crate::game::*;

/// How much of the encoding is worked out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Detail {
    /// The race, and who owns what.
    Basic,
    /// Also the dice odds, what the roll will pay, and where everybody can build.
    Odds,
    /// Also distances, longest roads, and what the robber costs whom.
    Full,
    /// Also the others' unplayed development cards, which `me` cannot see. For critics, which
    /// judge positions of finished games and of dealt worlds and never choose a move.
    Hidden,
}

impl Detail {
    pub const ALL: [Detail; 4] = [Detail::Basic, Detail::Odds, Detail::Full, Detail::Hidden];

    pub const fn name(self) -> &'static str {
        match self {
            Detail::Basic => "basic",
            Detail::Odds => "odds",
            Detail::Full => "full",
            Detail::Hidden => "hidden",
        }
    }

    /// Length of the context for `n` seats.
    pub const fn context_len(self, n: usize) -> usize {
        let basic = value::FEATURES * n + 4;
        match self {
            Detail::Basic => basic,
            Detail::Odds => basic + 40 + 12 * n,
            Detail::Full => basic + 40 + 14 * n,
            Detail::Hidden => basic + 40 + 14 * n + 5 * (n - 1),
        }
    }

    /// How many of the board codes' fields are worked out, for hexes, vertices and edges.
    pub const fn fields(self) -> [usize; 3] {
        match self {
            Detail::Basic => [3, 3, 1],
            Detail::Odds => [4, 6, 3],
            Detail::Full | Detail::Hidden => [HEX_FIELDS.len(), VERTEX_FIELDS.len(), EDGE_FIELDS.len()],
        }
    }
}

/// Where the context has the odds of the next roll, and those by the cards left in the dice deck.
pub const fn odds_at(n: usize) -> [usize; 2] {
    let next = Detail::Basic.context_len(n) + 13 + n;
    [next, next + 11 + n]
}

/// Scale of the probabilities in the context.
pub const ODDS_SCALE: f32 = 6.0;

/// How a byte of the board codes becomes inputs of a net.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    /// This many inputs. The one the byte names is 1, the others are 0.
    OneOf(u8),
    /// The same with values from 1 on. At 0 all inputs are 0.
    OneOrNone(u8),
    /// One input: the byte times this.
    Times(f32),
    /// The number on a hex. Two inputs hold its odds in the next roll and by the cards left in
    /// the dice deck, both over 5/36. Then ten inputs, one for each number of [`NUMBERS`]. All 0
    /// for the desert.
    Number,
}

/// The numbers a hex can have.
pub const NUMBERS: [u8; 10] = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12];

impl Rule {
    pub const fn inputs(self) -> usize {
        match self {
            Rule::OneOf(n) | Rule::OneOrNone(n) => n as usize,
            Rule::Times(_) => 1,
            Rule::Number => 2 + NUMBERS.len(),
        }
    }
}

/// A byte of the board codes: its name and its rule. "They" are all other seats: the nearest or
/// largest of them, or their sum on a hex.
pub type Field = (&'static str, Rule);

pub const HEX_FIELDS: [Field; 10] = [
    ("resource, 5 the desert", Rule::OneOf(6)),
    ("pips", Rule::Times(1.0 / 5.0)),
    ("robber", Rule::Times(1.0)),
    ("number", Rule::Number),
    ("my building levels", Rule::Times(1.0 / 3.0)),
    ("their building levels", Rule::Times(1.0 / 3.0)),
    ("cards a roll pays me here by the dice deck, x 100", Rule::Times(0.05)),
    ("cards a roll pays them", Rule::Times(0.05)),
    ("percent of my pips of this resource", Rule::Times(0.01)),
    ("percent of their pips", Rule::Times(0.01)),
];

pub const VERTEX_FIELDS: [Field; 17] = [
    ("owner: nobody, me, then the others in turn order", Rule::OneOf(5)),
    ("empty, settlement, city", Rule::OneOf(3)),
    ("harbour: none, 2:1 by resource, 3:1", Rule::OneOf(7)),
    ("free by the distance rule", Rule::Times(1.0)),
    ("free and on my roads", Rule::Times(1.0)),
    ("free and on their roads", Rule::Times(1.0)),
    ("1 + roads I need to get here, 0 if more than three", Rule::OneOrNone(4)),
    ("1 + roads they need", Rule::OneOrNone(4)),
    ("by how much my settlement here would shorten their longest road", Rule::Times(1.0 / 3.0)),
    ("by how much theirs would shorten mine", Rule::Times(1.0 / 3.0)),
    ("mine would cost them the longest road award", Rule::Times(1.0)),
    ("theirs would cost me the award", Rule::Times(1.0)),
    ("pips of wood", Rule::Times(1.0 / 5.0)),
    ("pips of brick", Rule::Times(1.0 / 5.0)),
    ("pips of sheep", Rule::Times(1.0 / 5.0)),
    ("pips of wheat", Rule::Times(1.0 / 5.0)),
    ("pips of ore", Rule::Times(1.0 / 5.0)),
];

pub const EDGE_FIELDS: [Field; 7] = [
    ("owner, as for vertices", Rule::OneOf(5)),
    ("I may build here", Rule::Times(1.0)),
    ("they may build here", Rule::Times(1.0)),
    ("by how much a road here lengthens my longest road, 3 for more", Rule::OneOrNone(3)),
    ("it wins me the longest road award", Rule::Times(1.0)),
    ("by how much it lengthens theirs", Rule::OneOrNone(3)),
    ("it wins them the award", Rule::Times(1.0)),
];

/// Bytes of the board codes.
pub const BOARD_LEN: usize = N_HEX * HEX_FIELDS.len() + N_VERT * VERTEX_FIELDS.len() + N_EDGE * EDGE_FIELDS.len();

/// The board as a net sees it. A byte per field, 0 where the [`Detail`] did not ask for it.
#[derive(Clone, Debug, PartialEq)]
pub struct BoardCodes {
    pub hexes: [[u8; HEX_FIELDS.len()]; N_HEX],
    pub vertices: [[u8; VERTEX_FIELDS.len()]; N_VERT],
    pub edges: [[u8; EDGE_FIELDS.len()]; N_EDGE],
}

impl BoardCodes {
    /// All bytes: hexes, vertices, edges.
    pub fn bytes(&self) -> impl Iterator<Item = u8> + '_ {
        self.hexes.as_flattened().iter().chain(self.vertices.as_flattened()).chain(self.edges.as_flattened()).copied()
    }

    /// The reverse of [`BoardCodes::bytes`]. `None` if there are not [`BOARD_LEN`] of them, or if
    /// one names something that does not exist.
    pub fn from_bytes(bytes: &[u8]) -> Option<BoardCodes> {
        fn table<const F: usize, const N: usize>(bytes: &mut &[u8], fields: &[Field; F]) -> Option<[[u8; F]; N]> {
            let (now, rest) = bytes.split_at_checked(N * F)?;
            *bytes = rest;
            let mut out = [[0; F]; N];
            out.as_flattened_mut().copy_from_slice(now);
            let known = |x: u8, rule: Rule| match rule {
                Rule::OneOf(n) => x < n,
                Rule::OneOrNone(n) => x <= n,
                Rule::Number => x == 0 || NUMBERS.contains(&x),
                Rule::Times(_) => true,
            };
            out.iter().all(|row| row.iter().zip(fields).all(|(&x, f)| known(x, f.1))).then_some(out)
        }
        let mut rest = bytes;
        let codes = BoardCodes {
            hexes: table(&mut rest, &HEX_FIELDS)?,
            vertices: table(&mut rest, &VERTEX_FIELDS)?,
            edges: table(&mut rest, &EDGE_FIELDS)?,
        };
        rest.is_empty().then_some(codes)
    }
}

/// A position from one seat's point of view.
#[derive(Clone, Debug, PartialEq)]
pub struct View {
    pub context: Vec<f32>,
    pub board: BoardCodes,
}

/// The seat that makes the next dice roll.
pub fn next_roller(s: &State) -> u8 {
    match s.phase {
        Phase::SetupSettlement | Phase::SetupRoad => 0,
        _ if s.has_rolled => (s.turn_player + 1) % s.n,
        _ => s.turn_player,
    }
}

/// Share of each sum among the cards left in the dice deck.
fn left_odds(d: &DiceDeck) -> [f32; 11] {
    let left = if d.on && !d.is_due() { d.left } else { FULL_DECK };
    let total: u32 = left.iter().map(|&x| x as u32).sum();
    left.map(|x| x as f32 / total as f32)
}

/// Cards of each resource that a roll with these odds is expected to pay `seat`.
fn expected_pay(s: &State, seat: u8, odds: &[f32; 11]) -> [f32; 5] {
    let mut out = [0f32; 5];
    for h in 0..N_HEX {
        let r = s.board.hex_res[h] as usize;
        if r >= 5 || h == s.robber as usize {
            continue;
        }
        for &v in &topo().hex_vertices[h] {
            if s.vowner[v as usize] == seat {
                out[r] += odds[s.board.hex_num[h] as usize - 2] * s.vlevel[v as usize] as f32;
            }
        }
    }
    out
}

/// The context up to [`Detail::Basic`] or, for any other detail, [`Detail::Odds`].
pub fn context(s: &State, me: u8, unseen: &[u8; 5], detail: Detail) -> Vec<f32> {
    let n = s.n;
    let seat = |k: u8| (me + k) % n;
    let mut c = Vec::with_capacity(Detail::Hidden.context_len(n as usize));
    let race = RaceParams::NET_INPUTS.eval(s, me, unseen, false);
    let rows = value::features(s, me, &race, unseen);
    for k in 0..n {
        c.extend_from_slice(&rows[seat(k) as usize]);
    }
    let flag = |b: bool| b as u8 as f32;
    c.extend([
        s.rules.vp_to_win as f32 / 15.0,
        s.rules.discard_limit as f32 / 9.0,
        flag(s.rules.friendly_vp > 0),
        flag(s.rules.balanced_dice),
    ]);
    if detail == Detail::Basic {
        return c;
    }
    c.extend((0..8).map(|k| flag(s.phase as usize == k)));
    let roller = next_roller(s);
    c.extend([flag(s.has_rolled), flag(s.dev_played), s.free_roads as f32 / 2.0, flag(me == 0), flag(roller == me)]);
    c.extend((0..n).map(|k| s.discard[seat(k) as usize] as f32 / 8.0));
    let odds = |roller: u8| s.dice_deck.odds(roller, n).map(|p| p as f32);
    let next = odds(roller);
    c.extend(next.map(|p| p * ODDS_SCALE));
    c.extend((0..n).map(|k| odds(seat(k))[5] * ODDS_SCALE));
    let left = left_odds(&s.dice_deck);
    c.extend(left.map(|p| p * ODDS_SCALE));
    c.push(if s.dice_deck.on { s.dice_deck.n_left as f32 / 36.0 } else { 1.0 });
    for odds in [&next, &left] {
        for k in 0..n {
            c.extend(expected_pay(s, seat(k), odds).map(|x| x * 5.0));
        }
    }
    c.extend([KNIGHT, ROADB, YOP, MONO].map(|d| s.p[me as usize].playable(d) as f32 / 2.0));
    debug_assert_eq!(c.len(), Detail::Odds.context_len(n as usize));
    c
}

/// The position as `me` sees it. `unseen` are the development cards `me` has not seen.
pub fn view(s: &State, me: u8, unseen: &[u8; 5], detail: Detail) -> View {
    let t = topo();
    let n = s.n;
    let mut c = context(s, me, unseen, detail);
    let owner = |o: u8| if o == NONE { 0 } else { 1 + (o + n - me) % n };
    let mut hexes = [[0u8; HEX_FIELDS.len()]; N_HEX];
    let mut vertices = [[0u8; VERTEX_FIELDS.len()]; N_VERT];
    let mut edges = [[0u8; EDGE_FIELDS.len()]; N_EDGE];
    for (h, x) in hexes.iter_mut().enumerate() {
        x[0] = s.board.hex_res[h];
        x[1] = s.board.hex_pips[h];
        x[2] = (s.robber as usize == h) as u8;
    }
    for (v, x) in vertices.iter_mut().enumerate() {
        x[0] = owner(s.vowner[v]);
        x[1] = s.vlevel[v];
        x[2] = s.board.vertex_port[v].wrapping_add(1);
    }
    for (e, x) in edges.iter_mut().enumerate() {
        x[0] = owner(s.eowner[e]);
    }
    if detail == Detail::Basic {
        return View { context: c, board: BoardCodes { hexes, vertices, edges } };
    }

    // Who has a road at each vertex, as a bit mask.
    let mut roads = [0u8; N_VERT];
    for e in (0..N_EDGE).filter(|&e| s.eowner[e] != NONE) {
        t.edge_vertices[e].iter().for_each(|&v| roads[v as usize] |= 1 << s.eowner[e]);
    }
    for (h, x) in hexes.iter_mut().enumerate() {
        x[3] = s.board.hex_num[h];
    }
    for (v, x) in vertices.iter_mut().enumerate() {
        if s.distance_ok(v) {
            x[3] = 1;
            x[4] = (roads[v] & 1 << me != 0) as u8;
            x[5] = (roads[v] & !(1 << me) != 0) as u8;
        }
    }
    let full = detail >= Detail::Full;
    let gains: Vec<[Option<RoadChange>; N_EDGE]> =
        if full { (0..n).map(|k| road_gains(s, (me + k) % n)).collect() } else { Vec::new() };
    for (e, x) in edges.iter_mut().enumerate() {
        if s.eowner[e] != NONE {
            continue;
        }
        if !full {
            x[1] = s.road_ok(e, me) as u8;
            x[2] = (1..n).any(|k| s.road_ok(e, (me + k) % n)) as u8;
            continue;
        }
        if let Some(g) = gains[0][e] {
            (x[1], x[3], x[4]) = (1, g.by.min(3), g.award as u8);
        }
        for g in gains[1..].iter().filter_map(|g| g[e]) {
            (x[2], x[5], x[6]) = (1, x[5].max(g.by.min(3)), x[6] | g.award as u8);
        }
    }
    if !full {
        return View { context: c, board: BoardCodes { hexes, vertices, edges } };
    }

    c.extend(gains.iter().map(|g| g.iter().flatten().map(|g| g.by).max().unwrap_or(0) as f32 / 3.0));
    c.extend(gains.iter().map(|g| g.iter().flatten().any(|g| g.award) as u8 as f32));
    debug_assert_eq!(c.len(), Detail::Full.context_len(n as usize));
    let others = || (1..n).map(|k| (me + k) % n);
    if detail == Detail::Hidden {
        c.extend(others().flat_map(|o| s.p[o as usize].dev).map(|x| x as f32 / 2.0));
    }

    let mine = road_distances(s, me, 3);
    let mut theirs = [u8::MAX; N_VERT];
    for o in others() {
        let d = road_distances(s, o, 3);
        (0..N_VERT).for_each(|v| theirs[v] = theirs[v].min(d[v]));
    }
    for (v, x) in vertices.iter_mut().enumerate() {
        let near = |d: u8| if d > 3 { 0 } else { d + 1 };
        (x[6], x[7]) = (near(mine[v]), near(theirs[v]));
        x[12..17].copy_from_slice(&s.board.vertex_pips(v));
        // Cuts, where the settlement is at most a road away.
        if x[3] == 1 && mine[v] <= 1 {
            for cut in others().map(|o| road_cut(s, o, v)) {
                (x[8], x[10]) = (x[8].max(cut.by.min(7)), x[10] | cut.award as u8);
            }
        }
        if x[3] == 1 && theirs[v] <= 1 {
            let cut = road_cut(s, me, v);
            (x[9], x[11]) = (cut.by.min(7), cut.award as u8);
        }
    }

    // Building levels on every hex, and pips of every resource, by seat.
    let mut levels = [[0u8; N_HEX]; 4];
    let mut pips = [[0u32; 6]; 4];
    for h in 0..N_HEX {
        for &v in t.hex_vertices[h].iter().filter(|&&v| s.vowner[v as usize] != NONE) {
            levels[s.vowner[v as usize] as usize][h] += s.vlevel[v as usize];
        }
        for q in 0..n as usize {
            pips[q][s.board.hex_res[h] as usize] += levels[q][h] as u32 * s.board.hex_pips[h] as u32;
        }
    }
    let odds = left_odds(&s.dice_deck);
    for (h, x) in hexes.iter_mut().enumerate() {
        let r = s.board.hex_res[h] as usize;
        let level = |q: u8| levels[q as usize][h];
        (x[4], x[5]) = (level(me), others().map(level).sum());
        if r < 5 {
            let p = odds[s.board.hex_num[h] as usize - 2];
            let pay = |l: u8| (100.0 * p * l as f32).round().min(255.0) as u8;
            let share = |q: u8| {
                (100 * level(q) as u32 * s.board.hex_pips[h] as u32).checked_div(pips[q as usize][r]).unwrap_or(0) as u8
            };
            (x[6], x[7]) = (pay(x[4]), pay(x[5]));
            (x[8], x[9]) = (share(me), others().map(share).max().unwrap_or(0));
        }
    }
    View { context: c, board: BoardCodes { hexes, vertices, edges } }
}

/// Numbers that describe a move, apart from the place it acts on.
pub const MOVE_LEN: usize = 42;

const PIPS: usize = 17;
const PORT: usize = PIPS + 5;
const EXTRA: usize = PORT + 6;
const FIRST: usize = EXTRA + 2;
const SECOND: usize = FIRST + 5;
const PLACE: usize = SECOND + 5;

/// A legal move as a net sees it.
///
/// | numbers | what |
/// |---|---|
/// | 0-16 | the kind of move, one of 17, in the order of [`Action`] |
/// | 17-21 | pips of each resource at the vertex, or at both ends of the road, / 36. Robber: the hex's pips / 5, my building levels / 3, theirs / 3, nobody robbed, the victim's public points / 15 |
/// | 22-27 | harbours at the place, one per kind. Robber: the hex's resource, one of 6 |
/// | 28-29 | the owner (1 me, -1 another) and the level / 2 of the vertex. Roads: the owners of both ends. Robber: the victim's cards / 10. Bank trades: the rate / 4. Answers: 1 for yes. Confirming a trade: the seat / 4 |
/// | 30-34, 35-39 | the resources given and received, or taken with a development card. Offers: counts / 3 |
/// | 40-41 | where the place is on the board |
#[derive(Clone, Debug, PartialEq)]
pub struct MoveCode {
    pub features: [f32; MOVE_LEN],
    /// The place it acts on: vertex `v`, edge as `54 + e`, hex as `126 + h`.
    pub place: Option<u8>,
}

impl MoveCode {
    pub fn new(s: &State, me: u8, a: &Action) -> MoveCode {
        let t = topo();
        let mut f = [0f32; MOVE_LEN];
        let mut place = None;
        let owner = |v: usize| match s.vowner[v] {
            NONE => 0.0,
            o if o == me => 1.0,
            _ => -1.0,
        };
        let position = |v: usize| -> [f32; 2] {
            let k = t.vertex_key[v];
            [
                (k[0].0 as f32 + k[1].0 as f32 + k[2].0 as f32) / 9.0,
                (k[0].1 as f32 + k[1].1 as f32 + k[2].1 as f32) / 9.0,
            ]
        };
        // A resource, or nothing.
        let mark = |f: &mut [f32], r: u8| {
            if r < 5 {
                f[r as usize] = 1.0;
            }
        };
        let kind = match *a {
            Action::Roll => 0,
            Action::EndTurn => 1,
            Action::BuildRoad(e) => {
                place = Some((N_VERT + e as usize) as u8);
                let ends = t.edge_vertices[e as usize].map(|v| v as usize);
                let (a, b) = (s.board.vertex_pips(ends[0]), s.board.vertex_pips(ends[1]));
                (0..5).for_each(|r| f[PIPS + r] = (a[r] + b[r]) as f32 / 36.0);
                for (k, &v) in ends.iter().enumerate() {
                    if s.board.vertex_port[v] != NONE {
                        f[PORT + s.board.vertex_port[v] as usize] = 1.0;
                    }
                    f[EXTRA + k] = owner(v);
                }
                let (a, b) = (position(ends[0]), position(ends[1]));
                (0..2).for_each(|i| f[PLACE + i] = (a[i] + b[i]) / 2.0);
                2
            }
            Action::BuildSettlement(v) | Action::BuildCity(v) => {
                place = Some(v);
                let v = v as usize;
                let pips = s.board.vertex_pips(v);
                (0..5).for_each(|r| f[PIPS + r] = pips[r] as f32 / 36.0);
                if s.board.vertex_port[v] != NONE {
                    f[PORT + s.board.vertex_port[v] as usize] = 1.0;
                }
                f[EXTRA] = owner(v);
                f[EXTRA + 1] = s.vlevel[v] as f32 / 2.0;
                f[PLACE..].copy_from_slice(&position(v));
                if matches!(a, Action::BuildCity(_)) { 4 } else { 3 }
            }
            Action::BuyDev => 5,
            Action::PlayKnight => 6,
            Action::PlayRoadBuilding => 7,
            Action::PlayYearOfPlenty(a, b) => {
                mark(&mut f[FIRST..], a);
                mark(&mut f[SECOND..], b);
                8
            }
            Action::PlayMonopoly(r) => {
                mark(&mut f[FIRST..], r);
                9
            }
            Action::MaritimeTrade(give, get) => {
                mark(&mut f[FIRST..], give);
                mark(&mut f[SECOND..], get);
                f[EXTRA] = s.p[me as usize].rate(give as usize) as f32 / 4.0;
                10
            }
            Action::MoveRobber(h, victim) => {
                place = Some((N_VERT + N_EDGE + h as usize) as u8);
                let h = h as usize;
                f[PORT + s.board.hex_res[h] as usize] = 1.0;
                f[PIPS] = s.board.hex_pips[h] as f32 / 5.0;
                for &v in &t.hex_vertices[h] {
                    let v = v as usize;
                    if s.vowner[v] != NONE {
                        f[PIPS + 1 + (s.vowner[v] != me) as usize] += s.vlevel[v] as f32;
                    }
                }
                f[PIPS + 1] /= 3.0;
                f[PIPS + 2] /= 3.0;
                if victim == NONE {
                    f[PIPS + 3] = 1.0;
                } else {
                    f[PIPS + 4] = s.public_vp(victim as usize) as f32 / 15.0;
                    f[EXTRA] = s.p[victim as usize].n_res() as f32 / 10.0;
                }
                let c = t.hex_cube[h];
                f[PLACE..].copy_from_slice(&[c.0 as f32 / 3.0, c.1 as f32 / 3.0]);
                11
            }
            Action::Discard(r) => {
                mark(&mut f[FIRST..], r);
                12
            }
            Action::Propose(o) => {
                for r in 0..5 {
                    f[FIRST + r] = o.give[r] as f32 / 3.0;
                    f[SECOND + r] = o.get[r] as f32 / 3.0;
                }
                13
            }
            Action::Respond(yes) => {
                f[EXTRA] = yes as u8 as f32;
                14
            }
            Action::Confirm(seat) => {
                f[EXTRA] = seat as f32 / 4.0;
                15
            }
            Action::Cancel => 16,
        };
        f[kind] = 1.0;
        MoveCode { features: f, place }
    }
}
