//! Positions and moves as one seat, or a spectator, may see them.

use crate::game::*;
use serde::{Deserialize, Serialize};

/// Names of the development cards.
pub const DEV_NAMES: [&str; 5] = ["knight", "victory point", "road building", "year of plenty", "monopoly"];

/// The board, which stays the same for the whole game.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoardView {
    /// `wood`, `brick`, `sheep`, `wheat`, `ore` or `desert`.
    pub resources: Vec<String>,
    /// 0 for the desert.
    pub numbers: Vec<u8>,
    pub harbours: Vec<Harbour>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Harbour {
    pub vertices: [u8; 2],
    /// The resource it takes 2:1, or `any` for 3:1.
    pub trades: String,
}

/// Fields with a default may be left out of positions that come from other programs. The others
/// may not, even where `null` is possible.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PositionView {
    /// The seat that looks. `null`: a spectator, who sees every card.
    #[serde(deserialize_with = "Option::deserialize")]
    pub me: Option<u8>,
    pub phase: String,
    /// The seat that must decide now. Others than the player whose turn it is discard and answer
    /// offers.
    pub to_move: u8,
    pub turn_player: u8,
    /// Turns finished.
    pub turn: u16,
    #[serde(default)]
    pub winner: Option<u8>,
    /// The game is over. Without a winner it is a draw.
    #[serde(default)]
    pub over: bool,
    /// Sum of the last roll.
    #[serde(default)]
    pub last_roll: Option<u8>,
    pub has_rolled: bool,
    /// A development card has been played this turn.
    pub card_played: bool,
    /// Roads still to place for a road building card.
    #[serde(default)]
    pub free_roads: u8,
    pub robber: u8,
    /// In the order of their turns. Seat 0 begins.
    pub players: Vec<PlayerView>,
    #[serde(deserialize_with = "Option::deserialize")]
    pub longest_road: Option<u8>,
    #[serde(deserialize_with = "Option::deserialize")]
    pub largest_army: Option<u8>,
    pub bank: [u8; 5],
    /// Development cards left to buy, and what is unknown to the seat that looks: those and the
    /// others' hidden cards.
    pub deck: u8,
    #[serde(default)]
    pub unseen: [u8; 5],
    #[serde(default)]
    pub offer: Option<OfferView>,
    /// Offers the player may still make this turn.
    #[serde(default)]
    pub offers_left: u8,
    /// Odds of the sums 2 to 12 for the next roll.
    #[serde(default)]
    pub odds: [f32; 11],
    /// What balanced dice remember. `null` with fair dice.
    #[serde(default)]
    pub dice: Option<DiceView>,
}

/// See [`DiceDeck`]. All of it is public.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiceView {
    /// Cards left of the sums 2 to 12.
    pub left: [u8; 11],
    /// The latest sums, newest first.
    pub recent: Vec<u8>,
    /// Sevens rolled by each seat.
    pub sevens: Vec<u8>,
    /// How many of the latest sevens one seat rolled in a row, and which seat.
    pub run: u8,
    pub run_seat: Option<u8>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlayerView {
    /// Victory points, with the own hidden ones.
    #[serde(default)]
    pub points: u8,
    /// Resource cards.
    pub cards: u8,
    /// By resource. `null` if hidden.
    #[serde(default)]
    pub hand: Option<[u8; 5]>,
    /// What the public record suggests the hand is.
    #[serde(default)]
    pub expected: [f32; 5],
    /// Unplayed development cards.
    pub development: u8,
    /// By kind. `null` if hidden.
    #[serde(default)]
    pub development_hand: Option<[u8; 5]>,
    /// Those bought this turn, which cannot be played yet. `null` if hidden.
    #[serde(default)]
    pub bought: Option<[u8; 5]>,
    /// Those that may be played this turn. `null` if hidden.
    #[serde(default)]
    pub playable: Option<[u8; 5]>,
    pub played: [u8; 5],
    pub settlements: Vec<u8>,
    pub cities: Vec<u8>,
    pub roads: Vec<u8>,
    #[serde(default)]
    pub road_length: u8,
    /// Cards the bank takes for one, by resource.
    #[serde(default)]
    pub rates: [u8; 5],
    /// Cards still to discard.
    #[serde(default)]
    pub to_discard: u8,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OfferView {
    /// What the player whose turn it is gives, and gets for it.
    pub give: [u8; 5],
    pub get: [u8; 5],
    /// Seats that have accepted so far.
    #[serde(default)]
    pub accepted: Vec<u8>,
}

/// A move that was played, and what everybody saw of it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub by: u8,
    #[serde(rename = "move")]
    pub action: Action,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roll: Option<u8>,
    /// Resource cards every seat gained or lost, by resource. `null` where the seat that looks
    /// cannot know.
    pub cards: Vec<Option<[i8; 5]>>,
    /// The development card bought, if the seat that looks may know.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bought: Option<String>,
}

pub fn board(b: &Board) -> BoardView {
    let name = |r: u8, other: &str| RES_NAMES.get(r as usize).unwrap_or(&other).to_string();
    let harbour = |(v, &r): (&[u8; 2], &u8)| Harbour { vertices: *v, trades: name(r, "any") };
    BoardView {
        resources: b.hex_res.iter().map(|&r| name(r, "desert")).collect(),
        numbers: b.hex_num.to_vec(),
        harbours: topo().port_vertices.iter().zip(&b.port_type).map(harbour).collect(),
    }
}

impl BoardView {
    /// The reverse of [`board()`].
    pub fn read(&self) -> Result<Board, String> {
        let resource = |name: &str| RES_NAMES.iter().position(|r| *r == name).map(|r| r as u8);
        let fill = |x: &[u8]| x.try_into().map_err(|_| format!("a board has {N_HEX} hexes"));
        let mut hexes = Vec::new();
        for name in &self.resources {
            hexes.push(if name == "desert" {
                DESERT
            } else {
                resource(name).ok_or(format!("unknown resource {name:?}"))?
            });
        }
        let (hex_res, hex_num): ([u8; N_HEX], [u8; N_HEX]) = (fill(&hexes)?, fill(&self.numbers)?);
        if hex_res.iter().filter(|&&r| r == DESERT).count() != 1 {
            return Err("a board has one desert".into());
        }
        let numbers = || (0..N_HEX).filter(|&h| hex_res[h] != DESERT).map(|h| hex_num[h]);
        if let Some(x) = numbers().find(|&x| pips(x) == 0 || numbers().filter(|&y| y == x).count() > 2) {
            return Err(format!("number {x} cannot be on a hex, or not on so many"));
        }
        let mut port_type = [NONE; N_PORT];
        for h in &self.harbours {
            let [a, b] = h.vertices;
            let slot = topo()
                .port_vertices
                .iter()
                .position(|v| *v == [a, b] || *v == [b, a])
                .ok_or(format!("there is no harbour at the vertices {a} and {b}"))?;
            port_type[slot] = if h.trades == "any" {
                GENERIC_PORT
            } else {
                resource(&h.trades).ok_or(format!("a harbour cannot trade {:?}", h.trades))?
            };
        }
        if port_type.contains(&NONE) {
            return Err(format!("a board has {N_PORT} harbours"));
        }
        Ok(Board::from_parts(hex_res, hex_num, port_type))
    }
}

fn dice(d: &DiceDeck, n: usize) -> DiceView {
    DiceView {
        left: d.left,
        recent: d.recent.iter().copied().filter(|&x| x > 0).collect(),
        sevens: d.sevens[..n].to_vec(),
        run: d.run,
        run_seat: seat(d.run_owner),
    }
}

fn seat(x: u8) -> Option<u8> {
    (x != NONE).then_some(x)
}

/// What `me` sees, or a spectator without one. When the game is over, everybody shows their
/// cards.
pub fn position(game: &Game, me: Option<u8>) -> PositionView {
    let s = &game.state;
    let player = |i: usize| {
        let p = &s.p[i];
        let open = s.is_over() || me.is_none_or(|me| me as usize == i);
        let pieces = |owner: &[u8], is: &dyn Fn(usize) -> bool| {
            (0..owner.len()).filter(|&x| owner[x] as usize == i && is(x)).map(|x| x as u8).collect()
        };
        PlayerView {
            points: if open { s.actual_vp(i) } else { s.public_vp(i) },
            cards: p.n_res() as u8,
            hand: open.then_some(p.res),
            expected: if open {
                p.res.map(|x| x as f32)
            } else {
                me.map_or([0.0; 5], |me| game.ledger.e[me as usize][i])
            },
            development: p.n_dev() as u8,
            development_hand: open.then_some(p.dev),
            bought: open.then_some(p.dev_new),
            playable: open.then(|| std::array::from_fn(|d| if d == VPCARD { 0 } else { p.playable(d) })),
            played: p.played,
            settlements: pieces(&s.vowner, &|v| s.vlevel[v] == 1),
            cities: pieces(&s.vowner, &|v| s.vlevel[v] == 2),
            roads: pieces(&s.eowner, &|_| true),
            road_length: p.road_len,
            rates: std::array::from_fn(|r| p.rate(r)),
            to_discard: s.discard[i],
        }
    };
    let unseen = match me {
        Some(me) => unseen_dev(s, me as usize),
        None => {
            std::array::from_fn(|d| s.deck[..s.deck_len as usize].iter().filter(|&&x| x as usize == d).count() as u8)
        }
    };
    let offered = matches!(s.phase, Phase::TradeRespond | Phase::TradeChoose);
    PositionView {
        me,
        phase: s.phase.name().into(),
        to_move: s.cur,
        turn_player: s.turn_player,
        turn: s.turns,
        winner: seat(s.winner),
        over: s.is_over(),
        last_roll: (s.last_roll > 0).then_some(s.last_roll),
        has_rolled: s.has_rolled,
        card_played: s.dev_played,
        free_roads: s.free_roads,
        robber: s.robber,
        players: (0..s.n as usize).map(player).collect(),
        longest_road: seat(s.lr_owner),
        largest_army: seat(s.la_owner),
        bank: s.bank,
        deck: s.deck_len,
        unseen,
        offer: offered.then(|| OfferView {
            give: s.offer.give,
            get: s.offer.get,
            accepted: (0..s.n).filter(|j| s.accepted & 1 << j != 0).collect(),
        }),
        offers_left: s.rules.max_proposals.saturating_sub(s.proposals),
        odds: s.dice_deck.odds(crate::net::encode::next_roller(s), s.n).map(|x| x as f32),
        dice: s.dice_deck.on.then(|| dice(&s.dice_deck, s.n as usize)),
    }
}

/// What `me` sees of a move.
pub fn event(before: &State, a: Action, after: &State, me: Option<u8>) -> Event {
    let by = before.cur;
    let hidden = |i: u8| match a {
        // Only the two players know which card was stolen.
        Action::MoveRobber(_, victim) if victim != NONE => {
            (i == by || i == victim) && me.is_some_and(|me| me != by && me != victim)
        }
        _ => false,
    };
    let change = |i: u8| -> [i8; 5] {
        std::array::from_fn(|r| after.p[i as usize].res[r] as i8 - before.p[i as usize].res[r] as i8)
    };
    let bought = (a == Action::BuyDev && me.is_none_or(|me| me == by)).then(|| {
        let (had, has) = (&before.p[by as usize].dev, &after.p[by as usize].dev);
        DEV_NAMES[(0..5).find(|&d| has[d] > had[d]).unwrap()].to_string()
    });
    Event {
        by,
        action: a,
        roll: (a == Action::Roll).then_some(after.last_roll),
        cards: (0..before.n).map(|i| (!hidden(i)).then(|| change(i))).collect(),
        bought,
    }
}

/// Where everything is on the board. A hex has sides of length 1, x goes right and y down.
#[derive(Clone, Debug, Serialize)]
pub struct Geometry {
    /// Centres.
    pub hexes: Vec<[f32; 2]>,
    pub vertices: Vec<[f32; 2]>,
    /// The two vertices of every edge.
    pub edges: Vec<[u8; 2]>,
    /// The six vertices around every hex, clockwise from the top.
    pub hex_vertices: Vec<[u8; 6]>,
    /// The centre of the water hex each harbour lies on, in the order of [`BoardView::harbours`].
    pub harbours: Vec<[f32; 2]>,
}

pub fn geometry() -> Geometry {
    let t = topo();
    let centre = |c: &Cube| [3f32.sqrt() * (c.0 as f32 + c.2 as f32 / 2.0), 1.5 * c.2 as f32];
    let middle = |k: &[Cube; 3]| {
        let c = k.map(|c| centre(&c));
        [0, 1].map(|i| (c[0][i] + c[1][i] + c[2][i]) / 3.0)
    };
    Geometry {
        hexes: t.hex_cube.iter().map(centre).collect(),
        vertices: t.vertex_key.iter().map(middle).collect(),
        edges: t.edge_vertices.to_vec(),
        hex_vertices: t.hex_vertices.to_vec(),
        harbours: PORT_SLOTS.iter().map(|(water, _)| centre(water)).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corners_are_one_side_from_their_hex() {
        let g = geometry();
        for (h, around) in g.hex_vertices.iter().enumerate() {
            for (k, &v) in around.iter().enumerate() {
                let (c, p) = (g.hexes[h], g.vertices[v as usize]);
                assert!(((p[0] - c[0]).hypot(p[1] - c[1]) - 1.0).abs() < 1e-5);
                // Clockwise from the top.
                let angle = (k as f32 * 60.0 - 90.0).to_radians();
                assert!((p[0] - c[0] - angle.cos()).abs() < 1e-5 && (p[1] - c[1] - angle.sin()).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn hidden_cards_stay_hidden() {
        let mut rng = Rng::new(5);
        let mut game = Game::new(5, &Setup::CLASSIC);
        let mut legal = Vec::new();
        let mut stolen = 0;
        while !game.state.is_over() && game.state.turns < 120 {
            game.state.legal(&mut legal);
            let a = legal[rng.below(legal.len() as u32) as usize];
            let before = game.state;
            game.apply(a);
            for me in 0..4u8 {
                let p = position(&game, Some(me));
                for (i, q) in p.players.iter().enumerate() {
                    let mine = i == me as usize || p.over;
                    assert!([q.hand, q.development_hand, q.bought, q.playable].iter().all(|x| x.is_some() == mine));
                    assert!(mine || q.points == game.state.public_vp(i));
                    assert!((q.expected.iter().sum::<f32>() - q.cards as f32).abs() < 1e-3);
                }
                let e = event(&before, a, &game.state, Some(me));
                if let Action::MoveRobber(_, victim) = a
                    && victim != NONE
                {
                    stolen += 1;
                    let knows = me == before.cur || me == victim;
                    assert_eq!(e.cards[victim as usize].is_some(), knows);
                    assert_eq!(e.cards[before.cur as usize].is_some(), knows);
                }
                assert!(e.bought.is_none() || me == before.cur);
            }
        }
        assert!(stolen > 0);
    }
}
