//! Moves, and how they are written as text and as numbers.

use super::board::RES_NAMES;
use super::topology::{N_EDGE, N_HEX, N_VERT, NONE};
use std::fmt;
use std::str::FromStr;

/// A trade between players: what the proposer gives and gets, by resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Offer {
    pub give: [u8; 5],
    pub get: [u8; 5],
}

/// One move. Vertices, edges and hexes are indices into [`super::topology::Topology`],
/// resources are 0..=4 (wood, brick, sheep, wheat, ore), players are seats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    Roll,
    EndTurn,
    /// Edge. Free during setup and after a road building card.
    BuildRoad(u8),
    /// Vertex. Free during setup.
    BuildSettlement(u8),
    /// Vertex.
    BuildCity(u8),
    BuyDev,
    PlayKnight,
    PlayRoadBuilding,
    /// Two resources. The second is [`NONE`] when the bank has only one card to give.
    PlayYearOfPlenty(u8, u8),
    PlayMonopoly(u8),
    /// (give, get) with the bank, at the player's best rate for `give`.
    MaritimeTrade(u8, u8),
    /// (hex, seat to steal from, or [`NONE`]).
    MoveRobber(u8, u8),
    /// One card of a resource; asked for one card at a time.
    Discard(u8),
    /// Offers a trade to the table. Never listed by [`super::State::legal`], because there are
    /// too many: [`super::State::offer_ok`] says whether one is allowed.
    Propose(Offer),
    /// Accepts or rejects the offer on the table.
    Respond(bool),
    /// Trades with this seat, which accepted the offer.
    Confirm(u8),
    /// Withdraws the offer.
    Cancel,
}

/// Moves of the fixed numbering, for programs that want one number per move.
pub const N_ACTIONS: usize = 357;

const ROADS: usize = 0;
const SETTLEMENTS: usize = ROADS + N_EDGE;
const CITIES: usize = SETTLEMENTS + N_VERT;
const ROBBER: usize = CITIES + N_VERT; // hex * 4 + (0: nobody, 1..=3: seats after the player)
const BANK: usize = ROBBER + 4 * N_HEX; // give * 5 + get
const PLENTY: usize = BANK + 25; // a * 6 + b, b = 5: one card
const MONOPOLY: usize = PLENTY + 30;
const DISCARD: usize = MONOPOLY + 5;
const ROLL: usize = DISCARD + 5;
const END: usize = ROLL + 1;
const BUY: usize = ROLL + 2;
const KNIGHT: usize = ROLL + 3;
const ROAD_BUILDING: usize = ROLL + 4;
const REJECT: usize = ROLL + 5;
const ACCEPT: usize = ROLL + 6;
const CANCEL: usize = ROLL + 7;
const CONFIRM: usize = ROLL + 8; // + 0..=2: seats after the player
const OFFERS: usize = CONFIRM + 3; // one card for one: give * 5 + get
const _: () = assert!(OFFERS + 25 == N_ACTIONS);

impl Action {
    /// The move's number, 0..[`N_ACTIONS`]. Seats are counted from the player `me` of `n`, so the
    /// numbering means the same in every seat. Offers of more than one card a side have none.
    pub fn index(&self, me: u8, n: u8) -> Option<usize> {
        let after = |seat: u8| ((seat + n - me) % n) as usize;
        Some(match *self {
            Action::BuildRoad(e) => ROADS + e as usize,
            Action::BuildSettlement(v) => SETTLEMENTS + v as usize,
            Action::BuildCity(v) => CITIES + v as usize,
            Action::MoveRobber(h, v) => ROBBER + 4 * h as usize + if v == NONE { 0 } else { after(v) },
            Action::MaritimeTrade(g, r) => BANK + 5 * g as usize + r as usize,
            Action::PlayYearOfPlenty(a, b) => PLENTY + 6 * a as usize + if b == NONE { 5 } else { b as usize },
            Action::PlayMonopoly(r) => MONOPOLY + r as usize,
            Action::Discard(r) => DISCARD + r as usize,
            Action::Roll => ROLL,
            Action::EndTurn => END,
            Action::BuyDev => BUY,
            Action::PlayKnight => KNIGHT,
            Action::PlayRoadBuilding => ROAD_BUILDING,
            Action::Respond(false) => REJECT,
            Action::Respond(true) => ACCEPT,
            Action::Cancel => CANCEL,
            Action::Confirm(j) => CONFIRM + after(j) - 1,
            Action::Propose(o) => {
                let one = |x: &[u8; 5]| (x.iter().sum::<u8>() == 1).then(|| x.iter().position(|&c| c == 1).unwrap());
                OFFERS + 5 * one(&o.give)? + one(&o.get)?
            }
        })
    }

    /// The move with number `i` for the player `me` of `n`.
    pub fn from_index(i: usize, me: u8, n: u8) -> Option<Action> {
        let seat = |k: usize| (k > 0 && k < n as usize).then(|| (me + k as u8) % n);
        let r = |x: usize| x as u8;
        Some(match i {
            _ if i < SETTLEMENTS => Action::BuildRoad(r(i - ROADS)),
            _ if i < CITIES => Action::BuildSettlement(r(i - SETTLEMENTS)),
            _ if i < ROBBER => Action::BuildCity(r(i - CITIES)),
            _ if i < BANK => {
                let (h, k) = ((i - ROBBER) / 4, (i - ROBBER) % 4);
                Action::MoveRobber(r(h), if k == 0 { NONE } else { seat(k)? })
            }
            _ if i < PLENTY => Action::MaritimeTrade(r((i - BANK) / 5), r((i - BANK) % 5)),
            _ if i < MONOPOLY => {
                let (a, b) = ((i - PLENTY) / 6, (i - PLENTY) % 6);
                Action::PlayYearOfPlenty(r(a), if b == 5 { NONE } else { r(b) })
            }
            _ if i < DISCARD => Action::PlayMonopoly(r(i - MONOPOLY)),
            _ if i < ROLL => Action::Discard(r(i - DISCARD)),
            ROLL => Action::Roll,
            END => Action::EndTurn,
            BUY => Action::BuyDev,
            KNIGHT => Action::PlayKnight,
            ROAD_BUILDING => Action::PlayRoadBuilding,
            REJECT => Action::Respond(false),
            ACCEPT => Action::Respond(true),
            CANCEL => Action::Cancel,
            _ if i < OFFERS => Action::Confirm(seat(i - CONFIRM + 1)?),
            _ if i < N_ACTIONS => {
                let mut o = Offer::default();
                o.give[(i - OFFERS) / 5] = 1;
                o.get[(i - OFFERS) % 5] = 1;
                Action::Propose(o)
            }
            _ => return None,
        })
    }
}

fn write_cards(f: &mut fmt::Formatter, cards: &[u8; 5]) -> fmt::Result {
    let mut first = true;
    for r in 0..5 {
        if cards[r] > 0 {
            write!(f, "{}{}{}", if first { "" } else { "+" }, cards[r], RES_NAMES[r])?;
            first = false;
        }
    }
    if first { write!(f, "0") } else { Ok(()) }
}

/// The text of a move, for example `road 12`, `robber 9 2` (steal from seat 2) or
/// `offer 1wood+1brick for 1ore`.
impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let res = |r: u8| RES_NAMES[r as usize];
        match *self {
            Action::Roll => write!(f, "roll"),
            Action::EndTurn => write!(f, "end"),
            Action::BuildRoad(e) => write!(f, "road {e}"),
            Action::BuildSettlement(v) => write!(f, "settlement {v}"),
            Action::BuildCity(v) => write!(f, "city {v}"),
            Action::BuyDev => write!(f, "buy"),
            Action::PlayKnight => write!(f, "knight"),
            Action::PlayRoadBuilding => write!(f, "roadbuilding"),
            Action::PlayYearOfPlenty(a, NONE) => write!(f, "plenty {}", res(a)),
            Action::PlayYearOfPlenty(a, b) => write!(f, "plenty {} {}", res(a), res(b)),
            Action::PlayMonopoly(r) => write!(f, "monopoly {}", res(r)),
            Action::MaritimeTrade(g, r) => write!(f, "bank {} {}", res(g), res(r)),
            Action::MoveRobber(h, NONE) => write!(f, "robber {h}"),
            Action::MoveRobber(h, v) => write!(f, "robber {h} {v}"),
            Action::Discard(r) => write!(f, "discard {}", res(r)),
            Action::Propose(o) => {
                write!(f, "offer ")?;
                write_cards(f, &o.give)?;
                write!(f, " for ")?;
                write_cards(f, &o.get)
            }
            Action::Respond(true) => write!(f, "accept"),
            Action::Respond(false) => write!(f, "reject"),
            Action::Confirm(j) => write!(f, "trade {j}"),
            Action::Cancel => write!(f, "cancel"),
        }
    }
}

fn parse_cards(s: &str) -> Option<[u8; 5]> {
    let mut out = [0u8; 5];
    for part in s.split('+') {
        let at = part.find(|c: char| !c.is_ascii_digit())?;
        let r = RES_NAMES.iter().position(|n| *n == &part[at..])?;
        out[r] = out[r].checked_add(part[..at].parse().ok()?)?;
    }
    Some(out)
}

impl FromStr for Action {
    type Err = String;

    fn from_str(s: &str) -> Result<Action, String> {
        let words: Vec<&str> = s.split_whitespace().collect();
        let num = |w: &str, limit: usize| w.parse::<u8>().ok().filter(|&x| (x as usize) < limit);
        let res = |w: &str| RES_NAMES.iter().position(|n| *n == w).map(|r| r as u8);
        let parsed = match words[..] {
            ["roll"] => Some(Action::Roll),
            ["end"] => Some(Action::EndTurn),
            ["road", e] => num(e, N_EDGE).map(Action::BuildRoad),
            ["settlement", v] => num(v, N_VERT).map(Action::BuildSettlement),
            ["city", v] => num(v, N_VERT).map(Action::BuildCity),
            ["buy"] => Some(Action::BuyDev),
            ["knight"] => Some(Action::PlayKnight),
            ["roadbuilding"] => Some(Action::PlayRoadBuilding),
            ["plenty", a] => res(a).map(|a| Action::PlayYearOfPlenty(a, NONE)),
            // Either order means the same; the rules list the lower resource first.
            ["plenty", a, b] => res(a).zip(res(b)).map(|(a, b)| Action::PlayYearOfPlenty(a.min(b), a.max(b))),
            ["monopoly", r] => res(r).map(Action::PlayMonopoly),
            ["bank", g, r] => res(g).zip(res(r)).map(|(g, r)| Action::MaritimeTrade(g, r)),
            ["robber", h] => num(h, N_HEX).map(|h| Action::MoveRobber(h, NONE)),
            ["robber", h, v] => num(h, N_HEX).zip(num(v, 4)).map(|(h, v)| Action::MoveRobber(h, v)),
            ["discard", r] => res(r).map(Action::Discard),
            ["offer", give, "for", get] => {
                parse_cards(give).zip(parse_cards(get)).map(|(give, get)| Action::Propose(Offer { give, get }))
            }
            ["accept"] => Some(Action::Respond(true)),
            ["reject"] => Some(Action::Respond(false)),
            ["trade", j] => num(j, 4).map(Action::Confirm),
            ["cancel"] => Some(Action::Cancel),
            _ => None,
        };
        parsed.ok_or_else(|| format!("not a move: {s:?}"))
    }
}

/// Moves are text in JSON.
impl serde::Serialize for Action {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for Action {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d)?.parse().map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_text_round_trip() {
        for (me, n) in [(0, 2), (1, 2), (2, 3), (0, 4), (3, 4)] {
            let mut known = 0;
            for i in 0..N_ACTIONS {
                let Some(a) = Action::from_index(i, me, n) else { continue };
                known += 1;
                assert_eq!(a.index(me, n), Some(i), "{a}");
                let text = a.to_string();
                let back: Action = text.parse().unwrap();
                match a {
                    // The text keeps the rules' order of the two resources.
                    Action::PlayYearOfPlenty(x, y) if y != NONE => {
                        assert_eq!(back, Action::PlayYearOfPlenty(x.min(y), x.max(y)))
                    }
                    _ => assert_eq!(back, a, "{text}"),
                }
            }
            // Every number means a move, except those that name absent seats.
            assert_eq!(N_ACTIONS - known, (4 - n as usize) * (N_HEX + 1));
        }
        assert!(Action::from_index(N_ACTIONS, 0, 4).is_none());
    }

    #[test]
    fn offers_and_bad_text() {
        let a: Action = "offer 1wood+2brick for 1ore".parse().unwrap();
        assert_eq!(a, Action::Propose(Offer { give: [1, 2, 0, 0, 0], get: [0, 0, 0, 0, 1] }));
        assert_eq!(a.to_string(), "offer 1wood+2brick for 1ore");
        assert_eq!(a.index(0, 4), None);
        for bad in [
            "",
            "road",
            "road 72",
            "road x",
            "settlement 54",
            "bank wood gold",
            "offer wood for ore",
            "offer 1wood",
            "plenty",
        ] {
            assert!(bad.parse::<Action>().is_err(), "{bad:?}");
        }
    }
}
