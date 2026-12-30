//! A game in progress, and what happened in it.

use super::*;
use serde::{Deserialize, Serialize};

/// How a game is set up. Together with a seed it fixes everything but the players' moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Setup {
    pub board: BoardKind,
    pub players: u8,
    pub rules: Rules,
}

impl Setup {
    /// Four players, the board game's own rules.
    pub const CLASSIC: Setup = Setup { board: BoardKind::Standard, players: 4, rules: Rules::CLASSIC };
    /// Two players, the rules online tables use for 1v1.
    pub const DUEL: Setup = Setup { board: BoardKind::Standard, players: 2, rules: Rules::DUEL };

    pub fn parse(name: &str) -> Result<Setup, String> {
        match name {
            "classic" => Ok(Setup::CLASSIC),
            "duel" => Ok(Setup::DUEL),
            _ => Err(format!("unknown game {name:?}: use classic or duel")),
        }
    }
}

impl Default for Setup {
    fn default() -> Self {
        Setup::CLASSIC
    }
}

/// A position together with the public ledger, which is all a game needs to go on.
#[derive(Clone, Copy, Debug)]
pub struct Game {
    pub state: State,
    pub ledger: Ledger,
    /// Deals the hidden cards of observations.
    pub(crate) deals: Rng,
}

impl Game {
    pub fn new(seed: u64, setup: &Setup) -> Game {
        Game::from_state(State::new(seed, setup.board, setup.players, setup.rules), seed)
    }

    /// A game that starts at `state`, which must be a fresh one: the ledger starts empty.
    pub fn from_state(state: State, seed: u64) -> Game {
        Game { state, ledger: Ledger::default(), deals: Rng::derive(seed, 0x0B5) }
    }

    /// Gives dice, robberies and the deals of observations new random streams.
    pub fn reseed(&mut self, seed: u64) {
        self.state.dice_rng = Rng::derive(seed, 1);
        self.state.steal_rng = Rng::derive(seed, 2);
        self.deals = Rng::derive(seed, 0x0B5);
    }

    /// What the seat to decide sees. Every call deals the hidden cards anew.
    pub fn observe(&mut self) -> Observation {
        observe(&self.state, &self.ledger, self.state.cur, &mut self.deals)
    }

    /// See [`State::has_choice`].
    pub fn has_choice(&self, legal: &[Action]) -> bool {
        self.state.has_choice(legal)
    }

    /// Plays a legal move and keeps the ledger.
    pub fn apply(&mut self, a: Action) -> Outcome {
        self.apply_forced(a, NONE)
    }

    /// [`Game::apply`] with a chosen chance outcome, see [`State::apply_forced`].
    pub fn apply_forced(&mut self, a: Action, chance: u8) -> Outcome {
        let before = self.state;
        let out = self.state.apply_forced(a, chance);
        self.ledger.update(&before, &a, &self.state, &out);
        out
    }
}

/// What one seat did in a game.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeatStats {
    pub final_vp: u32,
    pub longest_road: bool,
    pub largest_army: bool,
    pub roads: u32,
    pub settlements: u32,
    pub cities: u32,
    pub devs_bought: u32,
    pub knights: u32,
    pub monopolies: u32,
    pub monopoly_cards: u32,
    pub yop: u32,
    pub road_building: u32,
    pub robber_moves: u32,
    /// Cards stolen by the robber.
    pub stolen: u32,
    /// Cards received from the dice, by resource.
    pub collected: [u32; 5],
    /// Cards discarded to sevens.
    pub discarded: u32,
    /// Trades with the bank.
    pub maritime: u32,
    pub proposals: u32,
    pub accepts: u32,
    pub rejects: u32,
    pub trades_as_proposer: u32,
    pub trades_as_responder: u32,
    /// Cards given and received in trades with players.
    pub cards_given: u32,
    pub cards_received: u32,
    /// Pips of the seat's buildings at the end, cities counted twice, by resource.
    pub pips: [u32; 5],
    /// Moves that were not legal and were replaced.
    pub illegal: u32,
}

/// Takes note of one move in every seat's stats.
pub fn note_move(stats: &mut [SeatStats], before: &State, a: &Action, after: &State, out: &Outcome) {
    let me = before.cur as usize;
    let count = |cards: &[u8; 5]| cards.iter().map(|&x| x as u32).sum::<u32>();
    let mine = &mut stats[me];
    match *a {
        Action::BuildRoad(_) => mine.roads += 1,
        Action::BuildSettlement(_) => mine.settlements += 1,
        Action::BuildCity(_) => mine.cities += 1,
        Action::BuyDev => mine.devs_bought += 1,
        Action::PlayKnight => mine.knights += 1,
        Action::PlayRoadBuilding => mine.road_building += 1,
        Action::PlayYearOfPlenty(..) => mine.yop += 1,
        Action::PlayMonopoly(r) => {
            mine.monopolies += 1;
            mine.monopoly_cards += (after.p[me].res[r as usize] - before.p[me].res[r as usize]) as u32;
        }
        Action::MaritimeTrade(..) => mine.maritime += 1,
        Action::MoveRobber(..) => {
            mine.robber_moves += 1;
            mine.stolen += (out.stolen != NONE) as u32;
        }
        Action::Discard(_) => mine.discarded += 1,
        Action::Propose(_) => mine.proposals += 1,
        Action::Respond(true) => mine.accepts += 1,
        Action::Respond(false) => mine.rejects += 1,
        Action::Confirm(j) => {
            let (gave, got) = (count(&before.offer.give), count(&before.offer.get));
            mine.trades_as_proposer += 1;
            mine.cards_given += gave;
            mine.cards_received += got;
            let other = &mut stats[j as usize];
            other.trades_as_responder += 1;
            other.cards_given += got;
            other.cards_received += gave;
        }
        Action::Roll => {
            for (j, seat) in stats.iter_mut().enumerate() {
                for r in 0..5 {
                    seat.collected[r] += after.p[j].res[r].saturating_sub(before.p[j].res[r]) as u32;
                }
            }
        }
        Action::Cancel | Action::EndTurn => {}
    }
}

/// Fills in what only the last position tells.
pub fn note_end(stats: &mut [SeatStats], s: &State) {
    for (i, seat) in stats.iter_mut().enumerate() {
        seat.final_vp = s.actual_vp(i) as u32;
        seat.longest_road = s.lr_owner as usize == i;
        seat.largest_army = s.la_owner as usize == i;
        seat.pips = [0; 5];
        for v in (0..N_VERT).filter(|&v| s.vowner[v] as usize == i) {
            let pips = s.board.vertex_pips(v);
            for r in 0..5 {
                seat.pips[r] += pips[r] as u32 * s.vlevel[v] as u32;
            }
        }
    }
}
