//! Questions to agents: a position as one seat sees it, and the moves to choose from.
//!
//! Bots in other languages are asked such questions ([`crate::agents::external`]). The agents of
//! this library can be asked them too, with [`Question::read`], and so play in other programs.

use super::log::check;
use super::view::{self, BoardView, DiceView, PositionView};
use crate::game::*;
use serde::{Deserialize, Serialize};

/// Of the format. Bots can rely on it: a change that breaks them gets a new number.
pub const VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Question {
    #[serde(default = "version")]
    pub version: u32,
    /// Tells one game from another, for bots that remember something.
    #[serde(default)]
    pub game: String,
    pub setup: Setup,
    pub board: BoardView,
    pub position: PositionView,
    /// Without them, all moves that the rules allow.
    #[serde(default)]
    pub legal: Vec<Action>,
}

fn version() -> u32 {
    VERSION
}

impl Question {
    /// The question for the seat that sees `obs`. `game` tells it one game from another.
    pub fn new(game: &str, obs: &Observation, legal: &[Action]) -> Question {
        let s = &obs.state;
        let mut ledger = Ledger::default();
        ledger.e[obs.me as usize] = obs.belief;
        let seen = Game { state: *s, ledger, deals: Rng::new(0) };
        Question {
            version: VERSION,
            game: game.into(),
            setup: Setup { board: BoardKind::Standard, players: s.n, rules: s.rules },
            board: view::board(&s.board),
            position: view::position(&seen, Some(obs.me)),
            legal: legal.to_vec(),
        }
    }

    /// A number for the game, to seed what agents do at random.
    pub fn seed(&self) -> u64 {
        hash(&self.game)
    }

    /// The reverse of [`Question::new`]: what the seat sees, and its legal moves. The same
    /// question always deals the hidden cards in the same way.
    ///
    /// Whatever cannot be true of a game is an error, because it means that the program which
    /// asks has a fault.
    pub fn read(&self) -> Result<(Observation, Vec<Action>), String> {
        if self.version != VERSION {
            return Err(format!("the question has version {}, and this program knows version {VERSION}", self.version));
        }
        check(&self.setup)?;
        let s = self.state()?;
        let me = s.cur;
        let mut ledger = Ledger::default();
        ledger.e[me as usize] = self.expected(&s);
        let mut rng = Rng::derive(self.seed(), hash(&serde_json::to_string(&self.position).unwrap()));
        let obs = observe(&s, &ledger, me, &mut rng);
        let mut legal = Vec::new();
        obs.state.legal(&mut legal);
        if !self.legal.is_empty() {
            legal.retain(|a| self.legal.contains(a));
        }
        if legal.is_empty() {
            return Err(format!(
                "none of these moves is legal here: {}",
                self.legal.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ")
            ));
        }
        Ok((obs, legal))
    }

    /// The position with everything that the seat to decide knows. Of the others' cards only the
    /// numbers are right.
    fn state(&self) -> Result<State, String> {
        let (v, n) = (&self.position, self.setup.players);
        let seat = |x: u8, what: &str| {
            if x < n { Ok(x) } else { Err(format!("{what} is seat {x}, but the seats are 0 to {}", n - 1)) }
        };
        let holder = |x: Option<u8>, what: &str| x.map_or(Ok(NONE), |x| seat(x, what));
        if v.over || v.winner.is_some() {
            return Err("the game is over".into());
        }
        let me = seat(v.to_move, "to_move")?;
        if v.me != Some(me) {
            return Err(format!("the position must be seen by the seat that decides: `me` is not {me}"));
        }
        if v.players.len() != n as usize {
            return Err(format!("the position has {} players, and the setup {n}", v.players.len()));
        }
        let mut s = State::with_board(self.board.read()?, 0, n, self.setup.rules);
        s.phase = Phase::parse(&v.phase)?;
        s.cur = me;
        s.turns = v.turn;
        s.has_rolled = v.has_rolled;
        s.dev_played = v.card_played;
        s.last_roll = v.last_roll.unwrap_or(0);
        s.rolls = v.turn as u32 + v.has_rolled as u32;
        s.robber = v.robber;
        if v.robber as usize >= N_HEX {
            return Err(format!("the robber is on hex {}, but the hexes are 0 to {}", v.robber, N_HEX - 1));
        }
        s.lr_owner = holder(v.longest_road, "longest_road")?;
        s.la_owner = holder(v.largest_army, "largest_army")?;
        s.bank = v.bank;
        s.deck_len = v.deck;
        s.proposals = s.rules.max_proposals.saturating_sub(v.offers_left);
        if let Some(d) = &v.dice {
            s.dice_deck = read_dice(d, &s)?;
        }
        self.pieces(&mut s)?;
        self.cards(&mut s)?;
        self.turn(&mut s)?;
        Ok(s)
    }

    fn pieces(&self, s: &mut State) -> Result<(), String> {
        for (i, q) in self.position.players.iter().enumerate() {
            for (level, places) in [(1, &q.settlements), (2, &q.cities)] {
                for &v in places {
                    if s.vowner.get(v as usize) != Some(&NONE) {
                        return Err(format!("two buildings are on vertex {v}, or it does not exist"));
                    }
                    (s.vowner[v as usize], s.vlevel[v as usize]) = (i as u8, level);
                    let harbour = s.board.vertex_port[v as usize];
                    if harbour != NONE {
                        s.p[i].ports |= 1 << harbour;
                    }
                }
            }
            for &e in &q.roads {
                if s.eowner.get(e as usize) != Some(&NONE) {
                    return Err(format!("two roads are on edge {e}, or it does not exist"));
                }
                s.eowner[e as usize] = i as u8;
            }
            let p = &mut s.p[i];
            let left = |stock: u8, used: usize, what| {
                (stock as usize)
                    .checked_sub(used)
                    .map(|x| x as u8)
                    .ok_or(format!("seat {i} has {used} {what}, and there are only {stock}"))
            };
            p.settles_left = left(p.settles_left, q.settlements.len(), "settlements")?;
            p.cities_left = left(p.cities_left, q.cities.len(), "cities")?;
            p.roads_left = left(p.roads_left, q.roads.len(), "roads")?;
        }
        for i in 0..s.n {
            s.p[i as usize].road_len = s.longest_road(i);
        }
        Ok(())
    }

    fn cards(&self, s: &mut State) -> Result<(), String> {
        let me = s.cur as usize;
        for (i, q) in self.position.players.iter().enumerate() {
            let p = &mut s.p[i];
            p.played = q.played;
            if i == me {
                p.res = q.hand.ok_or("the `hand` of the seat that decides is missing")?;
                p.dev = q.development_hand.ok_or("the `development_hand` of the seat that decides is missing")?;
                p.dev_new = q.bought.unwrap_or_default();
                if p.n_res() != q.cards as u32 || p.n_dev() != q.development as u32 {
                    return Err(format!("the cards of seat {i} do not add up to their numbers"));
                }
                if (0..5).any(|d| p.dev_new[d] > p.dev[d]) {
                    return Err(format!("seat {i} has bought more development cards this turn than it holds"));
                }
            } else {
                // `observe` deals them.
                (p.res[0], p.dev[0]) = (q.cards, q.development);
            }
        }
        let known = |r: usize| s.bank[r] as u32 + s.p[me].res[r] as u32;
        if let Some(r) = (0..5).find(|&r| known(r) > BANK_START as u32) {
            return Err(format!(
                "the bank and seat {me} have {} {} together, and there are only {BANK_START}",
                known(r),
                RES_NAMES[r]
            ));
        }
        let all = s.bank.iter().map(|&x| x as u32).sum::<u32>() + s.p.iter().map(|p| p.n_res()).sum::<u32>();
        if all != 5 * BANK_START as u32 {
            return Err(format!(
                "the bank and the players have {all} resource cards, and there are {}",
                5 * BANK_START as u32
            ));
        }
        let used = |d: usize| s.p[me].dev[d] as u32 + s.p.iter().map(|p| p.played[d] as u32).sum::<u32>();
        if let Some(d) = (0..5).find(|&d| used(d) > DEV_COUNTS[d] as u32) {
            return Err(format!(
                "{} cards of the kind {:?} are known, and there are only {}",
                used(d),
                view::DEV_NAMES[d],
                DEV_COUNTS[d]
            ));
        }
        let all = s.deck_len as u32
            + s.p.iter().map(|p| p.n_dev() + p.played.iter().map(|&x| x as u32).sum::<u32>()).sum::<u32>();
        if all != s.deck.len() as u32 {
            return Err(format!(
                "the deck and the players have {all} development cards, and there are {}",
                s.deck.len()
            ));
        }
        Ok(())
    }

    /// Whose turn it is, and what they are in the middle of.
    fn turn(&self, s: &mut State) -> Result<(), String> {
        let (v, me) = (&self.position, s.cur);
        if v.turn_player >= s.n {
            return Err(format!("turn_player is seat {}, but the seats are 0 to {}", v.turn_player, s.n - 1));
        }
        s.turn_player = v.turn_player;
        if s.phase != Phase::Discard && (me == s.turn_player) == (s.phase == Phase::TradeRespond) {
            return Err(format!(
                "seat {me} cannot be the one to decide in the phase {:?} of seat {}'s turn",
                v.phase, s.turn_player
            ));
        }
        if matches!(s.phase, Phase::SetupSettlement | Phase::SetupRoad) {
            let placed = self.position.players.iter().map(|p| p.settlements.len()).sum::<usize>() as u8;
            let road = s.phase == Phase::SetupRoad;
            s.setup_idx = placed.wrapping_sub(road as u8);
            if s.setup_idx >= 2 * s.n || s.setup_player(s.setup_idx) != me {
                return Err(format!("seat {me} cannot be the one to decide in the setup after {placed} settlements"));
            }
            if road {
                let alone = |v: &usize| s.vowner[*v] == me && !s.touches_own_road(*v, me);
                s.last_settle = (0..N_VERT).find(alone).ok_or("every settlement has its road already")? as u8;
            }
            return Ok(());
        }
        s.setup_idx = 2 * s.n;
        if matches!(s.phase, Phase::PreRoll | Phase::Main) && s.has_rolled != (s.phase == Phase::Main) {
            return Err(format!("`has_rolled` is {} in the phase {:?}", s.has_rolled, v.phase));
        }
        match s.phase {
            Phase::Discard => {
                for (i, q) in v.players.iter().enumerate() {
                    s.discard[i] = q.to_discard;
                }
                if s.discard[me as usize] == 0 || s.discard[me as usize] as u32 > s.p[me as usize].n_res() {
                    return Err(format!("seat {me} cannot discard {} cards", s.discard[me as usize]));
                }
            }
            Phase::RoadBuilding => {
                if !(1..=2).contains(&v.free_roads) {
                    return Err(format!("there cannot be {} free roads to place", v.free_roads));
                }
                s.free_roads = v.free_roads;
            }
            Phase::TradeRespond | Phase::TradeChoose => {
                let o = v.offer.as_ref().ok_or("the `offer` is missing")?;
                s.offer = Offer { give: o.give, get: o.get };
                s.accepted = o.accepted.iter().filter(|&&j| j < s.n).fold(0, |mask, &j| mask | 1 << j);
            }
            _ => {}
        }
        if s.turn_player == me && s.actual_vp(me as usize) >= s.rules.vp_to_win {
            return Err(format!("seat {me} has won already, with {} points", s.actual_vp(me as usize)));
        }
        Ok(())
    }

    /// Everybody's resource cards as the seat to decide expects them. Seats without any
    /// expectation get one from what their buildings earn.
    fn expected(&self, s: &State) -> [[f32; 5]; 4] {
        let me = s.cur as usize;
        let mut e = [[0f32; 5]; 4];
        let mut unknown = Vec::new();
        let mut pool: [f32; 5] = std::array::from_fn(|r| BANK_START as f32 - s.bank[r] as f32 - s.p[me].res[r] as f32);
        for (i, q) in self.position.players.iter().enumerate().filter(|(i, _)| *i != me) {
            let given = q.expected.map(|x| x.max(0.0));
            let (sum, cards) = (given.iter().sum::<f32>(), q.cards as f32);
            // Leave numbers that fit as they are.
            let fits = (sum - cards).abs() < 1e-2;
            if !fits && sum < 1e-3 {
                unknown.push((i, q.cards as u32));
                continue;
            }
            let k = if fits { 1.0 } else { cards / sum };
            e[i] = given.map(|x| x * k);
            for r in 0..5 {
                pool[r] -= e[i][r];
            }
        }
        if !unknown.is_empty() {
            let prior = production_prior(s, &unknown, Some(pool));
            for (i, _) in unknown {
                e[i] = prior[i];
            }
        }
        e[me] = s.p[me].res.map(|x| x as f32);
        e
    }
}

fn read_dice(d: &DiceView, s: &State) -> Result<DiceDeck, String> {
    let mut deck = DiceDeck {
        on: s.rules.balanced_dice,
        left: d.left,
        n_left: d.left.iter().sum(),
        run: d.run,
        run_owner: d.run_seat.unwrap_or(NONE),
        ..DiceDeck::default()
    };
    if d.sevens.len() != s.n as usize
        || d.recent.len() > deck.recent.len()
        || (0..11).any(|i| d.left[i] > FULL_DECK[i])
        || d.recent.iter().any(|x| !(2..=12).contains(x))
    {
        return Err("the deck of the balanced dice is not possible".into());
    }
    deck.sevens[..d.sevens.len()].copy_from_slice(&d.sevens);
    deck.recent[..d.recent.len()].copy_from_slice(&d.recent);
    Ok(deck)
}

/// FNV-1a.
fn hash(text: &str) -> u64 {
    text.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3))
}
