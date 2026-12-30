use super::Agent;
use crate::game::*;

/// A plain rule-based bot, and a good first opponent: it builds the most valuable thing it can
/// pay for, trades with the bank only to finish a build, and robs whoever is ahead. It never
/// trades with other players.
#[derive(Clone)]
pub struct GreedyAgent {
    rng: Rng,
}

impl GreedyAgent {
    pub fn new() -> Self {
        GreedyAgent { rng: Rng::new(0) }
    }
}

impl Default for GreedyAgent {
    fn default() -> Self {
        GreedyAgent::new()
    }
}

/// How much `me` wants to build on vertex `v`: pips, more for new resources and harbours.
fn site_score(s: &State, v: usize, me: u8) -> f32 {
    let pips = s.board.vertex_pips(v);
    let mut have = [0u32; 5];
    for u in (0..N_VERT).filter(|&u| s.vowner[u] == me) {
        let q = s.board.vertex_pips(u);
        for r in 0..5 {
            have[r] += q[r] as u32;
        }
    }
    let mut score = 0.0;
    for r in 0..5 {
        score += pips[r] as f32;
        if pips[r] > 0 && have[r] == 0 {
            score += 2.5;
        }
    }
    score += 0.4 * (pips[WHEAT] + pips[ORE]) as f32 + 0.3 * (pips[WOOD] + pips[BRICK]) as f32;
    score
        + match s.board.vertex_port[v] {
            NONE => 0.0,
            GENERIC_PORT => 1.0,
            r if pips[r as usize] > 0 || have[r as usize] >= 5 => 2.0,
            _ => 0.5,
        }
}

/// The first of `moves` with the highest score.
fn best<K>(moves: impl Iterator<Item = (Action, K)>, better: impl Fn(&K, &K) -> bool) -> Option<Action> {
    moves.reduce(|a, b| if better(&b.1, &a.1) { b } else { a }).map(|(a, _)| a)
}

fn best_settlement(s: &State, me: u8, legal: &[Action]) -> Option<Action> {
    let sites = legal.iter().filter_map(|a| {
        if let Action::BuildSettlement(v) = a { Some((*a, site_score(s, *v as usize, me))) } else { None }
    });
    best(sites, |x, y| x > y)
}

fn best_city(s: &State, legal: &[Action]) -> Option<Action> {
    let pips = |v: u8| s.board.vertex_pips(v as usize).iter().map(|&x| x as u32).sum::<u32>();
    best(legal.iter().filter_map(|a| if let Action::BuildCity(v) = a { Some((*a, pips(*v))) } else { None }), |x, y| {
        x > y
    })
}

/// The road that leads to, or towards, the best free site.
fn best_road(s: &State, me: u8, legal: &[Action]) -> Option<Action> {
    let t = topo();
    let roads = legal.iter().filter_map(|a| {
        let Action::BuildRoad(e) = a else { return None };
        let mut score = 0.0f32;
        for &v in t.edge_vertices[*e as usize].iter() {
            let v = v as usize;
            if s.distance_ok(v) {
                score = score.max(site_score(s, v, me) + 1.0);
            }
            for k in 0..t.vertex_deg[v] as usize {
                let w = t.vertex_vertices[v][k] as usize;
                if s.distance_ok(w) {
                    score = score.max(site_score(s, w, me) * 0.6);
                }
            }
        }
        Some((*a, score))
    });
    best(roads, |x, y| x > y)
}

fn best_robber(s: &State, me: u8, legal: &[Action]) -> Option<Action> {
    let t = topo();
    let hexes = legal.iter().filter_map(|a| {
        let Action::MoveRobber(h, victim) = a else { return None };
        let mut score = 0.0;
        for &v in t.hex_vertices[*h as usize].iter() {
            let o = s.vowner[v as usize];
            if o == me {
                score -= 10.0;
            } else if o != NONE {
                score += s.board.hex_pips[*h as usize] as f32
                    * s.vlevel[v as usize] as f32
                    * (1.0 + 0.2 * s.public_vp(o as usize) as f32);
            }
        }
        if *victim != NONE {
            score += 0.5 * s.p[*victim as usize].n_res() as f32;
        }
        Some((*a, score))
    });
    best(hexes, |x, y| x > y)
}

/// A bank trade that completes `cost`, when exactly one card is missing.
fn trade_toward(s: &State, me: u8, cost: &[u8; 5]) -> Option<Action> {
    let pl = &s.p[me as usize];
    let missing: u8 = (0..5).map(|r| cost[r].saturating_sub(pl.res[r])).sum();
    let need = (0..5).find(|&r| pl.res[r] < cost[r])?;
    if missing != 1 || s.bank[need] == 0 {
        return None;
    }
    let spare = (0..5).find(|&r| r != need && pl.res[r] >= cost[r] + pl.rate(r))?;
    Some(Action::MaritimeTrade(spare as u8, need as u8))
}

/// The knight would free an own hex or win the largest army.
fn wants_knight(s: &State, me: u8) -> bool {
    let robbed = topo().hex_vertices[s.robber as usize].iter().any(|&v| s.vowner[v as usize] == me);
    robbed || (s.p[me as usize].knights() + 1 >= 3 && s.la_owner != me)
}

fn dev_play(obs: &Observation, legal: &[Action]) -> Option<Action> {
    let s = &obs.state;
    let me = obs.me as usize;
    let pl = &s.p[me];
    for a in legal {
        match *a {
            Action::PlayMonopoly(_) => {
                let held = |r: usize| (0..s.n as usize).filter(|&j| j != me).map(|j| obs.belief[j][r]).sum::<f32>();
                let r = (0..5).max_by(|&a, &b| held(a).partial_cmp(&held(b)).unwrap()).unwrap();
                if held(r) >= 3.0 {
                    return Some(Action::PlayMonopoly(r as u8));
                }
            }
            Action::PlayYearOfPlenty(r1, r2) => {
                let mut with = *pl;
                with.res[r1 as usize] += 1;
                if r2 != NONE {
                    with.res[r2 as usize] += 1;
                }
                if (pl.cities_left > 0 && with.has(&COST_CITY)) || (pl.settles_left > 0 && with.has(&COST_SETTLE)) {
                    return Some(*a);
                }
            }
            Action::PlayRoadBuilding => return Some(*a),
            Action::PlayKnight if wants_knight(s, obs.me) => return Some(*a),
            _ => {}
        }
    }
    None
}

impl GreedyAgent {
    fn main_turn(&mut self, obs: &Observation, legal: &[Action]) -> Action {
        let s = &obs.state;
        let me = obs.me;
        let pl = &s.p[me as usize];
        if let Some(a) = dev_play(obs, legal).or_else(|| best_city(s, legal)).or_else(|| best_settlement(s, me, legal))
        {
            return a;
        }
        let mut spots = Vec::new();
        s.settlement_spots(me, &mut spots);
        let goals = [
            (&COST_CITY, pl.cities_left > 0 && pl.n_settlements() > 0),
            (&COST_SETTLE, pl.settles_left > 0 && !spots.is_empty()),
        ];
        if let Some(a) = goals.iter().filter(|(_, open)| *open).find_map(|(cost, _)| trade_toward(s, me, cost)) {
            return a;
        }
        let road = best_road(s, me, legal);
        if let (true, Some(a)) = (spots.is_empty(), road) {
            return a;
        }
        if legal.contains(&Action::BuyDev) && (pl.res[ORE] > 1 || pl.cities_left == 0 || self.rng.f64() < 0.5) {
            return Action::BuyDev;
        }
        if pl.n_res() > s.rules.discard_limit as u32 {
            // Better to spend cards than to lose half of them to a seven.
            if let Some(a) = road.or_else(|| legal.iter().copied().find(|a| matches!(a, Action::MaritimeTrade(..)))) {
                return a;
            }
        }
        Action::EndTurn
    }
}

impl Agent for GreedyAgent {
    fn name(&self) -> String {
        "greedy".into()
    }

    fn new_game(&mut self, seat: u8, seed: u64) {
        self.rng = Rng::derive(seed, 0x6EED + seat as u64);
    }

    fn act(&mut self, obs: &Observation, legal: &[Action]) -> Action {
        let s = &obs.state;
        let me = obs.me;
        match s.phase {
            Phase::SetupSettlement => best_settlement(s, me, legal).unwrap_or(legal[0]),
            Phase::SetupRoad | Phase::RoadBuilding => best_road(s, me, legal).unwrap_or(legal[0]),
            Phase::Discard => {
                let res = s.p[me as usize].res;
                Action::Discard((0..5).max_by_key(|&r| res[r]).unwrap() as u8)
            }
            Phase::MoveRobber => best_robber(s, me, legal).unwrap_or(legal[0]),
            Phase::TradeRespond => Action::Respond(false),
            Phase::TradeChoose => Action::Cancel,
            Phase::PreRoll if legal.contains(&Action::PlayKnight) && wants_knight(s, me) => Action::PlayKnight,
            Phase::PreRoll => Action::Roll,
            Phase::Main => self.main_turn(obs, legal),
            Phase::GameOver => legal[0],
        }
    }
}
