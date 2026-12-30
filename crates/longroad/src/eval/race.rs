//! The race calculus: from a position to everybody's chance of winning, without any learning.
//!
//! Every seat is seen as an economy racing to the target. For each seat we
//!
//! 1. read its income per roll, its bank rates and its hand;
//! 2. run a build schedule: buy, again and again, what promises the most points soonest, with
//!    the exact time until each purchase can be paid when surplus cards go through the bank;
//!    this gives the expected number of rolls the seat needs to finish;
//! 3. put a log-normal distribution around that time;
//! 4. ask who finishes first, given that a seat can only win in its own turn.
//!
//! Only public information goes into other seats: their hands are the observer's estimates and
//! their development cards are priced from the cards the observer has not seen.
//!
//! The default parameters were fitted to the outcomes of games.

use crate::game::*;
use crate::math::{expf, logf, powf};
use crate::simd::{Vector, dispatch};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct RaceParams {
    /// Spread of the finishing time, relative to its mean.
    pub cv: f32,
    /// Spread of the finishing time that is always there, in rolls.
    pub sd_floor: f32,
    /// Bank rates are this much worse than they say, because trades come in whole cards.
    pub friction: f32,
    /// Share of the robbed hex's income that counts as lost.
    pub robber_block: f32,
    /// Cards of each resource that a typical later point costs.
    pub basket: [f32; 5],
    /// Weight of the rest of the race when choosing the next purchase.
    pub lookahead: f32,
    /// Building sites considered at each step.
    pub site_topk: f32,
    /// Longest way to a site that is considered, in roads.
    pub max_road_dist: f32,
    /// How much opponents close to a site make it less attractive.
    pub contest: f32,
    /// How much likelier than the unseen cards say a held development card is a point.
    pub vp_tilt: f32,
    /// What the progress cards are worth, in resource cards.
    pub yop_cards: f32,
    pub mono_cards: f32,
    pub rb_cards: f32,
    /// How much of the two points of largest army and longest road count.
    pub la_weight: f32,
    pub lr_weight: f32,
    /// Weight of the cards a seven would cost.
    pub discard_risk: f32,
    /// How fast a lead in knights or roads makes those points safe.
    pub hold_slope: f32,
    /// Purchases to look ahead.
    pub plan_steps: f32,
    /// Weight of harbours in the choice of sites.
    pub port_weight: f32,
    /// Rolls the leader loses for each point above the average. Negative: rolls that the lead
    /// saves.
    pub leader_tax: f32,
    /// A lead saves no more than this share of the rolls that are left. 0 for no limit.
    pub lead_cap: f32,
    /// Cards in hand are worth this much less than buildings.
    pub hand_dep: f32,
    /// Chance that somebody takes an open site within 20 rolls.
    pub site_hazard: f32,
    /// Factor on every spread once somebody has 8 points.
    pub end_sigma: f32,
}

impl RaceParams {
    /// The parameters the policy nets were trained with. They are part of those nets' inputs, so
    /// they must not change.
    pub const NET_INPUTS: RaceParams = RaceParams {
        cv: 0.35,
        sd_floor: 6.0,
        friction: 1.2,
        robber_block: 0.5,
        basket: [1.0, 1.0, 0.6, 1.4, 1.4],
        lookahead: 1.0,
        site_topk: 4.0,
        max_road_dist: 3.0,
        contest: 0.35,
        vp_tilt: 1.5,
        yop_cards: 2.0,
        mono_cards: 3.0,
        rb_cards: 4.0,
        la_weight: 0.6,
        lr_weight: 0.6,
        discard_risk: 1.0,
        hold_slope: 0.8,
        plan_steps: 14.0,
        port_weight: 1.0,
        leader_tax: 0.0,
        lead_cap: 0.0,
        hand_dep: 0.12,
        site_hazard: 0.15,
        end_sigma: 1.0,
    };

    /// Fitted to the outcomes of 4-player games. The value nets read what they say, so they must
    /// not change either.
    pub const FITTED: RaceParams = RaceParams {
        cv: 0.83960634,
        sd_floor: 20.942057,
        friction: 1.2,
        robber_block: 0.5,
        basket: [1.0876006, 2.7585015, 1.5556203, 2.9183836, 2.7802923],
        lookahead: 1.0,
        site_topk: 4.0,
        max_road_dist: 3.0,
        contest: 0.037499994,
        vp_tilt: 0.80289215,
        yop_cards: 1.375,
        mono_cards: 2.2633169,
        rb_cards: 3.8125,
        la_weight: 0.36562502,
        lr_weight: 0.50625,
        discard_risk: 1.0,
        hold_slope: 1.4945968,
        plan_steps: 14.0,
        port_weight: 1.0,
        leader_tax: -4.0,
        lead_cap: 0.0,
        hand_dep: 0.12,
        site_hazard: 0.0,
        end_sigma: 0.8824969,
    };

    /// For agents without nets. By the fitted numbers a large lead saves more rolls than are left,
    /// and whoever believes to have won already sees no difference between one plan and another.
    pub const ALONE: RaceParams = RaceParams { lead_cap: 0.9, ..RaceParams::FITTED };
}

impl Default for RaceParams {
    fn default() -> Self {
        RaceParams::ALONE
    }
}

/// Distances between vertices, in roads.
pub fn vertex_distances() -> &'static [[u8; N_VERT]; N_VERT] {
    static D: OnceLock<Box<[[u8; N_VERT]; N_VERT]>> = OnceLock::new();
    D.get_or_init(|| {
        let t = topo();
        let mut d = Box::new([[255u8; N_VERT]; N_VERT]);
        for s in 0..N_VERT {
            let mut queue = std::collections::VecDeque::from([s]);
            d[s][s] = 0;
            while let Some(v) = queue.pop_front() {
                for &w in &t.vertex_vertices[v][..t.vertex_deg[v] as usize] {
                    if d[s][w as usize] == 255 {
                        d[s][w as usize] = d[s][v] + 1;
                        queue.push_back(w as usize);
                    }
                }
            }
        }
        d
    })
}

/// Roads `pl` still needs to each vertex, not through other players' buildings or roads; 0 for
/// vertices it touches already, 255 beyond `maxd`.
pub fn road_distances(s: &State, pl: u8, maxd: u8) -> [u8; N_VERT] {
    let t = topo();
    let mut d = [255u8; N_VERT];
    let mut queue = [0u8; N_VERT];
    let (mut head, mut tail) = (0usize, 0usize);
    for v in 0..N_VERT {
        let own_road = || (0..t.vertex_deg[v] as usize).any(|k| s.eowner[t.vertex_edges[v][k] as usize] == pl);
        if s.vowner[v] == pl || (s.vowner[v] == NONE && own_road()) {
            d[v] = 0;
            queue[tail] = v as u8;
            tail += 1;
        }
    }
    while head < tail {
        let v = queue[head] as usize;
        head += 1;
        if d[v] >= maxd {
            continue;
        }
        for k in 0..t.vertex_deg[v] as usize {
            let w = t.vertex_vertices[v][k] as usize;
            let free_edge = s.eowner[t.vertex_edges[v][k] as usize] == NONE;
            if free_edge && (s.vowner[w] == NONE || s.vowner[w] == pl) && d[w] == 255 {
                d[w] = d[v] + 1;
                queue[tail] = w as u8;
                tail += 1;
            }
        }
    }
    d
}

/// Purchases whose waiting time is wanted, stored by column so that many are solved at once.
#[repr(C, align(64))]
struct Purchases {
    cost: [[f32; Purchases::MAX]; 5],
    hand: [[f32; Purchases::MAX]; 5],
    income: [[f32; Purchases::MAX]; 5],
    rate: [[f32; Purchases::MAX]; 5],
    wild: [f32; Purchases::MAX],
    /// The answers.
    rolls: [f32; Purchases::MAX],
    n: usize,
}

/// A purchase that can never be paid takes this many rolls.
const NEVER: f32 = 1.0e4;

impl Purchases {
    /// More than a step of the schedule ever needs, and a multiple of every vector's size.
    const MAX: usize = 32;

    fn new() -> Self {
        const COL: [f32; Purchases::MAX] = [0.0; Purchases::MAX];
        Purchases {
            cost: [COL; 5],
            hand: [COL; 5],
            income: [COL; 5],
            rate: [[1.0; Self::MAX]; 5],
            wild: COL,
            rolls: COL,
            n: 0,
        }
    }

    /// Adds a purchase and returns its number.
    #[inline]
    fn add(&mut self, cost: &[f32; 5], hand: &[f32; 5], income: &[f32; 5], rate: &[f32; 5], wild: f32) -> usize {
        let i = self.n;
        for r in 0..5 {
            self.cost[r][i] = cost[r];
            self.hand[r][i] = hand[r];
            self.income[r][i] = income[r];
            self.rate[r][i] = rate[r];
        }
        self.wild[i] = wild;
        self.n += 1;
        i
    }

    fn solve(&mut self) {
        solve_purchases(self);
    }
}

/// Fills in the least t >= 0 at which hand and income pay the cost of each purchase, when
/// `rate[r]` surplus cards of resource r buy any missing card and `wild` cards are anything:
///
/// sum_r max(0, hand + t income - cost) / rate + wild >= sum_r max(0, cost - hand - t income)
///
/// Surplus minus shortage grows with t and is linear between the times at which a resource
/// stops being short, so we find the last of those times that is too early and go on in a
/// straight line from there.
#[inline(always)]
unsafe fn solve_purchases_with<V: Vector>(p: &mut Purchases) {
    const { assert!(Purchases::MAX.is_multiple_of(V::LANES)) };
    let mut from = 0;
    while from < p.n {
        unsafe {
            let load = |m: &[[f32; Purchases::MAX]; 5]| -> [V; 5] {
                std::array::from_fn(|r| V::load(m[r].as_ptr().add(from)))
            };
            let (cost, hand, income, rate) = (load(&p.cost), load(&p.hand), load(&p.income), load(&p.rate));
            let (zero, tiny, never, infinity) =
                (V::splat(0.0), V::splat(1e-9), V::splat(NEVER), V::splat(f32::INFINITY));
            let sold: [V; 5] = std::array::from_fn(|r| income[r].div(rate[r]));
            // When each resource stops being short: from the start, at some time, or never.
            let ready: [V; 5] = std::array::from_fn(|r| {
                let missing = cost[r].sub(hand[r]);
                let t = V::select(tiny.lt(income[r]), missing.div(income[r]), infinity);
                V::select(zero.lt(missing), t, zero)
            });
            // The balance and its slope now, and at each of the times in `ready`.
            let mut at = [zero; 6];
            at[1..].copy_from_slice(&ready);
            let mut balance = [V::load(p.wild.as_ptr().add(from)); 6];
            let mut slope = [zero; 6];
            for k in 0..6 {
                // A time that never comes is never looked at below.
                let t = V::select(at[k].lt(infinity), at[k], zero);
                for r in 0..5 {
                    let x = hand[r].add(t.mul(income[r])).sub(cost[r]);
                    let enough = ready[r].le(t);
                    balance[k] = balance[k].add(V::select(enough, x.div(rate[r]), x));
                    slope[k] = slope[k].add(V::select(enough, sold[r], income[r]));
                }
            }
            // The first time that is late enough, and the last one before it.
            let mut enough = infinity;
            for k in 1..6 {
                enough =
                    V::select(V::and(zero.le(balance[k]), V::and(zero.lt(at[k]), at[k].lt(enough))), at[k], enough);
            }
            let (mut t0, mut b0, mut s0) = (zero, balance[0], slope[0]);
            for k in 1..6 {
                let later = V::and(at[k].lt(enough), t0.lt(at[k]));
                t0 = V::select(later, at[k], t0);
                b0 = V::select(later, balance[k], b0);
                s0 = V::select(later, slope[k], s0);
            }
            let grows = tiny.lt(s0);
            let more = V::select(grows, zero.sub(b0).div(s0), zero);
            let before = V::select(grows, t0.add(more.max(zero)), enough);
            let after = t0.add(more);
            let after = V::select(V::and(grows, after.lt(never)), after, never);
            let t = V::select(enough.lt(infinity), before, after);
            V::select(balance[0].lt(zero), t, zero).store(p.rolls.as_mut_ptr().add(from));
        }
        from += V::LANES;
    }
}

dispatch! {
    fn solve_purchases(p: &mut Purchases) = solve_purchases_with
}

/// The waiting time of one purchase.
#[cfg(test)]
fn time_to_afford(cost: &[f32; 5], hand: &[f32; 5], income: &[f32; 5], rate: &[f32; 5], wild: f32) -> f32 {
    let mut p = Purchases::new();
    p.add(cost, hand, income, rate, wild);
    p.solve();
    p.rolls[0]
}

/// Takes `cost` out of `hand`, with surplus cards sold at `rate` for what is missing.
fn pay(hand: &mut [f32; 5], cost: &[f32; 5], rate: &[f32; 5], wild: &mut f32) {
    let mut missing = 0.0;
    for r in 0..5 {
        hand[r] -= cost[r];
        if hand[r] < 0.0 {
            missing -= hand[r];
            hand[r] = 0.0;
        }
    }
    if missing <= 0.0 {
        return;
    }
    let from_wild = missing.min(*wild);
    *wild -= from_wild;
    missing -= from_wild;
    if missing <= 0.0 {
        return;
    }
    let for_sale: f32 = (0..5).map(|r| hand[r] / rate[r]).sum();
    if for_sale > 1e-9 {
        let k = (missing / for_sale).min(1.0);
        for x in hand {
            *x -= *x * k;
        }
    }
}

/// An open building site.
#[derive(Clone, Copy, Debug)]
struct Site {
    income: [f32; 5],
    port: u8,
    /// Roads needed to reach it.
    dist: f32,
    /// How many opponents are as close to it, the closer the more.
    pressure: f32,
    v: u8,
    open: bool,
}

/// What the race calculus says about one seat.
#[derive(Clone, Copy, Debug, Default)]
pub struct SeatRace {
    /// Expected points now, with the hidden ones.
    pub vp: f32,
    pub hand: [f32; 5],
    /// Cards of any kind that the seat's progress cards stand for.
    pub wild: f32,
    /// Expected cards per roll.
    pub income: [f32; 5],
    pub rate: [f32; 5],
    /// Expected rolls until the seat reaches the target, and their spread.
    pub finish: f32,
    pub sigma: f32,
    /// Rolls until the seat's next chance to build.
    pub offset: f32,
}

/// The race calculus' view of a position.
#[derive(Clone, Debug)]
pub struct Race {
    /// Everybody's chance of winning.
    pub p: [f32; 4],
    pub seats: [SeatRace; 4],
    /// [`road_distances`] of every seat up to `maxd`.
    pub dists: [[u8; N_VERT]; 4],
    pub maxd: u8,
}

const CITY: [f32; 5] = [0.0, 0.0, 0.0, 2.0, 3.0];
const SETTLE: [f32; 5] = [1.0, 1.0, 1.0, 1.0, 0.0];
const ROAD: [f32; 5] = [1.0, 1.0, 0.0, 0.0, 0.0];
const DEV: [f32; 5] = [0.0, 0.0, 1.0, 1.0, 1.0];

fn add5(a: &mut [f32; 5], b: &[f32; 5]) {
    for r in 0..5 {
        a[r] += b[r];
    }
}

/// Rolls until each seat's next chance to build. `turn_over` treats the present turn as done.
fn offsets(s: &State, turn_over: bool) -> [f32; 4] {
    let n = s.n as usize;
    let mut o = [0f32; 4];
    for k in 0..n {
        let seat = (s.turn_player as usize + k) % n;
        o[seat] = match (s.has_rolled, turn_over) {
            (true, false) => k as f32,
            (false, false) => (k + 1) as f32,
            (_, true) if k == 0 => n as f32,
            (_, true) => k as f32,
        };
    }
    o
}

/// Makes `rate` what it becomes with a harbour of type `port`.
fn add_port(rate: &mut [f32; 5], port: u8, friction: f32, weight: f32) {
    let w = weight.clamp(0.0, 1.0);
    let mut better = |r: usize, cards: f32| {
        let new = (cards * friction).min(rate[r]);
        rate[r] += (new - rate[r]) * w;
    };
    if port == GENERIC_PORT { (0..5).for_each(|r| better(r, 3.0)) } else { better(port as usize, 2.0) }
}

/// What the unseen development cards say about a card nobody has shown.
#[derive(Clone, Copy)]
struct Unseen {
    knight: f32,
    vp: f32,
    progress: f32,
    /// Resource cards that an average progress card stands for.
    progress_cards: f32,
}

impl Unseen {
    fn new(unseen: &[u8; 5], prm: &RaceParams) -> Unseen {
        let total: f32 = unseen.iter().map(|&x| x as f32).sum::<f32>().max(1.0);
        let progress = unseen[ROADB] + unseen[YOP] + unseen[MONO];
        let progress_cards = if progress > 0 {
            (unseen[ROADB] as f32 * prm.rb_cards
                + unseen[YOP] as f32 * prm.yop_cards
                + unseen[MONO] as f32 * prm.mono_cards)
                / progress as f32
        } else {
            0.0
        };
        Unseen {
            knight: unseen[KNIGHT] as f32 / total,
            vp: unseen[VPCARD] as f32 / total,
            progress: progress as f32 / total,
            progress_cards,
        }
    }
}

/// A seat's position at the start of its build schedule.
struct Economy {
    vp: f32,
    hand: [f32; 5],
    wild: f32,
    income: [f32; 5],
    /// Income of each settlement, which a city would add once more.
    settlements: Vec<[f32; 5]>,
    sites: Vec<Site>,
    settles_left: i32,
    cities_left: i32,
    roads_left: f32,
    deck: f32,
    /// Knights still to draw for the largest army, roads still to build for the longest road.
    la_need: f32,
    lr_need: f32,
}

/// One thing a seat could buy next in its schedule.
#[derive(Clone, Copy)]
struct Purchase {
    kind: Kind,
    vp: f32,
    income: [f32; 5],
    cost: [f32; 5],
    /// Numbers of the waiting times: until it is paid, and per later point afterwards.
    wait: usize,
    after: Option<usize>,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    City(usize),
    Settlement(usize),
    Dev,
    LongestRoad,
}

impl RaceParams {
    /// Judges `s` as seat `me` sees it. `unseen` are the development cards `me` has not seen.
    /// `turn_over`: what the player could still do in this turn does not count.
    pub fn eval(&self, s: &State, me: u8, unseen: &[u8; 5], turn_over: bool) -> Race {
        let n = s.n as usize;
        let mut seats = [SeatRace::default(); 4];
        if s.phase == Phase::GameOver {
            let mut p = [0f32; 4];
            if s.winner != NONE {
                p[s.winner as usize] = 1.0;
            } else {
                p[..n].fill(1.0 / n as f32);
            }
            return Race { p, seats, dists: [[255; N_VERT]; 4], maxd: 0 };
        }
        let offs = offsets(s, turn_over);
        let maxd = self.max_road_dist.clamp(0.0, 6.0) as u8;
        let mut dists = [[255u8; N_VERT]; 4];
        for q in 0..n {
            dists[q] = road_distances(s, q as u8, maxd);
        }
        let cards = Unseen::new(unseen, self);
        for q in 0..n {
            seats[q] = self.seat(s, q, me as usize, &cards, offs[q], &dists);
        }
        if self.leader_tax != 0.0 {
            let mean = seats[..n].iter().map(|x| x.vp).sum::<f32>() / n as f32;
            for x in &mut seats[..n] {
                let rolls = self.leader_tax * (x.vp - mean).max(0.0);
                x.finish += if self.lead_cap > 0.0 { rolls.max(-self.lead_cap * x.finish) } else { rolls };
            }
        }
        if self.end_sigma != 1.0 && seats[..n].iter().any(|x| x.vp >= 8.0) {
            for x in &mut seats[..n] {
                x.sigma *= self.end_sigma.max(0.05);
            }
        }
        Race { p: first_to_finish(&seats[..n]), seats, dists, maxd }
    }

    fn seat(
        &self,
        s: &State,
        q: usize,
        me: usize,
        unseen: &Unseen,
        offset: f32,
        dists: &[[u8; N_VERT]; 4],
    ) -> SeatRace {
        let t = topo();
        let b = &s.board;
        let n = s.n as usize;
        let pl = &s.p[q];
        let others = || (0..n).filter(|&o| o != q);
        let hex_income = |v: usize, robber: bool| {
            let mut x = [0f32; 5];
            for &h in t.vertex_hexes[v].iter().filter(|&&h| h != NONE && b.hex_res[h as usize] != DESERT) {
                let mut per_roll = b.hex_pips[h as usize] as f32 * (1.0 / 36.0);
                if robber && h == s.robber {
                    per_roll *= 1.0 - self.robber_block;
                }
                x[b.hex_res[h as usize] as usize] += per_roll;
            }
            x
        };

        let mut income = [0f32; 5];
        let mut settlements = Vec::with_capacity(8);
        for v in (0..N_VERT).filter(|&v| s.vowner[v] as usize == q) {
            let x = hex_income(v, true);
            for r in 0..5 {
                income[r] += x[r] * s.vlevel[v] as f32;
            }
            if s.vlevel[v] == 1 {
                settlements.push(x);
            }
        }
        let rate = std::array::from_fn(|r| pl.rate(r) as f32 * self.friction);

        // Hidden cards of other seats count by what the observer has not seen.
        let mut vp = s.public_vp(q) as f32;
        let wild;
        let knights;
        if q == me {
            vp += pl.dev[VPCARD] as f32;
            wild = pl.dev[YOP] as f32 * self.yop_cards
                + pl.dev[MONO] as f32 * self.mono_cards
                + pl.dev[ROADB] as f32 * self.rb_cards * 0.5;
            knights = pl.dev[KNIGHT] as f32;
        } else {
            let held = pl.n_dev() as f32;
            let p_vp = (unseen.vp * self.vp_tilt).min(1.0);
            vp += held * p_vp;
            let rest = (1.0 - p_vp).max(0.0);
            let share = if unseen.knight + unseen.progress > 0.0 {
                unseen.knight / (unseen.knight + unseen.progress)
            } else {
                0.0
            };
            knights = held * rest * share;
            wild = held * rest * (1.0 - share) * unseen.progress_cards * 0.5;
        }

        let mut hand = pl.res.map(|x| x as f32);
        let cards: f32 = hand.iter().sum();
        let limit = s.rules.discard_limit as f32;
        if cards > limit && self.discard_risk > 0.0 {
            let p_seven = 1.0 - powf(5.0 / 6.0, offset.max(1.0));
            let keep = 1.0 - self.discard_risk * p_seven * 0.5 * (cards - limit).min(cards * 0.5) / cards * 2.0;
            let keep = keep.clamp(0.4, 1.0);
            hand = hand.map(|x| x * keep);
        }
        hand = hand.map(|x| x * (1.0 - self.hand_dep));

        let mut sites = Vec::with_capacity(16);
        for v in (0..N_VERT).filter(|&v| dists[q][v] != 255 && s.distance_ok(v)) {
            let mine = dists[q][v];
            let mut pressure = 0.0;
            for o in others() {
                let theirs = dists[o][v];
                if theirs != 255 && theirs <= mine + 1 {
                    pressure += 1.0 / (1.0 + (theirs as f32 - mine as f32).max(0.0));
                }
            }
            sites.push(Site {
                income: hex_income(v, false),
                port: b.vertex_port[v],
                dist: mine as f32,
                pressure,
                v: v as u8,
                open: true,
            });
        }

        // Largest army and longest road: what is missing, or how safe they are.
        let my_knights = pl.knights() as f32;
        let their_knights = others().map(|o| s.p[o].knights() as f32).fold(0.0, f32::max);
        let my_road = pl.road_len as f32;
        let their_road = others().map(|o| s.p[o].road_len as f32).fold(0.0, f32::max);
        let at_risk = |margin: f32| 1.0 - 1.0 / (1.0 + expf(-self.hold_slope * (margin + 0.5)));
        let (mut la_need, mut lr_need) = (0.0, 0.0);
        if s.la_owner as usize == q {
            vp -= 2.0 * at_risk(my_knights + knights - their_knights) * self.la_weight;
        } else {
            la_need = ((their_knights + 1.0).max(3.0) - my_knights).max(0.0);
        }
        if s.lr_owner as usize == q {
            vp -= 2.0 * at_risk(my_road - their_road) * self.lr_weight;
        } else {
            lr_need = ((their_road + 1.0).max(5.0) - my_road).max(0.0);
        }

        let start = Economy {
            vp,
            hand,
            wild,
            income,
            settlements,
            sites,
            settles_left: pl.settles_left as i32,
            cities_left: pl.cities_left as i32,
            roads_left: pl.roads_left as f32,
            deck: s.deck_len as f32,
            la_need: (la_need - knights).max(0.0),
            lr_need,
        };
        let mut rate_now: [f32; 5] = rate;
        let finish = self.schedule(start, &mut rate_now, unseen, s.rules.vp_to_win as f32);
        let spread = self.cv * finish;
        let sigma = (spread * spread + self.sd_floor * self.sd_floor).sqrt();
        SeatRace { vp, hand, wild, income, rate: rate_now, finish, sigma, offset }
    }

    /// Runs the build schedule and returns the rolls it takes to reach `target` points. `rate`
    /// ends up with the harbours won on the way.
    fn schedule(&self, start: Economy, rate: &mut [f32; 5], unseen: &Unseen, target: f32) -> f32 {
        let Economy {
            mut vp,
            mut hand,
            mut wild,
            mut income,
            mut settlements,
            mut sites,
            mut settles_left,
            mut cities_left,
            mut roads_left,
            mut deck,
            la_need,
            mut lr_need,
        } = start;
        let basket = self.basket;
        let basket_cards: f32 = basket.iter().sum::<f32>().max(1e-3);
        let worth = |x: &[f32; 5]| -> f32 { (0..5).map(|r| x[r] * basket[r]).sum::<f32>() / basket_cards };
        let site_worth: Vec<(f32, f32)> =
            sites.iter().map(|x| (worth(&x.income), 1.0 + self.contest * x.pressure)).collect();
        let top = (self.site_topk.max(1.0) as usize).min(8);
        let mut t = 0.0f32;
        let mut la_progress = 0.0f32;
        // Rolls per later point with the present income, until a build changes it.
        let mut per_point: Option<f32> = None;
        // At most 1 + 8 + 2 purchases, and a basket after the first 9 of them and now.
        let mut options: Vec<Purchase> = Vec::with_capacity(11);
        let mut waits = Purchases::new();
        for _ in 0..self.plan_steps.max(1.0) as usize {
            if vp >= target - 1e-3 {
                return t;
            }
            options.clear();
            waits.n = 0;
            let more_needed = target - vp - 1.0 > 0.0;
            if cities_left > 0 && !settlements.is_empty() {
                let mut best = (0, f32::MIN);
                for (i, x) in settlements.iter().enumerate() {
                    let w = worth(x);
                    if w > best.1 {
                        best = (i, w);
                    }
                }
                let more = settlements[best.0];
                let wait = waits.add(&CITY, &hand, &income, rate, wild);
                let after = more_needed.then(|| {
                    let mut then = income;
                    add5(&mut then, &more);
                    waits.add(&basket, &[0.0; 5], &then, rate, 0.0)
                });
                options.push(Purchase { kind: Kind::City(best.0), vp: 1.0, income: more, cost: CITY, wait, after });
            }
            if settles_left > 0 && !sites.is_empty() {
                // The sites with the most income for their cost.
                let mut ranked = [(f32::MIN, usize::MAX); 8];
                for (i, x) in sites.iter().enumerate() {
                    if !x.open || x.dist > roads_left {
                        continue;
                    }
                    let mut value = site_worth[i].0 / ((4.0 + 2.0 * x.dist) * site_worth[i].1);
                    if x.port != NONE {
                        value *= 1.0 + 0.15 * self.port_weight;
                    }
                    if value > ranked[top - 1].0 {
                        let mut j = top - 1;
                        ranked[j] = (value, i);
                        while j > 0 && ranked[j].0 > ranked[j - 1].0 {
                            ranked.swap(j, j - 1);
                            j -= 1;
                        }
                    }
                }
                for &(_, i) in ranked[..top].iter().filter(|x| x.1 != usize::MAX) {
                    let site = sites[i];
                    let cost = std::array::from_fn(|r| SETTLE[r] + ROAD[r] * site.dist);
                    let wait = waits.add(&cost, &hand, &income, rate, wild);
                    let after = more_needed.then(|| {
                        let mut then = income;
                        add5(&mut then, &site.income);
                        let mut new_rate = *rate;
                        if site.port != NONE {
                            add_port(&mut new_rate, site.port, self.friction, self.port_weight);
                        }
                        waits.add(&basket, &[0.0; 5], &then, &new_rate, 0.0)
                    });
                    options.push(Purchase {
                        kind: Kind::Settlement(i),
                        vp: 1.0,
                        income: site.income,
                        cost,
                        wait,
                        after,
                    });
                }
            }
            if deck >= 1.0 {
                let per_knight = if la_need > 0.0 && la_need <= 4.0 && la_progress < la_need {
                    2.0 * self.la_weight / la_need
                } else {
                    0.0
                };
                let gain =
                    unseen.vp + unseen.knight * per_knight + unseen.progress * unseen.progress_cards / basket_cards;
                if gain > 1e-3 {
                    options.push(Purchase {
                        kind: Kind::Dev,
                        vp: gain,
                        income: [0.0; 5],
                        cost: DEV,
                        wait: waits.add(&DEV, &hand, &income, rate, wild),
                        after: None,
                    });
                }
            }
            if lr_need > 0.0 && lr_need <= 4.0 && lr_need <= roads_left {
                let cost = ROAD.map(|x| x * lr_need);
                options.push(Purchase {
                    kind: Kind::LongestRoad,
                    vp: 2.0 * self.lr_weight,
                    income: [0.0; 5],
                    cost,
                    wait: waits.add(&cost, &hand, &income, rate, wild),
                    after: None,
                });
            }
            let now = per_point.is_none().then(|| waits.add(&basket, &[0.0; 5], &income, rate, 0.0));
            waits.solve();
            let per_now = *per_point.get_or_insert_with(|| waits.rolls[now.unwrap()]);

            let mut best: Option<(f32, f32, &Purchase)> = None;
            for x in &options {
                let mut wait = waits.rolls[x.wait];
                if let Kind::Settlement(i) = x.kind {
                    // Somebody may take the site before we get there.
                    let still_open = expf(-(self.site_hazard + self.contest * sites[i].pressure) * (t + wait) / 20.0);
                    wait /= still_open.max(0.05);
                }
                let left = target - vp - if x.kind == Kind::LongestRoad { x.vp } else { 1.0 };
                let ahead = if left <= 0.0 { 0.0 } else { left * x.after.map_or(per_now, |k| waits.rolls[k]) };
                // A card brings a fraction of a point: compare by time per whole point.
                let first = if x.kind == Kind::Dev { wait / x.vp.min(1.0) } else { wait };
                let score = first + self.lookahead * ahead;
                if score < best.map_or(f32::INFINITY, |b| b.0) {
                    best = Some((score, wait, x));
                }
            }
            let Some((_, wait, &x)) = best else { break };
            if wait >= 1.0e3 {
                break;
            }
            t += wait;
            for r in 0..5 {
                hand[r] += wait * income[r];
            }
            pay(&mut hand, &x.cost, rate, &mut wild);
            vp += x.vp;
            add5(&mut income, &x.income);
            match x.kind {
                Kind::City(i) => {
                    settlements.swap_remove(i);
                    cities_left -= 1;
                    settles_left += 1;
                    per_point = None;
                }
                Kind::Settlement(i) => {
                    let new = sites[i];
                    roads_left -= new.dist;
                    settles_left -= 1;
                    settlements.push(new.income);
                    if new.port != NONE {
                        add_port(rate, new.port, self.friction, self.port_weight);
                    }
                    // It closes the sites next to it and brings the others nearer.
                    let dist = &vertex_distances()[new.v as usize];
                    for other in sites.iter_mut().filter(|x| x.open) {
                        let d = dist[other.v as usize];
                        if d <= 1 {
                            other.open = false;
                        } else {
                            other.dist = other.dist.min((d as f32 - 1.0).max(1.0));
                        }
                    }
                    per_point = None;
                }
                Kind::Dev => {
                    deck -= 1.0;
                    la_progress += unseen.knight;
                }
                Kind::LongestRoad => {
                    roads_left -= lr_need;
                    lr_need = 0.0;
                }
            }
        }
        if vp >= target - 1e-3 {
            return t;
        }
        let per = per_point.unwrap_or_else(|| {
            waits.n = 0;
            waits.add(&basket, &[0.0; 5], &income, rate, 0.0);
            waits.solve();
            waits.rolls[0]
        });
        (t + (target - vp) * per).min(NEVER)
    }
}

/// The standard normal distribution function (Abramowitz and Stegun 7.1.26).
#[allow(clippy::excessive_precision)]
#[inline]
fn norm_cdf(x: f32) -> f32 {
    let z = x / std::f32::consts::SQRT_2;
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
            * t
            * expf(-a * a);
    0.5 * (1.0 + z.signum() * y)
}

/// ln(i + 0.5).
fn ln_half() -> &'static [f32; 272] {
    static L: OnceLock<[f32; 272]> = OnceLock::new();
    L.get_or_init(|| std::array::from_fn(|i| logf(i as f32 + 0.5)))
}

/// Each seat's chance of being the first to finish, when seat q can claim the win only at rolls
/// `offset_q`, `offset_q + n`, `offset_q + 2n`, ...
fn first_to_finish(seats: &[SeatRace]) -> [f32; 4] {
    /// Own turns looked at.
    const TURNS: usize = 64;
    let n = seats.len();
    let ln = ln_half();
    // done[q][j]: seat q has finished by its (j + 1)-th own turn.
    let mut done = [[1f32; TURNS]; 4];
    for (q, x) in seats.iter().enumerate() {
        if x.finish <= 1e-3 {
            continue;
        }
        let var = logf(1.0 + (x.sigma * x.sigma) / (x.finish * x.finish));
        let mu = logf(x.finish) - 0.5 * var;
        let sd = var.sqrt();
        for (j, d) in done[q].iter_mut().enumerate() {
            *d = norm_cdf((ln[x.offset as usize + j * n] - mu) / sd);
        }
    }
    let mut p = [0f32; 4];
    for q in 0..n {
        // Seat i has had j + earlier[i] own turns before seat q's (j + 1)-th.
        let earlier: [i32; 4] = std::array::from_fn(|i| {
            if i < n {
                (seats[q].offset as i32 - seats[i].offset as i32 + n as i32 - 1).div_euclid(n as i32)
            } else {
                0
            }
        });
        let mut before = 0.0f32;
        for j in 0..TURNS {
            let just_now = done[q][j] - before;
            before = done[q][j];
            if just_now <= 1e-7 {
                continue;
            }
            let mut nobody_else = 1.0f32;
            for i in (0..n).filter(|&i| i != q) {
                let turns = j as i32 + earlier[i];
                if turns > 0 {
                    nobody_else *= 1.0 - done[i][(turns as usize - 1).min(TURNS - 1)];
                }
            }
            p[q] += just_now * nobody_else;
        }
    }
    let total: f32 = p[..n].iter().sum();
    if total > 1e-9 {
        p[..n].iter_mut().for_each(|x| *x /= total);
    } else {
        p[..n].fill(1.0 / n as f32);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waiting_times() {
        let rate = [4.0; 5];
        // One each of four resources at 0.1 a roll, from nothing.
        let t = time_to_afford(&SETTLE, &[0.0; 5], &[0.1, 0.1, 0.1, 0.1, 0.0], &rate, 0.0);
        assert!((t - 10.0).abs() < 1e-3, "{t}");
        // Ore on top, sold 4:1: 0.425 t = 4.
        let t = time_to_afford(&SETTLE, &[0.0; 5], &[0.1; 5], &rate, 0.0);
        assert!((t - 4.0 / 0.425).abs() < 1e-3, "{t}");
        // In hand already, and through the bank without income.
        assert_eq!(time_to_afford(&SETTLE, &[1.0, 1.0, 1.0, 1.0, 0.0], &[0.1; 5], &rate, 0.0), 0.0);
        assert_eq!(time_to_afford(&ROAD, &[0.0, 0.0, 0.0, 0.0, 8.0], &[0.0; 5], &rate, 0.0), 0.0);
        assert_eq!(time_to_afford(&ROAD, &[0.0, 0.0, 0.0, 0.0, 4.0], &[0.0; 5], &rate, 0.0), NEVER);
        assert_eq!(time_to_afford(&ROAD, &[1.0, 0.0, 0.0, 0.0, 0.0], &[0.0; 5], &rate, 1.0), 0.0);
    }

    /// The balance of surplus and shortage is zero at the answer, or not negative from the start.
    #[test]
    fn waiting_times_balance() {
        let mut rng = Rng::new(5);
        for _ in 0..3000 {
            let mut p = Purchases::new();
            let mut problems = Vec::new();
            for _ in 0..1 + rng.below(Purchases::MAX as u32) {
                let cost: [f32; 5] = std::array::from_fn(|_| rng.below(4) as f32);
                let hand: [f32; 5] = std::array::from_fn(|_| rng.below(5) as f32 * 0.88);
                let income: [f32; 5] = std::array::from_fn(|_| rng.below(8) as f32 / 36.0);
                let rate: [f32; 5] = std::array::from_fn(|_| (2.0 + rng.below(3) as f32) * 1.2);
                let wild = rng.below(3) as f32 * 0.7;
                p.add(&cost, &hand, &income, &rate, wild);
                problems.push((cost, hand, income, rate, wild));
            }
            p.solve();
            for (j, (cost, hand, income, rate, wild)) in problems.iter().enumerate() {
                let balance = |t: f64| -> f64 {
                    let x = |r: usize| hand[r] as f64 + t * income[r] as f64 - cost[r] as f64;
                    *wild as f64 + (0..5).map(|r| if x(r) >= 0.0 { x(r) / rate[r] as f64 } else { x(r) }).sum::<f64>()
                };
                let t = p.rolls[j] as f64;
                if t == 0.0 {
                    assert!(balance(t) > -1e-5);
                } else if t < NEVER as f64 {
                    assert!(balance(0.0) < 0.0 && balance(t).abs() < 1e-4 * (1.0 + t), "{t}: {}", balance(t));
                } else {
                    assert!(balance(0.9 * NEVER as f64) < 0.0);
                }
            }
        }
    }

    #[test]
    fn equal_seats_share_the_race() {
        let mut seats = [SeatRace { finish: 40.0, sigma: 8.0, ..Default::default() }; 4];
        for (q, x) in seats.iter_mut().enumerate() {
            x.offset = q as f32 + 1.0;
        }
        let p = first_to_finish(&seats);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(p[0] > p[3] && p[0] < 0.4, "{p:?}");
        seats[2].finish = 30.0;
        assert!(first_to_finish(&seats)[2] > 0.5);
    }
}
