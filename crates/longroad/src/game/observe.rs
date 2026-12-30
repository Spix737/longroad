//! What a seat may know.
//!
//! The [`Ledger`] tracks, for every seat, what the others hold in expectation, from public
//! events alone: income from the dice, builds, trades, discards and monopolies are public; a
//! steal is seen in full only by the thief and the victim.
//!
//! [`observe`] turns a position into an [`Observation`]: hidden cards are dealt anew in a way
//! that fits what the seat knows, and every random stream gets a new seed. A program that
//! searches from an observation can therefore neither read hidden cards nor replay the dice
//! that will really come.

use super::action::Action;
use super::rng::Rng;
use super::state::*;
use super::topology::{N_VERT, NONE};

/// Everybody's expectation of everybody's resource cards.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ledger {
    /// `e[o][t][r]`: cards of resource `r` that seat `o` expects in the hand of seat `t`.
    pub e: [[[f32; 5]; 4]; 4],
}

impl Ledger {
    /// Takes note of one move, given the positions around it and what chance decided.
    pub fn update(&mut self, before: &State, action: &Action, after: &State, out: &Outcome) {
        let n = after.n as usize;
        let mut delta = [[0i32; 5]; 4];
        for t in 0..n {
            for r in 0..5 {
                delta[t][r] = after.p[t].res[r] as i32 - before.p[t].res[r] as i32;
            }
        }
        let steal = match action {
            Action::MoveRobber(_, v) if *v != NONE && out.stolen != NONE => Some((before.cur as usize, *v as usize)),
            _ => None,
        };
        for o in 0..n {
            for t in (0..n).filter(|&t| t != o) {
                match steal {
                    Some((thief, victim)) if o != thief && o != victim && (t == thief || t == victim) => {
                        // Seen from outside: one card of unknown type went from victim to thief.
                        if t == victim {
                            let hand = self.e[o][victim];
                            let total: f32 = hand.iter().sum();
                            if total > 1e-6 {
                                for r in 0..5 {
                                    let p = hand[r] / total;
                                    self.e[o][victim][r] = (self.e[o][victim][r] - p).max(0.0);
                                    self.e[o][thief][r] += p;
                                }
                            }
                        }
                    }
                    _ => {
                        for r in 0..5 {
                            let d = delta[t][r];
                            if d > 0 {
                                self.e[o][t][r] += d as f32;
                            } else if d < 0 {
                                self.spend(o, t, r, (-d) as f32);
                            }
                        }
                    }
                }
            }
        }
        self.reconcile(after);
    }

    fn spend(&mut self, o: usize, t: usize, r: usize, amount: f32) {
        let hand = &mut self.e[o][t];
        hand[r] -= amount;
        if hand[r] < 0.0 {
            // They had more of it than expected, so less of everything else.
            let deficit = -hand[r];
            hand[r] = 0.0;
            let others: f32 = (0..5).filter(|&x| x != r).map(|x| hand[x]).sum();
            if others > 1e-6 {
                let k = (deficit / others).min(1.0);
                for x in (0..5).filter(|&x| x != r) {
                    hand[x] -= hand[x] * k;
                }
            }
        }
    }

    /// Fits the expectations to what is public exactly: the size of each hand, and how many
    /// cards of each resource the others hold together. Two sweeps of proportional fitting.
    pub(crate) fn reconcile(&mut self, s: &State) {
        let n = s.n as usize;
        for o in 0..n {
            self.e[o][o] = s.p[o].res.map(|x| x as f32);
            for _ in 0..2 {
                for r in 0..5 {
                    let target = BANK_START as f32 - s.bank[r] as f32 - s.p[o].res[r] as f32;
                    let cur: f32 = (0..n).filter(|&t| t != o).map(|t| self.e[o][t][r]).sum();
                    if cur > 1e-6 {
                        let k = target / cur;
                        for t in (0..n).filter(|&t| t != o) {
                            self.e[o][t][r] *= k;
                        }
                    } else if target > 0.0 {
                        // Cards nobody was expected to hold: spread them over the hands.
                        let holders = |t: &usize| *t != o && s.p[*t].n_res() > 0;
                        let count = (0..n).filter(holders).count() as f32;
                        for t in (0..n).filter(holders) {
                            self.e[o][t][r] += target / count;
                        }
                    }
                }
                for t in (0..n).filter(|&t| t != o) {
                    let total = s.p[t].n_res() as f32;
                    let cur: f32 = self.e[o][t].iter().sum();
                    if cur > 1e-6 {
                        let k = total / cur;
                        for r in 0..5 {
                            self.e[o][t][r] *= k;
                        }
                    } else if total > 0.0 {
                        self.e[o][t] = [total / 5.0; 5];
                    }
                }
            }
        }
    }
}

/// Development cards that `me` cannot see: the deck and the others' unplayed cards.
pub fn unseen_dev(s: &State, me: usize) -> [u8; 5] {
    let mut u = DEV_COUNTS;
    for d in 0..5 {
        u[d] -= s.p[me].dev[d];
        for p in &s.p[..s.n as usize] {
            u[d] -= p.played[d];
        }
    }
    u
}

/// A position as one seat may see it.
#[derive(Clone, Copy, Debug)]
pub struct Observation {
    /// The position with the hidden parts dealt anew: a possible world, not the true one.
    pub state: State,
    pub me: u8,
    /// Expected resource cards of every seat, exact for `me`.
    pub belief: [[f32; 5]; 4],
    /// [`unseen_dev`] for `me`.
    pub unseen_dev: [u8; 5],
}

/// The whole-number hand of `size` cards closest to the expected hand `e`.
pub fn round_hand(e: &[f32; 5], size: u32) -> [u8; 5] {
    let mut out = [0u8; 5];
    if size == 0 {
        return out;
    }
    let total: f32 = e.iter().sum();
    let mut rest = [(0f32, 0usize); 5];
    let mut used = 0u32;
    for r in 0..5 {
        let x = if total > 1e-6 { e[r] * (size as f32 / total) } else { size as f32 / 5.0 };
        let whole = x.floor().max(0.0);
        out[r] = whole as u8;
        used += whole as u32;
        rest[r] = (x - whole, r);
    }
    rest.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut k = 0;
    while used < size {
        out[rest[k % 5].1] += 1;
        used += 1;
        k += 1;
    }
    out
}

/// Expected cards of each resource per roll for seat `j`, leaving the robber out.
pub fn income(s: &State, j: usize) -> [f32; 5] {
    let mut out = [0f32; 5];
    for v in (0..N_VERT).filter(|&v| s.vowner[v] as usize == j) {
        let pips = s.board.vertex_pips(v);
        for r in 0..5 {
            out[r] += pips[r] as f32 * s.vlevel[v] as f32 / 36.0;
        }
    }
    out
}

/// Expected hands for positions that come without a history. Each hand in `sizes` (seat, cards)
/// follows its seat's income; with `pool`, the cards of each resource these seats hold together,
/// the hands are fitted to it.
pub fn production_prior(s: &State, sizes: &[(usize, u32)], pool: Option<[f32; 5]>) -> [[f32; 5]; 4] {
    let mut e = [[0f32; 5]; 4];
    for &(j, n) in sizes {
        // One pip of everything, so that nothing is impossible.
        let w = income(s, j).map(|x| x + 1.0 / 36.0);
        let total: f32 = w.iter().sum();
        e[j] = w.map(|x| n as f32 * x / total);
    }
    if let Some(pool) = pool {
        for _ in 0..50 {
            for r in 0..5 {
                let held: f32 = sizes.iter().map(|&(j, _)| e[j][r]).sum();
                if held > 1e-6 {
                    let k = pool[r].max(0.0) / held;
                    for &(j, _) in sizes {
                        e[j][r] *= k;
                    }
                }
            }
            for &(j, n) in sizes {
                let held: f32 = e[j].iter().sum();
                if held > 1e-6 {
                    let k = n as f32 / held;
                    e[j] = e[j].map(|x| x * k);
                }
            }
        }
    }
    e
}

/// What seat `me` sees. The others' resource cards are the whole-number hands closest to what
/// `me` expects, their development cards a random deal of the unseen ones.
pub fn observe(s: &State, ledger: &Ledger, me: u8, rng: &mut Rng) -> Observation {
    let mut o = deal(s, ledger, me, rng, false);
    repair(&mut o);
    o
}

/// Like [`observe`], but the others' resource cards are drawn at random too: one possible world.
pub fn sample_world(s: &State, ledger: &Ledger, me: u8, rng: &mut Rng) -> Observation {
    let mut o = deal(s, ledger, me, rng, true);
    repair(&mut o);
    o
}

/// The deal without `repair`.
pub(crate) fn deal(s: &State, ledger: &Ledger, me: u8, rng: &mut Rng, sample: bool) -> Observation {
    let mut o = *s;
    let mi = me as usize;
    let opps: Vec<usize> = (0..s.n as usize).filter(|&t| t != mi).collect();
    let expected = &ledger.e[mi];
    if sample {
        // Card by card from what the others hold together, by the shares `me` expects.
        let mut pool = [0i32; 5];
        for r in 0..5 {
            pool[r] = BANK_START as i32 - s.bank[r] as i32 - s.p[mi].res[r] as i32;
        }
        let (last, others) = opps.split_last().unwrap();
        for &t in others {
            let mut hand = [0u8; 5];
            for _ in 0..s.p[t].n_res() {
                let mut w = [0f64; 5];
                for r in (0..5).filter(|&r| pool[r] > 0) {
                    let all = opps.iter().map(|&u| expected[u][r]).sum::<f32>().max(1e-3);
                    w[r] = pool[r] as f64 * ((expected[t][r] / all) as f64 + 0.02);
                }
                let total: f64 = w.iter().sum();
                if total <= 0.0 {
                    break;
                }
                let mut x = rng.f64() * total;
                let mut pick = 4;
                for r in 0..5 {
                    x -= w[r];
                    if x <= 0.0 && w[r] > 0.0 {
                        pick = r;
                        break;
                    }
                }
                hand[pick] += 1;
                pool[pick] -= 1;
            }
            o.p[t].res = hand;
        }
        o.p[*last].res = pool.map(|x| x.max(0) as u8);
    } else {
        for &t in &opps {
            o.p[t].res = round_hand(&expected[t], s.p[t].n_res());
        }
    }
    let unseen = unseen_dev(s, mi);
    let mut cards = cards_of(&unseen);
    rng.shuffle(&mut cards);
    let mut next = cards.into_iter();
    for &t in &opps {
        o.p[t].dev = [0; 5];
        o.p[t].dev_new = [0; 5];
        for c in next.by_ref().take(s.p[t].n_dev() as usize) {
            o.p[t].dev[c as usize] += 1;
        }
    }
    o.deck = [0; 25];
    o.deck_len = next.len() as u8;
    for (slot, c) in o.deck.iter_mut().zip(next) {
        *slot = c;
    }
    o.dice_rng = Rng::new(rng.next_u64());
    o.steal_rng = Rng::new(rng.next_u64());
    let mut belief = *expected;
    belief[mi] = s.p[mi].res.map(|x| x as f32);
    Observation { state: o, me, belief, unseen_dev: unseen }
}

fn cards_of(counts: &[u8; 5]) -> Vec<u8> {
    (0..5u8).flat_map(|d| std::iter::repeat_n(d, counts[d as usize] as usize)).collect()
}

/// Seat `t` would have won with this many victory point cards, which it has not. A seat that
/// shows enough points already is left out: no deal can help it.
fn has_won_with(s: &State, t: usize, vp_cards: u8) -> bool {
    let public = s.public_vp(t);
    public < s.rules.vp_to_win && public + vp_cards >= s.rules.vp_to_win
}

/// Deals the others' development cards again if the deal gave one of them a won game, which
/// everybody can see is not so. Leaves the observation alone if its card counts do not add up
/// or no deal works.
fn repair(o: &mut Observation) {
    let s = &o.state;
    let me = o.me as usize;
    let opps: Vec<usize> = (0..s.n as usize).filter(|&t| t != me).collect();
    if !opps.iter().any(|&t| has_won_with(s, t, s.p[t].dev[VPCARD])) {
        return;
    }
    let mut pool = cards_of(&o.unseen_dev);
    let held: usize = opps.iter().map(|&t| s.p[t].n_dev() as usize).sum();
    if held + s.deck_len as usize != pool.len() {
        return;
    }
    let mut dice = s.dice_rng;
    let mut rng = Rng::derive(dice.next_u64(), 0xC0D1);
    for _ in 0..10_000 {
        rng.shuffle(&mut pool);
        let mut hands = [[0u8; 5]; 4];
        let mut at = 0;
        let possible = opps.iter().all(|&t| {
            let k = s.p[t].n_dev() as usize;
            for &c in &pool[at..at + k] {
                hands[t][c as usize] += 1;
            }
            at += k;
            !has_won_with(s, t, hands[t][VPCARD])
        });
        if possible {
            for &t in &opps {
                o.state.p[t].dev = hands[t];
                o.state.p[t].dev_new = [0; 5];
            }
            o.state.deck[..pool.len() - at].copy_from_slice(&pool[at..]);
            return;
        }
    }
}
