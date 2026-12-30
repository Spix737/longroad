//! Nets that turn the race calculus into better win probabilities.
//!
//! A net looks at 80 numbers per seat, the same net for every seat: `h_q = encoder(x_q)`,
//! then `z_q = prior * ln(race_q) + head(h_q, mean of the others' h)`, and the softmax of `z`
//! over the seats gives the chances of winning. A net without an encoder looks at each seat
//! alone: `z_q = prior * ln(race_q) + head(x_q)`.
//!
//! The inputs hold only what the observer may know: other seats' hands are estimates, their
//! development cards enter as counts.

use super::race::{Race, road_distances};
use crate::game::*;
use crate::math::{expf, logf};
use crate::net::Tensors;
use crate::net::dense::Layer;
use crate::net::matrix::{Buffer, Mlp};
use std::sync::Arc;

/// Inputs per seat.
pub const FEATURES: usize = 80;

/// The nets' inputs for every seat of `s`, as `me` sees it. `race` must come from the same
/// position.
pub fn features(s: &State, me: u8, race: &Race, unseen: &[u8; 5]) -> [[f32; FEATURES]; 4] {
    let n = s.n as usize;
    let me = me as usize;
    let t = topo();
    let flag = |b: bool| b as u8 as f32;
    let max_vp = race.seats[..n].iter().map(|x| x.vp).fold(f32::MIN, f32::max);
    let min_finish = race.seats[..n].iter().map(|x| x.finish).fold(f32::MAX, f32::min);
    let mut dists = race.dists;
    if race.maxd != 3 {
        for q in 0..n {
            dists[q] = road_distances(s, q as u8, 3);
        }
    }
    let open: Vec<usize> = (0..N_VERT).filter(|&v| s.distance_ok(v)).collect();
    let unseen_total: f32 = unseen.iter().map(|&x| x as f32).sum::<f32>().max(1.0);
    let mut f = [[0f32; FEATURES]; 4];
    for q in 0..n {
        let seat = &race.seats[q];
        let pl = &s.p[q];
        let others = || (0..n).filter(|&o| o != q).map(|o| &s.p[o]);
        let x = &mut f[q];
        let mut k = 0;
        let mut put = |v: f32| {
            x[k] = v;
            k += 1;
        };
        // The race (6).
        put(logf(race.p[q].max(1e-4)));
        put(seat.finish.min(400.0) / 100.0);
        put(seat.sigma.min(200.0) / 100.0);
        put((seat.finish - min_finish).min(400.0) / 100.0);
        put(seat.offset / 4.0);
        put(seat.wild / 5.0);
        // Points (6).
        put(seat.vp / 10.0);
        put((seat.vp - max_vp) / 5.0);
        put(s.public_vp(q) as f32 / 10.0);
        put(flag(s.lr_owner as usize == q));
        put(flag(s.la_owner as usize == q));
        put(if q == me { pl.dev[VPCARD] as f32 / 2.0 } else { 0.0 });
        // Income and bank rates (13).
        put(seat.income.iter().sum::<f32>() * 5.0);
        for r in 0..5 {
            put(seat.income[r] * 10.0);
        }
        for r in 0..5 {
            put(pl.rate(r) as f32 / 4.0);
        }
        put(seat.income.iter().filter(|&&v| v > 1e-6).count() as f32 / 5.0);
        let robbed: f32 = t.hex_vertices[s.robber as usize]
            .iter()
            .filter(|&&v| s.vowner[v as usize] as usize == q)
            .map(|&v| s.board.hex_pips[s.robber as usize] as f32 * s.vlevel[v as usize] as f32)
            .sum();
        put(robbed / 10.0);
        // Pieces on the board (3).
        put(pl.n_cities() as f32 / 4.0);
        put(pl.n_settlements() as f32 / 5.0);
        put((15 - pl.roads_left) as f32 / 15.0);
        // Hand (11).
        for r in 0..5 {
            put(pl.res[r] as f32 / 5.0);
        }
        put(pl.n_res() as f32 / 10.0);
        put(flag(pl.n_res() > s.rules.discard_limit as u32));
        put(flag(pl.has(&COST_CITY)));
        put(flag(pl.has(&COST_SETTLE)));
        put(flag(pl.has(&COST_DEV)));
        put(flag(pl.has(&COST_ROAD)));
        // Development cards (9).
        put(pl.n_dev() as f32 / 5.0);
        put(pl.knights() as f32 / 5.0);
        put((pl.knights() as f32 - others().map(|p| p.knights()).max().unwrap_or(0) as f32) / 3.0);
        for d in [KNIGHT, VPCARD, ROADB, YOP, MONO] {
            put(if q == me { pl.dev[d] as f32 / 2.0 } else { 0.0 });
        }
        put(if q == me { pl.dev_new.iter().map(|&x| x as f32).sum::<f32>() / 2.0 } else { pl.n_dev() as f32 / 2.0 });
        // Roads (3).
        put(pl.road_len as f32 / 10.0);
        put((pl.road_len as f32 - others().map(|p| p.road_len).max().unwrap_or(0) as f32) / 5.0);
        put(pl.roads_left as f32 / 15.0);
        // Sites within two roads (9): how many, the best of them, and who else is close.
        let mut count = [0u32; 3];
        let mut best = [0f32; 3];
        let mut best_new = 0f32;
        let mut new_port = false;
        let mut sites: Vec<(f32, usize)> = Vec::new();
        for &v in open.iter().filter(|&&v| dists[q][v] <= 2) {
            let by_res = s.board.vertex_pips(v);
            let pips: f32 = by_res.iter().map(|&x| x as f32).sum();
            for d in dists[q][v] as usize..3 {
                count[d] += 1;
                best[d] = best[d].max(pips);
            }
            best_new = best_new.max((0..5).filter(|&r| seat.income[r] <= 1e-6).map(|r| by_res[r] as f32).sum());
            let port = s.board.vertex_port[v];
            new_port |= port != NONE && pl.ports & (1 << port) == 0;
            sites.push((pips, v));
        }
        put(count[0] as f32 / 3.0);
        put(count[1] as f32 / 5.0);
        put(count[2] as f32 / 8.0);
        for b in best {
            put(b / 15.0);
        }
        put(best_new / 15.0);
        put(flag(new_port));
        sites.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let contested =
            sites.iter().take(5).filter(|&&(_, v)| (0..n).any(|o| o != q && dists[o][v] <= dists[q][v])).count();
        put(contested as f32 / 5.0);
        // Who the seat is (6).
        put(flag(q == me));
        put(flag(q == s.turn_player as usize));
        for j in 0..4 {
            put(flag((q + n - me) % n == j));
        }
        // The table (13).
        put(s.turns.min(300) as f32 / 100.0);
        for r in 0..5 {
            put(s.bank[r] as f32 / 19.0);
        }
        put(s.deck_len as f32 / 25.0);
        for d in [KNIGHT, VPCARD, ROADB, YOP, MONO] {
            put(unseen[d] as f32 / unseen_total);
        }
        put(open.len() as f32 / 20.0);
        debug_assert_eq!(k, FEATURES);
    }
    f
}

/// See the module's description.
#[derive(Clone, Debug)]
pub struct ValueNet {
    encoder: Option<Mlp>,
    head: Mlp,
    mean: Vec<f32>,
    std: Vec<f32>,
    /// Weight of the race calculus.
    prior: f32,
}

impl ValueNet {
    pub fn from_tensors(t: &Tensors) -> Result<ValueNet, String> {
        if t.note("kind")? != "value" {
            return Err(format!("this is a {:?} net, not a value net", t.note("kind")?));
        }
        let encoder =
            if t.arrays.contains_key("encoder.0.weight") { Some(Layer::read_all(t, "encoder")?) } else { None };
        let head = Layer::read_all(t, "head")?;
        let ends = (head[0].n_in, head.last().unwrap().n_out);
        let fits = match &encoder {
            Some(l) => l[0].n_in == FEATURES && ends == (2 * l.last().unwrap().n_out, 1),
            None => ends == (FEATURES, 1),
        };
        if !fits {
            return Err("the layers do not fit a value net".into());
        }
        let std = t.expect("std", &[FEATURES])?.to_vec();
        if std.iter().any(|&x| x <= 0.0) {
            return Err("a standard deviation is not positive".into());
        }
        Ok(ValueNet {
            encoder: encoder.map(|l| Mlp::new(&l, true)),
            head: Mlp::new(&head, false),
            mean: t.expect("mean", &[FEATURES])?.to_vec(),
            std,
            prior: t.expect("prior", &[])?[0],
        })
    }

    /// Everybody's chance of winning.
    pub fn eval(&self, n: usize, f: &[[f32; FEATURES]; 4], race: &Race) -> [f32; 4] {
        self.read(n, f, &race.p.map(|p| logf(p.max(1e-5))))
    }

    /// [`ValueNet::eval`] from the logs of the chances by the race calculus.
    pub fn read(&self, n: usize, f: &[[f32; FEATURES]; 4], race: &[f32; 4]) -> [f32; 4] {
        let mut x = Buffer::new(n * FEATURES);
        for (x, f) in x.chunks_exact_mut(FEATURES).zip(f) {
            (0..FEATURES).for_each(|i| x[i] = (f[i] - self.mean[i]) / self.std[i]);
        }
        let out = match &self.encoder {
            None => self.head.run(n, &x, FEATURES),
            Some(encoder) => {
                let (codes, stride, code) = (encoder.run(n, &x, FEATURES), encoder.n_out(), self.head.n_in() / 2);
                let mut x = Buffer::zeros(n * 2 * code);
                for (q, x) in x.chunks_exact_mut(2 * code).enumerate() {
                    let (own, others) = x.split_at_mut(code);
                    own.copy_from_slice(&codes[q * stride..][..code]);
                    for o in (0..n).filter(|&o| o != q) {
                        others.iter_mut().zip(&codes[o * stride..]).for_each(|(x, c)| *x += c);
                    }
                    others.iter_mut().for_each(|x| *x /= (n - 1) as f32);
                }
                self.head.run(n, &x, 2 * code)
            }
        };
        let z: [f32; 4] =
            std::array::from_fn(|q| if q < n { self.prior * race[q] + out[q * self.head.n_out()] } else { 0.0 });
        softmax(&z[..n])
    }
}

/// Reads a value net from a file.
pub fn load_value_net(path: &str) -> Result<Arc<ValueNet>, String> {
    ValueNet::from_tensors(&Tensors::load(path)?).map(Arc::new).map_err(|e| format!("{path}: {e}"))
}

fn softmax(z: &[f32]) -> [f32; 4] {
    let max = z.iter().copied().fold(f32::MIN, f32::max);
    let mut p = [0f32; 4];
    for (p, z) in p.iter_mut().zip(z) {
        *p = expf(z - max);
    }
    let total: f32 = p.iter().sum();
    p.map(|x| x / total)
}
