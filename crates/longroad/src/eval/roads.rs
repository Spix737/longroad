//! What single roads and settlements do to the longest roads.

use crate::game::*;

/// A road, or a settlement, that changes a longest road.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoadChange {
    /// By how many roads.
    pub by: u8,
    /// Whether the longest road award changes hands: won by the road's owner, or lost by the
    /// seat whose road is cut.
    pub award: bool,
}

/// The longest trail of `seat`'s roads that goes on from vertex `v` over roads not in `used`. It
/// may end at another seat's building, or at `shut`, but not pass it.
fn trail(s: &State, seat: u8, v: usize, used: u128, shut: usize) -> u8 {
    let o = s.vowner[v];
    if v == shut || (o != NONE && o != seat) {
        return 0;
    }
    let t = topo();
    let mut best = 0;
    for &e in &t.vertex_edges[v][..t.vertex_deg[v] as usize] {
        let e = e as usize;
        if s.eowner[e] == seat && used >> e & 1 == 0 {
            best = best.max(1 + trail(s, seat, t.other_end(e, v), used | 1 << e, shut));
        }
    }
    best
}

/// The most roads of a trail on from `v` and one from `b` that share no road.
fn both_ways(s: &State, seat: u8, v: usize, b: usize, used: u128) -> u8 {
    let mut best = trail(s, seat, b, used, usize::MAX);
    let o = s.vowner[v];
    if o != NONE && o != seat {
        return best;
    }
    let t = topo();
    for &e in &t.vertex_edges[v][..t.vertex_deg[v] as usize] {
        let e = e as usize;
        if s.eowner[e] == seat && used >> e & 1 == 0 {
            best = best.max(1 + both_ways(s, seat, t.other_end(e, v), b, used | 1 << e));
        }
    }
    best
}

fn longest_of_others(s: &State, seat: u8) -> u8 {
    (0..s.n).filter(|&o| o != seat).map(|o| s.p[o as usize].road_len).max().unwrap_or(0)
}

/// What a road of `seat` on each edge would do to its longest road, `None` where it may not
/// build one now, the price aside.
pub fn road_gains(s: &State, seat: u8) -> [Option<RoadChange>; N_EDGE] {
    let t = topo();
    let now = s.p[seat as usize].road_len;
    let others = longest_of_others(s, seat);
    // The longest trail on from each vertex, worked out when it is first needed.
    let mut known = [u8::MAX; N_VERT];
    let mut from = |v: usize| {
        if known[v] == u8::MAX {
            known[v] = trail(s, seat, v, 0, usize::MAX);
        }
        known[v]
    };
    std::array::from_fn(|e| {
        if !s.road_ok(e, seat) {
            return None;
        }
        let [a, b] = t.edge_vertices[e].map(|v| v as usize);
        let (x, y) = (from(a), from(b));
        // If the road closes a loop, the trails from its ends may use the same roads.
        let len = if x == 0 || y == 0 { 1 + x + y } else { 1 + both_ways(s, seat, a, b, 1 << e) };
        Some(RoadChange { by: len.saturating_sub(now), award: s.lr_owner != seat && len >= 5 && len > others })
    })
}

/// What a settlement of somebody else on the free vertex `v` would do to `seat`'s longest road.
pub fn road_cut(s: &State, seat: u8, v: usize) -> RoadChange {
    let t = topo();
    let roads = t.vertex_edges[v][..t.vertex_deg[v] as usize].iter().filter(|&&e| s.eowner[e as usize] == seat).count();
    if roads < 2 {
        return RoadChange::default();
    }
    let ends = (0..N_EDGE).filter(|&e| s.eowner[e] == seat).flat_map(|e| t.edge_vertices[e].map(|w| (e, w as usize)));
    let len = ends.map(|(e, w)| 1 + trail(s, seat, w, 1 << e, v)).max().unwrap_or(0);
    RoadChange {
        by: s.p[seat as usize].road_len.saturating_sub(len),
        award: s.lr_owner == seat && (len < 5 || len < longest_of_others(s, seat)),
    }
}
