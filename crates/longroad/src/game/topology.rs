//! Static geometry of the standard 19-hex board.
//!
//! Every array below is indexed by our own numbering: 19 hexes, 54 vertices, 72 edges.
//! Vertices and edges are also *named geometrically*: a vertex is the sorted triple of
//! hex cube coordinates that meet at it (water hexes included), an edge the sorted
//! pair of hexes it separates. Another engine's board can therefore be imported by
//! asking which hexes touch each of its nodes, with no hand-written index table.

use std::sync::OnceLock;

pub const N_HEX: usize = 19;
pub const N_VERT: usize = 54;
pub const N_EDGE: usize = 72;
pub const N_PORT: usize = 9;
/// "Nobody" or "nothing" wherever a `u8` index is expected.
pub const NONE: u8 = 255;

/// Cube coordinates of a hex; the three always sum to zero.
pub type Cube = (i8, i8, i8);

// Directions between pointy-top hexes.
pub const E: Cube = (1, -1, 0);
pub const SE: Cube = (0, -1, 1);
pub const SW: Cube = (-1, 0, 1);
pub const W: Cube = (-1, 1, 0);
pub const NW: Cube = (0, 1, -1);
pub const NE: Cube = (1, 0, -1);

pub fn add(a: Cube, b: Cube) -> Cube {
    (a.0 + b.0, a.1 + b.1, a.2 + b.2)
}

/// Distance of a cube coordinate from the origin, in hexes.
pub fn dist(a: Cube) -> i8 {
    a.0.abs().max(a.1.abs()).max(a.2.abs())
}

/// Corner k (N, NE, SE, S, SW, NW) is shared with these two neighbours.
const CORNER_NEIGHBOURS: [(Cube, Cube); 6] = [(NW, NE), (NE, E), (E, SE), (SE, SW), (SW, W), (W, NW)];
/// Edge toward direction d joins these two corners.
const EDGE_DIRS: [Cube; 6] = [E, SE, SW, W, NW, NE];
const EDGE_CORNERS: [(usize, usize); 6] = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 1)];

/// Standard harbour slots: (water hex, direction from water toward land).
pub const PORT_SLOTS: [(Cube, Cube); 9] = [
    ((3, -3, 0), W),
    ((1, -3, 2), NW),
    ((-1, -2, 3), NW),
    ((-3, 0, 3), NE),
    ((-3, 2, 1), E),
    ((-2, 3, -1), E),
    ((0, 3, -3), SE),
    ((2, 1, -3), SW),
    ((3, -1, -2), SW),
];

/// The board graph. Rows shorter than their array are padded with [`NONE`].
pub struct Topology {
    pub hex_cube: [Cube; N_HEX],
    /// Corners of a hex, clockwise from the north: N, NE, SE, S, SW, NW.
    pub hex_vertices: [[u8; 6]; N_HEX],
    /// Sides of a hex: E, SE, SW, W, NW, NE.
    pub hex_edges: [[u8; 6]; N_HEX],
    pub vertex_hexes: [[u8; 3]; N_VERT],
    pub vertex_vertices: [[u8; 3]; N_VERT],
    pub vertex_edges: [[u8; 3]; N_VERT],
    /// How many entries of `vertex_vertices` and `vertex_edges` are used (2 or 3).
    pub vertex_deg: [u8; N_VERT],
    pub edge_vertices: [[u8; 2]; N_EDGE],
    pub vertex_key: [[Cube; 3]; N_VERT],
    pub edge_key: [[Cube; 2]; N_EDGE],
    /// The two vertices each harbour slot serves.
    pub port_vertices: [[u8; 2]; N_PORT],
    /// Land hexes in the official coast-following spiral, starting at (2,-2,0).
    pub spiral: [u8; N_HEX],
}

impl Topology {
    pub fn hex_index(&self, c: Cube) -> Option<usize> {
        self.hex_cube.iter().position(|&h| h == c)
    }

    pub fn vertex_by_key(&self, mut k: [Cube; 3]) -> Option<usize> {
        k.sort();
        self.vertex_key.iter().position(|&v| v == k)
    }

    pub fn edge_by_key(&self, mut k: [Cube; 2]) -> Option<usize> {
        k.sort();
        self.edge_key.iter().position(|&e| e == k)
    }

    pub fn edge_between(&self, a: usize, b: usize) -> Option<usize> {
        for i in 0..self.vertex_deg[a] as usize {
            let e = self.vertex_edges[a][i] as usize;
            let ev = self.edge_vertices[e];
            if ev[0] as usize == b || ev[1] as usize == b {
                return Some(e);
            }
        }
        None
    }

    #[inline]
    pub fn other_end(&self, e: usize, v: usize) -> usize {
        let ev = self.edge_vertices[e];
        if ev[0] as usize == v { ev[1] as usize } else { ev[0] as usize }
    }
}

fn build() -> Topology {
    // Land hexes in a fixed order: centre, ring 1, ring 2.
    let land: [Cube; N_HEX] = [
        (0, 0, 0),
        (1, -1, 0),
        (0, -1, 1),
        (-1, 0, 1),
        (-1, 1, 0),
        (0, 1, -1),
        (1, 0, -1),
        (2, -2, 0),
        (1, -2, 1),
        (0, -2, 2),
        (-1, -1, 2),
        (-2, 0, 2),
        (-2, 1, 1),
        (-2, 2, 0),
        (-1, 2, -1),
        (0, 2, -2),
        (1, 1, -2),
        (2, 0, -2),
        (2, -1, -1),
    ];
    let mut vkeys: Vec<[Cube; 3]> = Vec::new();
    let mut ekeys: Vec<[Cube; 2]> = Vec::new();
    let mut hex_vertices = [[0u8; 6]; N_HEX];
    let mut hex_edges = [[0u8; 6]; N_HEX];
    for (hi, &h) in land.iter().enumerate() {
        for (k, &(a, b)) in CORNER_NEIGHBOURS.iter().enumerate() {
            let mut key = [h, add(h, a), add(h, b)];
            key.sort();
            let idx = match vkeys.iter().position(|&x| x == key) {
                Some(i) => i,
                None => {
                    vkeys.push(key);
                    vkeys.len() - 1
                }
            };
            hex_vertices[hi][k] = idx as u8;
        }
    }
    let mut edge_vertices_v: Vec<[u8; 2]> = Vec::new();
    for (hi, &h) in land.iter().enumerate() {
        for (d, &dir) in EDGE_DIRS.iter().enumerate() {
            let mut key = [h, add(h, dir)];
            key.sort();
            let idx = match ekeys.iter().position(|&x| x == key) {
                Some(i) => i,
                None => {
                    ekeys.push(key);
                    let (c0, c1) = EDGE_CORNERS[d];
                    edge_vertices_v.push([hex_vertices[hi][c0], hex_vertices[hi][c1]]);
                    ekeys.len() - 1
                }
            };
            hex_edges[hi][d] = idx as u8;
        }
    }
    assert_eq!(vkeys.len(), N_VERT, "vertex count");
    assert_eq!(ekeys.len(), N_EDGE, "edge count");

    let mut vertex_hexes = [[NONE; 3]; N_VERT];
    for (hi, vs) in hex_vertices.iter().enumerate() {
        for &v in vs {
            let slot = vertex_hexes[v as usize].iter().position(|&x| x == NONE).unwrap();
            vertex_hexes[v as usize][slot] = hi as u8;
        }
    }
    let mut vertex_vertices = [[NONE; 3]; N_VERT];
    let mut vertex_edges = [[NONE; 3]; N_VERT];
    let mut vertex_deg = [0u8; N_VERT];
    let mut edge_vertices = [[0u8; 2]; N_EDGE];
    for (e, ev) in edge_vertices_v.iter().enumerate() {
        edge_vertices[e] = *ev;
        for side in 0..2 {
            let v = ev[side] as usize;
            let o = ev[1 - side];
            let d = vertex_deg[v] as usize;
            vertex_vertices[v][d] = o;
            vertex_edges[v][d] = e as u8;
            vertex_deg[v] += 1;
        }
    }
    let mut vertex_key = [[(0, 0, 0); 3]; N_VERT];
    vertex_key.copy_from_slice(&vkeys);
    let mut edge_key = [[(0, 0, 0); 2]; N_EDGE];
    edge_key.copy_from_slice(&ekeys);

    let mut port_vertices = [[0u8; 2]; N_PORT];
    for (i, &(water, dir)) in PORT_SLOTS.iter().enumerate() {
        let land_hex = add(water, dir);
        let mut key = [water, land_hex];
        key.sort();
        let e = ekeys.iter().position(|&x| x == key).expect("port edge");
        port_vertices[i] = edge_vertices[e];
    }

    let mut hex_cube = [(0, 0, 0); N_HEX];
    hex_cube.copy_from_slice(&land);
    let spiral = spiral_order(&land);
    Topology {
        hex_cube,
        hex_vertices,
        hex_edges,
        vertex_hexes,
        vertex_vertices,
        vertex_edges,
        vertex_deg,
        edge_vertices,
        vertex_key,
        edge_key,
        port_vertices,
        spiral,
    }
}

/// The official number spiral: walk the coast from (2,-2,0), turning inward.
fn spiral_order(land: &[Cube; N_HEX]) -> [u8; N_HEX] {
    let is_land = |c: Cube| land.contains(&c);
    let dirs: [Cube; 6] = [NE, NW, W, SW, SE, E];
    let start: Cube = (2, -2, 0);
    let mut di = 0usize;
    for i in 0..6 {
        let prev = dirs[(i + 5) % 6];
        if is_land(add(start, dirs[i])) && !is_land(add(start, prev)) {
            di = i;
            break;
        }
    }
    let mut out = [0u8; N_HEX];
    let mut visited: Vec<Cube> = Vec::new();
    let mut c = start;
    while visited.len() < N_HEX {
        if !visited.contains(&c) {
            out[visited.len()] = land.iter().position(|&h| h == c).unwrap() as u8;
            visited.push(c);
        }
        let nxt = add(c, dirs[di]);
        if is_land(nxt) && !visited.contains(&nxt) {
            c = nxt;
            continue;
        }
        di = (di + 1) % 6;
    }
    out
}

static TOPO: OnceLock<Topology> = OnceLock::new();

/// The one board graph, built on first use.
pub fn topo() -> &'static Topology {
    TOPO.get_or_init(build)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_degrees() {
        let t = topo();
        let deg2 = t.vertex_deg.iter().filter(|&&d| d == 2).count();
        let deg3 = t.vertex_deg.iter().filter(|&&d| d == 3).count();
        assert_eq!(deg2 + deg3, N_VERT);
        assert_eq!(deg2 * 2 + deg3 * 3, 2 * N_EDGE);
        // Every hex corner is counted once per land hex that meets there.
        let mut mult = [0usize; 4];
        for v in 0..N_VERT {
            mult[t.vertex_hexes[v].iter().filter(|&&h| h != NONE).count()] += 1;
        }
        assert_eq!(mult[1] + mult[2] + mult[3], N_VERT);
        assert_eq!(mult[1] + mult[2] * 2 + mult[3] * 3, N_HEX * 6);
    }

    #[test]
    fn ports_are_coastal_and_disjoint() {
        let t = topo();
        let mut seen = Vec::new();
        for p in t.port_vertices {
            for v in p {
                assert!(!seen.contains(&v));
                seen.push(v);
                let land = t.vertex_hexes[v as usize].iter().filter(|&&h| h != NONE).count();
                assert!(land <= 2);
            }
            assert!(t.edge_between(p[0] as usize, p[1] as usize).is_some());
        }
    }

    #[test]
    fn spiral_visits_every_hex_once() {
        let t = topo();
        let mut s = t.spiral.to_vec();
        s.sort();
        assert_eq!(s, (0..19u8).collect::<Vec<_>>());
        assert_eq!(t.hex_cube[t.spiral[0] as usize], (2, -2, 0));
        assert_eq!(t.hex_cube[t.spiral[18] as usize], (0, 0, 0));
    }
}
