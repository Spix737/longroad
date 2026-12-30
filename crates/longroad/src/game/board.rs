use super::rng::Rng;
use super::topology::{N_HEX, N_PORT, N_VERT, NONE, topo};
use serde::{Deserialize, Serialize};

pub const WOOD: usize = 0;
pub const BRICK: usize = 1;
pub const SHEEP: usize = 2;
pub const WHEAT: usize = 3;
pub const ORE: usize = 4;
/// The desert's "resource".
pub const DESERT: u8 = 5;
/// Harbour types 0..=4 trade that resource 2:1; this one trades anything 3:1.
pub const GENERIC_PORT: u8 = 5;

pub const RES_NAMES: [&str; 5] = ["wood", "brick", "sheep", "wheat", "ore"];

/// Ways of dealing a board. Tiles and harbours are always shuffled; the kinds differ in
/// how the number tokens are laid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoardKind {
    /// By the seed, either the official spiral started at a random corner or random
    /// numbers with 6 and 8 never side by side. The default, and what the duel nets
    /// were trained on.
    Standard,
    /// The official A to R spiral, always from the same corner.
    Spiral,
    /// Random numbers, but no 6 or 8 next to another 6 or 8.
    Balanced,
    /// Random numbers without any constraint.
    Random,
    /// By the seed, one of `Spiral`, `Random` and `Balanced` in equal shares. What the
    /// 4-player nets were trained on.
    Mixed,
}

/// The number tokens in the order of the letters A to R.
pub const SPIRAL_NUMBERS: [u8; 18] = [5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11];

/// Tiles, numbers and harbours of one game, with the lookups the rules need.
#[derive(Clone, Copy, Debug)]
pub struct Board {
    /// Resource of each hex, or [`DESERT`].
    pub hex_res: [u8; N_HEX],
    /// Number token of each hex; 0 on the desert.
    pub hex_num: [u8; N_HEX],
    pub port_type: [u8; N_PORT],
    /// Harbour type at each vertex, or [`NONE`].
    pub vertex_port: [u8; N_VERT],
    pub desert: u8,
    /// Hexes carrying each number (indexed by the number), padded with [`NONE`].
    pub num_hexes: [[u8; 2]; 13],
    /// Pips (ways out of 36 to roll the number) of each hex; 0 on the desert.
    pub hex_pips: [u8; N_HEX],
}

/// Ways out of 36 to roll `n` with two dice; 0 for a 7, which no hex carries.
#[inline]
pub fn pips(n: u8) -> u8 {
    if !(2..=12).contains(&n) || n == 7 { 0 } else { 6 - (7i8 - n as i8).unsigned_abs() }
}

impl BoardKind {
    pub const ALL: [BoardKind; 5] =
        [BoardKind::Standard, BoardKind::Spiral, BoardKind::Balanced, BoardKind::Random, BoardKind::Mixed];

    pub fn name(self) -> &'static str {
        match self {
            BoardKind::Standard => "standard",
            BoardKind::Spiral => "spiral",
            BoardKind::Balanced => "balanced",
            BoardKind::Random => "random",
            BoardKind::Mixed => "mixed",
        }
    }

    pub fn parse(name: &str) -> Result<BoardKind, String> {
        BoardKind::ALL
            .into_iter()
            .find(|k| k.name() == name)
            .ok_or_else(|| format!("unknown board {name:?}: use standard, spiral, balanced, random or mixed"))
    }
}

impl Board {
    /// A board from its parts. `hex_num` is ignored on the desert.
    ///
    /// # Panics
    /// If a number is on more than two hexes or there is not exactly one desert.
    pub fn from_parts(hex_res: [u8; N_HEX], hex_num: [u8; N_HEX], port_type: [u8; N_PORT]) -> Board {
        let t = topo();
        let mut vertex_port = [NONE; N_VERT];
        for (i, pv) in t.port_vertices.iter().enumerate() {
            vertex_port[pv[0] as usize] = port_type[i];
            vertex_port[pv[1] as usize] = port_type[i];
        }
        let mut num_hexes = [[NONE; 2]; 13];
        let mut hex_pips = [0u8; N_HEX];
        let mut desert = NONE;
        for h in 0..N_HEX {
            if hex_res[h] == DESERT {
                assert!(desert == NONE, "a board has one desert");
                desert = h as u8;
                continue;
            }
            let n = hex_num[h] as usize;
            let slot = num_hexes[n]
                .iter()
                .position(|&x| x == NONE)
                .unwrap_or_else(|| panic!("number {n} is on more than two hexes"));
            num_hexes[n][slot] = h as u8;
            hex_pips[h] = pips(hex_num[h]);
        }
        assert!(desert != NONE, "a board has one desert");
        Board { hex_res, hex_num, port_type, vertex_port, desert, num_hexes, hex_pips }
    }

    /// The board of `seed`: the same one on every machine.
    pub fn generate(seed: u64, kind: BoardKind) -> Board {
        let any_corner = kind == BoardKind::Standard;
        let kind = match kind {
            BoardKind::Mixed => [BoardKind::Spiral, BoardKind::Random, BoardKind::Balanced][(seed % 3) as usize],
            BoardKind::Standard => [BoardKind::Spiral, BoardKind::Balanced][(seed % 2) as usize],
            k => k,
        };
        let t = topo();
        let mut rng = Rng::derive(seed, 0xB0A2D);
        let mut hex_res: [u8; N_HEX] = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, DESERT];
        let mut port_type: [u8; N_PORT] = [0, 1, 2, 3, 4, 5, 5, 5, 5];
        rng.shuffle(&mut hex_res);
        rng.shuffle(&mut port_type);
        let mut hex_num = [0u8; N_HEX];
        if kind == BoardKind::Spiral {
            let corner = if any_corner { rng.below(6) } else { 0 };
            let mut numbers = SPIRAL_NUMBERS.iter();
            for &h in t.spiral.iter() {
                let mut h = h as usize;
                if any_corner {
                    // The walk mirrored, then turned by `corner` sixths of a circle.
                    let (x, y, z) = t.hex_cube[h];
                    h = t.hex_index((0..corner).fold((x, z, y), |(x, y, z), _| (-z, -x, -y))).unwrap();
                }
                if hex_res[h] != DESERT {
                    hex_num[h] = *numbers.next().unwrap();
                }
            }
        } else {
            loop {
                let mut nums = SPIRAL_NUMBERS;
                rng.shuffle(&mut nums);
                let mut numbers = nums.iter();
                for h in 0..N_HEX {
                    hex_num[h] = if hex_res[h] == DESERT { 0 } else { *numbers.next().unwrap() };
                }
                if kind == BoardKind::Random || !red_numbers_touch(&hex_num) {
                    break;
                }
            }
        }
        Board::from_parts(hex_res, hex_num, port_type)
    }

    /// Pips of each resource around a vertex.
    pub fn vertex_pips(&self, v: usize) -> [u8; 5] {
        let t = topo();
        let mut out = [0u8; 5];
        for &h in t.vertex_hexes[v].iter() {
            if h == NONE {
                continue;
            }
            let r = self.hex_res[h as usize];
            if r != DESERT {
                out[r as usize] += self.hex_pips[h as usize];
            }
        }
        out
    }
}

fn red_numbers_touch(hex_num: &[u8; N_HEX]) -> bool {
    let t = topo();
    let red: Vec<usize> = (0..N_HEX).filter(|&h| hex_num[h] == 6 || hex_num[h] == 8).collect();
    red.iter().any(|&a| {
        red.iter().any(|&b| {
            let (ca, cb) = (t.hex_cube[a], t.hex_cube[b]);
            super::topology::dist((ca.0 - cb.0, ca.1 - cb.1, ca.2 - cb.2)) == 1
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boards_have_standard_composition() {
        for kind in BoardKind::ALL {
            for seed in 0..60 {
                let b = Board::generate(seed, kind);
                let mut counts = [0; 6];
                for &r in b.hex_res.iter() {
                    counts[r as usize] += 1;
                }
                assert_eq!(counts, [4, 3, 4, 4, 3, 1]);
                let total_pips: u32 = b.hex_pips.iter().map(|&p| p as u32).sum();
                assert_eq!(total_pips, 58);
                if !matches!(kind, BoardKind::Random | BoardKind::Mixed) {
                    assert!(!red_numbers_touch(&b.hex_num), "{kind:?} seed {seed}");
                }
            }
        }
    }

    #[test]
    fn names_round_trip() {
        for kind in BoardKind::ALL {
            assert_eq!(BoardKind::parse(kind.name()), Ok(kind));
        }
        assert!(BoardKind::parse("hexagon").is_err());
    }
}
