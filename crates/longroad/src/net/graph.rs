//! Graph nets: small nets that choose moves in a position or judge it.
//!
//! The board is a graph of hexes, vertices and edges, and one more node, the *global* one, for
//! all that has no place on the board. Every node is a row of `width` numbers:
//!
//! 1. The global node starts as `context(normalised context)`, a net of a few layers. Hexes,
//!    vertices and edges start as linear functions of their board codes ([`super::encode`]).
//! 2. In every round the nodes hear from their neighbours, one kind after the other. Each kind
//!    has its own two layers per round, `f(x) = B relu(A x + a) + b`, and brackets put rows one
//!    after the other:
//!    - `v += f([v, mean of its hexes, mean of its edges, g])`
//!    - `h += f([h, mean of its vertices, g])`
//!    - `e += f([e, mean of its vertices, g])`
//!    - `g += f([g, mean of all v, mean of all e, mean of all h])`
//! 3. The policy gives a move the logit `policy([g, normalised move, its place's row or zeros])`.
//!    The value is `tanh(value([g, mean v, mean e, mean h, normalised context]))`: 1 is a sure
//!    win of the seat that looks, -1 a sure loss.
//!
//! `training/longroad_train/nets.py` has the same net in PyTorch. A file of it holds the module's
//! `state_dict` and may lack the policy or the value.
//!
//! The first layer of a round is linear in its inputs, so what many nodes hear is multiplied
//! only once: the global node's part, and each hex's part before the vertices take their means.

use super::Tensors;
use super::dense::Layer;
use super::encode::{
    self, BoardCodes, Detail, EDGE_FIELDS, Field, HEX_FIELDS, MOVE_LEN, MoveCode, ODDS_SCALE, Rule, VERTEX_FIELDS, View,
};
use super::matrix::{Buffer, Matrix, Mlp, Neighbours, Sparse, Terms, Write, mean_rows, padded, padded_copy};
use crate::game::*;
use crate::math::tanhf;
use std::sync::{Arc, OnceLock};

const SET: Write = Write { add: false, relu: false };
const ADD: Write = Write { add: true, relu: false };
const ADD_RELU: Write = Write { add: true, relu: true };

#[derive(Clone, Debug)]
pub struct GraphNet {
    players: usize,
    /// Length of a node's row, padded.
    width: usize,
    detail: Detail,
    normal: Normal,
    context: Mlp,
    hex: Embedding,
    vertex: Embedding,
    edge: Embedding,
    rounds: Vec<Round>,
    policy: Option<Policy>,
    value: Option<Mlp>,
}

/// Subtracts means and divides by standard deviations.
#[derive(Clone, Debug)]
struct Normal {
    mean: Vec<f32>,
    /// 1 over the standard deviation.
    scale: Vec<f32>,
}

impl Normal {
    fn read(t: &Tensors, name: &str, len: usize) -> Result<Normal, String> {
        let mean = t.expect(&format!("{name}_mean"), &[len])?.to_vec();
        let std = t.expect(&format!("{name}_std"), &[len])?;
        Ok(Normal { mean, scale: std.iter().map(|&x| if x > 0.0 { 1.0 / x } else { 1.0 }).collect() })
    }

    /// As many numbers from the front of `x` as this knows.
    fn apply(&self, x: &[f32]) -> Buffer {
        assert!(x.len() >= self.mean.len(), "a net that reads {} numbers of context got {}", self.mean.len(), x.len());
        let mut y = Buffer::new(self.mean.len());
        for (y, ((x, m), s)) in y.iter_mut().zip(x.iter().zip(&self.mean).zip(&self.scale)) {
            *y = (x - m) * s;
        }
        y
    }
}

/// A linear function of a node's board codes.
#[derive(Clone, Debug)]
struct Embedding {
    /// The fields it reads, and the first input of each.
    fields: Vec<(usize, Rule)>,
    bias: Buffer,
    weights: Sparse,
}

impl Embedding {
    fn read(t: &Tensors, name: &str, fields: &[Field]) -> Result<Embedding, String> {
        let l = Layer::read(t, name)?;
        let mut first = 0;
        let mut read = Vec::new();
        for (_, rule) in fields {
            if first < l.n_in {
                read.push((first, *rule));
                first += rule.inputs();
            }
        }
        if first != l.n_in {
            return Err(format!("{name}.weight reads {} inputs, which is not a number of whole board codes", l.n_in));
        }
        Ok(Embedding { fields: read, bias: padded_copy(&l.b), weights: Sparse::new(&l, 0..l.n_in, |_| 1.0) })
    }

    /// The rows of all nodes. `odds` are those of the sums 2 to 12, as in the context.
    fn apply<const F: usize>(&self, codes: &[[u8; F]], odds: [&[f32]; 2]) -> Buffer {
        // One input and its value for every node, field by field. Where a byte means nothing the
        // value is 0: that is faster than leaving it out.
        let mut terms: Vec<(u32, f32)> = Vec::with_capacity(codes.len() * (F + 2));
        for (f, &(first, rule)) in self.fields.iter().enumerate() {
            let bytes = codes.iter().map(|code| code[f] as usize);
            let some = |x: usize| (x > 0) as u8 as f32;
            match rule {
                Rule::OneOf(_) => terms.extend(bytes.map(|x| ((first + x) as u32, 1.0))),
                Rule::OneOrNone(_) => terms.extend(bytes.map(|x| ((first + x.max(1) - 1) as u32, some(x)))),
                Rule::Times(k) => terms.extend(bytes.map(|x| (first as u32, x as f32 * k))),
                Rule::Number => {
                    for (i, odds) in odds.iter().enumerate() {
                        let odds = |x: usize| if x == 0 { 0.0 } else { odds[x - 2] * (7.2 / ODDS_SCALE) };
                        terms.extend(bytes.clone().map(|x| ((first + i) as u32, odds(x))));
                    }
                    terms.extend(bytes.map(|x| ((first + x - (x > 7) as usize) as u32, some(x))));
                }
            }
        }
        let mut out = repeated(&self.bias, codes.len());
        self.weights.add_all(&terms, &mut out);
        out
    }
}

/// `n` copies of a row.
fn repeated(row: &[f32], n: usize) -> Buffer {
    let mut out = Buffer::new(n * row.len());
    out.chunks_exact_mut(row.len()).for_each(|x| x.copy_from_slice(row));
    out
}

/// The two layers of one kind of node in one round, the first one in parts.
#[derive(Clone, Debug)]
struct Update {
    /// The inputs that every node has for itself.
    own: Matrix,
    /// The rows of neighbours, multiplied before the mean is taken.
    sent: Option<Matrix>,
    /// The global node's row, and the bias.
    global: Matrix,
    bias: Buffer,
    second: Matrix,
}

impl Update {
    /// `own`, `sent` and `global` say which of the input rows are which.
    fn read(
        t: &Tensors,
        name: &str,
        width: usize,
        own: &[usize],
        sent: Option<usize>,
        global: usize,
    ) -> Result<Update, String> {
        let [first, second] = two_layers(t, name, width, own.len() + sent.is_some() as usize + 1)?;
        Ok(Update {
            own: rows_of(&first, width, own),
            sent: sent.map(|k| rows_of(&first, width, &[k])),
            global: rows_of(&first, width, &[global]),
            bias: padded_copy(&first.b),
            second: Matrix::new(&second),
        })
    }

    /// What all nodes hear alike.
    fn shared(&self, g: &[f32]) -> Buffer {
        let mut y = self.bias.clone();
        self.global.row(g, &mut y, ADD);
        y
    }

    /// Adds the update to `nodes`. `x` are the own inputs, `y` the rest of the first layer.
    fn finish(&self, x: &[f32], mut y: Buffer, nodes: &mut [f32]) {
        self.own.apply(x, self.own.n_in(), &mut y, ADD_RELU);
        self.second.apply(&y, self.second.n_out(), nodes, ADD);
    }
}

/// The part of a layer that reads some of its input rows, for rows that are padded.
fn rows_of(l: &Layer, width: usize, rows: &[usize]) -> Matrix {
    Matrix::of_inputs(
        l,
        rows.iter().flat_map(|k| (0..padded(width)).map(move |i| (i < width).then_some(k * width + i))),
    )
}

fn two_layers(t: &Tensors, name: &str, width: usize, rows: usize) -> Result<[Layer; 2], String> {
    let l: [Layer; 2] = Layer::read_all(t, name)?.try_into().map_err(|_| format!("{name:?} must have two layers"))?;
    if l[0].n_in != rows * width || l[1].n_out != width {
        return Err(format!("the layers {name:?} do not fit nodes of {width} numbers"));
    }
    Ok(l)
}

#[derive(Clone, Debug)]
struct Round {
    vertex: Update,
    hex: Update,
    edge: Update,
    global: [Matrix; 2],
}

#[derive(Clone, Debug)]
struct Policy {
    /// The first layer in parts: the move's mean is folded into the bias and its standard
    /// deviation into the weights.
    bias: Buffer,
    global: Matrix,
    moves: Sparse,
    place: Matrix,
    rest: Mlp,
}

impl Policy {
    fn read(t: &Tensors, width: usize) -> Result<Policy, String> {
        let normal = Normal::read(t, "move", MOVE_LEN)?;
        let layers = Layer::read_all(t, "policy")?;
        let l = &layers[0];
        if layers.len() < 2 || l.n_in != 2 * width + MOVE_LEN || layers.last().unwrap().n_out != 1 {
            return Err("the policy's layers do not fit the net".into());
        }
        let mut bias = padded_copy(&l.b);
        for o in 0..l.n_out {
            for i in 0..MOVE_LEN {
                bias[o] -= l.w[o * l.n_in + width + i] * normal.scale[i] * normal.mean[i];
            }
        }
        let place = Matrix::of_inputs(l, (0..padded(width)).map(|i| (i < width).then_some(width + MOVE_LEN + i)));
        let moves = Sparse::new(l, width..width + MOVE_LEN, |i| normal.scale[i]);
        Ok(Policy { bias, global: rows_of(l, width, &[0]), moves, place, rest: Mlp::new(&layers[1..], false) })
    }
}

/// The nodes after the last round.
struct Nodes {
    global: Buffer,
    hex: Buffer,
    vertex: Buffer,
    edge: Buffer,
    /// The normalised context.
    context: Buffer,
}

/// Who hears whom.
struct Graph {
    vertex_hexes: Neighbours,
    vertex_edges: Neighbours,
    hex_vertices: Neighbours,
    edge_vertices: Neighbours,
}

fn graph() -> &'static Graph {
    static GRAPH: OnceLock<Graph> = OnceLock::new();
    GRAPH.get_or_init(|| {
        let t = topo();
        Graph {
            vertex_hexes: Neighbours::new(&t.vertex_hexes, NONE),
            vertex_edges: Neighbours::new(&t.vertex_edges, NONE),
            hex_vertices: Neighbours::new(&t.hex_vertices, NONE),
            edge_vertices: Neighbours::new(&t.edge_vertices, NONE),
        }
    })
}

impl GraphNet {
    pub fn load(path: &str) -> Result<Arc<GraphNet>, String> {
        GraphNet::from_tensors(&Tensors::load(path)?).map(Arc::new).map_err(|e| format!("{path}: {e}"))
    }

    pub fn from_tensors(t: &Tensors) -> Result<GraphNet, String> {
        if t.note("kind")? != "graph" {
            return Err(format!("this is a {:?} net, not a graph net", t.note("kind")?));
        }
        let players = t.number("players")?;
        if !(2..=4).contains(&players) {
            return Err(format!("a net for {players} players"));
        }
        let context = Layer::read_all(t, "context")?;
        let (n_context, width) = (context[0].n_in, context.last().unwrap().n_out);
        let hex = Embedding::read(t, "embed.hex", &HEX_FIELDS)?;
        let vertex = Embedding::read(t, "embed.vertex", &VERTEX_FIELDS)?;
        let edge = Embedding::read(t, "embed.edge", &EDGE_FIELDS)?;
        if [&hex, &vertex, &edge].iter().any(|e| e.bias.len() != padded(width)) {
            return Err(format!("the embeddings do not have the context's width, {width}"));
        }
        let read = [hex.fields.len(), vertex.fields.len(), edge.fields.len()];
        let detail = Detail::ALL
            .into_iter()
            .find(|d| d.context_len(players) >= n_context && (0..3).all(|k| d.fields()[k] >= read[k]));
        let detail = detail.ok_or_else(|| {
            format!("a context of {n_context} numbers is more than this version knows for {players} players")
        })?;
        let mut rounds = Vec::new();
        while t.arrays.contains_key(&format!("rounds.{}.vertex.0.weight", rounds.len())) {
            let name = |kind: &str| format!("rounds.{}.{kind}", rounds.len());
            let global = two_layers(t, &name("global"), width, 4)?;
            rounds.push(Round {
                vertex: Update::read(t, &name("vertex"), width, &[0, 2], Some(1), 3)?,
                hex: Update::read(t, &name("hex"), width, &[0, 1], None, 2)?,
                edge: Update::read(t, &name("edge"), width, &[0], Some(1), 2)?,
                global: [rows_of(&global[0], width, &[0, 1, 2, 3]).with_bias(&global[0].b), Matrix::new(&global[1])],
            });
        }
        let has = |name: &str| t.arrays.contains_key(&format!("{name}.0.weight"));
        let policy = if has("policy") { Some(Policy::read(t, width)?) } else { None };
        let value = if has("value") { Some(Layer::read_all(t, "value")?) } else { None };
        if value.as_ref().is_some_and(|l| l[0].n_in != 4 * width + n_context || l.last().unwrap().n_out != 1) {
            return Err("the value's layers do not fit the net".into());
        }
        if policy.is_none() && value.is_none() {
            return Err("the net has neither a policy nor a value".into());
        }
        Ok(GraphNet {
            players,
            width: padded(width),
            detail,
            normal: Normal::read(t, "context", n_context)?,
            context: Mlp::new(&context, false),
            hex,
            vertex,
            edge,
            rounds,
            policy,
            value: value.map(|l| Mlp::new(&l, false)),
        })
    }

    /// The same net, with bytes for the numbers inside its rounds if the machine has instructions
    /// for that. It is about 1.6 times as fast, and its answers are a little off. That is good
    /// enough for games to learn from, but such games are not the same on every machine.
    pub fn rounded(&self) -> GraphNet {
        let mut net = self.clone();
        for r in &mut net.rounds {
            for u in [&mut r.vertex, &mut r.hex, &mut r.edge] {
                u.sent.iter_mut().chain([&mut u.own]).for_each(|m| m.round(true));
                // It reads what comes out of a ReLU.
                u.second.round(false);
            }
        }
        net
    }

    /// Seats of the games it plays.
    pub fn players(&self) -> usize {
        self.players
    }

    /// What it reads.
    pub fn detail(&self) -> Detail {
        self.detail
    }

    pub fn has_policy(&self) -> bool {
        self.policy.is_some()
    }

    pub fn has_value(&self) -> bool {
        self.value.is_some()
    }

    /// The position as this net sees it.
    pub fn view(&self, s: &State, me: u8, unseen: &[u8; 5]) -> View {
        encode::view(s, me, unseen, self.detail)
    }

    /// A logit for every move. The view may have more detail than the net reads.
    pub fn policy(&self, view: &View, moves: &[MoveCode]) -> Vec<f32> {
        self.logits(&self.nodes(view), moves)
    }

    /// The prospects of the seat that looks, from -1 (lost) to 1 (won).
    pub fn value(&self, view: &View) -> f32 {
        self.judge(&self.nodes(view))
    }

    pub fn policy_and_value(&self, view: &View, moves: &[MoveCode]) -> (Vec<f32>, f32) {
        let nodes = self.nodes(view);
        (self.logits(&nodes, moves), self.judge(&nodes))
    }

    fn nodes(&self, view: &View) -> Nodes {
        let w = self.width;
        let context = self.normal.apply(&view.context);
        let mut g = self.context.run(1, &context, 0);
        let odds = if self.detail > Detail::Basic {
            encode::odds_at(self.players).map(|at| &view.context[at..at + 11])
        } else {
            [&[][..]; 2]
        };
        let BoardCodes { hexes, vertices, edges } = &view.board;
        let mut h = self.hex.apply(hexes, odds);
        let mut v = self.vertex.apply(vertices, odds);
        let mut e = self.edge.apply(edges, odds);
        let t = graph();
        // `n` rows, and room for the mean of something behind each.
        let with_room = |rows: &[f32], n: usize| {
            let mut x = Buffer::new(2 * n * w);
            x.chunks_exact_mut(2 * w).zip(rows.chunks_exact(w)).for_each(|(x, r)| x[..w].copy_from_slice(r));
            x
        };
        let sent = |m: &Option<Matrix>, rows: &[f32]| {
            let mut y = Buffer::new(rows.len());
            m.as_ref().unwrap().apply(rows, w, &mut y, SET);
            y
        };
        for r in &self.rounds {
            let mut x = with_room(&v, N_VERT);
            t.vertex_edges.means(&e, w, &[], &mut x, 2 * w, w);
            let mut y = Buffer::new(N_VERT * w);
            t.vertex_hexes.means(&sent(&r.vertex.sent, &h), w, &r.vertex.shared(&g), &mut y, w, 0);
            r.vertex.finish(&x, y, &mut v);

            let mut x = with_room(&h, N_HEX);
            t.hex_vertices.means(&v, w, &[], &mut x, 2 * w, w);
            r.hex.finish(&x, repeated(&r.hex.shared(&g), N_HEX), &mut h);

            let mut y = Buffer::new(N_EDGE * w);
            t.edge_vertices.means(&sent(&r.edge.sent, &v), w, &r.edge.shared(&g), &mut y, w, 0);
            let x = e.clone();
            r.edge.finish(&x, y, &mut e);

            let x = summary(&g, &v, &e, &h);
            let mut y = Buffer::new(w);
            r.global[0].row(&x, &mut y, Write { add: false, relu: true });
            r.global[1].row(&y, &mut g, ADD);
        }
        Nodes { global: g, hex: h, vertex: v, edge: e, context }
    }

    fn logits(&self, nodes: &Nodes, moves: &[MoveCode]) -> Vec<f32> {
        let p = self.policy.as_ref().expect("this net has no policy");
        let w = self.width;
        let mut shared = p.bias.clone();
        p.global.row(&nodes.global, &mut shared, ADD);
        let mut y = repeated(&shared, moves.len());
        let mut places = Buffer::new(moves.len() * w);
        let mut terms = Terms::default();
        for (m, row) in moves.iter().zip(places.chunks_exact_mut(w)) {
            (0..MOVE_LEN).filter(|&i| m.features[i] != 0.0).for_each(|i| terms.push(i, m.features[i]));
            terms.end_row();
            let (table, k) = match m.place.map(|x| x as usize) {
                None => {
                    row.fill(0.0);
                    continue;
                }
                Some(x) if x < N_VERT => (&nodes.vertex, x),
                Some(x) if x < N_VERT + N_EDGE => (&nodes.edge, x - N_VERT),
                Some(x) => (&nodes.hex, x - N_VERT - N_EDGE),
            };
            row.copy_from_slice(&table[k * w..(k + 1) * w]);
        }
        p.moves.add(&terms, &mut y);
        p.place.apply(&places, w, &mut y, ADD_RELU);
        let out = p.rest.run(moves.len(), &y, p.place.n_out());
        out.iter().step_by(p.rest.n_out()).copied().collect()
    }

    fn judge(&self, nodes: &Nodes) -> f32 {
        let value = self.value.as_ref().expect("this net has no value");
        let rows = summary(&nodes.global, &nodes.vertex, &nodes.edge, &nodes.hex);
        let width = (value.n_in() - nodes.context.len()) / 4;
        let mut x = Buffer::new(value.n_in());
        x.chunks_exact_mut(width)
            .zip(rows.chunks_exact(self.width))
            .take(4)
            .for_each(|(x, r)| x.copy_from_slice(&r[..width]));
        x[4 * width..].copy_from_slice(&nodes.context);
        tanhf(value.run(1, &x, 0)[0])
    }
}

/// `[g, mean v, mean e, mean h]`.
fn summary(g: &[f32], v: &[f32], e: &[f32], h: &[f32]) -> Buffer {
    let w = g.len();
    let mut x = Buffer::new(4 * w);
    x[..w].copy_from_slice(g);
    for (x, rows) in x[w..].chunks_exact_mut(w).zip([v, e, h]) {
        mean_rows(rows, x);
    }
    x
}
