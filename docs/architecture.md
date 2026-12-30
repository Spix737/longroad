# How it is built

```
crates/longroad        the library: rules, agents, nets, search, matches, training data
crates/longroad-cli    the program `longroad`, with the local server
crates/longroad-wasm   the same library for the browser
python/                the Python package
weights/               the nets, with a small crate that carries them
web/                   the website, in React
training/              the trainers, in PyTorch
integrations/          Catanatron, both ways
examples/              bots to start from
```

Everything that plays or judges a game is in the one library. The program, the browser and Python are
thin layers over it, so a game is the same everywhere: the same seed gives the same board, dice and
moves on Windows, Linux and macOS, in Python and in the browser.

## The library

| Module | What is in it |
|---|---|
| [`game`](../crates/longroad/src/game) | The rules. `State` is 544 bytes of plain data without pointers, so a search copies positions freely. `Game` adds the public record. `observe` makes what a seat may know. |
| [`eval`](../crates/longroad/src/eval) | Who is ahead: the race calculus, the value nets of Apex, longest roads, and luck. |
| [`net`](../crates/longroad/src/net) | Small nets on the CPU without any other library: the encoding of positions, graph nets, weight files. |
| [`agents`](../crates/longroad/src/agents) | The players, and `spec`, which makes them from text such as `apex:beam=12`. |
| [`search`](../crates/longroad/src/search) | The search of the duel agent, and the dealing of hidden cards. |
| [`arena`](../crates/longroad/src/arena.rs), [`stats`](../crates/longroad/src/stats.rs) | Games, duplicate matches, intervals, sequential tests, ratings. |
| [`train`](../crates/longroad/src/train) | Data for learners: self-play with advantages, imitation, labels, many games at once. |
| [`protocol`](../crates/longroad/src/protocol) | Everything that goes in or out as JSON. |
| [`simd`](../crates/longroad/src/simd.rs), [`math`](../crates/longroad/src/math.rs) | Vector instructions behind one trait, and arithmetic that is the same everywhere. |

`cargo doc --open -p longroad` shows all of it with its documentation.

### What holds everywhere

- **No peeking.** An agent gets an `Observation`, in which every hidden card has been dealt anew and
  every random stream has a new seed. It could not cheat if it tried. `tests/hidden.rs` checks that
  an observation does not depend on what is hidden.
- **The same seed is the same game.** All chance comes from streams inside the state. Agents seed
  their own random numbers from the game's seed.
- **The same result on every machine.** Whatever decides between moves uses `math.rs` and not the
  system's functions, and sums run in the same order for every instruction set. The one exception is
  noted there: processors without fused multiply-add can differ in the last bits.
- **No dependencies where speed matters.** The library uses `serde` and `libm`, and nothing else.

### Speed

Random games run at about 10,000 a second on one core, 10 million moves. Choosing a move costs far
more than playing it, so nearly all of the optimising went into judging positions: the race calculus
works out many purchases at once, and the nets share all products that several nodes need. Hot loops
are written once over the `Vector` trait and compiled for AVX-512, AVX2, NEON, WebAssembly and plain
SSE2. The best one is chosen when the program starts. `longroad bench` measures your machine, and
`LONGROAD_SIMD=avx2` or `base` makes it use fewer instructions than it could.

## The website

`web/` is React without a server. The engine runs in a web worker as WebAssembly, and a search is
spread over several workers. They all speak the JSON of [sessions](protocol.md#sessions). When the
page comes from `longroad serve`, the same requests go to the local program instead.

| Folder | What is in it |
|---|---|
| `src/engine` | The two ways to the engine. |
| `src/game` | A game at the table, levels, rating, review, what is stored in the browser. |
| `src/board`, `src/ui`, `src/screens` | What you see. |

Every push to `main` publishes the website on GitHub Pages. A fork does the same once you choose
*GitHub Actions* as the source under *Settings, Pages*, so you can put your own agents online, free
of charge. `web/dist` runs from any other web server too, in any folder.

## Building

You need [Rust](https://rustup.rs) 1.89 or newer. For the website also [Node](https://nodejs.org) 22
or newer, and for the package Python 3.10 or newer.

**The program without the website**

```sh
cargo build --release                      # target/release/longroad
```

**The website**

```sh
rustup target add wasm32-unknown-unknown
cd web
npm ci
npm run engine                             # the engine and the nets for the browser
npm run dev                                # a site that follows your changes
npm run build                              # the finished site, in web/dist
```

**The program with the website in it**: build the website first, then the program.

**The Python package**

```sh
pip install maturin
cd python
maturin develop --release                  # into the active virtual environment
```

## Tests

```sh
cargo test --release --workspace --exclude longroad-py
cargo clippy --release --workspace --all-targets --exclude longroad-py
cargo fmt --all --check
cd python/tests && python -m pytest        # with the package installed
cd training && python -m pytest            # and PyTorch
cd integrations/catanatron && python -m pytest     # and Catanatron
cd web && npm run check && npm test
ruff check . && ruff format --check .
```

Test in release mode: the nets are slow without optimisation.

**Golden games.** [`tests/golden.jsonl`](../crates/longroad-cli/tests/golden.jsonl) has whole games of
every agent. If a change is not meant to change how anybody plays, these games must stay the same. If
it is, record them again, and say so in the pull request:

```sh
LONGROAD_BLESS=1 cargo test --release -p longroad-cli --test golden
```

## Changing things

**A new agent.** Implement `agents::Agent`, and give it a name in
[`agents/spec.rs`](../crates/longroad/src/agents/spec.rs). It then works in matches, on the website's
server and in Python.

**A new rule.** Rules that can be switched are fields of `Rules` in
[`game/state.rs`](../crates/longroad/src/game/state.rs), and everything else about them is in
[`game/play.rs`](../crates/longroad/src/game/play.rs). `Rules` is also what JSON and Python know.
Nets were trained on the rules as they are, and will not understand a new one.

**The encoding.** A net reads the front of the encoding, as much of it as it was trained on. So you
can add numbers at the end, and old nets keep working. The tables in
[`net/encode.rs`](../crates/longroad/src/net/encode.rs) are the only place that lists them, and
Python reads them from there.

**A new shape of net.** [`net/graph.rs`](../crates/longroad/src/net/graph.rs) and
[`training/longroad_train/nets.py`](../training/longroad_train/nets.py) must compute the same
function. A test compares them.
