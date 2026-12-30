//! Whole games: a setup, a seed and the moves. That is enough to play a game again exactly.

use crate::game::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GameLog {
    pub setup: Setup,
    pub seed: u64,
    /// Who sat where.
    #[serde(default)]
    pub seats: Vec<String>,
    /// All moves, forced ones included.
    pub moves: Vec<Action>,
}

/// The first byte of a code.
const VERSION: u8 = 1;
/// Setups that take one byte.
const KNOWN: [Setup; 2] = [Setup::CLASSIC, Setup::DUEL];

impl GameLog {
    /// Plays the moves, and calls `see(number, position before, move, position after)` for each.
    /// The last position comes back.
    pub fn replay(&self, mut see: impl FnMut(usize, &Game, Action, &Game)) -> Result<Game, String> {
        check(&self.setup)?;
        let mut game = Game::new(self.seed, &self.setup);
        for (i, &a) in self.moves.iter().enumerate() {
            if !game.state.is_legal(&a) {
                return Err(format!("move {} of the game, {a:?}, is not legal there", i + 1));
            }
            let before = game;
            game.apply(a);
            see(i, &before, a, &game);
        }
        Ok(game)
    }

    /// The same game for others to see. Folders on somebody's disk and the options of their programs
    /// are left out of the names, since they can hold more than the owner wants to show.
    pub fn for_sharing(&self) -> GameLog {
        GameLog { seats: self.seats.iter().map(|x| for_others(x)).collect(), ..self.clone() }
    }

    /// The game as a short text without special characters, for links. Every move is its place
    /// among the moves possible there, and moves without a choice are left out.
    pub fn code(&self) -> Result<String, String> {
        let mut out = vec![VERSION];
        match KNOWN.iter().position(|k| *k == self.setup) {
            Some(k) => out.push(k as u8),
            None => {
                let text = serde_json::to_vec(&self.setup).unwrap();
                out.push(255);
                number(&mut out, text.len() as u64);
                out.extend(text);
            }
        }
        number(&mut out, self.seed);
        let names = self.seats.join("\n");
        number(&mut out, names.len() as u64);
        out.extend(names.bytes());
        number(&mut out, self.moves.len() as u64);
        let mut choices = Vec::new();
        self.replay(|_, before, a, _| {
            before.state.choices(&mut choices);
            match choices.iter().position(|&x| x == a) {
                Some(_) if choices.len() == 1 => {}
                Some(k) => number(&mut out, k as u64),
                // An offer of several cards.
                None => {
                    let Action::Propose(o) = a else { unreachable!("{a} is legal but not listed") };
                    number(&mut out, choices.len() as u64);
                    out.extend(o.give);
                    out.extend(o.get);
                }
            }
        })?;
        Ok(to_base64(&out))
    }

    /// The reverse of [`GameLog::code`].
    pub fn from_code(code: &str) -> Result<GameLog, String> {
        let bytes = from_base64(code.trim()).ok_or("this is not the code of a game")?;
        let mut rest = &bytes[..];
        if take(&mut rest, 1)? != [VERSION] {
            return Err("the code was made by another version".into());
        }
        let setup = match take(&mut rest, 1)?[0] {
            255 => {
                let len = read(&mut rest)? as usize;
                serde_json::from_slice(take(&mut rest, len)?).map_err(|e| e.to_string())?
            }
            k => *KNOWN.get(k as usize).ok_or("unknown setup")?,
        };
        check(&setup)?;
        let seed = read(&mut rest)?;
        let len = read(&mut rest)? as usize;
        let names = std::str::from_utf8(take(&mut rest, len)?).map_err(|e| e.to_string())?;
        let mut log = GameLog {
            setup,
            seed,
            seats: if names.is_empty() { Vec::new() } else { names.split('\n').map(String::from).collect() },
            moves: Vec::new(),
        };
        let moves = read(&mut rest)?;
        let mut s = State::new(seed, setup.board, setup.players, setup.rules);
        let mut choices = Vec::new();
        for _ in 0..moves {
            s.choices(&mut choices);
            let a = if choices.len() == 1 {
                choices[0]
            } else {
                let k = read(&mut rest)? as usize;
                match choices.get(k) {
                    Some(&a) => a,
                    None if k == choices.len() && !s.is_over() => {
                        let x = take(&mut rest, 10)?;
                        let o = Offer { give: x[..5].try_into().unwrap(), get: x[5..].try_into().unwrap() };
                        if !s.offer_ok(&o) {
                            return Err("the code has an impossible offer".into());
                        }
                        Action::Propose(o)
                    }
                    // Also when the game is over already.
                    None => return Err("the code has an impossible move".into()),
                }
            };
            s.apply(a);
            log.moves.push(a);
        }
        Ok(log)
    }
}

/// Whether games can be played with this setup.
pub fn check(setup: &Setup) -> Result<(), String> {
    let r = &setup.rules;
    if !(2..=4).contains(&setup.players) {
        return Err(format!("{} players: there can be 2 to 4", setup.players));
    }
    if !(3..=22).contains(&r.vp_to_win) {
        return Err(format!("{} points to win: 3 to 22 are possible", r.vp_to_win));
    }
    if r.max_turns == 0 || r.max_turns > 10_000 {
        return Err("a game can have 1 to 10000 turns".into());
    }
    Ok(())
}

fn number(out: &mut Vec<u8>, mut x: u64) {
    while x > 127 {
        out.push(x as u8 | 128);
        x >>= 7;
    }
    out.push(x as u8);
}

fn take<'a>(rest: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
    if rest.len() < n {
        return Err("the code is cut off".into());
    }
    let (x, r) = rest.split_at(n);
    *rest = r;
    Ok(x)
}

fn read(rest: &mut &[u8]) -> Result<u64, String> {
    let mut x = 0u64;
    for k in 0..10 {
        let b = take(rest, 1)?[0];
        x |= ((b & 127) as u64) << (7 * k).min(63);
        if b < 128 {
            return Ok(x);
        }
    }
    Err("the code has a number that is too long".into())
}

const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn to_base64(bytes: &[u8]) -> String {
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let x = (0..3).fold(0u32, |x, i| x << 8 | *c.get(i).unwrap_or(&0) as u32);
        (0..=c.len()).for_each(|i| out.push(LETTERS[(x >> (18 - 6 * i)) as usize & 63] as char));
    }
    out
}

fn from_base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    for c in text.as_bytes().chunks(4) {
        if c.len() == 1 {
            return None;
        }
        let mut x = 0u32;
        for i in 0..4 {
            x = x << 6 | c.get(i).map_or(Some(0), |b| LETTERS.iter().position(|l| l == b))? as u32;
        }
        out.extend(&x.to_be_bytes()[1..c.len()]);
    }
    Some(out)
}

/// `policy:net=C:/Users/ann/net.safetensors` becomes `policy:net=net.safetensors`, and
/// `bot:python bots/mine.py --key 123` becomes `bot:python mine.py`.
fn for_others(name: &str) -> String {
    const BEFORE_A_PATH: [char; 6] = [' ', '=', '+', ':', '"', '\''];
    let from_the_root = |path: &str| {
        let drive = path.split_once(':').is_some_and(|(x, rest)| x.len() == 1 && rest.starts_with(['/', '\\']));
        drive || path.starts_with(['/', '\\', '~'])
    };
    let mut out = name.to_string();
    while let Some(end) = out.rfind(['/', '\\']) {
        let starts = || out[..end].match_indices(BEFORE_A_PATH).map(|(i, _)| i + 1);
        // A folder can have spaces in its name, so a path begins at the first root there is.
        let root = std::iter::once(0).chain(starts()).find(|&i| from_the_root(&out[i..]));
        let start = root.or(starts().next_back()).unwrap_or(0);
        out.replace_range(start..=end, "");
    }
    if out.starts_with("bot:") {
        out.truncate(out.find(" -").unwrap_or(out.len()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_game(seed: u64, setup: Setup, turns: u16) -> GameLog {
        let mut rng = Rng::derive(seed, 77);
        let mut s = State::new(seed, setup.board, setup.players, setup.rules);
        let mut log = GameLog { setup, seed, seats: vec!["a".into(), "ü b".into()], moves: Vec::new() };
        let mut choices = Vec::new();
        while !s.is_over() && s.turns < turns {
            s.choices(&mut choices);
            let mut a = choices[rng.below(choices.len() as u32) as usize];
            if let Action::Propose(o) = &mut a {
                // Sometimes ask for more.
                o.get[(0..5).find(|&r| o.get[r] > 0).unwrap()] += rng.below(2) as u8;
            }
            s.apply(a);
            log.moves.push(a);
        }
        log
    }

    #[test]
    fn games_round_trip() {
        let odd = Setup { players: 3, rules: Rules { vp_to_win: 7, ..Rules::CLASSIC }, board: BoardKind::Random };
        for (seed, setup, turns) in
            [(1, Setup::CLASSIC, 999), (u64::MAX, Setup::DUEL, 999), (3, odd, 999), (4, Setup::CLASSIC, 0)]
        {
            let log = random_game(seed, setup, turns);
            let code = log.code().unwrap();
            assert_eq!(GameLog::from_code(&code).unwrap(), log);
            let json = serde_json::to_string(&log).unwrap();
            assert_eq!(serde_json::from_str::<GameLog>(&json).unwrap(), log);
            assert!(code.len() < 3 * log.moves.len() + 200, "{} letters for {} moves", code.len(), log.moves.len());
        }
    }

    #[test]
    fn bad_codes_are_refused() {
        let code = random_game(9, Setup::DUEL, 40).code().unwrap();
        for bad in ["", "A", "!!!!", "AAAA", &code[..2], &code[1..]] {
            assert!(GameLog::from_code(bad).is_err(), "{bad:?}");
        }
        // Cut anywhere or changed anywhere, it is a game or an error but never a panic.
        for i in 0..code.len().min(400) {
            let _ = GameLog::from_code(&code[..i]);
            let mut other = code.clone().into_bytes();
            other[i] = if other[i] == b'z' { b'A' } else { b'z' };
            let _ = GameLog::from_code(std::str::from_utf8(&other).unwrap());
        }
    }

    #[test]
    fn links_do_not_tell_too_much() {
        for (name, shown) in [
            ("apex:beam=12,four=apex-four-1+apex-four-2", "apex:beam=12,four=apex-four-1+apex-four-2"),
            (
                "policy:net=C:/Users/Ann Lee/a net.safetensors,temperature=1",
                "policy:net=a net.safetensors,temperature=1",
            ),
            ("policy:net=runs/mine/policy.safetensors", "policy:net=policy.safetensors"),
            (r"bot:python C:\Users\Ann Lee\my bots\bot.py", "bot:python bot.py"),
            ("bot:/home/ann/my bots/bot --key 123", "bot:bot"),
            ("bot:node ../bots/bot.js", "bot:node bot.js"),
            ("bot:~/bot", "bot:bot"),
        ] {
            let log = GameLog { seats: vec!["human".into(), name.into()], ..Default::default() };
            assert_eq!(log.for_sharing().seats, ["human", shown]);
        }
    }
}
