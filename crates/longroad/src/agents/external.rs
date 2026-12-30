//! Bots in any language: programs that read positions and write moves.
//!
//! For every decision the program gets one line of JSON on its standard input:
//!
//! ```json
//! {"version": 1, "game": "42/0", "setup": {..}, "board": {..}, "position": {..}, "legal": ["end", "road 12"]}
//! ```
//!
//! and answers with one line, a move in its text form or its place in `legal`. The formats are
//! those of [`crate::protocol::question`]. `game` is the seed and the seat, and changes with every
//! game, for bots that remember something. When the input ends, the program should too.

use super::{Agent, AgentFactory};
use crate::game::*;
use crate::protocol::Question;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

struct Program {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

/// Programs that wait for their next game, so that a match does not start one per game.
struct Pool {
    command: Vec<String>,
    idle: Mutex<Vec<Program>>,
}

struct External {
    pool: Arc<Pool>,
    program: Option<Program>,
    game: String,
}

/// A factory of players that are all run by this command line. Quotes keep words together.
pub fn program(command: &str) -> Result<AgentFactory, String> {
    let command = words(command);
    if command.is_empty() {
        return Err("a bot needs a command, as in bot:python my_bot.py".into());
    }
    let pool = Arc::new(Pool { command, idle: Mutex::default() });
    // Fail now rather than in the middle of a match.
    let first = pool.start()?;
    pool.idle.lock().unwrap().push(first);
    Ok(Arc::new(move || Box::new(External { pool: pool.clone(), program: None, game: String::new() })))
}

impl Pool {
    fn start(&self) -> Result<Program, String> {
        let mut command = Command::new(&self.command[0]);
        if std::env::var_os("PYTHONHASHSEED").is_none() {
            // Python goes through sets in another order every time it is started, unless told not
            // to. A match should repeat itself.
            command.env("PYTHONHASHSEED", "0");
        }
        let mut child = command
            .args(&self.command[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start {:?}: {e}", self.command.join(" ")))?;
        let (input, output) = (child.stdin.take().unwrap(), BufReader::new(child.stdout.take().unwrap()));
        Ok(Program { child, input, output })
    }
}

impl Agent for External {
    fn name(&self) -> String {
        format!("bot:{}", self.pool.command.join(" "))
    }

    fn new_game(&mut self, seat: u8, seed: u64) {
        self.game = format!("{seed}/{seat}");
    }

    fn act(&mut self, obs: &Observation, legal: &[Action]) -> Action {
        let request = serde_json::to_string(&Question::new(&self.game, obs, legal)).unwrap();
        let pool = &self.pool;
        let command = pool.command.join(" ");
        // A program that fails is not used again: only a good answer puts it back.
        let idle = self.program.take().or_else(|| pool.idle.lock().unwrap().pop());
        let mut program = idle.unwrap_or_else(|| pool.start().unwrap_or_else(|e| panic!("{e}")));
        let mut answer = String::new();
        let sent = writeln!(program.input, "{request}").and_then(|_| program.input.flush());
        let got = sent.and_then(|_| program.output.read_line(&mut answer));
        if !matches!(got, Ok(n) if n > 0) {
            panic!("the bot {command:?} has stopped; if it wrote why, that is above");
        }
        let a = read_answer(&answer, legal).unwrap_or_else(|e| panic!("the bot {command:?} {e}"));
        self.program = Some(program);
        a
    }
}

/// The move that a bot's answer stands for.
pub fn read_answer(answer: &str, legal: &[Action]) -> Result<Action, String> {
    let answer = answer.trim();
    match answer.parse::<usize>() {
        Ok(i) => legal.get(i).copied().ok_or(format!("chose move {i} of {}", legal.len())),
        Err(_) => answer.parse().map_err(|e| format!("answered with no move: {e}")),
    }
}

impl Drop for External {
    fn drop(&mut self) {
        if let Some(program) = self.program.take() {
            self.pool.idle.lock().unwrap().push(program);
        }
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        // The program sees the end of its input when the pipe closes. One that does not care is
        // stopped.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn words(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let (mut word, mut quote, mut some) = (String::new(), None, false);
    for c in line.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => word.push(c),
            None if c == '"' || c == '\'' => (quote, some) = (Some(c), true),
            None if c.is_whitespace() => {
                if some || !word.is_empty() {
                    out.push(std::mem::take(&mut word));
                }
                some = false;
            }
            None => word.push(c),
        }
    }
    if some || !word.is_empty() {
        out.push(word);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_lines_are_split() {
        assert_eq!(words(r#"python "my bot.py" --name 'a b' "" x"#), ["python", "my bot.py", "--name", "a b", "", "x"]);
        assert!(words("  ").is_empty());
        assert!(program("").is_err());
        assert!(program("surely-no-such-program").is_err());
    }
}
