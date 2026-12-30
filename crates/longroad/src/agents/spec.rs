//! Agents by their text form, `name` or `name:option=value,option=value`.
//!
//! ```text
//! apex
//! apex:beam=12,trade.offers=0
//! policy:temperature=1
//! search:worlds=64,seconds=0.5
//! policy:net=runs/mine/net.safetensors
//! bot:python my_bot.py
//! ```
//!
//! Options with a dot belong to a group. Lists are joined with `+`: `turns=4+8+12`.

use super::{
    AgentFactory, Apex, ApexParams, Committee, GreedyAgent, Library, PolicyAgent, RandomAgent, SearchAgent, factory,
};
use crate::eval::luck::LuckJudge;
use crate::eval::race::RaceParams;
use crate::search::{SearchNets, SearchParams};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::time::Duration;

/// The kinds of agents and what they are.
pub const AGENTS: &[(&str, &str)] = &[
    ("random", "any legal move"),
    ("greedy", "a few simple rules; quick, and good for a first test of a new bot"),
    ("race", "Apex without nets and lookahead: plans whole turns by the race calculus"),
    ("apex", "the strongest agent for three and four players; it trades, and plays two as well"),
    ("policy", "two players: the moves of the duel net, without search"),
    ("search", "two players: the duel net with search, the strongest there"),
    ("bot", "another program that answers on its standard output, see docs/bots.md"),
];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ApexOptions {
    /// Value nets for three and four players, and for two.
    four: Vec<String>,
    two: Vec<String>,
    params: ApexParams,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PolicyOptions {
    net: String,
    temperature: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchOptions {
    policy: String,
    critic: String,
    /// A luck net, or `none`.
    luck: String,
    /// Time for a decision, 0 for no limit.
    seconds: f64,
    threads: usize,
    opening: SearchParams,
    main: SearchParams,
}

/// Makes the agent for a game of `players`.
pub fn agent(spec: &str, players: u8, library: &Library) -> Result<AgentFactory, String> {
    if let Some(known) = library.agent(spec) {
        return Ok(known.clone());
    }
    let (name, options) = spec.split_once(':').unwrap_or((spec, ""));
    let named = |e: String| format!("agent {spec:?}: {e}");
    let duel_only = |net_players: usize| {
        if net_players == players as usize {
            Ok(())
        } else {
            Err(named(format!("its net plays games of {net_players}, not of {players}")))
        }
    };
    match name {
        "random" | "greedy" if !options.is_empty() => Err(named("it has no options".into())),
        "random" => Ok(factory(RandomAgent::new())),
        "greedy" => Ok(factory(GreedyAgent::new())),
        "race" | "apex" => Ok(factory(apex(spec, players, library)?.named(spec))),
        "policy" => {
            let o = with_options(usual_policy(), options, |path| path.into()).map_err(named)?;
            let net = library.graph(&o.net).map_err(named)?;
            duel_only(net.players())?;
            if !net.has_policy() {
                return Err(named(format!("{} has no policy", o.net)));
            }
            Ok(factory(PolicyAgent::new(net, o.temperature).named(spec)))
        }
        "search" => {
            let agent = search(options, library).map_err(named)?;
            duel_only(agent.players())?;
            Ok(factory(agent.named(spec)))
        }
        "bot" if library.is_sealed() => Err(named("programs cannot be started from here".into())),
        #[cfg(not(target_arch = "wasm32"))]
        "bot" => super::external::program(options).map_err(named),
        _ => Err(format!(
            "there is no agent {name:?}; the kinds are {}",
            AGENTS.iter().map(|a| a.0).collect::<Vec<_>>().join(", ")
        )),
    }
}

fn usual_race() -> ApexParams {
    ApexParams { lookahead: 0, ..Default::default() }
}

fn usual_apex() -> ApexOptions {
    let names = |t: &str| (1..=4).map(|i| format!("apex-{t}-{i}")).collect();
    ApexOptions { four: names("four"), two: names("two"), params: ApexParams::default() }
}

fn usual_policy() -> PolicyOptions {
    PolicyOptions { net: "duel-policy".into(), temperature: 0.0 }
}

fn usual_search() -> SearchOptions {
    let net = |x: &str| format!("duel-{x}");
    SearchOptions {
        policy: net("policy"),
        critic: net("critic"),
        luck: net("luck"),
        seconds: 0.0,
        threads: 1,
        opening: SearchParams::opening(),
        main: SearchParams::main(),
    }
}

/// The options of a kind of agent with their usual values.
pub fn options(kind: &str) -> Vec<(String, String)> {
    fn list(at: &Value, path: String, out: &mut Vec<(String, String)>) {
        match at {
            Value::Object(o) => o
                .iter()
                .for_each(|(k, v)| list(v, if path.is_empty() { k.clone() } else { format!("{path}.{k}") }, out)),
            Value::Array(x) => out.push((path, x.iter().map(text).collect::<Vec<_>>().join("+"))),
            x => out.push((path, text(x))),
        }
    }
    fn text(x: &Value) -> String {
        match x {
            Value::String(x) => x.clone(),
            // Most are f32, which have too many digits as f64.
            Value::Number(n) if n.is_f64() => (n.as_f64().unwrap() as f32).to_string(),
            x => x.to_string(),
        }
    }
    let usual = match kind {
        "race" => serde_json::to_value(usual_race()),
        "apex" => serde_json::to_value(usual_apex()),
        "policy" => serde_json::to_value(usual_policy()),
        "search" => serde_json::to_value(usual_search()),
        _ => return Vec::new(),
    };
    let mut out = Vec::new();
    list(&usual.unwrap(), String::new(), &mut out);
    out.into_iter()
        .map(|(path, value)| (path.strip_prefix("params.").map_or(path.clone(), |p| p.into()), value))
        // Without nets apex has those of race too.
        .filter(|(path, _)| kind != "apex" || !path.starts_with("race."))
        .collect()
}

/// The agent `apex` or `race`, with its options. Only the nets for this number of players are
/// loaded.
pub fn apex(spec: &str, players: u8, library: &Library) -> Result<Apex, String> {
    let (name, options) = spec.split_once(':').unwrap_or((spec, ""));
    let named = |e: String| format!("agent {spec:?}: {e}");
    match name {
        "race" => {
            Ok(Apex::new(with_options(usual_race(), options, |path| path.into()).map_err(named)?, Committee::default()))
        }
        "apex" => {
            let o = with_options(usual_apex(), options, |path| {
                if matches!(path, "four" | "two") { path.into() } else { format!("params.{path}") }
            })
            .map_err(named)?;
            let nets =
                |names: &[String]| names.iter().map(|n| library.value(n)).collect::<Result<Vec<_>, _>>().map_err(named);
            let nets = if players == 2 {
                Committee { two: nets(&o.two)?, ..Default::default() }
            } else {
                Committee { four: nets(&o.four)?, ..Default::default() }
            };
            if !nets.seats(players).is_empty() && o.params.race != RaceParams::default() {
                return Err(named("race.* is for agents without nets, such as race".into()));
            }
            Ok(Apex::new(o.params, nets))
        }
        _ => Err(format!("{spec:?} is neither apex nor race")),
    }
}

/// The search agent with these options.
pub fn search(options: &str, library: &Library) -> Result<SearchAgent, String> {
    // An option of both searches sets both.
    let both = |path: &str| matches!(path, "moves" | "worlds" | "turns" | "least" | "margin");
    let options: Vec<String> = options
        .split(',')
        .filter(|x| !x.is_empty())
        .flat_map(|x| {
            if both(x.split('=').next().unwrap()) {
                vec![format!("opening.{x}"), format!("main.{x}")]
            } else {
                vec![x.to_string()]
            }
        })
        .collect();
    let o = with_options(usual_search(), &options.join(","), |path| path.into())?;
    let nets = SearchNets {
        policy: library.graph(&o.policy)?,
        critic: library.graph(&o.critic)?,
        luck: if o.luck == "none" { None } else { Some(library.luck(&o.luck)?) },
    };
    if !nets.policy.has_policy() || !nets.critic.has_value() {
        return Err("a search needs a net with a policy, and a critic with a value".into());
    }
    if nets.policy.players() != nets.critic.players() {
        return Err("the policy and the critic are for different numbers of players".into());
    }
    let mut agent = SearchAgent::new(nets, o.opening, o.main);
    agent.time = (o.seconds > 0.0).then(|| Duration::from_secs_f64(o.seconds));
    agent.threads = o.threads.max(1);
    Ok(agent)
}

/// Who judges the luck of games: `apex`, a luck net or a critic by name, or `usual` for the best
/// one there is for this number of players.
pub fn judge(name: &str, players: u8, library: &Library) -> Result<LuckJudge, String> {
    let name = match (name, players) {
        ("usual", 2) => "duel-luck",
        ("usual", _) => "apex",
        _ => name,
    };
    if name == "apex" {
        return Ok(LuckJudge::Apex(Box::new(apex("apex", players, library)?)));
    }
    let judge = match library.net(name)? {
        super::library::Net::Luck(net) => LuckJudge::Net(net),
        super::library::Net::Graph(net) if net.has_value() && net.players() == 2 => LuckJudge::Critic(net),
        _ => return Err(format!("{name} cannot judge luck: a luck net or a critic for duels can")),
    };
    if players != 2 {
        return Err(format!("{name} judges duels only; apex judges larger games"));
    }
    Ok(judge)
}

/// Sets `path=value` pairs in `usual`. Only options that are there can be set, and they keep
/// their type.
fn with_options<T: Serialize + DeserializeOwned>(
    usual: T,
    options: &str,
    full: impl Fn(&str) -> String,
) -> Result<T, String> {
    let mut v = serde_json::to_value(usual).unwrap();
    for option in options.split(',').filter(|x| !x.is_empty()) {
        let (path, text) =
            option.split_once('=').ok_or_else(|| format!("{option:?} is not of the form option=value"))?;
        let mut at = &mut v;
        let mut known: Vec<String>;
        for key in full(path.trim()).split('.') {
            known = at.as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default();
            at =
                at.get_mut(key).ok_or_else(|| format!("there is no option {path:?}; here are {}", known.join(", ")))?;
        }
        *at = read(at, text.trim()).ok_or_else(|| format!("{text:?} is no value for {path:?}, which is now {at}"))?;
    }
    serde_json::from_value(v).map_err(|e| e.to_string())
}

/// `text` as a value of the same type as `like`.
fn read(like: &Value, text: &str) -> Option<Value> {
    Some(match like {
        Value::String(_) => text.into(),
        Value::Bool(_) => text.parse::<bool>().ok()?.into(),
        Value::Number(x) if x.is_u64() => text.parse::<u64>().ok()?.into(),
        Value::Number(_) => Value::Number(serde_json::Number::from_f64(text.parse().ok()?)?),
        Value::Array(x) => {
            let like = x.first().cloned().unwrap_or(Value::String(String::new()));
            let items: Option<Vec<Value>> = text.split('+').filter(|x| !x.is_empty()).map(|x| read(&like, x)).collect();
            Value::Array(items?)
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_are_set_and_checked() {
        let p = with_options(SearchParams::main(), "worlds=64,turns=2+4,least=0.5", |x| x.into()).unwrap();
        assert_eq!(p, SearchParams { worlds: 64, turns: vec![2, 4], least: 0.5, ..SearchParams::main() });
        assert!(with_options(SearchParams::main(), "turns=", |x| x.into()).unwrap().turns.is_empty());
        let a = with_options(ApexParams::default(), "trade.offers=0,beam=3", |x| x.into()).unwrap();
        assert_eq!((a.trade.offers, a.beam), (0, 3));
        for bad in ["world=3", "worlds", "worlds=x", "worlds=-1", "worlds.x=1"] {
            assert!(with_options(SearchParams::main(), bad, |x| x.into()).is_err(), "{bad}");
        }
    }

    #[test]
    fn listed_options_can_be_set() {
        for kind in ["race", "apex", "policy", "search"] {
            let all = options(kind);
            assert!(!all.is_empty());
            let spec: Vec<String> = all.iter().map(|(path, value)| format!("{path}={value}")).collect();
            // Only the nets are missing here.
            let e = agent(&format!("{kind}:{}", spec.join(",")), 2, &Library::new()).err();
            assert!(e.as_ref().is_none_or(|e| e.contains("there is no net")), "{e:?}");
        }
    }

    #[test]
    fn specs_are_checked() {
        let empty = Library::new();
        for good in ["random", "greedy", "race", "race:beam=4,trade.offers=0", "apex:four=,two="] {
            assert!(agent(good, 4, &empty).is_ok(), "{good}");
        }
        for bad in ["", "stockfish", "random:x=1", "race:bean=4", "apex", "policy", "search:luck=none"] {
            assert!(agent(bad, 4, &empty).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_sealed_library_is_shut() {
        let mut library = Library::new();
        library.add_agent("mine", factory(GreedyAgent::new()));
        library.seal();
        assert!(agent("mine", 2, &library).is_ok());
        for bad in ["bot:python x.py", "policy:net=x.safetensors", "yours"] {
            let e = agent(bad, 2, &library).err().unwrap();
            assert!(!e.contains("cannot read"), "{e}");
        }
    }
}
