//! Positions that go out as JSON and come back.

mod common;

use longroad::agents::{Agent, spec};
use longroad::game::*;
use longroad::protocol::Question;
use serde_json::{Value, json};

/// The questions of a few random games.
fn questions(games: u64, mut see: impl FnMut(&Question, &Observation, &[Action])) {
    let trading = Setup { players: 3, ..Setup::CLASSIC };
    let even = Setup { rules: Rules { balanced_dice: true, ..Rules::CLASSIC }, ..Setup::CLASSIC };
    for seed in 0..games {
        for setup in [Setup::CLASSIC, Setup::DUEL, trading, even] {
            let mut legal = Vec::new();
            common::random_game(seed, &setup, |game, _| {
                game.state.legal(&mut legal);
                let obs = { *game }.observe();
                see(&Question::new(&format!("{seed}/{}", obs.me), &obs, &legal), &obs, &legal);
                true
            });
        }
    }
}

fn read(q: &Value) -> Result<(Observation, Vec<Action>), String> {
    serde_json::from_value::<Question>(q.clone()).map_err(|e| e.to_string())?.read()
}

/// Like `assert_eq`, but says where the difference is.
fn same(a: &Value, b: &Value, at: &str) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) if x.len() == y.len() => {
            x.iter().for_each(|(k, v)| same(v, &y[k], &format!("{at}.{k}")))
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            (0..x.len()).for_each(|i| same(&x[i], &y[i], &format!("{at}[{i}]")))
        }
        _ => assert_eq!(a, b, "{at}"),
    }
}

#[test]
fn a_question_comes_back_as_it_was() {
    let mut phases = std::collections::BTreeMap::new();
    questions(6, |q, obs, legal| {
        let text = serde_json::to_string(q).unwrap();
        let back: Question = serde_json::from_str(&text).unwrap();
        let (seen, moves) = back.read().unwrap_or_else(|e| panic!("{e}: {text}"));
        assert_eq!(moves, legal);
        assert_eq!(seen.belief, obs.belief);
        assert_eq!(seen.unseen_dev, obs.unseen_dev);
        same(
            &serde_json::to_value(Question::new(&q.game, &seen, &moves)).unwrap(),
            &serde_json::to_value(q).unwrap(),
            "",
        );
        // Everything that is not in the text but matters for the rest of the game.
        let (a, b) = (&seen.state, &obs.state);
        assert_eq!(
            (a.setup_idx, a.proposals, a.free_roads, a.dev_played, a.discard, a.accepted),
            (b.setup_idx, b.proposals, b.free_roads, b.dev_played, b.discard, b.accepted)
        );
        assert_eq!(a.dice_deck, b.dice_deck);
        if a.phase == Phase::SetupRoad {
            assert_eq!(a.last_settle, b.last_settle);
        }
        let me = obs.me as usize;
        assert_eq!(a.p[me], b.p[me]);
        *phases.entry(q.position.phase.clone()).or_insert(0) += 1;
    });
    assert_eq!(phases.len(), 9, "{phases:?}");
}

#[test]
fn the_same_question_gets_the_same_answer() {
    let library = longroad_weights::library();
    let mut policy = spec::agent("policy", 2, &library).unwrap()();
    let mut n = 0;
    questions(2, |q, obs, legal| {
        if q.setup.players == 2 && legal.len() > 1 {
            let (seen, moves) = q.read().unwrap();
            // The policy knows nothing but what is in the question, so the way it came is all the same.
            assert_eq!(policy.act(&seen, &moves), policy.act(obs, legal));
            let again = q.read().unwrap().0;
            assert_eq!(format!("{:?}", again.state), format!("{:?}", seen.state));
            n += 1;
        }
    });
    assert!(n > 100);
}

#[test]
fn little_is_enough() {
    let mut n = 0;
    questions(1, |q, obs, _| {
        let mut x = serde_json::to_value(q).unwrap();
        let v = x["position"].as_object_mut().unwrap();
        for key in ["winner", "over", "last_roll", "unseen", "odds", "dice"] {
            v.remove(key).unwrap();
        }
        for (i, p) in v["players"].as_array_mut().unwrap().iter_mut().enumerate() {
            let p = p.as_object_mut().unwrap();
            for key in ["points", "expected", "playable", "road_length", "rates"] {
                p.remove(key).unwrap();
            }
            if i != obs.me as usize {
                for key in ["hand", "development_hand", "bought"] {
                    p.remove(key).unwrap();
                }
            }
        }
        x.as_object_mut().unwrap().remove("legal").unwrap();
        x.as_object_mut().unwrap().remove("version").unwrap();
        let (seen, _) = read(&x).unwrap();
        // The others hold as many cards as they should, and all cards are somewhere.
        for t in 0..obs.state.n as usize {
            assert_eq!(seen.state.p[t].n_res(), obs.state.p[t].n_res());
            assert!((seen.belief[t].iter().sum::<f32>() - obs.state.p[t].n_res() as f32).abs() < 0.05);
            assert_eq!(seen.state.p[t].road_len, obs.state.p[t].road_len);
        }
        n += 1;
    });
    assert!(n > 500);
}

#[test]
fn faults_are_named() {
    let mut found = None;
    questions(1, |q, _, _| {
        if found.is_none() && q.position.phase == "main" && q.position.turn > 30 && q.setup.players == 4 {
            found = Some(serde_json::to_value(q).unwrap());
        }
    });
    let good = found.unwrap();
    assert!(read(&good).is_ok());
    let me = good["position"]["me"].as_u64().unwrap() as usize;
    type Fault<'a> = (&'a str, &'a dyn Fn(&mut Value));
    let faults: &[Fault] = &[
        ("missing field `robber`", &|x| drop(x["position"].as_object_mut().unwrap().remove("robber"))),
        ("missing field `longest_road`", &|x| drop(x["position"].as_object_mut().unwrap().remove("longest_road"))),
        ("unknown field `roads_lenght`", &|x| x["position"]["players"][0]["roads_lenght"] = json!(3)),
        ("version 2", &|x| x["version"] = json!(2)),
        ("unknown phase \"Main\"", &|x| x["position"]["phase"] = json!("Main")),
        ("cannot be the one to decide", &|x| x["position"]["turn_player"] = json!((me + 1) % 4)),
        ("must be seen by the seat that decides", &|x| x["position"]["me"] = json!((me + 1) % 4)),
        ("`hand` of the seat", &|x| x["position"]["players"][me]["hand"] = json!(null)),
        ("resource cards, and there are 95", &|x| x["position"]["players"][(me + 1) % 4]["cards"] = json!(77)),
        ("development cards, and there are 25", &|x| x["position"]["deck"] = json!(0)),
        ("do not add up", &|x| x["position"]["players"][me]["cards"] = json!(90)),
        ("the hexes are 0 to 18", &|x| x["position"]["robber"] = json!(19)),
        ("two roads are on edge", &|x| x["position"]["players"][0]["roads"] = json!([5, 5])),
        ("two buildings are on vertex", &|x| x["position"]["players"][0]["cities"] = json!([54])),
        ("3 players, and the setup 4", &|x| drop(x["position"]["players"].as_array_mut().unwrap().pop())),
        ("no harbour at the vertices 0 and 1", &|x| x["board"]["harbours"][0]["vertices"] = json!([0, 1])),
        ("one desert", &|x| x["board"]["resources"][0] = json!("desert")),
        ("number 7 cannot", &|x| x["board"]["numbers"] = json!(vec![7; 19])),
        ("none of these moves is legal here: road 0", &|x| x["legal"] = json!(["road 0"])),
        ("the game is over", &|x| x["position"]["over"] = json!(true)),
    ];
    for (message, fault) in faults {
        let mut bad = good.clone();
        fault(&mut bad);
        let error = read(&bad).err().unwrap_or_else(|| panic!("{message}: not noticed"));
        assert!(error.contains(message), "{message:?} expected: {error}");
    }
}

/// Changes one number somewhere.
fn damage(x: &mut Value, rng: &mut Rng) {
    match x {
        Value::Object(map) if !map.is_empty() => {
            let k = rng.below(map.len() as u32) as usize;
            damage(map.values_mut().nth(k).unwrap(), rng);
        }
        Value::Array(list) if !list.is_empty() => {
            let k = rng.below(list.len() as u32) as usize;
            match rng.below(8) {
                0 => drop(list.remove(k)),
                1 => list.push(list[k].clone()),
                _ => damage(&mut list[k], rng),
            }
        }
        Value::Number(_) => {
            let most = [8, 8, 256][rng.below(3) as usize];
            *x = json!(rng.below(most));
        }
        Value::Bool(b) => *b = !*b,
        Value::Null => *x = json!(rng.below(4)),
        _ => {}
    }
}

#[test]
fn damaged_questions_do_no_harm() {
    let library = longroad_weights::library();
    let agent = |name: &str, n| spec::agent(name, n, &library).unwrap()();
    let mut agents: Vec<(u8, Box<dyn Agent>)> = vec![
        (4, agent("greedy", 4)),
        (3, agent("race:beam=2,depth=2", 3)),
        (2, agent("policy", 2)),
        (4, agent("apex:beam=2,depth=2", 4)),
    ];
    let mut rng = Rng::new(1);
    let (mut read_anyway, mut refused) = (0, 0);
    questions(3, |q, _, _| {
        if rng.below(12) > 0 {
            return;
        }
        let good = serde_json::to_value(q).unwrap();
        for _ in 0..6 {
            let mut x = good.clone();
            for _ in 0..1 + rng.below(3) {
                damage(&mut x["position"], &mut rng);
            }
            let Ok((seen, legal)) = read(&x) else {
                refused += 1;
                continue;
            };
            read_anyway += 1;
            for (_, agent) in agents.iter_mut().filter(|(n, _)| *n == seen.state.n) {
                let a = agent.act(&seen, &legal);
                assert!(seen.state.is_legal(&a), "{a}: {x}");
            }
        }
    });
    assert!(read_anyway > 300 && refused > 300, "{read_anyway} {refused}");
}
