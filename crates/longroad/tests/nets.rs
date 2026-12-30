//! The nets, what they read, and the agents that use them.

mod common;

use common::random_game;
use longroad::agents::{AgentFactory, spec};
use longroad::arena::play_game;
use longroad::eval::luck::{LuckJudge, outcomes};
use longroad::game::*;
use longroad::net::choice::probabilities;
use longroad::net::encode::{BOARD_LEN, BoardCodes, Detail, view};
use longroad::net::{GraphNet, MoveCode};
use longroad::protocol::Session;
use longroad::search::{Search, SearchNets, SearchParams};
use longroad_weights::library;
use serde_json::{Value, json};

/// Every tenth position with a choice of some games of the duel policy.
fn duels(games: u64) -> Vec<Game> {
    let net = library().graph("duel-policy").unwrap();
    let mut out = Vec::new();
    for seed in 0..games {
        let mut game = Game::new(seed, &Setup::DUEL);
        let (mut legal, mut k) = (Vec::new(), 0);
        while !game.state.is_over() {
            game.state.legal(&mut legal);
            let mut a = legal[0];
            if legal.len() > 1 {
                a = legal[longroad::net::choice::argmax(&policy(&net, &game.state, &legal))];
                k += 1;
                if k % 10 == 0 {
                    out.push(game);
                }
            }
            game.apply(a);
        }
    }
    out
}

fn policy(net: &GraphNet, s: &State, moves: &[Action]) -> Vec<f32> {
    let codes: Vec<MoveCode> = moves.iter().map(|a| MoveCode::new(s, s.cur, a)).collect();
    net.policy(&net.view(s, s.cur, &unseen_dev(s, s.cur as usize)), &codes)
}

#[test]
fn more_detail_adds_to_less() {
    for setup in [Setup::CLASSIC, Setup::DUEL, Setup { players: 3, ..Setup::CLASSIC }] {
        random_game(1, &setup, |game, _| {
            let (s, me) = (&game.state, game.state.cur);
            let views = Detail::ALL.map(|d| view(s, me, &unseen_dev(s, me as usize), d));
            for (d, v) in Detail::ALL.iter().zip(&views) {
                assert_eq!(v.context.len(), d.context_len(s.n as usize));
                assert_eq!(v.context[..], views[3].context[..v.context.len()]);
                assert!(v.context.iter().all(|x| x.is_finite()));
                let [h, n, e] = d.fields();
                let all = &views[3].board;
                assert!(v.board.hexes.iter().zip(&all.hexes).all(|(a, b)| a[..h] == b[..h]));
                assert!(v.board.vertices.iter().zip(&all.vertices).all(|(a, b)| a[..n] == b[..n]));
                assert!(v.board.edges.iter().zip(&all.edges).all(|(a, b)| a[..e] == b[..e]));
            }
            let bytes: Vec<u8> = views[3].board.bytes().collect();
            assert_eq!(bytes.len(), BOARD_LEN);
            assert_eq!(BoardCodes::from_bytes(&bytes).as_ref(), Some(&views[3].board));
            game.state.turns < 40
        });
    }
}

#[test]
fn board_codes_are_checked() {
    let s = State::new(1, BoardKind::Standard, 2, Rules::DUEL);
    let mut bytes: Vec<u8> = view(&s, 0, &unseen_dev(&s, 0), Detail::Full).board.bytes().collect();
    assert!(BoardCodes::from_bytes(&bytes[1..]).is_none(), "one is missing");
    bytes[0] = 200;
    assert!(BoardCodes::from_bytes(&bytes).is_none(), "there is no such resource");
}

#[test]
fn the_policy_does_not_know_what_the_other_holds() {
    let lib = library();
    let (net, critic) = (lib.graph("duel-policy").unwrap(), lib.graph("duel-critic").unwrap());
    let mut looked = 0;
    for game in duels(2) {
        let (s, me) = (game.state, game.state.cur as usize);
        let held = s.p[1 - me].n_dev() as u8;
        let unseen = unseen_dev(&s, me);
        let hands: Vec<[u8; 5]> = (0..5)
            .filter(|&d| unseen[d] >= held && d != VPCARD)
            .map(|d| std::array::from_fn(|k| if k == d { held } else { 0 }))
            .collect();
        if held == 0 || hands.len() < 2 {
            continue;
        }
        let mut legal = Vec::new();
        s.legal(&mut legal);
        let read = |hand: [u8; 5]| {
            let mut s = s;
            s.p[1 - me].dev = hand;
            (policy(&net, &s, &legal), critic.value(&critic.view(&s, me as u8, &unseen)))
        };
        let (a, b) = (read(hands[0]), read(hands[1]));
        assert_eq!(a.0, b.0);
        assert_ne!(a.1, b.1, "the critic judges with all cards open");
        looked += 1;
    }
    assert!(looked > 3);
}

#[test]
fn rounded_nets_say_nearly_the_same() {
    let lib = library();
    let (net, critic) = (lib.graph("duel-policy").unwrap(), lib.graph("duel-critic").unwrap());
    let (rounded, rounded_critic) = (net.rounded(), critic.rounded());
    let games = duels(6);
    let (mut apart, mut off) = (0.0, 0.0);
    for game in &games {
        let s = &game.state;
        let mut legal = Vec::new();
        s.legal(&mut legal);
        let [p, q] = [&*net, &rounded].map(|n| probabilities(&policy(n, s, &legal)));
        apart += p.iter().zip(&q).map(|(p, q)| p * (p.max(1e-12) / q.max(1e-12)).ln()).sum::<f64>();
        let view = critic.view(s, s.cur, &unseen_dev(s, s.cur as usize));
        off += (critic.value(&view) - rounded_critic.value(&view)).abs() as f64;
    }
    let n = games.len() as f64;
    assert!(apart / n < 0.004, "the policies are {} apart", apart / n);
    assert!(off / n < 0.01, "the values are {} apart", off / n);
}

#[test]
fn luck_is_zero_on_average() {
    let lib = library();
    let judges = [
        LuckJudge::Net(lib.luck("duel-luck").unwrap()),
        LuckJudge::Critic(lib.graph("duel-critic").unwrap()),
        LuckJudge::Apex(Box::new(spec::apex("apex", 2, &lib).unwrap())),
    ];
    let mut kinds = [0; 3];
    for game in duels(3) {
        let s = game.state;
        let mut legal = Vec::new();
        s.legal(&mut legal);
        for a in legal {
            let all = outcomes(&s, &a);
            if all.is_empty() {
                continue;
            }
            assert!((all.iter().map(|x| x.1).sum::<f64>() - 1.0).abs() < 1e-9);
            kinds[match a {
                Action::Roll => 0,
                Action::BuyDev => 1,
                _ => 2,
            }] += 1;
            for judge in &judges {
                for seat in 0..2 {
                    let luck: Vec<f64> = all
                        .iter()
                        .map(|&(x, _)| {
                            let mut after = s;
                            after.apply_forced(a, x);
                            judge.luck(&s, &a, &after, seat)
                        })
                        .collect();
                    let mean: f64 = all.iter().zip(&luck).map(|((_, p), l)| p * l).sum();
                    assert!(mean.abs() < 1e-6, "{a}: {mean}");
                    assert!(luck.iter().all(|l| l.abs() <= 1.0));
                }
            }
        }
    }
    assert!(kinds.iter().all(|&k| k > 3), "rolls, cards bought and steals: {kinds:?}");
}

fn search_nets() -> SearchNets {
    let lib = library();
    SearchNets {
        policy: lib.graph("duel-policy").unwrap(),
        critic: lib.graph("duel-critic").unwrap(),
        luck: Some(lib.luck("duel-luck").unwrap()),
    }
}

#[test]
fn a_search_takes_a_win() {
    let nets = search_nets();
    let mut tried = 0;
    for mut game in duels(3) {
        let s = &mut game.state;
        let me = s.cur as usize;
        if s.phase != Phase::Main || s.p[me].cities_left == 0 || s.p[me].n_settlements() == 0 {
            continue;
        }
        // One point short, with the cards for a city. The nets have never seen such a short game.
        s.rules.vp_to_win = s.actual_vp(me) + 1;
        s.p[1 - me].dev[VPCARD] = 0;
        s.p[me].res = [0, 0, 0, 2, 3];
        let mut legal = Vec::new();
        s.legal(&mut legal);
        let obs = game.observe();
        let mut search =
            Search::new(&nets, &SearchParams { worlds: 32, moves: 2, ..SearchParams::main() }, &obs, &legal, 1);
        while !search.is_over() {
            search.step(1);
        }
        let best = &search.candidates[search.best()];
        assert!(matches!(best.action, Action::BuildCity(_)), "{}", best.action);
        assert_eq!((best.wins, best.mean()), (true, 1.0));
        tried += 1;
    }
    assert!(tried > 5);
}

#[test]
fn a_search_is_the_same_on_any_number_of_threads() {
    let nets = search_nets();
    for mut game in duels(1).into_iter().step_by(6) {
        let mut legal = Vec::new();
        game.state.legal(&mut legal);
        let obs = game.observe();
        let run = |threads| {
            let mut search = Search::new(&nets, &SearchParams { worlds: 24, ..SearchParams::main() }, &obs, &legal, 9);
            while !search.is_over() {
                search.step(threads);
            }
            (search.best(), search.candidates.iter().map(|c| c.results.clone()).collect::<Vec<_>>())
        };
        assert_eq!(run(1), run(3));
    }
}

/// One move is never played out. Its chance is that of the position, and not one in two.
#[test]
fn a_hint_for_the_only_move() {
    let mut session = Session::new(library().into());
    let mut ask = |request: Value| -> Value {
        let answer: Value = serde_json::from_str(&session.answer(&request.to_string())).unwrap();
        assert!(answer.get("error").is_none(), "{request}: {answer}");
        answer["ok"].clone()
    };
    ask(json!({"do": "new", "setup": Setup::DUEL, "seed": 4, "seats": ["human", "human"]}));
    let mut looked_at = 0;
    while looked_at < 5 {
        let legal = [0, 1].map(|seat| ask(json!({"do": "view", "seat": seat}))["legal"].clone());
        let seat = legal.iter().position(|x| x != &json!([])).unwrap();
        if legal[seat] == json!(["end"]) {
            let now = ask(json!({"do": "chances", "seat": seat}))[seat].as_f64().unwrap();
            let search = ask(json!({"do": "search"}));
            assert_eq!(search["done"], true);
            for hint in [&ask(json!({"do": "advise"}))[0], &search["candidates"][0]] {
                assert_eq!(hint["move"], "end");
                assert!((hint["chance"].as_f64().unwrap() - now).abs() < 0.03, "{hint}, {now}");
            }
            looked_at += 1;
        }
        ask(json!({"do": "play", "move": legal[seat][0], "seat": seat}));
    }
}

/// Against somebody who hardly takes part, `race` once sat on its cards until the game was called
/// off, because it took its lead for the win.
#[test]
fn a_leader_goes_on_building() {
    let lib = library();
    let [race, random] = ["race", "random"].map(|x| spec::agent(x, 2, &lib).unwrap());
    let won = |seed: &u64| play_game(&mut [race(), random()], *seed, &Setup::DUEL).winner == Some(0);
    assert_eq!((1..=12).filter(won).count(), 12);
}

/// Nets read the race calculus as they learned it, so its options would change nothing.
#[test]
fn no_option_is_ignored() {
    let lib = library();
    for (name, players) in [("race:race.cv=1", 4), ("apex:four=,race.cv=1", 4), ("apex:two=,race.cv=1", 2)] {
        assert!(spec::agent(name, players, &lib).is_ok(), "{name}");
    }
    for players in [2, 4] {
        let e = spec::agent("apex:race.cv=1", players, &lib).err().unwrap();
        assert!(e.contains("without nets"), "{e}");
    }
    assert!(spec::options("apex").iter().all(|(path, _)| !path.starts_with("race.")));
}

#[test]
fn agents_play_whole_games_by_the_rules() {
    let lib = library();
    let agents = [
        ("random", 4),
        ("greedy", 4),
        ("race", 4),
        ("apex", 4),
        ("apex", 3),
        ("apex", 2),
        ("policy", 2),
        ("policy:net=duel-free,temperature=1", 2),
        ("search:main.worlds=2,opening.worlds=2,main.moves=2", 2),
    ];
    for (name, players) in agents {
        let make: AgentFactory = spec::agent(name, players, &lib).unwrap();
        for setup in [
            Setup { players, ..Setup::CLASSIC },
            Setup { players, board: BoardKind::Random, rules: Rules { max_proposals: 3, ..Rules::DUEL } },
        ] {
            let mut table: Vec<_> = (0..players).map(|_| make()).collect();
            let game = play_game(&mut table, 3, &setup);
            assert!(game.seats.iter().all(|s| s.illegal == 0), "{name}, {players} players");
            // Random play may take for ever.
            assert!(game.winner.is_some() || name == "random", "{name}, {players} players");
        }
    }
}
