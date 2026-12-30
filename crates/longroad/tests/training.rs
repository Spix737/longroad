//! Data for training.

use longroad::agents::spec;
use longroad::arena::parallel_map;
use longroad::game::*;
use longroad::net::choice::{argmax, probabilities};
use longroad::net::encode::{BOARD_LEN, BoardCodes, MOVE_LEN, View};
use longroad::net::{Detail, GraphNet, MoveCode};
use longroad::train::*;
use longroad_weights::library;
use std::sync::Arc;

fn nets() -> (Arc<GraphNet>, Arc<GraphNet>) {
    let lib = library();
    (lib.graph("duel-policy").unwrap(), lib.graph("duel-critic").unwrap())
}

/// What a net says of the moves of row `i`.
fn read(net: &GraphNet, rows: &Decisions, i: usize) -> Vec<f32> {
    let view = View {
        context: rows.context[i * rows.width..(i + 1) * rows.width].to_vec(),
        board: BoardCodes::from_bytes(&rows.board[i * BOARD_LEN..(i + 1) * BOARD_LEN]).unwrap(),
    };
    let code = |k: usize| MoveCode {
        features: rows.moves[k * MOVE_LEN..(k + 1) * MOVE_LEN].try_into().unwrap(),
        place: u8::try_from(rows.places[k]).ok(),
    };
    net.policy(&view, &(rows.offsets[i] as usize..rows.offsets[i + 1] as usize).map(code).collect::<Vec<_>>())
}

/// All decisions of eight duels, unless `keep` or something else is changed.
fn work<'a>(policy: &'a GraphNet, critic: &'a GraphNet) -> SelfPlay<'a> {
    let keep = Keep { least: 1.0, share: 1.0, ..Keep::default() };
    SelfPlay {
        policy,
        critic,
        self_share: 1.0,
        rivals: Vec::new(),
        setup: Setup::DUEL,
        first_seed: 1,
        games: 8,
        threads: 2,
        lambda: 0.8,
        critic_lambda: 0.9,
        luck: None,
        keep,
    }
}

#[test]
fn looking_to_the_end_a_target_is_the_outcome() {
    let (policy, critic) = nets();
    let rows = SelfPlay { critic_lambda: 1.0, ..work(&policy, &critic) }.play();
    assert_eq!(rows.policy.len(), rows.stats.decisions);
    assert_eq!(rows.critic.len(), rows.stats.decisions);
    assert!(rows.critic.target.iter().zip(&rows.critic.outcome).all(|(t, o)| (t - o).abs() < 1e-3));
    assert!(rows.policy.outcome.iter().all(|o| o.abs() == 1.0));
    // Looking one decision ahead, it is what the critic says of the next one.
    let short = SelfPlay { lambda: 0.0, critic_lambda: 0.0, ..work(&policy, &critic) }.play();
    assert!(short.stats.spread < rows.stats.spread);
}

#[test]
fn rows_say_what_the_net_said() {
    let (policy, critic) = nets();
    let rows = SelfPlay { games: 2, ..work(&policy, &critic) }.play().policy;
    for i in (0..rows.len()).step_by(7) {
        let p = probabilities(&read(&policy, &rows, i));
        assert!((p[rows.chosen[i] as usize].ln() - rows.log_prob[i] as f64).abs() < 1e-3);
    }
}

#[test]
fn fewer_rows_stand_for_all() {
    let (policy, critic) = nets();
    let play = |keep| SelfPlay { games: 64, threads: 3, keep, ..work(&policy, &critic) }.play();
    let all = play(Keep { least: 1.0, share: 1.0, ..Keep::default() });
    let some = play(Keep { critic_rows: 500, ..Keep::default() });
    assert_eq!(some.stats.decisions, all.stats.decisions, "the games are the same");
    assert!(some.policy.len() * 4 < all.policy.len(), "{} of {} rows", some.policy.len(), all.policy.len());
    let total: f64 = some.policy.weight.iter().map(|&w| w as f64).sum();
    assert!(
        (total / all.policy.len() as f64 - 1.0).abs() < 0.15,
        "they stand for {total} rows of {}",
        all.policy.len()
    );
    assert!((400..600).contains(&some.critic.len()));
}

#[test]
fn without_luck_advantages_say_more() {
    let (policy, critic) = nets();
    let judge = longroad::eval::luck::LuckJudge::Net(library().luck("duel-luck").unwrap());
    let spread = |luck| SelfPlay { games: 32, threads: 3, luck, ..work(&policy, &critic) }.play().stats.spread;
    let (with, without) = (spread(None), spread(Some(&judge)));
    assert!(without < 0.8 * with, "{without} is not much less than {with}");
}

#[test]
fn rivals_have_the_other_seats() {
    let (policy, critic) = nets();
    let lib = library();
    let rivals = vec![(spec::agent("random", 2, &lib).unwrap(), 1.0), (spec::agent("greedy", 2, &lib).unwrap(), 3.0)];
    let rows = SelfPlay { games: 40, self_share: 0.5, rivals, threads: 3, ..work(&policy, &critic) }.play();
    let met: Vec<u32> = rows.stats.rivals.iter().map(|r| r.1).collect();
    let won: u32 = rows.stats.rivals.iter().map(|r| r.0).sum();
    assert!((10..30).contains(&met.iter().sum::<u32>()) && met[1] > met[0], "{met:?}");
    assert!(won as f64 > 0.8 * met.iter().sum::<u32>() as f64);
}

#[test]
fn demos_are_the_moves_of_the_agent() {
    let lib = library();
    let agent = spec::agent("policy", 2, &lib).unwrap();
    let demos = Demos {
        agent: &agent,
        setup: Setup::DUEL,
        first_seed: 1,
        games: 2,
        threads: 2,
        rate: 1.0,
        detail: Detail::Full,
    };
    let (rows, open) = demos.play();
    assert_eq!(rows.len(), open.len());
    assert_eq!(open.target, open.outcome);
    // The policy plays its favourite.
    let net = lib.graph("duel-policy").unwrap();
    for i in (0..rows.len()).step_by(5) {
        assert_eq!(argmax(&read(&net, &rows, i)) as i64, rows.chosen[i]);
    }
}

#[test]
fn labels_are_chances_and_do_not_depend_on_threads() {
    let lib = library();
    let (race, judge) = (spec::agent("race", 4, &lib).unwrap(), spec::apex("race", 4, &lib).unwrap());
    let greedy = spec::agent("greedy", 4, &lib).unwrap();
    let tables = vec![Table {
        seats: vec![race.clone(), greedy.clone(), greedy.clone(), greedy],
        learners: vec![true, false, false, false],
    }];
    let play = |threads| {
        Labels {
            tables: tables.clone(),
            judge: &judge,
            setup: Setup::CLASSIC,
            first_seed: 1,
            games: 3,
            threads,
            rates: Rates { horizon: 4, playouts: 2, ..Rates::default() },
        }
        .play()
    };
    let rows = play(3);
    assert_eq!(rows, play(1));
    assert!(rows.len() > 50);
    assert!(rows.target.chunks(4).all(|t| (t.iter().sum::<f32>() - 1.0).abs() < 1e-4));
    assert!(rows.features.iter().chain(&rows.race).all(|x| x.is_finite()));
    // The learner sits elsewhere in every game, and only it is looked at.
    let seats = |game: i64| {
        rows.me.iter().zip(&rows.game).filter(|x| *x.1 == game).map(|x| *x.0).collect::<std::collections::BTreeSet<_>>()
    };
    assert!((1..4).all(|g| seats(g).len() == 1));
    assert_ne!(seats(1), seats(2));
}

#[test]
fn games_of_all_sizes_become_rows() {
    let rows = parallel_map(3, 3, |i| {
        let players = i as u8 + 2;
        let game = Game::new(1, &Setup { players, ..Setup::CLASSIC });
        Decisions::open(&[(game, 0)], Detail::Full, 1)
    });
    assert!(
        rows.iter().enumerate().all(|(i, r)| r.width == Detail::Full.context_len(i + 2) && r.places.len() == N_VERT)
    );
}
