//! Random games of all kinds: whatever is played, no card or piece gets lost, the public ledger
//! counts right, and every move has a number and a text.

mod common;

use common::random_game;
use longroad::game::*;

fn setups() -> Vec<Setup> {
    let mut out = vec![Setup::DUEL];
    for (i, &board) in BoardKind::ALL.iter().enumerate() {
        out.push(Setup { board, players: 2 + (i % 3) as u8, rules: Rules::CLASSIC });
        out.push(Setup {
            board,
            players: 4,
            rules: Rules {
                friendly_vp: 3,
                balanced_dice: i % 2 == 0,
                vp_to_win: 8 + i as u8,
                max_proposals: 10,
                ..Rules::CLASSIC
            },
        });
    }
    out
}

#[test]
fn random_games_keep_the_books() {
    let mut won = 0;
    let setups = setups();
    for seed in 0..200u64 {
        let setup = setups[seed as usize % setups.len()];
        let n = setup.players as usize;
        let mut step = 0;
        let end = random_game(seed, &setup, |game, a| {
            let s = &game.state;
            s.check_invariants().unwrap_or_else(|e| panic!("game {seed}, move {step}, before {a}: {e}"));
            assert!(s.is_legal(a));
            let me = s.cur;
            if let Some(i) = a.index(me, s.n) {
                assert_eq!(Action::from_index(i, me, s.n), Some(*a));
            }
            assert_eq!(a.to_string().parse::<Action>().unwrap(), *a);
            for o in 0..n {
                for t in 0..n {
                    let expected = game.ledger.e[o][t];
                    assert!(expected.iter().all(|&x| x >= 0.0));
                    assert!(
                        (expected.iter().sum::<f32>() - s.p[t].n_res() as f32).abs() < 1e-2,
                        "the size of a hand is public"
                    );
                    // With two players nothing but development cards is hidden.
                    if o == t || n == 2 {
                        assert!(
                            expected.iter().zip(s.p[t].res).all(|(&e, x)| (e - x as f32).abs() < 1e-2),
                            "game {seed}, move {step}"
                        );
                    }
                }
            }
            step += 1;
            true
        });
        end.state.check_invariants().unwrap();
        if end.state.winner != NONE {
            won += 1;
            assert!(end.state.actual_vp(end.state.winner as usize) >= setup.rules.vp_to_win);
            assert_eq!(end.state.winner, end.state.turn_player);
        } else {
            assert_eq!(end.state.turns, setup.rules.max_turns);
        }
    }
    assert!(won > 150, "only {won} of 200 games had a winner");
}

#[test]
fn the_same_seed_is_the_same_game() {
    for setup in [Setup::CLASSIC, Setup::DUEL] {
        let moves = |seed| {
            let mut out = Vec::new();
            random_game(seed, &setup, |_, a| {
                out.push(*a);
                true
            });
            out
        };
        assert_eq!(moves(5), moves(5));
        assert_ne!(moves(5), moves(6));
    }
}
