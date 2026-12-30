//! What a seat may not know never reaches it.

mod common;

use common::random_game;
use longroad::game::*;

/// Positions of random games before a decision, and whose it is.
fn positions(setup: &Setup, games: u64, fits: impl Fn(&Game) -> bool) -> Vec<Game> {
    let mut out = Vec::new();
    for seed in 0..games {
        random_game(seed, setup, |game, _| {
            if out.len() < 20 * (seed as usize + 1) && fits(game) {
                out.push(*game);
            }
            true
        });
    }
    assert!(out.len() >= 20, "only {} positions", out.len());
    out
}

/// The same position for everybody but the others themselves: what they hold is dealt anew, as
/// far as the seat to decide cannot tell, and so are the deck and the dice.
fn twin(game: &Game, rng: &mut Rng) -> Game {
    let mut out = *game;
    let s = &mut out.state;
    let (me, n) = (s.cur as usize, s.n as usize);
    let others: Vec<usize> = (0..n).filter(|&t| t != me).collect();
    let mut cards: Vec<u8> = (0..5u8).flat_map(|d| vec![d; unseen_dev(s, me)[d as usize] as usize]).collect();
    rng.shuffle(&mut cards);
    for &t in &others {
        let hand = cards.split_off(cards.len() - s.p[t].n_dev() as usize);
        (s.p[t].dev, s.p[t].dev_new) = ([0; 5], [0; 5]);
        hand.iter().for_each(|&d| s.p[t].dev[d as usize] += 1);
    }
    assert_eq!(cards.len(), s.deck_len as usize);
    s.deck[..cards.len()].copy_from_slice(&cards);
    if n > 2 {
        let mut cards: Vec<u8> = others
            .iter()
            .flat_map(|&t| (0..5u8).flat_map(|r| vec![r; s.p[t].res[r as usize] as usize]).collect::<Vec<_>>())
            .collect();
        rng.shuffle(&mut cards);
        for &t in &others {
            let hand = cards.split_off(cards.len() - s.p[t].n_res() as usize);
            s.p[t].res = [0; 5];
            hand.iter().for_each(|&r| s.p[t].res[r as usize] += 1);
        }
    }
    (s.dice_rng, s.steal_rng) = (Rng::new(rng.next_u64()), Rng::new(rng.next_u64()));
    s.check_invariants().unwrap();
    // What the seat remembers is the same. What the others remember is none of its business.
    let mine = out.ledger.e[me];
    out.ledger = Ledger::default();
    out.ledger.e[me] = mine;
    out
}

#[test]
fn an_observation_is_the_same_whatever_is_hidden() {
    let mut rng = Rng::new(3);
    for setup in [Setup::CLASSIC, Setup::DUEL] {
        let mut different = 0;
        for game in positions(&setup, 6, |g| g.state.phase == Phase::Main && g.state.turns > 20) {
            let other = twin(&game, &mut rng);
            let me = game.state.cur;
            different += (format!("{:?}", game.state.p) != format!("{:?}", other.state.p)) as u32;
            for seed in 0..3 {
                let see = |g: &Game| {
                    format!(
                        "{:?}{:?}",
                        observe(&g.state, &g.ledger, me, &mut Rng::new(seed)),
                        sample_world(&g.state, &g.ledger, me, &mut Rng::new(seed))
                    )
                };
                assert_eq!(see(&game), see(&other));
            }
        }
        assert!(different > 10, "the twins must differ, or this test says nothing");
    }
}

#[test]
fn a_deal_has_the_right_cards_and_other_dice() {
    for game in positions(&Setup::CLASSIC, 6, |g| g.state.turns > 20) {
        let s = &game.state;
        for seed in 0..3 {
            for o in [
                observe(s, &game.ledger, s.cur, &mut Rng::new(seed)),
                sample_world(s, &game.ledger, s.cur, &mut Rng::new(seed)),
            ] {
                assert_eq!(o.state.p[s.cur as usize], s.p[s.cur as usize], "the own hand is known");
                for t in 0..4 {
                    assert_eq!(
                        (o.state.p[t].n_res(), o.state.p[t].n_dev(), o.state.p[t].played),
                        (s.p[t].n_res(), s.p[t].n_dev(), s.p[t].played)
                    );
                }
                assert_ne!(o.state.dice_rng, s.dice_rng);
                assert_eq!(o.state.deck_len, s.deck_len);
            }
        }
    }
}

#[test]
fn a_drawn_world_adds_up() {
    for game in positions(&Setup::CLASSIC, 6, |g| g.state.turns > 20) {
        for seed in 0..5 {
            sample_world(&game.state, &game.ledger, game.state.cur, &mut Rng::new(seed))
                .state
                .check_invariants()
                .unwrap();
        }
    }
}

#[test]
fn nobody_has_won_already_in_a_deal() {
    // The other player holds only knights and is one point short, so any victory point card
    // dealt to them would mean that the game is over, which it is not.
    let mut found = 0;
    for mut game in
        positions(&Setup::DUEL, 6, |g| g.state.phase == Phase::Main && g.state.p[1 - g.state.cur as usize].n_dev() >= 2)
    {
        let s = &mut game.state;
        let (me, other) = (s.cur as usize, 1 - s.cur as usize);
        let held = s.p[other].n_dev() as u8;
        if unseen_dev(s, me)[KNIGHT] < held || unseen_dev(s, me)[VPCARD] == 0 {
            continue;
        }
        s.p[other].dev = [held, 0, 0, 0, 0];
        s.rules.vp_to_win = s.public_vp(other) + 1;
        for seed in 0..20 {
            let o = observe(&game.state, &game.ledger, me as u8, &mut Rng::new(seed));
            assert!(o.state.actual_vp(other) < o.state.rules.vp_to_win);
        }
        found += 1;
    }
    assert!(found > 5);
}
