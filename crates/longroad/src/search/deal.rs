//! Worlds a player cannot tell from the real one.

use crate::game::*;

/// How likely each kind of development card is to be still held, against a victory point card,
/// if as many of both are unseen. Players play their cards and keep their points: in self-play
/// a held card was a victory point 51% to 66% of the time, against 25% to 40% in a blind deal.
const HELD: [f64; 5] = [0.31, 1.0, 0.14, 0.24, 0.35];

/// Deals the others' hands and the deck anew, by what the seat knows and `seed`.
pub fn deal_world(obs: &Observation, seed: u64) -> State {
    let me = obs.me as usize;
    let mut ledger = Ledger::default();
    ledger.e[me] = obs.belief;
    let mut s = sample_world(&obs.state, &ledger, obs.me, &mut Rng::derive(seed, 0xDE7)).state;
    let mut rng = Rng::derive(seed, 0x4E1D);
    let others = || (0..s.n as usize).filter(move |&t| t != me);
    'deal: for _ in 0..1000 {
        let mut left = obs.unseen_dev.map(|x| x as f64);
        let mut hands = [[0u8; 5]; 4];
        for t in others() {
            for _ in 0..obs.state.p[t].n_dev() {
                let weights: [f64; 5] = std::array::from_fn(|d| left[d] * HELD[d]);
                let total: f64 = weights.iter().sum();
                if total <= 0.0 {
                    return s;
                }
                let mut u = rng.f64() * total;
                let mut card = (0..5).rev().find(|&d| weights[d] > 0.0).unwrap();
                for (d, w) in weights.iter().enumerate() {
                    if u < *w {
                        card = d;
                        break;
                    }
                    u -= w;
                }
                hands[t][card] += 1;
                left[card] -= 1.0;
            }
            // Nobody has won already.
            if s.public_vp(t) < s.rules.vp_to_win && s.public_vp(t) + hands[t][VPCARD] >= s.rules.vp_to_win {
                continue 'deal;
            }
        }
        let mut deck: Vec<u8> = (0..5).flat_map(|d| std::iter::repeat_n(d as u8, left[d] as usize)).collect();
        if deck.len() != s.deck_len as usize {
            return s;
        }
        rng.shuffle(&mut deck);
        for t in others() {
            s.p[t].dev = hands[t];
            s.p[t].dev_new = [0; 5];
        }
        s.deck[..deck.len()].copy_from_slice(&deck);
        return s;
    }
    s
}

/// A game that goes on from what a seat sees, with the hidden cards dealt by `seed`.
///
/// The seat does not know what the others expect. So they expect of each other what the seat
/// does, and of the seat itself what its buildings earn.
pub fn deal_game(obs: &Observation, seed: u64) -> Game {
    let (s, me) = (deal_world(obs, seed), obs.me as usize);
    let mut game = Game::from_state(s, seed);
    let mine = production_prior(&s, &[(me, s.p[me].n_res())], None)[me];
    for (o, expected) in game.ledger.e.iter_mut().enumerate().take(s.n as usize) {
        *expected = obs.belief;
        if o != me {
            expected[me] = mine;
        }
    }
    game.ledger.reconcile(&s);
    game.ledger.e[me] = obs.belief;
    game.reseed(seed);
    game
}
