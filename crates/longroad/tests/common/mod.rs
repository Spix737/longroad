//! What several tests need.

use longroad::game::*;

/// Plays random moves, builds and offers more often than others, until the game is over or `see`
/// says stop. `see` gets the game before each move and the move.
pub fn random_game(seed: u64, setup: &Setup, mut see: impl FnMut(&Game, &Action) -> bool) -> Game {
    let mut game = Game::new(seed, setup);
    let mut rng = Rng::derive(seed, 0xF022);
    let mut legal = Vec::new();
    while !game.state.is_over() {
        let s = &game.state;
        s.choices(&mut legal);
        let builds: Vec<Action> = legal
            .iter()
            .copied()
            .filter(|a| {
                matches!(a, Action::BuildCity(_) | Action::BuildSettlement(_) | Action::BuyDev | Action::BuildRoad(_))
            })
            .collect();
        let from = if !builds.is_empty() && rng.f64() < 0.85 { &builds } else { &legal };
        let mut a = from[rng.below(from.len() as u32) as usize];
        // Offers of several cards are not among the choices.
        let mut o = Offer::default();
        o.give[rng.below(5) as usize] = 1 + rng.below(2) as u8;
        o.get[rng.below(5) as usize] = 1 + rng.below(3) as u8;
        if rng.f64() < 0.1 && s.offer_ok(&o) {
            a = Action::Propose(o);
        }
        if !see(&game, &a) {
            break;
        }
        game.apply(a);
    }
    game
}
