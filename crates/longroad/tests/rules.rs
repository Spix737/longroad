//! The rules, one test for each. docs/rules.md tells them in words.

use longroad::game::*;

fn start(n: u8, rules: Rules) -> State {
    State::new(1, BoardKind::Standard, n, rules)
}

fn legal(s: &State) -> Vec<Action> {
    let mut out = Vec::new();
    s.legal(&mut out);
    out
}

/// Plays the setup with the first legal moves.
fn after_setup(n: u8, rules: Rules) -> State {
    let mut s = start(n, rules);
    while matches!(s.phase, Phase::SetupSettlement | Phase::SetupRoad) {
        s.apply(legal(&s)[0]);
    }
    s
}

/// The same after a roll that gives nobody anything, with empty hands.
fn in_a_turn(n: u8, rules: Rules) -> State {
    let mut s = after_setup(n, rules);
    s.robber = s.board.desert;
    (0..n as usize).for_each(|i| hand(&mut s, i, [0; 5]));
    let quiet = (2..=12)
        .find(|&x| {
            x != 7 && s.board.num_hexes[x as usize].iter().all(|&h| h == NONE || corners(&s, h as usize).is_empty())
        })
        .expect("some number pays nobody");
    s.apply_forced(Action::Roll, quiet);
    assert_eq!(s.phase, Phase::Main);
    s
}

/// Owners of the buildings around a hex.
fn corners(s: &State, h: usize) -> Vec<u8> {
    topo().hex_vertices[h].iter().map(|&v| s.vowner[v as usize]).filter(|&o| o != NONE).collect()
}

/// Gives a player exactly these cards. The bank has the rest.
fn hand(s: &mut State, i: usize, cards: [u8; 5]) {
    for (r, &want) in cards.iter().enumerate() {
        s.bank[r] = s.bank[r] + s.p[i].res[r] - want;
        s.p[i].res[r] = want;
    }
    s.check_invariants().unwrap();
}

/// Gives a player a development card out of the deck, bought in an earlier turn.
fn give_dev(s: &mut State, i: usize, card: usize) {
    let at = (0..s.deck_len as usize).find(|&k| s.deck[k] as usize == card).expect("there is one left");
    let last = s.deck_len as usize - 1;
    s.deck.swap(at, last);
    s.deck_len -= 1;
    s.p[i].dev[card] += 1;
}

/// Corners in a row, each next to the one before.
fn path(length: usize) -> Vec<usize> {
    let t = topo();
    let mut path = vec![0];
    while path.len() < length {
        let v = *path.last().unwrap();
        let next = (0..t.vertex_deg[v] as usize)
            .map(|k| t.vertex_vertices[v][k] as usize)
            .find(|w| !path.contains(w))
            .unwrap();
        path.push(next);
    }
    path
}

/// An empty board with roads for `seat` along a path.
fn with_roads(s: &mut State, seat: u8, along: &[usize]) {
    for w in along.windows(2) {
        s.eowner[topo().edge_between(w[0], w[1]).unwrap()] = seat;
        s.p[seat as usize].roads_left -= 1;
    }
    s.p[seat as usize].road_len = s.longest_road(seat);
}

#[test]
fn the_setup_goes_around_the_table_and_back() {
    let mut s = start(4, Rules::CLASSIC);
    let mut order = Vec::new();
    while s.phase == Phase::SetupSettlement {
        order.push(s.cur);
        let v = legal(&s)[5];
        let Action::BuildSettlement(at) = v else { panic!("{v:?}") };
        s.apply(v);
        let roads = legal(&s);
        assert!(
            roads.iter().all(|a| matches!(a, Action::BuildRoad(e) if topo().edge_vertices[*e as usize].contains(&at))),
            "a road starts at the settlement just built"
        );
        s.apply(roads[0]);
    }
    assert_eq!(order, [0, 1, 2, 3, 3, 2, 1, 0]);
    assert_eq!((s.phase, s.cur), (Phase::PreRoll, 0));
}

#[test]
fn the_second_settlement_pays_a_card_for_each_hex() {
    let mut s = start(2, Rules::CLASSIC);
    let mut placed = [Vec::new(), Vec::new()];
    while s.phase == Phase::SetupSettlement {
        let (me, a) = (s.cur as usize, legal(&s)[7]);
        let Action::BuildSettlement(v) = a else { panic!() };
        placed[me].push(v as usize);
        s.apply(a);
        s.apply(legal(&s)[0]);
    }
    for me in 0..2 {
        let mut want = [0u8; 5];
        for &h in
            topo().vertex_hexes[placed[me][1]].iter().filter(|&&h| h != NONE && s.board.hex_res[h as usize] != DESERT)
        {
            want[s.board.hex_res[h as usize] as usize] += 1;
        }
        assert_eq!(s.p[me].res, want);
    }
}

#[test]
fn settlements_keep_their_distance() {
    let mut s = start(2, Rules::CLASSIC);
    s.apply(Action::BuildSettlement(20));
    s.apply(legal(&s)[0]);
    let spots = legal(&s);
    assert!(!spots.contains(&Action::BuildSettlement(20)));
    let next = topo().vertex_vertices[20];
    assert!(next.iter().filter(|&&v| v != NONE).all(|&v| !spots.contains(&Action::BuildSettlement(v))));
    assert_eq!(spots.len(), N_VERT - 1 - topo().vertex_deg[20] as usize);
}

#[test]
fn building_costs_cards_and_pieces() {
    let mut s = in_a_turn(4, Rules::CLASSIC);
    assert_eq!(legal(&s), [Action::EndTurn], "without cards there is nothing to do");
    hand(&mut s, 0, [1, 1, 0, 0, 0]);
    let roads: Vec<Action> = legal(&s).into_iter().filter(|a| matches!(a, Action::BuildRoad(_))).collect();
    s.apply(roads[0]);
    assert_eq!((s.p[0].n_res(), s.p[0].roads_left), (0, 12));

    hand(&mut s, 0, [0, 0, 0, 2, 3]);
    let city = legal(&s).into_iter().find(|a| matches!(a, Action::BuildCity(_))).unwrap();
    s.apply(city);
    assert_eq!(
        (s.p[0].n_res(), s.p[0].cities_left, s.p[0].settles_left),
        (0, 3, 4),
        "the settlement goes back to its owner"
    );
    assert_eq!(s.public_vp(0), 3);

    // Two roads on, a settlement may stand.
    let mut spots = Vec::new();
    while spots.is_empty() {
        hand(&mut s, 0, [1, 1, 0, 0, 0]);
        let road = legal(&s).into_iter().find(|a| matches!(a, Action::BuildRoad(_))).unwrap();
        s.apply(road);
        s.settlement_spots(0, &mut spots);
    }
    hand(&mut s, 0, [1, 1, 1, 1, 0]);
    s.apply(Action::BuildSettlement(spots[0]));
    assert_eq!((s.p[0].n_res(), s.public_vp(0)), (0, 4));

    hand(&mut s, 0, [0, 0, 1, 1, 1]);
    s.apply(Action::BuyDev);
    assert_eq!((s.p[0].n_res(), s.p[0].n_dev(), s.deck_len), (0, 1, 24));
    s.check_invariants().unwrap();
}

#[test]
fn a_roll_pays_one_card_a_settlement_and_two_a_city() {
    let mut s = after_setup(2, Rules::CLASSIC);
    let h = (0..N_HEX)
        .find(|&h| h != s.robber as usize && s.board.hex_res[h] != DESERT && !corners(&s, h).is_empty())
        .unwrap();
    let (r, number) = (s.board.hex_res[h] as usize, s.board.hex_num[h]);
    let v = topo().hex_vertices[h].iter().map(|&v| v as usize).find(|&v| s.vowner[v] != NONE).unwrap();
    let owner = s.vowner[v] as usize;
    let gain = |s: &State| {
        let mut after = *s;
        after.apply_forced(Action::Roll, number);
        after.check_invariants().unwrap();
        after.p[owner].res[r] - s.p[owner].res[r]
    };
    let one = gain(&s);
    assert!(one >= 1);
    let mut city = s;
    (city.vlevel[v], city.p[owner].cities_left, city.p[owner].settles_left) = (2, 3, 4);
    assert_eq!(gain(&city), one + 1);
    s.robber = h as u8;
    assert!(gain(&s) < one, "nothing comes from under the robber");
}

#[test]
fn a_short_bank_pays_a_player_alone_in_the_claim_and_else_nobody() {
    for (others, want) in [(false, (2, 0)), (true, (0, 2))] {
        let mut s = after_setup(2, Rules::CLASSIC);
        // The only hex of its number, with nobody around it.
        let h = (0..N_HEX)
            .find(|&h| {
                h != s.robber as usize
                    && s.board.hex_res[h] != DESERT
                    && s.board.num_hexes[s.board.hex_num[h] as usize].iter().filter(|&&x| x != NONE).count() == 1
            })
            .unwrap();
        let (r, vs) = (s.board.hex_res[h] as usize, topo().hex_vertices[h].map(|v| v as usize));
        vs.iter().for_each(|&v| (s.vowner[v], s.vlevel[v]) = (NONE, 0));
        // Seat 0 is owed three cards, and the bank has two.
        (s.vowner[vs[0]], s.vlevel[vs[0]]) = (0, 2);
        (s.vowner[vs[2]], s.vlevel[vs[2]]) = (0, 1);
        if others {
            (s.vowner[vs[4]], s.vlevel[vs[4]]) = (1, 1);
        }
        s.bank[r] = 2;
        let before = s.p[0].res[r];
        s.apply_forced(Action::Roll, s.board.hex_num[h]);
        assert_eq!((s.p[0].res[r] - before, s.bank[r]), want);
    }
}

#[test]
fn a_seven_halves_large_hands() {
    for (rules, cards, discards) in [
        (Rules::CLASSIC, 7, 0),
        (Rules::CLASSIC, 8, 4),
        (Rules::CLASSIC, 11, 5),
        (Rules::DUEL, 9, 0),
        (Rules::DUEL, 10, 5),
    ] {
        let mut s = after_setup(2, rules);
        hand(&mut s, 0, [0; 5]);
        hand(&mut s, 1, [cards, 0, 0, 0, 0]);
        s.apply_forced(Action::Roll, 7);
        assert_eq!(s.discard, [0, discards, 0, 0], "{cards} cards");
        assert_eq!((s.phase, s.cur), if discards > 0 { (Phase::Discard, 1) } else { (Phase::MoveRobber, 0) });
        for _ in 0..discards {
            s.apply(Action::Discard(0));
        }
        assert_eq!((s.phase, s.cur, s.p[1].res[0]), (Phase::MoveRobber, 0, cards - discards));
    }
}

#[test]
fn players_discard_in_turn_order() {
    let mut s = after_setup(4, Rules::CLASSIC);
    (0..4).for_each(|i| hand(&mut s, i, [0; 5]));
    for (i, r) in [(0, 0), (2, 1), (3, 2)] {
        let mut cards = [0; 5];
        cards[r] = 8;
        hand(&mut s, i, cards);
    }
    s.apply_forced(Action::Roll, 7);
    let mut order = Vec::new();
    while s.phase == Phase::Discard {
        order.push(s.cur);
        s.apply(legal(&s)[0]);
    }
    order.dedup();
    assert_eq!(order, [0, 2, 3]);
    assert_eq!((s.phase, s.cur), (Phase::MoveRobber, 0));
}

#[test]
fn the_robber_moves_and_steals_a_card() {
    let mut s = after_setup(2, Rules::CLASSIC);
    hand(&mut s, 0, [0; 5]);
    hand(&mut s, 1, [0, 0, 3, 0, 0]);
    s.apply_forced(Action::Roll, 7);
    let moves = legal(&s);
    assert!(moves.iter().all(|a| !matches!(a, Action::MoveRobber(h, _) if *h == s.robber)), "it has to move");
    let a = *moves.iter().find(|a| matches!(a, Action::MoveRobber(_, 1))).unwrap();
    let Action::MoveRobber(h, _) = a else { unreachable!() };
    assert!(corners(&s, h as usize).contains(&1), "only who lives there can be robbed");
    assert!(!moves.contains(&Action::MoveRobber(h, NONE)), "and somebody must be");
    let out = s.apply(a);
    assert_eq!((out.stolen, s.robber), (SHEEP as u8, h));
    assert_eq!((s.p[0].res[SHEEP], s.p[1].res[SHEEP]), (1, 2));
}

#[test]
fn the_friendly_robber_spares_the_poor() {
    let mut s = after_setup(2, Rules::DUEL);
    s.phase = Phase::MoveRobber;
    let kind = legal(&s);
    // After the setup everybody has two points.
    assert!(
        !kind.is_empty()
            && kind.iter().all(|a| matches!(a, Action::MoveRobber(h, NONE) if corners(&s, *h as usize).is_empty()))
    );
    s.rules.friendly_vp = 0;
    assert!(legal(&s).len() > kind.len());
    // With nowhere else to go, it goes anywhere.
    s.rules.friendly_vp = 20;
    for h in 0..N_HEX {
        let v = topo().hex_vertices[h][0] as usize;
        s.vowner[v] = 1;
    }
    assert_eq!(
        legal(&s)
            .iter()
            .filter_map(|a| if let Action::MoveRobber(h, _) = a { Some(*h) } else { None })
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        N_HEX - 1
    );
}

#[test]
fn development_cards_wait_a_turn_and_come_one_a_turn() {
    let mut s = in_a_turn(2, Rules::CLASSIC);
    hand(&mut s, 0, [0, 0, 1, 1, 1]);
    s.apply_forced(Action::BuyDev, KNIGHT as u8);
    assert!(!legal(&s).contains(&Action::PlayKnight), "not in the turn it was bought");
    give_dev(&mut s, 0, KNIGHT);
    give_dev(&mut s, 0, MONO);
    assert!(legal(&s).contains(&Action::PlayKnight), "an old one can be played");
    s.apply(Action::PlayKnight);
    s.apply(legal(&s)[0]);
    assert!(!legal(&s).contains(&Action::PlayMonopoly(0)), "but only one a turn");
    s.apply(Action::EndTurn);
    s.apply_forced(Action::Roll, 12);
    s.apply(Action::EndTurn);
    assert_eq!((s.phase, s.cur), (Phase::PreRoll, 0));
    assert!(
        legal(&s).contains(&Action::PlayKnight) && legal(&s).contains(&Action::PlayMonopoly(0)),
        "also before the roll"
    );
    s.apply(Action::PlayKnight);
    s.apply(legal(&s)[0]);
    assert_eq!(s.phase, Phase::PreRoll, "the roll is still to come");
}

#[test]
fn three_knights_make_the_largest_army() {
    let mut s = in_a_turn(2, Rules::CLASSIC);
    s.p[1].played[KNIGHT] = 2;
    s.p[0].played[KNIGHT] = 2;
    give_dev(&mut s, 0, KNIGHT);
    s.apply(Action::PlayKnight);
    assert_eq!((s.la_owner, s.public_vp(0)), (0, 4));
    // Three are not more than three.
    s.apply(legal(&s)[0]);
    s.apply(Action::EndTurn);
    for want in [0, 1] {
        give_dev(&mut s, 1, KNIGHT);
        s.dev_played = false;
        s.apply(Action::PlayKnight);
        s.apply(legal(&s)[0]);
        assert_eq!(s.la_owner, want);
    }
}

#[test]
fn road_building_places_two_free_roads() {
    let mut s = in_a_turn(2, Rules::CLASSIC);
    give_dev(&mut s, 0, ROADB);
    s.apply(Action::PlayRoadBuilding);
    for _ in 0..2 {
        assert_eq!(s.phase, Phase::RoadBuilding);
        s.apply(legal(&s)[0]);
    }
    assert_eq!((s.phase, s.p[0].roads_left), (Phase::Main, 11));
    // With one road left there is one free road.
    let mut s = in_a_turn(2, Rules::CLASSIC);
    give_dev(&mut s, 0, ROADB);
    s.p[0].roads_left = 1;
    s.apply(Action::PlayRoadBuilding);
    s.apply(legal(&s)[0]);
    assert_eq!(s.phase, Phase::Main);
}

#[test]
fn year_of_plenty_and_monopoly() {
    let mut s = in_a_turn(3, Rules::CLASSIC);
    give_dev(&mut s, 0, YOP);
    s.apply(Action::PlayYearOfPlenty(ORE as u8, ORE as u8));
    assert_eq!(s.p[0].res, [0, 0, 0, 0, 2]);

    hand(&mut s, 1, [3, 0, 0, 1, 0]);
    hand(&mut s, 2, [2, 0, 0, 0, 0]);
    give_dev(&mut s, 0, MONO);
    s.dev_played = false;
    s.apply(Action::PlayMonopoly(WOOD as u8));
    assert_eq!((s.p[0].res, s.p[1].res, s.p[2].res), ([5, 0, 0, 0, 2], [0, 0, 0, 1, 0], [0; 5]));
    s.check_invariants().unwrap();

    // A bank with a single card of one kind gives that one.
    give_dev(&mut s, 0, YOP);
    s.dev_played = false;
    s.bank = [0, 1, 0, 0, 0];
    let plenty: Vec<Action> = legal(&s).into_iter().filter(|a| matches!(a, Action::PlayYearOfPlenty(..))).collect();
    assert_eq!(plenty, [Action::PlayYearOfPlenty(BRICK as u8, NONE)]);
}

#[test]
fn five_roads_make_the_longest_road() {
    let line = path(12);
    let mut s = start(2, Rules::CLASSIC);
    s.phase = Phase::Main;
    with_roads(&mut s, 0, &line[..5]);
    let build = |s: &mut State, seat: u8, a: usize, b: usize| {
        (s.cur, s.turn_player) = (seat, seat);
        hand(s, seat as usize, [1, 1, 0, 0, 0]);
        s.apply(Action::BuildRoad(topo().edge_between(a, b).unwrap() as u8));
    };
    assert_eq!((s.longest_road(0), s.lr_owner), (4, NONE));
    build(&mut s, 0, line[4], line[5]);
    assert_eq!((s.longest_road(0), s.lr_owner, s.public_vp(0)), (5, 0, 2));

    // As long is not longer.
    with_roads(&mut s, 1, &line[6..11]);
    build(&mut s, 1, line[10], line[11]);
    assert_eq!((s.p[1].road_len, s.lr_owner), (5, 0));

    // A settlement in the middle cuts a road in two, and then the other one is the longest.
    (s.cur, s.turn_player) = (1, 1);
    hand(&mut s, 1, [1, 1, 1, 1, 0]);
    s.apply(Action::BuildSettlement(line[2] as u8));
    assert_eq!((s.longest_road(0), s.lr_owner, s.public_vp(1)), (3, 1, 3));
}

#[test]
fn nobody_holds_the_longest_road_when_several_are_left_with_the_same() {
    let line = path(24);
    let mut s = start(4, Rules::CLASSIC);
    s.phase = Phase::Main;
    with_roads(&mut s, 0, &line[..7]);
    with_roads(&mut s, 1, &line[7..13]);
    with_roads(&mut s, 2, &line[13..19]);
    s.lr_owner = 0;
    assert_eq!([0, 1, 2].map(|p| s.longest_road(p)), [6, 5, 5]);
    (s.cur, s.turn_player) = (3, 3);
    hand(&mut s, 3, [1, 1, 1, 1, 0]);
    s.apply(Action::BuildSettlement(line[3] as u8));
    assert_eq!(s.lr_owner, NONE);
}

#[test]
fn harbours_trade_at_their_rate() {
    let mut s = in_a_turn(2, Rules::CLASSIC);
    let ore_for_wood = Action::MaritimeTrade(ORE as u8, WOOD as u8);
    for (ports, rate) in [(0, 4), (1 << GENERIC_PORT, 3), (1 << ORE, 2), (1 << WHEAT, 4)] {
        s.p[0].ports = ports;
        hand(&mut s, 0, [0, 0, 0, 0, rate - 1]);
        assert!(!legal(&s).contains(&ore_for_wood));
        hand(&mut s, 0, [0, 0, 0, 0, rate]);
        let mut after = s;
        after.apply(ore_for_wood);
        assert_eq!(after.p[0].res, [1, 0, 0, 0, 0], "{rate} for one");
        s.bank[WOOD] = 0;
        assert!(!legal(&s).contains(&ore_for_wood), "the bank must have the card");
        s.bank[WOOD] = BANK_START;
    }
}

#[test]
fn offers_go_around_the_table() {
    let mut s = in_a_turn(4, Rules::CLASSIC);
    hand(&mut s, 0, [2, 0, 0, 0, 0]);
    hand(&mut s, 1, [0, 1, 0, 0, 0]);
    hand(&mut s, 3, [0, 1, 0, 0, 0]);
    let offer: Action = "offer 1wood for 1brick".parse().unwrap();
    assert!(s.is_legal(&offer));
    assert!(!s.is_legal(&"offer 3wood for 1brick".parse().unwrap()), "only cards in hand can be offered");
    assert!(!s.is_legal(&"offer 1wood for 2wood".parse().unwrap()), "not a resource for itself");
    s.apply(offer);
    for seat in 1..4 {
        assert_eq!((s.phase, s.cur), (Phase::TradeRespond, seat));
        assert_eq!(legal(&s).contains(&Action::Respond(true)), seat != 2, "seat 2 has no brick");
        s.apply(Action::Respond(seat != 2));
    }
    assert_eq!(legal(&s), [Action::Cancel, Action::Confirm(1), Action::Confirm(3)]);
    s.apply(Action::Confirm(3));
    assert_eq!((s.p[0].res, s.p[1].res, s.p[3].res), ([1, 1, 0, 0, 0], [0, 1, 0, 0, 0], [1, 0, 0, 0, 0]));

    // Nobody wants it: the turn goes on. The third offer is the last one of a turn.
    for left in [1, 0] {
        assert!(s.is_legal(&offer), "{left} left after this");
        s.apply(offer);
        (0..3).for_each(|_| _ = s.apply(Action::Respond(false)));
        assert_eq!((s.phase, s.cur), (Phase::Main, 0));
    }
    assert!(!s.is_legal(&offer));

    let mut duel = in_a_turn(2, Rules::DUEL);
    hand(&mut duel, 0, [2, 0, 0, 0, 0]);
    assert!(!duel.is_legal(&offer), "there are no offers in duels");
}

#[test]
fn a_player_wins_in_their_own_turn() {
    let mut s = in_a_turn(2, Rules::CLASSIC);
    // Seat 1 has ten points, three of them hidden, but it is not their turn.
    s.p[1].cities_left = 2;
    s.p[1].settles_left = 2;
    s.p[1].dev[VPCARD] = 3;
    assert_eq!((s.public_vp(1), s.actual_vp(1)), (7, 10));
    s.p[0].res = [1, 1, 0, 0, 0];
    let road = legal(&s).into_iter().find(|a| matches!(a, Action::BuildRoad(_))).unwrap();
    s.apply(road);
    assert!(!s.is_over());
    s.apply(Action::EndTurn);
    assert_eq!((s.is_over(), s.winner), (true, 1));
}

#[test]
fn a_game_without_end_is_a_draw() {
    let mut s = after_setup(2, Rules { max_turns: 3, ..Rules::CLASSIC });
    for turn in 1..=3 {
        s.apply_forced(Action::Roll, 2);
        s.apply(Action::EndTurn);
        assert_eq!(s.is_over(), turn == 3);
    }
    assert_eq!(s.winner, NONE);
}

fn new_deck() -> DiceDeck {
    DiceDeck { on: true, ..Default::default() }
}

#[test]
fn balanced_dice_have_nearly_the_odds_of_dice_and_fewer_repeats() {
    let (mut deck, mut rng, n) = (new_deck(), Rng::new(11), 200_000);
    let (mut count, mut repeats, mut last) = ([0; 13], 0, 0);
    for i in 0..n {
        let sum = deck.draw(&mut rng, i as u8 % 2, 2);
        count[sum as usize] += 1;
        repeats += (sum == last) as u32;
        last = sum;
        assert_eq!(deck.left.iter().sum::<u8>(), deck.n_left);
        assert!(deck.n_left >= 11, "with twelve cards left the deck is shuffled anew");
    }
    let share = |x: u32| x as f64 / n as f64;
    assert!((share(count[7]) - 6.0 / 36.0).abs() < 0.02);
    assert!((share(count[2]) - 1.0 / 36.0).abs() < 0.015);
    // Dice repeat the last sum in 11.3% of rolls.
    assert!(share(repeats) < 0.10);
}

#[test]
fn balanced_dice_spread_the_sevens() {
    let mut deck = new_deck();
    let scales = |d: &DiceDeck, want: [f64; 2]| {
        let got = [d.seven_scale(0, 2), d.seven_scale(1, 2)];
        assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-9), "{got:?} is not {want:?}");
    };
    scales(&deck, [1.0, 1.0]);
    // One seven, by seat 0: their next one is less likely, until the other rolls one.
    deck.record(7, 0);
    scales(&deck, [0.6, 1.4]);
    [5, 9, 8, 4, 10].iter().enumerate().for_each(|(k, &sum)| deck.record(sum, 1 - (k % 2) as u8));
    scales(&deck, [0.6, 1.4]);
    // All sevens by seat 0 so far: the next is not theirs.
    deck.record(7, 0);
    scales(&deck, [0.0, 2.0]);
}
