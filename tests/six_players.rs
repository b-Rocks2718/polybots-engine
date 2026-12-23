//! Games of five and six seats: map generation on every preset and size, play to the end, the
//! ranking of many eliminated seats and diplomacy among them.

mod common;

use common::*;
use engine_fast::menu;
use engine_fast::reset::{reset, Config};
use engine_fast::state::{Game, Xy, PEACE};
use engine_fast::tables::Tables;
use engine_fast::view::{self, View};
use engine_fast::{queries, turns};

const CATALOG: &str = include_str!("../rules/rules-124.json");
/// the special tribes among them
const TRIBES: [i32; 6] = [2, 9, 12, 16, 7, 17];

fn config(seats: usize, size: i32, map: i32, mode: i32, seed: i32) -> Config {
    Config {
        rules: 124,
        seed,
        size,
        map,
        mode,
        tribes: TRIBES[..seats].to_vec(),
        action_limit: 10_000,
    }
}

fn distance(a: Xy, b: Xy) -> i32 {
    (a.x - b.x).abs().max((a.y - b.y).abs())
}

#[test]
fn maps_of_five_and_six_seats_are_complete() {
    let t = Tables::compile(CATALOG).unwrap();
    let mut made = 0;
    for seats in [5, 6] {
        for size in 11..=30 {
            for map in 1..=6 {
                for seed in 0..(if size < 16 { 6 } else { 1 }) {
                    let at = format!("{seats} seats, side {size}, map {map}, seed {seed}");
                    let g = reset(&config(seats, size, map, 4, seed), CATALOG, &t)
                        .unwrap_or_else(|e| panic!("{at}: {e}"));
                    assert_eq!(g.players.len(), seats + 1, "{at}");
                    let starts: Vec<Xy> = g.players[..seats].iter().map(|p| p.start_tile).collect();
                    for (k, &c) in starts.iter().enumerate() {
                        let x = g
                            .tile(c)
                            .unwrap_or_else(|| panic!("{at}: a start off the board"));
                        let id = k as i32 + 1;
                        assert_eq!((x.owner, x.capital_of), (id, id), "{at}");
                        assert!(x.unit.is_some(), "{at}: no starting unit");
                        for &d in &starts[..k] {
                            assert!(distance(c, d) >= 2, "{at}: capitals {c:?} and {d:?}");
                        }
                    }
                    made += 1;
                }
            }
        }
    }
    eprintln!("{made} maps");
}

const DOMINATION: i32 = 2;
const MIGHT: i32 = 4;

/// Random legal play to the decision limit or the end: every position has a view, a menu and a
/// scoreboard of every seat, and an exported state comes back the same.
#[test]
fn five_and_six_seats_play_on() {
    let t = Tables::compile(CATALOG).unwrap();
    let mut random = 1u64;
    let mut next = |n: usize| {
        random = random
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (random >> 33) as usize % n
    };
    for (seats, size, mode) in [
        (5, 11, 4),
        (6, 11, 3),
        (6, 14, 4),
        (5, 16, 1),
        (6, 16, 2),
        (6, 30, 4),
    ] {
        let mut g = reset(&config(seats, size, 2, mode, 9), CATALOG, &t).unwrap();
        let mut moved = [false; 7];
        for k in 0..900 {
            if g.current_state == ENDED {
                break;
            }
            let id = mover(&g);
            moved[id as usize] = true;
            let mut v = View::default();
            view::write(&g, &t, id, &mut v).unwrap();
            let rows = menu::menu(&g, &t).unwrap();
            let c = rows[next(rows.len())].clone();
            play(&mut g, &t, &c);
            if k % 150 == 0 {
                let mut rows = Vec::new();
                queries::scoreboard(&g, id, &mut rows).unwrap();
                assert_eq!(rows.len(), seats);
                let state = g.export();
                assert_eq!(Game::import(&state).unwrap().export(), state);
            }
        }
        assert_eq!(
            moved.iter().filter(|m| **m).count(),
            seats,
            "{seats} seats, side {size}"
        );
    }
}

/// Five and six seats eliminated one after another by one of them, down to the last: four and
/// five eliminated players are ranked, and the conqueror wins.
#[test]
fn one_seat_eliminates_all_the_others() {
    let t = Tables::compile(CATALOG).unwrap();
    for seats in [5, 6] {
        for mode in [DOMINATION, MIGHT] {
            for victor in [1, seats as i32] {
                let mut g = reset(&config(seats, 16, 2, mode, 3), CATALOG, &t).unwrap();
                let victims: Vec<i32> = (1..=seats as i32).filter(|&p| p != victor).collect();
                for (k, &victim) in victims.iter().enumerate() {
                    assert_ne!(g.current_state, menu::FINAL_TURN, "ended with rivals alive");
                    take_capital(&mut g, &t, victor, victim);
                    let out = g.players.iter().filter(|p| p.wiped_at_command >= 0).count();
                    assert_eq!(out, k + 1);
                }
                assert_eq!(
                    settle(&mut g, &t),
                    Some(victor),
                    "{seats} seats, mode {mode}"
                );
            }
        }
    }
}

/// The ranking itself with every seat of six eliminated: the last to go ranks first, whatever
/// the order, a resignation counting from when it was made.
#[test]
fn six_eliminated_seats_rank_by_the_latest() {
    let t = Tables::compile(CATALOG).unwrap();
    let start = reset(&config(6, 16, 2, MIGHT, 3), CATALOG, &t).unwrap();
    for shift in 0..6 {
        let mut g = start.clone();
        for k in 0..6 {
            // 10 .. 60 in an order that is neither rising nor falling
            g.players[k].wiped_at_command = [30, 10, 50, 20, 60, 40][(k + shift) % 6];
        }
        let last = (0..6).find(|k| (k + shift) % 6 == 4).unwrap();
        assert_eq!(turns::winner(&mut g).unwrap().0, last as i32 + 1);
        let resigned = (last + 1) % 6;
        g.players[resigned].resigned_at_command = 70;
        assert_eq!(turns::winner(&mut g).unwrap().0, resigned as i32 + 1);
    }
}

/// Six seats that all know each other hold a relation with, and may have a request from, each
/// of the others; every pair can make peace.
#[test]
fn every_pair_of_six_seats_makes_peace() {
    let t = Tables::compile(CATALOG).unwrap();
    let mut g = reset(&config(6, 16, 2, MIGHT, 3), CATALOG, &t).unwrap();
    meet_all(&mut g, &t);
    for a in 1..=6 {
        turn_of(&mut g, &t, a);
        for b in a + 1..=6 {
            let ask = menu::menu(&g, &t).unwrap().into_iter();
            let mut ask = ask.filter(|c| c.action.kind == 27 && c.action.opponent == Some(b));
            play(&mut g, &t, &ask.next().expect("a peace treaty to offer"));
        }
        assert_eq!(g.player(a).unwrap().known_players.len(), 5);
        if a == 5 {
            // seat 6 has a request from each of the five others
            assert_eq!(g.player(6).unwrap().messages.len(), 5);
        }
        // (`turn_of` accepts what is pending)
    }
    turn_of(&mut g, &t, 1);
    for a in 1..=6 {
        for b in (1..=6).filter(|&b| b != a) {
            let r = g.player(a).unwrap().relation(b).unwrap();
            assert_eq!(r.state, PEACE, "{a} toward {b}");
        }
    }
    let state = g.export();
    assert_eq!(Game::import(&state).unwrap().export(), state);
}
