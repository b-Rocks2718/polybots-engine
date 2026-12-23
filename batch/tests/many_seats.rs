//! Batches with room for more than four seats, and team games in a batch.

#[path = "../../tests/common/mod.rs"]
mod common;

use common::*;
use engine_fast::from_view::Fill;
use engine_fast::menu;
use engine_fast::reset::{reset_match, Config, Match};
use engine_fast::state::Game;
use engine_fast::tables::Tables;
use engine_fast_batch::outputs::{progression_len, view_rows, PROGRESSION_LEN};
use engine_fast_batch::{table, Applied, Batch, Move, Status, SKIP};

const CATALOG: &str = include_str!("../../rules/rules-124.json");
const RESIGN: i32 = 35;

fn config(seats: usize, size: i32, seed: i32) -> Config {
    Config {
        rules: 124,
        seed,
        size,
        map: 2,
        mode: 4,
        tribes: [2, 9, 6, 16, 7, 4][..seats].to_vec(),
        action_limit: 1_000,
    }
}

fn on_teams(teams: &[i32]) -> Match {
    Match {
        config: config(teams.len(), 16, 4),
        teams: Some(teams.to_vec()),
    }
}

/// Games of two to six seats side by side: every output has rows for six, the action table
/// holds every row, and a shadow of the mover's view plays on.
#[test]
fn a_batch_with_room_for_six_plays_every_seat_count() {
    let mut b = Batch::with_seats(CATALOG, 6, 2, 6).unwrap();
    assert_eq!(b.max_seats(), 6);
    let games: Vec<(usize, Config)> = (2..=6).map(|n| (n - 2, config(n, 14, 7))).collect();
    b.reset(&games).unwrap();
    let mut random = 3u64;
    let (mut rows, mut mask) = (Vec::new(), Vec::new());
    for k in 0..500 {
        let mut choice = vec![SKIP; 6];
        for (slot, pick) in choice.iter_mut().enumerate().take(5) {
            assert_eq!(b.status(slot), Status::Playing, "{}", b.reason(slot));
            assert!(b.table(slot, &mut rows, &mut mask).unwrap());
            let f = engine_fast_batch::outputs::table_frame(b.game(slot).unwrap()).unwrap();
            table::check(b.moves(slot), &f, &mask).unwrap();
            let moves = b.moves(slot);
            random = random
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut at = (random >> 33) as usize % moves.len();
            if moves[at][0] == RESIGN {
                at = 0;
            }
            *pick = at as i32;
            if k % 100 != 0 {
                continue;
            }
            let seats = slot + 2;
            assert_eq!(b.team_ids(slot), (0..seats as u8).collect::<Vec<_>>());
            let scores = b.scoreboard(slot).unwrap().unwrap();
            assert_eq!(scores.len(), 12);
            assert_eq!(scores.chunks(2).filter(|r| r[0] > 0).count(), seats);
            let row = b.progression(slot).unwrap().unwrap();
            assert_eq!(row.len(), progression_len(6));
            let v = b.view(slot).unwrap();
            let mut players = vec![0; 24];
            let mut tiles = vec![0; v.tiles.len()];
            let mut tech = vec![0; b.tech_ids()];
            view_rows(v, &mut tiles, &mut [0; 3], &mut players, &mut tech).unwrap();
            b.load_view_of(5, slot, &Fill::default()).unwrap();
            assert_eq!(b.status(5), Status::Playing, "{}", b.reason(5));
            // (a bridge whose far bank is in the fog cannot be known from the view)
            let known = |slot| {
                let rows = b.moves(slot).iter().copied();
                rows.filter(|m| m[0] != 1 || m[3] != 48)
                    .collect::<Vec<Move>>()
            };
            assert_eq!(known(5), known(slot), "{seats} seats, decision {k}");
        }
        b.step(&choice, &mut [Applied::Skipped; 6]).unwrap();
    }
}

/// The default batch has room for four; a larger game is refused in its slot alone, whichever
/// way it comes.
#[test]
fn a_game_with_more_seats_than_room_is_refused() {
    let mut b = Batch::new(CATALOG, 3, 1).unwrap();
    assert_eq!((b.max_seats(), progression_len(4)), (4, PROGRESSION_LEN));
    b.reset(&[(0, config(5, 14, 1)), (1, config(4, 14, 1))])
        .unwrap();
    let why = "a game of 5 seats in a batch with room for 4 (max_seats)";
    assert_eq!((b.status(0), b.reason(0)), (Status::Refused, why));
    assert_eq!(b.status(1), Status::Playing);

    let mut five = Batch::with_seats(CATALOG, 1, 1, 5).unwrap();
    five.reset(&[(0, config(5, 14, 1))]).unwrap();
    b.load_state(2, &five.export_state(0).unwrap()).unwrap();
    assert_eq!((b.status(2), b.reason(2)), (Status::Refused, why));
    let snap = five.snapshot(0).unwrap();
    assert_eq!(b.restore(1, &snap).unwrap_err(), why);
    assert_eq!(b.status(1), Status::Playing);

    for seats in [0, 3, 7] {
        assert!(Batch::with_seats(CATALOG, 1, 1, seats).is_err());
    }
}

/// Load `g` and play its mover's capture, then EndMatch if that decides the game.
fn capture(b: &mut Batch, g: Game) {
    b.load_game(0, g).unwrap();
    for kind in [7, 22] {
        let Some(i) = b.moves(0).iter().position(|m| m[0] == kind) else {
            return;
        };
        b.step(&[i as i32], &mut [Applied::Skipped]).unwrap();
    }
}

/// A team's victory and its survivors, as the batch tells them; before the end, nobody's.
#[test]
fn a_team_victory_is_told() {
    let t = Tables::compile(CATALOG).unwrap();
    let mut b = Batch::with_seats(CATALOG, 1, 1, 6).unwrap();
    b.reset(&[(0, on_teams(&[2, 1, 2, 1, 2, 1]))]).unwrap();
    assert_eq!(b.team_ids(0), [2, 1, 2, 1, 2, 1]);
    assert_eq!((b.winning_team(0), b.winning_seats(0)), (None, vec![]));

    // seat 5 falls first; then 1 and 3 take the other team down
    let mut g = reset_match(&on_teams(&[2, 1, 2, 1, 2, 1]), CATALOG, &t).unwrap();
    take_capital(&mut g, &t, 2, 5);
    eliminate(&mut g, &t, 1, 2);
    eliminate(&mut g, &t, 3, 4);
    turn_of(&mut g, &t, 1);
    let at = capital(&g, 6);
    poise(&mut g, 1, at);
    capture(&mut b, g);
    assert_eq!(b.status(0), Status::Ended);
    assert!([1, 3].contains(&b.winner(0)));
    assert_eq!(
        (b.winning_team(0), b.winning_seats(0)),
        (Some(2), vec![1, 3])
    );

    // the state of the ended game says the same wherever it is loaded
    let state = b.export_state(0).unwrap();
    let mut other = Batch::with_seats(CATALOG, 1, 1, 6).unwrap();
    other.load_state(0, &state).unwrap();
    assert_eq!(other.winning_team(0), Some(2));
    assert_eq!(other.winning_seats(0), [1, 3]);
}

/// Without teams the winner is its own team and the only winning seat.
#[test]
fn a_lone_winner_is_its_own_team() {
    let t = Tables::compile(CATALOG).unwrap();
    let mut b = Batch::new(CATALOG, 1, 1).unwrap();
    let plain = Match::from(config(2, 14, 4));
    let mut g = reset_match(&plain, CATALOG, &t).unwrap();
    turn_of(&mut g, &t, 2);
    let at = capital(&g, 1);
    poise(&mut g, 2, at);
    capture(&mut b, g);
    assert_eq!((b.status(0), b.winner(0)), (Status::Ended, 2));
    assert_eq!((b.winning_team(0), b.winning_seats(0)), (Some(1), vec![2]));

    b.reset(&[(0, plain)]).unwrap();
    let resign = b.moves(0).iter().position(|m| m[0] == RESIGN).unwrap();
    let mover = b.view(0).unwrap().viewer;
    b.step(&[resign as i32], &mut [Applied::Skipped]).unwrap();
    assert_eq!(b.winner(0), 3 - i32::from(mover));
    assert_eq!(b.winning_seats(0), [b.winner(0)]);
}

/// A shadow of a team game's view is a game of the same teams.
#[test]
fn a_shadow_keeps_the_teams() {
    let mut b = Batch::new(CATALOG, 2, 1).unwrap();
    b.reset(&[(0, on_teams(&[0, 0, 1, 1]))]).unwrap();
    b.load_view_of(1, 0, &Fill::default()).unwrap();
    assert_eq!(b.status(1), Status::Playing, "{}", b.reason(1));
    assert_eq!(b.team_ids(1), [0, 0, 1, 1]);
    let fill = Fill {
        teams: Some(vec![0, 1, 0, 1]),
        ..Fill::default()
    };
    b.load_view_of(1, 0, &fill).unwrap();
    assert_eq!(b.team_ids(1), [0, 1, 0, 1]);
    // bad teams refuse the slot alone
    b.reset(&[(1, on_teams(&[0, 0, 0, 0]))]).unwrap();
    assert_eq!(b.status(1), Status::Refused);
    assert_eq!(b.reason(1), "every seat is on one team: a game needs two");
    assert_eq!(b.status(0), Status::Playing);
    assert_eq!(menu::STARTED, b.game(0).unwrap().current_state);
}
