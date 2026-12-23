//! Games of five and six seats, and team games, on the kernel sources' host build: the
//! engine's own tests of them (`tests/six_players.rs`, `tests/teams.rs`) played again, every
//! move and winner check of theirs made on the block too; and the batch outputs with rows for
//! five and six seats.

#![allow(clippy::duplicate_mod)] // each of the two has its `common`

#[path = "../../tests/six_players.rs"]
mod six_players;
#[path = "../../tests/teams.rs"]
mod teams;

use engine_fast::menu::{self, Cand};
use engine_fast::reset::{reset, reset_match, Config, Match};
use engine_fast::state::Game;
use engine_fast::tables::Tables;
use engine_fast::view::{self, View};
use engine_fast::{queries, turns};
use engine_fast_batch::outputs::{progression_len, progression_row, scoreboard_row};
use engine_fast_batch::{as_move, sort_key, Batch, Move};
use engine_fast_gpu::menu::twin_menu;
use engine_fast_gpu::outputs::{
    twin_progression_of, twin_scoreboard_of, twin_teams, twin_winner, TeamRow,
};
use engine_fast_gpu::step::twin_advance;
use engine_fast_gpu::tables::DeviceTables;
use engine_fast_gpu::{state as device, view as device_view};
use std::cell::Cell;

const CATALOG: &str = include_str!("../../rules/rules-124.json");
const ENDED: i64 = 4;

thread_local! {
    static FLAT: DeviceTables =
        DeviceTables::new(&Tables::compile(CATALOG).unwrap()).unwrap();
    /// moves and winner checks compared, and the games of theirs that ended
    static SEEN: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
}

/// The block of `before` after the same move is the block of `after`; so are its legal moves
/// (a sample of them: they are dear), its winner check, and who has won.
fn played(before: &Game, t: &Tables, c: &Cand, after: &Game) {
    FLAT.with(|flat| {
        let mut block = device::to_device(before).unwrap();
        twin_advance(&mut block, flat, &c.action).unwrap_or_else(|e| panic!("{c:?}: {e:?}"));
        let want = device::canonical(after).unwrap();
        let got = device::from_device(&block, before).unwrap();
        let mut got = device::canonical(&got).unwrap();
        // what no rule reads is not in the block
        got.side = want.side.clone();
        got.memory = want.memory.clone();
        assert!(got == want, "{c:?}: the states differ");
        let (n, checks, ended) = SEEN.get();
        SEEN.set((n + 1, checks, ended));
        if after.current_state == ENDED {
            told(&block, after);
            SEEN.set((n + 1, checks, ended + 1));
            return;
        }
        ranked(after, t, turns::winner(&mut after.clone()).unwrap());
        assert_eq!(twin_teams(&block, 1, 0).winning_team, -1);
        if n.is_multiple_of(8) {
            let width = after.width;
            let mut rows: Vec<Move> = (menu::menu(after, t).unwrap().iter())
                .map(|c| as_move(width, c))
                .collect();
            rows.sort_unstable_by_key(sort_key);
            assert_eq!(
                twin_menu(&block, flat).unwrap(),
                rows,
                "{c:?}: the lists differ"
            );
        }
    });
}

fn ranked(g: &Game, _: &Tables, found: (i32, bool)) {
    FLAT.with(|flat| {
        let block = device::to_device(g).unwrap();
        assert_eq!(twin_winner(&block, flat).unwrap(), found);
    });
    let (n, checks, ended) = SEEN.get();
    SEEN.set((n, checks + 1, ended));
}

/// The team row of an ended game: what the CPU batch says of it.
fn told(block: &device::Block, g: &Game) -> TeamRow {
    let mut cpu = Batch::with_seats(CATALOG, 1, 1, 6).unwrap();
    cpu.load_game(0, g.clone()).unwrap();
    let row = twin_teams(block, 2, queries::winner(g).unwrap().unwrap());
    assert_eq!(u8::try_from(row.winning_team).ok(), cpu.winning_team(0));
    assert_eq!(row.seats(), cpu.winning_seats(0));
    assert_eq!(row.teams(), cpu.team_ids(0));
    row
}

macro_rules! again {
    ($($module:ident :: $test:ident),* $(,)?) => {$(
        #[test]
        fn $test() {
            $module::common::WATCH.set(Some($module::common::Watch { played, ranked }));
            $module::$test();
            let (moves, checks, ended) = SEEN.get();
            println!("{moves} moves, {checks} winner checks, {ended} games to the end");
            assert!(moves + checks > 0, "nothing was compared");
        }
    )*};
}

mod on_the_block {
    use super::*;
    again!(
        six_players::five_and_six_seats_play_on,
        six_players::one_seat_eliminates_all_the_others,
        six_players::six_eliminated_seats_rank_by_the_latest,
        six_players::every_pair_of_six_seats_makes_peace,
        teams::two_against_two_ends_with_the_last_enemy,
        teams::three_teams_of_two_play_until_one_is_left,
        teams::a_fallen_teammate_does_not_win,
        teams::a_team_wins_might_with_the_capitals_between_its_seats,
        teams::a_team_of_three_needs_all_six_capitals,
        teams::teammates_make_peace_by_treaty,
        teams::teams_change_nothing_but_the_winner,
        teams::without_teams_two_survivors_play_on,
        teams::a_turn_limit_goes_to_the_first_in_the_ranking,
    );
}

fn config(seats: usize, size: i32) -> Config {
    Config {
        rules: 124,
        seed: 12,
        size,
        map: 2,
        mode: 4,
        tribes: [2, 9, 6, 16, 7, 4][..seats].to_vec(),
        action_limit: 10_000,
    }
}

/// The view, the progression row and the scoreboard of every seat, in batches with room for
/// as many seats as there are and for more; with too few rows the scoreboard refuses alike.
#[test]
fn the_outputs_have_a_row_for_every_seat() {
    let t = Tables::compile(CATALOG).unwrap();
    let flat = DeviceTables::new(&t).unwrap();
    for (seats, size) in [(2, 11), (4, 14), (5, 14), (6, 16)] {
        let mut g = reset(&config(seats, size), CATALOG, &t).unwrap();
        six_players::common::meet_all(&mut g, &t);
        let block = device::to_device(&g).unwrap();
        for viewer in 1..=seats as i32 {
            let mut v = View::default();
            view::write(&g, &t, viewer, &mut v).unwrap();
            assert!(
                device_view::twin(&block, &flat, viewer).unwrap() == v,
                "seat {viewer}"
            );
            for room in 4..=6 {
                let mut want = vec![0; progression_len(room)];
                let cpu = progression_row(&g, &v, &mut want).map(|()| want);
                assert_eq!(cpu.is_ok(), seats <= room);
                // (the kernel cuts a list longer than its rows, as in the view's exports; no
                // batch holds a game that has one)
                if let Ok(want) = cpu {
                    let ours = twin_progression_of(&block, &flat, viewer, room).unwrap();
                    assert_eq!(ours, want, "{seats} seats, room for {room}");
                }
                let mut want = vec![0; 2 * room];
                let cpu = scoreboard_row(&g, viewer, &mut want).map(|()| want);
                assert_eq!(twin_scoreboard_of(&block, &flat, viewer, room), cpu);
                assert_eq!(cpu.is_ok(), seats <= room);
            }
        }
    }
}

/// The teams are in the block, and a block of other teams is not this game's.
#[test]
fn the_block_holds_the_teams() {
    let t = Tables::compile(CATALOG).unwrap();
    let on = |teams: Option<Vec<i32>>| {
        let config = config(4, 14);
        reset_match(&Match { config, teams }, CATALOG, &t).unwrap()
    };
    let (plain, two) = (on(None), on(Some(vec![1, 0, 0, 1])));
    let block = device::to_device(&two).unwrap();
    assert_eq!(block.team_id[..5], [1, 0, 0, 1, 4]);
    assert_eq!(
        device::to_device(&plain).unwrap().team_id[..5],
        [0, 1, 2, 3, 4]
    );
    assert_eq!(twin_teams(&block, 1, 0).team_ids, [1, 0, 0, 1, -1, -1]);
    for no_game in [0, 4, 5] {
        assert_eq!(twin_teams(&block, no_game, 1), TeamRow::EMPTY);
    }
    assert!(device::from_device(&block, &two).is_ok());
    let e = device::from_device(&block, &plain).unwrap_err();
    assert_eq!(e, "the block's teams are not the template's");
}
