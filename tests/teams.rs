//! Team games: the winner check alone knows of teams. A game goes on while two teams live, ends
//! at once with one left (its teammates all alive), and where capitals win, as soon as one team
//! holds them all between its seats.

mod common;

use common::*;
use engine_fast::menu;
use engine_fast::reset::{reset, reset_match, Config, Match};
use engine_fast::state::{check_teams, Game, PEACE};
use engine_fast::tables::Tables;
use engine_fast::turns;
use serde_json::json;

const CATALOG: &str = include_str!("../rules/rules-124.json");
const PERFECTION: i32 = 1;
const DOMINATION: i32 = 2;
const GLORY: i32 = 3;
const MIGHT: i32 = 4;

fn config(seats: usize, mode: i32) -> Config {
    Config {
        rules: 124,
        seed: 4,
        size: 16,
        map: 2,
        mode,
        tribes: [2, 9, 6, 16, 7, 4][..seats].to_vec(),
        action_limit: 10_000,
    }
}

fn game(teams: &[i32], mode: i32, t: &Tables) -> Game {
    let m = Match {
        config: config(teams.len(), mode),
        teams: Some(teams.to_vec()),
    };
    reset_match(&m, CATALOG, t).unwrap()
}

fn playing(g: &Game) {
    assert_eq!(g.current_state, menu::STARTED, "the game goes on");
}

/// Two against two, every mode: with one enemy gone the game goes on; with both gone it ends
/// at that capture, both victors alive.
#[test]
fn two_against_two_ends_with_the_last_enemy() {
    let t = Tables::compile(CATALOG).unwrap();
    for mode in [PERFECTION, DOMINATION, GLORY, MIGHT] {
        for teams in [[0, 0, 1, 1], [0, 1, 0, 1], [3, 1, 1, 3]] {
            let ours: Vec<i32> = (1..=4)
                .filter(|&p| teams[p as usize - 1] == teams[0])
                .collect();
            let theirs: Vec<i32> = (1..=4).filter(|p| !ours.contains(p)).collect();
            let mut g = game(&teams, mode, &t);
            assert!(g.teams_in_use());
            take_capital(&mut g, &t, ours[0], theirs[0]);
            playing(&g);
            take_capital(&mut g, &t, ours[1], theirs[1]);
            let winner = settle(&mut g, &t).unwrap_or_else(|| panic!("mode {mode} goes on"));
            assert!(
                ours.contains(&winner),
                "{teams:?} mode {mode}: {winner} won"
            );
            let team = g.team_of(winner).unwrap();
            assert_eq!(i32::from(team), teams[0]);
            assert_eq!(&g.living_of(team).unwrap()[..], &ours[..]);
        }
    }
}

/// Three teams of two: two teams left are a game still.
#[test]
fn three_teams_of_two_play_until_one_is_left() {
    let t = Tables::compile(CATALOG).unwrap();
    for mode in [DOMINATION, MIGHT] {
        let mut g = game(&[0, 0, 1, 1, 2, 2], mode, &t);
        for (actor, victim) in [(1, 3), (5, 4), (2, 5)] {
            eliminate(&mut g, &t, actor, victim);
            playing(&g);
        }
        // seat 6 alone is left of the third team, the second is gone
        assert!(g.living_of(1).unwrap().is_empty());
        eliminate(&mut g, &t, 1, 6);
        assert!([1, 2].contains(&settle(&mut g, &t).unwrap()));
        assert_eq!(&g.living_of(0).unwrap()[..], &[1, 2]);
    }
}

/// A winning team's fallen seat is not among its survivors, and cannot be the winner.
#[test]
fn a_fallen_teammate_does_not_win() {
    let t = Tables::compile(CATALOG).unwrap();
    let mut g = game(&[0, 0, 1, 1], DOMINATION, &t);
    take_capital(&mut g, &t, 3, 1);
    playing(&g);
    eliminate(&mut g, &t, 2, 3);
    eliminate(&mut g, &t, 2, 4);
    assert_eq!(settle(&mut g, &t), Some(2));
    assert_eq!(&g.living_of(0).unwrap()[..], &[2]);
}

/// Give `id` a second city, far from being its capital, so that losing the capital does not
/// eliminate it.
fn second_city(g: &mut Game, id: i32) {
    let from = g.index(capital(g, id)).unwrap();
    let city = g.tiles[from].improvement;
    let i = (0..g.tiles.len())
        .find(|&i| {
            let x = &g.tiles[i];
            x.owner == 0 && x.improvement.is_none() && x.unit.is_none()
        })
        .unwrap();
    let x = g.tile_mut(i);
    x.owner = id;
    x.ruling_city = x.coordinates;
    x.improvement = city;
    let k = g.players.iter().position(|p| p.action.id == id).unwrap();
    g.players[k].cities += 1;
}

/// Might, where capitals win: one team's seats hold all four capitals, two each, with both
/// enemies still alive elsewhere. In Domination the same position goes on; so does it in Might
/// without teams, where one seat has to hold them all.
#[test]
fn a_team_wins_might_with_the_capitals_between_its_seats() {
    let t = Tables::compile(CATALOG).unwrap();
    let play_out = |g: &mut Game| {
        second_city(g, 3);
        second_city(g, 4);
        take_capital(g, &t, 1, 3);
        playing(g);
        take_capital(g, &t, 2, 4);
        for id in [3, 4] {
            assert!(g.player(id).unwrap().wiped_at_command < 0);
            assert!(g.player(id).unwrap().cities > 0);
        }
    };
    let mut g = game(&[0, 0, 1, 1], MIGHT, &t);
    play_out(&mut g);
    assert!([1, 2].contains(&settle(&mut g, &t).expect("the team holds every capital")));
    assert_eq!(&g.living_of(0).unwrap()[..], &[1, 2]);
    assert_eq!(&g.living_of(1).unwrap()[..], &[3, 4]);

    let mut g = game(&[0, 0, 1, 1], DOMINATION, &t);
    play_out(&mut g);
    playing(&g);
    let mut g = reset(&config(4, MIGHT), CATALOG, &t).unwrap();
    play_out(&mut g);
    playing(&g);
}

/// Three teams of two in Might: all six capitals in one team's hands, its own two included; a
/// capital a third team still holds keeps the game going.
#[test]
fn a_team_of_three_needs_all_six_capitals() {
    let t = Tables::compile(CATALOG).unwrap();
    let mut g = game(&[0, 1, 2, 0, 1, 2], MIGHT, &t);
    for id in [2, 3, 5, 6] {
        second_city(&mut g, id);
    }
    // seat 5 of the second team takes seat 1's: the first team has to take it back as well
    take_capital(&mut g, &t, 5, 1);
    for (actor, victim) in [(4, 2), (4, 3), (4, 5), (4, 6)] {
        take_capital(&mut g, &t, actor, victim);
        playing(&g);
    }
    take_capital(&mut g, &t, 4, 1);
    assert_eq!(settle(&mut g, &t), Some(4));
}

/// Teams are no rule of diplomacy or combat: teammates start as neutrals who may attack each
/// other, and make peace by asking, as any two seats do.
#[test]
fn teammates_make_peace_by_treaty() {
    let t = Tables::compile(CATALOG).unwrap();
    let mut g = game(&[0, 0, 1, 1], MIGHT, &t);
    meet_all(&mut g, &t);
    turn_of(&mut g, &t, 1);
    let state = |g: &Game, a, b| g.player(a).unwrap().relation(b).map_or(0, |r| r.state);
    assert_ne!(state(&g, 1, 2), PEACE);
    let ask = (menu::menu(&g, &t).unwrap().into_iter())
        .find(|c| c.action.kind == 27 && c.action.opponent == Some(2));
    play(&mut g, &t, &ask.expect("a treaty to offer to the teammate"));
    assert_ne!(state(&g, 1, 2), PEACE, "asking is not peace");
    turn_of(&mut g, &t, 2); // accepts
    assert_eq!((state(&g, 1, 2), state(&g, 2, 1)), (PEACE, PEACE));
    // peace is no victory
    playing(&g);
    take_capital(&mut g, &t, 1, 3);
    playing(&g);
    take_capital(&mut g, &t, 2, 4);
    assert!(settle(&mut g, &t).is_some());

    // a teammate's city can be taken like any other
    let mut g = game(&[0, 0, 1, 1], MIGHT, &t);
    take_capital(&mut g, &t, 1, 2);
    playing(&g);
    assert!(g.player(2).unwrap().wiped_at_command >= 0);
}

/// The same game with and without teams, move for move, in positions no team has won: equal
/// states but for the teams themselves. One team per seat is no teams at all, to the end.
#[test]
fn teams_change_nothing_but_the_winner() {
    let t = Tables::compile(CATALOG).unwrap();
    let without = |g: &Game| {
        let mut s = g.export();
        s["config"].as_object_mut().unwrap().remove("teams");
        s
    };
    for (teams, seats) in [(vec![0, 0, 1, 1], 4), (vec![2, 1, 0], 3), (vec![1, 0], 2)] {
        let mut plain = reset(&config(seats, MIGHT), CATALOG, &t).unwrap();
        assert!(plain.export()["config"].get("teams").is_none());
        assert!(!plain.teams_in_use());
        let mut g = game(&teams, MIGHT, &t);
        assert_eq!(without(&g), plain.export());
        let mut random = 7u64;
        for _ in 0..600 {
            let rows = menu::menu(&plain, &t).unwrap();
            assert_eq!(menu::menu(&g, &t).unwrap(), rows);
            random = random
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let c = &rows[(random >> 33) as usize % rows.len()];
            if c.action.kind == 35 {
                continue;
            }
            play(&mut plain, &t, c);
            play(&mut g, &t, c);
        }
        assert_eq!(without(&g), plain.export());
        if seats < 4 {
            assert!(!g.teams_in_use());
            for victim in 2..=seats as i32 {
                if plain.player(victim).unwrap().wiped_at_command < 0 {
                    take_capital(&mut plain, &t, 1, victim);
                    take_capital(&mut g, &t, 1, victim);
                }
            }
            assert_eq!(settle(&mut plain, &t), settle(&mut g, &t));
        }
    }
}

/// Ending a free-for-all of four needs one seat to do it all: two survivors go on, whoever
/// they are.
#[test]
fn without_teams_two_survivors_play_on() {
    let t = Tables::compile(CATALOG).unwrap();
    let mut g = reset(&config(4, DOMINATION), CATALOG, &t).unwrap();
    take_capital(&mut g, &t, 1, 3);
    take_capital(&mut g, &t, 2, 4);
    playing(&g);
    eliminate(&mut g, &t, 1, 2);
    assert_eq!(settle(&mut g, &t), Some(1));
}

/// Teams are part of the state: exported, imported, and checked on the way in.
#[test]
fn teams_travel_with_the_state() {
    let t = Tables::compile(CATALOG).unwrap();
    let g = game(&[0, 1, 1, 0], MIGHT, &t);
    assert_eq!(&g.fixed.teams[..], &[0, 1, 1, 0, 4]);
    let state = g.export();
    assert_eq!(state["config"]["teams"], json!([0, 1, 1, 0]));
    let back = Game::import(&state).unwrap();
    assert_eq!(back.fixed.teams, g.fixed.teams);
    assert_eq!(back.export(), state);
    for bad in [
        json!([0, 1, 1]),
        json!([0, 0, 0, 0]),
        json!([0, 1, 1, 4]),
        json!([0, -1, 1, 0]),
    ] {
        let mut s = state.clone();
        s["config"]["teams"] = bad.clone();
        assert!(Game::import(&s).is_err(), "{bad}");
    }
}

#[test]
fn bad_teams_are_refused() {
    assert!(check_teams(&[0, 0, 1, 1], 4).is_ok());
    assert!(check_teams(&[0, 5, 3, 3, 3, 0], 6).is_ok());
    for (teams, seats, why) in [
        (&[0, 1][..], 4, "2 team ids for 4 seats"),
        (&[0, 4, 1, 1], 4, "team id 4 is outside 0 to 3"),
        (&[-1, 0], 2, "team id -1 is outside 0 to 1"),
        (&[1, 1, 1], 3, "every seat is on one team: a game needs two"),
    ] {
        assert_eq!(check_teams(teams, seats).unwrap_err(), why);
    }
    let t = Tables::compile(CATALOG).unwrap();
    let m = Match {
        config: config(2, MIGHT),
        teams: Some(vec![0, 0]),
    };
    assert!(reset_match(&m, CATALOG, &t).is_err());
}

/// The player selected in a turn-limited game is the ranking's first, whose team wins with it.
#[test]
fn a_turn_limit_goes_to_the_first_in_the_ranking() {
    let t = Tables::compile(CATALOG).unwrap();
    let mut g = game(&[0, 0, 1, 1], PERFECTION, &t);
    g.players[2].score = 100_000;
    assert_eq!(turns::winner(&mut g).unwrap(), (3, false));
    g.current_turn = 30;
    assert_eq!(turns::winner(&mut g).unwrap(), (3, true));
    assert_eq!(g.team_of(3), Some(1));
}
