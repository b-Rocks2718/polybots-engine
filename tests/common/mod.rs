//! Shared by the tests of many-seat and team games: a game played by hand, a city at a time.
#![allow(dead_code)] // each test file uses its part

use engine_fast::menu::{self, kind, Cand};
use engine_fast::queries;
use engine_fast::state::{Game, Xy};
use engine_fast::step;
use engine_fast::tables::Tables;

const CAPTURE: i32 = 7;
/// `Game::current_state` once the match has ended
pub const ENDED: i64 = 4;

pub fn mover(g: &Game) -> i32 {
    g.players[g.current_player_index as usize].action.id
}

pub fn play(g: &mut Game, t: &Tables, c: &Cand) {
    step::step(g, t, &c.action).unwrap_or_else(|e| panic!("{c:?}: {e}"));
}

/// The first legal move of a command kind.
pub fn offered(g: &Game, t: &Tables, kind: i32) -> Option<Cand> {
    let rows = menu::menu(g, t).unwrap();
    rows.into_iter().find(|c| c.action.kind == kind)
}

/// Play on with the first choice of whatever is pending, else EndTurn, until `id` is to move.
pub fn turn_of(g: &mut Game, t: &Tables, id: i32) {
    for _ in 0..100 {
        let rows = menu::menu(g, t).unwrap();
        let choosing = |c: &&Cand| {
            [kind::CITY_REWARD as i32, kind::PEACE_REPLY as i32].contains(&c.action.kind)
        };
        let pending = rows.iter().find(choosing);
        if mover(g) == id && pending.is_none() {
            return;
        }
        let end = |c: &&Cand| c.action.kind == kind::END_TURN as i32;
        let c = pending
            .or(rows.iter().find(end))
            .expect("a move to go on with");
        play(g, t, &c.clone());
        assert_eq!(g.current_state, menu::STARTED, "the game stopped");
    }
    panic!("seat {id} never moves");
}

/// `actor`, to move, takes the city at `at` with its own unit, set down there ready to act (what
/// stood there is taken off): the capture itself is the engine's.
pub fn seize(g: &mut Game, t: &Tables, actor: i32, at: Xy) {
    assert_eq!(mover(g), actor);
    let node = (g.tiles.iter().filter_map(|x| x.unit))
        .find(|&n| g.units[n as usize].owner == actor)
        .expect("a unit to capture with");
    let from = g.index(g.units[node as usize].coordinates).unwrap();
    let to = g.index(at).unwrap();
    g.set_unit_at(from, None);
    g.set_unit_at(to, Some(node));
    let u = g.unit_mut(node as usize);
    u.coordinates = at;
    u.moved = false;
    u.attacked = false;
    if !g.tiles[to].explorers.contains(&actor) {
        g.tile_mut(to).explorers.push(actor);
    }
    let c = offered(g, t, CAPTURE).expect("the city can be captured");
    play(g, t, &c);
}

pub fn capital(g: &Game, id: i32) -> Xy {
    g.player(id).unwrap().start_tile
}

/// `actor` waits for its turn and takes `victim`'s capital.
pub fn take_capital(g: &mut Game, t: &Tables, actor: i32, victim: i32) {
    turn_of(g, t, actor);
    let at = capital(g, victim);
    seize(g, t, actor, at);
}

/// `actor` takes every city `victim` has, one on each of its turns.
pub fn eliminate(g: &mut Game, t: &Tables, actor: i32, victim: i32) {
    while g.player(victim).unwrap().wiped_at_command < 0 {
        turn_of(g, t, actor);
        let city = (g.tiles.iter())
            .find(|x| x.owner == victim && x.improvement.as_ref().is_some_and(|m| m.kind == 1));
        let at = city.expect("a living seat has a city").coordinates;
        seize(g, t, actor, at);
    }
}

/// Whether the match is decided (its last command is EndMatch); then ends it and returns the
/// winner.
pub fn settle(g: &mut Game, t: &Tables) -> Option<i32> {
    if g.current_state != menu::FINAL_TURN {
        return None;
    }
    let c = offered(g, t, kind::END_MATCH as i32).expect("EndMatch");
    play(g, t, &c);
    assert_eq!(g.current_state, ENDED);
    Some(queries::winner(g).unwrap().expect("a winner"))
}

/// Every seat knows every other and can offer peace.
pub fn meet_all(g: &mut Game, t: &Tables) {
    let tech = t.techs.id("shields").unwrap() as i32;
    let ids: Vec<i32> = (g.players.iter().map(|p| p.action.id))
        .filter(|&p| p != 255)
        .collect();
    for p in g.players.iter_mut().filter(|p| p.action.id != 255) {
        for &q in ids.iter().filter(|&&q| q != p.action.id) {
            if !p.known_players.contains(&q) {
                p.known_players.push(q);
            }
        }
        if !p.available_tech.contains(&tech) {
            p.available_tech.push(tech);
        }
        p.unlocked_tech_cache = Some(p.available_tech);
    }
}
