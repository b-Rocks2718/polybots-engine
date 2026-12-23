//! The batch's optional outputs equal the per-game queries at every decision of a few games:
//! `income`, every `Plane`, `city_score` and `progression`. The maximum health equals a second
//! statement of the panel's rule written here on purpose, and `progression` one of
//! its layout from the game's own fields, so a mistake in the batch's or the query's copy
//! shows. Masking of hidden units and the outputs' hidden categories are the lockstep crate's
//! non-interference test.

use engine_fast::menu;
use engine_fast::queries::{self, UnitStats, UNKNOWN};
use engine_fast::reset::Config;
use engine_fast::state::{Game, Unit};
use engine_fast::tables::Tables;
use engine_fast_batch::outputs::{
    scoreboard_row, Plane, PROGRESSION_LEN, SCOREBOARD_FIELDS, SCOREBOARD_LEN, VIEW_SEATS,
};
use engine_fast_batch::{Applied, Batch, Status, SKIP};

const CATALOG: &str = include_str!("../../rules/rules-124.json");
const DECISIONS: u32 = 400;
const RESIGN: i32 = 35;

fn configs() -> Vec<Config> {
    [(1, 11, 2), (3, 11, 3), (4, 11, 4), (6, 16, 2), (9, 14, 4)]
        .into_iter()
        .map(|(seed, size, seats)| Config {
            rules: 124,
            seed,
            size,
            map: 2,
            mode: 4,
            tribes: vec![7; seats],
            action_limit: DECISIONS,
        })
        .collect()
}

fn choose(seed: i32, decision: u64, n: usize, resign: &[bool]) -> usize {
    let mut x = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ decision;
    x = (x ^ (x >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let kept: Vec<usize> = (0..n).filter(|&i| !resign[i]).collect();
    kept[((x >> 33) as usize) % kept.len()]
}

fn kind<'a>(t: &'a Tables, u: &Unit) -> &'a engine_fast::tables::UnitData {
    t.units.get(u.kind as usize).unwrap()
}

/// The panel's maximum health of the unit on tile `i` for `viewer`, stated again.
fn panel_max_health(g: &Game, t: &Tables, i: usize, viewer: i32) -> i16 {
    let Some(u) = menu::visible_unit(g, &g.tiles[i], viewer) else {
        return UNKNOWN;
    };
    if u.health == 0 || u.is_temporary_explorer {
        return UNKNOWN;
    }
    let shown: &Unit = match u.passenger {
        Some(p) if !kind(t, u).unit_abilities.has("protect") => &g.units[p as usize],
        _ => u,
    };
    let max = kind(t, shown).health + shown.promotion_level * 50;
    ((max + 9) / 10) as i16
}

/// `progression` stated again from the game: the viewer's player record and relations, and
/// the view's lists.
fn progression_again(g: &Game, t: &Tables, viewer: i32) -> Vec<i32> {
    let mut v = engine_fast::view::View::default();
    engine_fast::view::write(g, t, viewer, &mut v).unwrap();
    let me = g.player(viewer).unwrap();
    let mut out = vec![me.casualties, i32::from(v.start_tile), v.revealed_resources as i32];
    let pad = |out: &mut Vec<i32>, rows: usize, width: usize, used: usize| {
        out.extend(std::iter::repeat_n(-1, (rows - used) * width))
    };
    out.extend(me.built_unique_improvements.iter().copied());
    pad(&mut out, 8, 1, me.built_unique_improvements.len());
    for task in &v.tasks {
        out.extend([i32::from(task.kind), i32::from(task.completed), task.counter]);
    }
    pad(&mut out, 10, 3, v.tasks.len());
    for l in &v.lighthouses {
        out.push(i32::from(l.tile));
        // (a row for four seats and Nature)
        out.extend(l.explorers.iter().take(5).map(|&e| i32::from(e)));
    }
    pad(&mut out, 4, 6, v.lighthouses.len());
    let level = |p: &engine_fast::state::Player, other: i32| {
        p.relations
            .iter()
            .find(|(id, _)| *id == other)
            .map_or(0, |(_, r)| r.embassy_level)
    };
    for p in &v.players {
        let them = g.player(i32::from(p.seat)).unwrap();
        out.extend([level(me, i32::from(p.seat)), level(them, viewer)]);
    }
    pad(&mut out, 4, 2, v.players.len());
    out
}

#[test]
fn the_outputs_equal_the_queries() {
    let t = Tables::compile(CATALOG).unwrap();
    let configs = configs();
    let mut batch = Batch::new(CATALOG, configs.len() + 1, 3).unwrap();
    batch
        .reset(&configs.iter().cloned().enumerate().collect::<Vec<_>>())
        .unwrap();
    for i in 0..configs.len() {
        assert_eq!(batch.status(i), Status::Playing, "{}", batch.reason(i));
    }
    let none = |batch: &Batch, i: usize| {
        assert_eq!(batch.income(i).unwrap(), None);
        assert_eq!(batch.city_score(i), None);
        assert_eq!(batch.progression(i).unwrap(), None);
        assert_eq!(batch.scoreboard(i).unwrap(), None);
        for p in Plane::ALL {
            assert_eq!(batch.plane(i, p).unwrap(), None, "{p:?}");
        }
    };
    none(&batch, configs.len());
    let mut applied = vec![Applied::Skipped; batch.len()];
    // what the games covered: incomes above zero, foreign units shown, carriers showing a
    // passenger's maximum health different from their own kind's, and a few of the rest
    let (mut paying, mut foreign, mut carried) = (0, 0, 0);
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    for decision in 0..u64::from(DECISIONS) {
        let mut moves = vec![SKIP; batch.len()];
        for (i, c) in configs.iter().enumerate() {
            if batch.status(i) != Status::Playing {
                none(&batch, i);
                continue;
            }
            let g = batch.game(i).unwrap();
            let mover = g.players[g.current_player_index as usize].action.id;
            let at = format!("game {i} decision {decision}");
            let income = batch.income(i).unwrap().unwrap();
            assert_eq!(income, queries::income(g, &t, mover).unwrap(), "{at}");
            paying += usize::from(income > 0);
            let mut stats = UnitStats::default();
            queries::unit_stats(g, &t, mover, &mut stats).unwrap();
            // in Plane::ALL's order
            let (mut work, mut units, mut siege, mut borders, mut nearby) = Default::default();
            queries::city_work(g, &t, mover, &mut work).unwrap();
            queries::city_units(g, mover, &mut units);
            queries::city_siege(g, mover, &mut siege);
            queries::border_edges(g, mover, &mut borders);
            queries::hidden_enemy_nearby(g, mover, &mut nearby);
            let want: [Vec<i16>; 9] = [
                stats.defence,
                stats.max_health,
                stats.movement,
                stats.attack_modifier,
                work,
                units,
                siege,
                borders,
                nearby,
            ];
            for (p, want) in Plane::ALL.into_iter().zip(&want) {
                let got = batch.plane(i, p).unwrap().unwrap();
                assert_eq!(&got, want, "{at}: {p:?}");
                let positive = got.iter().filter(|&&v| v > 0).count();
                *seen.entry(p.name()).or_default() += positive;
            }
            let mut score = Vec::new();
            queries::city_score(g, &t, mover, &mut score);
            assert_eq!(batch.city_score(i).unwrap(), score, "{at}: city_score");
            let row = batch.progression(i).unwrap().unwrap();
            assert_eq!(row.len(), PROGRESSION_LEN);
            assert_eq!(row, progression_again(g, &t, mover), "{at}: progression");
            let sb = batch.scoreboard(i).unwrap().unwrap();
            assert_eq!(sb.len(), SCOREBOARD_LEN);
            let mut want_sb = vec![0; SCOREBOARD_LEN];
            scoreboard_row(g, mover, &mut want_sb).unwrap();
            assert_eq!(sb, want_sb, "{at}: scoreboard");
            let mut q_sb = Vec::new();
            queries::scoreboard(g, mover, &mut q_sb).unwrap();
            assert_eq!(q_sb.len(), c.tribes.len(), "{at}: scoreboard count");
            assert_eq!(sb[0], i64::from(mover), "{at}: scoreboard viewer first");
            for (k, &[seat, score]) in q_sb.iter().enumerate() {
                assert_eq!(&sb[2 * k..2 * k + 2], &[seat, score], "{at}: scoreboard row {k}");
            }
            for k in q_sb.len()..VIEW_SEATS {
                assert_eq!(&sb[2 * k..2 * k + 2], &[-1, -1], "{at}: scoreboard pad {k}");
            }
            let embassies = row[PROGRESSION_LEN - 8..].iter().filter(|&&v| v > 0).count();
            *seen.entry("embassy").or_default() += embassies;
            let plane = &want[1];
            for (k, &v) in plane.iter().enumerate() {
                assert_eq!(v, panel_max_health(g, &t, k, mover), "{at}: tile {k}");
                let Some(u) = g.tiles[k].unit.map(|n| &g.units[n as usize]) else {
                    continue;
                };
                if v == UNKNOWN {
                    continue;
                }
                foreign += usize::from(u.owner != mover);
                let own = (kind(&t, u).health + u.promotion_level * 50 + 9) / 10;
                carried += usize::from(u.passenger.is_some() && i32::from(v) != own);
            }
            let resign: Vec<bool> = batch.moves(i).iter().map(|m| m[0] == RESIGN).collect();
            moves[i] = choose(c.seed, decision, resign.len(), &resign) as i32;
        }
        if moves.iter().all(|&m| m == SKIP) {
            break;
        }
        batch.step(&moves, &mut applied).unwrap();
    }
    println!("positive entries by output: {seen:?}");
    assert!(
        paying > 0 && foreign > 0 && carried > 0,
        "{paying} {foreign} {carried}"
    );
    for name in ["city_work", "city_units", "border_edges", "movement"] {
        assert!(seen[name] > 0, "no {name} above zero");
    }
}

#[test]
fn hidden_enemy_nearby_detects_adjacent_invisible_hostiles_only() {
    let t = Tables::compile(CATALOG).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 77,
        size: 11,
        map: 2,
        mode: 4,
        tribes: vec![7, 7, 7],
        action_limit: DECISIONS,
    };
    let mut g = engine_fast::reset::reset(&cfg, CATALOG, &t).unwrap();
    let viewer = g.players[0].action.id;
    let enemy = g.players[1].action.id;
    let ally = g.players[2].action.id;
    let own_tile = g
        .tiles
        .iter()
        .position(|x| x.unit.is_some_and(|n| g.units[n as usize].owner == viewer))
        .unwrap();
    let own_xy = g.tiles[own_tile].coordinates;
    // Find an empty adjacent tile for the invisible unit, and another own unit far away.
    let adj_tile = (0..g.tiles.len())
        .find(|&i| {
            let c = g.tiles[i].coordinates;
            g.tiles[i].unit.is_none()
                && (c.x - own_xy.x).abs().max((c.y - own_xy.y).abs()) == 1
        })
        .unwrap();
    let far_tile = (0..g.tiles.len())
        .find(|&i| {
            let c = g.tiles[i].coordinates;
            g.tiles[i].unit.is_none()
                && (c.x - own_xy.x).abs().max((c.y - own_xy.y).abs()) >= 3
        })
        .unwrap();
    let adj_xy = g.tiles[adj_tile].coordinates;
    let far_xy = g.tiles[far_tile].coordinates;
    let base_unit = g.units[g.tiles[own_tile].unit.unwrap() as usize];
    // Place a second own unit far from adj_tile (explored so it has a panel).
    let mut far_own = base_unit;
    far_own.id = 9001;
    far_own.coordinates = far_xy;
    let far_idx = g.push_unit(far_own);
    g.set_unit_at(far_tile, Some(far_idx));
    if !g.tiles[far_tile].explorers.contains(&viewer) {
        g.tiles_mut()[far_tile].explorers.push(viewer);
    }

    // Place an enemy unit adjacent to own_tile: first visible (0), then invisible (1).
    let mut invisible = engine_fast::inline::Inline::<i64, 9>::new();
    invisible.push(3);
    let inv_effects = g.push_effects(invisible);
    let mut foe = base_unit;
    foe.id = 9002;
    foe.owner = enemy;
    foe.coordinates = adj_xy;
    foe.effects = 0;
    let foe_idx = g.push_unit(foe);
    g.set_unit_at(adj_tile, Some(foe_idx));

    let plane = Plane::HiddenEnemyNearby.of(&g, &t, viewer).unwrap();
    assert_eq!(plane[own_tile], 0, "visible enemy must not warn");
    assert_eq!(plane[far_tile], 0);
    assert_eq!(plane[adj_tile], UNKNOWN, "foreign unit tile must be UNKNOWN");

    g.unit_mut(foe_idx as usize).effects = inv_effects;
    let plane = Plane::HiddenEnemyNearby.of(&g, &t, viewer).unwrap();
    assert_eq!(plane[own_tile], 1, "adjacent invisible enemy must warn");
    assert_eq!(plane[far_tile], 0, "non-adjacent own unit must stay 0");
    assert_eq!(plane[adj_tile], UNKNOWN);

    // At peace with ally: adjacent invisible ally must not warn.
    g.unit_mut(foe_idx as usize).owner = ally;
    let v_idx = g.players.iter().position(|p| p.action.id == viewer).unwrap();
    g.players[v_idx].relations.push((
        ally,
        engine_fast::state::Relation {
            state: engine_fast::state::PEACE,
            ..engine_fast::state::Relation::DEFAULT
        },
    ));
    let plane = Plane::HiddenEnemyNearby.of(&g, &t, viewer).unwrap();
    assert_eq!(plane[own_tile], 0, "invisible ally at peace must not warn");

    // Own invisible unit adjacent to own unit must not warn.
    g.unit_mut(foe_idx as usize).owner = viewer;
    let plane = Plane::HiddenEnemyNearby.of(&g, &t, viewer).unwrap();
    assert_eq!(plane[own_tile], 0, "own invisible unit must not warn");
    assert_eq!(plane[adj_tile], 0, "own invisible unit itself has panel 0");

    // Invisible Nature (owner 255) unit adjacent to own unit warns (not viewer and not peace).
    g.unit_mut(foe_idx as usize).owner = 255;
    let plane = Plane::HiddenEnemyNearby.of(&g, &t, viewer).unwrap();
    assert_eq!(plane[own_tile], 1, "adjacent invisible Nature unit must warn");

    // Dead own unit (health == 0) and temporary explorer have no panel -> UNKNOWN.
    let own_idx = g.tiles[own_tile].unit.unwrap() as usize;
    let saved_hp = g.units[own_idx].health;
    g.unit_mut(own_idx).health = 0;
    assert_eq!(
        Plane::HiddenEnemyNearby.of(&g, &t, viewer).unwrap()[own_tile],
        UNKNOWN,
        "dead own unit must be UNKNOWN"
    );
    g.unit_mut(own_idx).health = saved_hp;
    g.unit_mut(own_idx).is_temporary_explorer = true;
    assert_eq!(
        Plane::HiddenEnemyNearby.of(&g, &t, viewer).unwrap()[own_tile],
        UNKNOWN,
        "temporary explorer must be UNKNOWN"
    );
}

#[test]
fn scoreboard_lists_all_non_nature_seats_from_turn_zero_and_sorts_deterministically() {
    assert_eq!(SCOREBOARD_FIELDS, ["seat", "score"]);
    let t = Tables::compile(CATALOG).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 91,
        size: 11,
        map: 2,
        mode: 4,
        tribes: vec![7, 4, 16],
        action_limit: DECISIONS,
    };
    let mut g = engine_fast::reset::reset(&cfg, CATALOG, &t).unwrap();
    // On Turn 0, viewer 1 has not met seats 2 or 3: view.players has only seat 1, while
    // scoreboard lists seats 1, 2, 3 (excluding Nature 255) with live scores and -1 in slot 3.
    let mut v = engine_fast::view::View::default();
    engine_fast::view::write(&g, &t, 1, &mut v).unwrap();
    assert_eq!(v.players.len(), 1);
    assert_eq!(v.players[0].seat, 1);

    let mut row = vec![0i64; SCOREBOARD_LEN];
    scoreboard_row(&g, 1, &mut row).unwrap();
    assert_eq!(row[0], 1);
    assert_eq!(row[2], 2);
    assert_eq!(row[4], 3);
    assert_eq!(&row[6..8], &[-1, -1]);
    for seat in [1i32, 2, 3] {
        let p = g.player(seat).unwrap();
        let pos = (0..3).find(|&k| row[2 * k] == i64::from(seat)).unwrap();
        assert_eq!(row[2 * pos + 1], p.score);
        assert!(p.score > 0);
    }

    // Viewer 2 comes first, then remaining non-Nature seats 1 and 3 in ascending order even when
    // g.players is stored out of seat order or a seat is marked wiped/resigned.
    g.players.reverse();
    let idx3 = g.players.iter().position(|p| p.action.id == 3).unwrap();
    g.players[idx3].wiped_at_command = 10;
    g.players[idx3].resigned_at_command = 10;
    g.players[idx3].score = 1234;
    scoreboard_row(&g, 2, &mut row).unwrap();
    assert_eq!(
        row,
        vec![
            2,
            g.player(2).unwrap().score,
            1,
            g.player(1).unwrap().score,
            3,
            1234,
            -1,
            -1,
        ]
    );

    // Mutating unmet player's tribe/stars/cities/tech with fixed score changes zero entries.
    let before = row.clone();
    let idx1 = g.players.iter().position(|p| p.action.id == 1).unwrap();
    g.players[idx1].tribe = 17;
    g.players[idx1].action.currency = 999;
    g.players[idx1].cities = 9;
    g.players[idx1].available_tech.push(5);
    scoreboard_row(&g, 2, &mut row).unwrap();
    assert_eq!(row, before);

    // Large u32 scores (> i32::MAX) survive losslessly in i64.
    let big = i64::from(u32::MAX);
    g.players[idx1].score = big;
    scoreboard_row(&g, 2, &mut row).unwrap();
    assert_eq!(row[2], 1);
    assert_eq!(row[3], big);

    // Boundary & error checks: wrong buffer length, missing viewer, Nature (255) viewer, > 4 seats.
    let mut short = vec![0i64; SCOREBOARD_LEN - 1];
    assert!(scoreboard_row(&g, 2, &mut short).is_err());
    assert_eq!(
        scoreboard_row(&g, 99, &mut row).unwrap_err(),
        "view for a missing player"
    );
    assert_eq!(
        scoreboard_row(&g, 255, &mut row).unwrap_err(),
        "view for a missing player"
    );
    let mut five = g.clone();
    five.players.retain(|p| p.action.id != 255);
    let mut p4 = five.players[0];
    p4.action.id = 4;
    let mut p5 = five.players[0];
    p5.action.id = 5;
    five.players.push(p4);
    five.players.push(p5);
    assert_eq!(
        scoreboard_row(&five, 1, &mut row).unwrap_err(),
        "a scoreboard larger than its rows"
    );
}
