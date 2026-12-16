//! Leak-free belief determinization for Slice 3b information-set search.
//!
//! Given a playing game slot and a viewer `seat`, `determinize_game` builds a fresh, engine-valid
//! `Game` that agrees with `seat`'s public view on every explored tile while completely wiping and
//! replacing every hidden part of the state (unexplored tiles, unrevealed resources, invisible
//! enemy units, hidden enemy city internals, opponent stars/techs/score, unit IDs, memory, and
//! RNG seeds) strictly from caller-supplied belief samples and a fresh `rng_seed`.
//!
//! The belief describes one opponent, so a game of more than two seats is refused: its other
//! seats would keep their real hidden state.

use std::sync::Arc;

use engine_fast::inline::{Counts, Inline};
use engine_fast::state::{
    Game, Improvement, Memory, PlayerSide, Relation, Seeds, Side, Tile, Unit, Xy, PEACE,
};
use engine_fast::tables::Tables;
use engine_fast::view::{self, View};

const CITY: i32 = 1;
const RUIN: i32 = 2;
const CITY_WALL: i32 = 1;
const PARK: i32 = 2;
const SUPER_UNIT: i32 = 6;
const INVISIBLE: i64 = 3; // engine-fast/src/view.rs unit effect id for Invisible
const NULL_XY: Xy = Xy { x: -1, y: -1 };

// Valid standard terrains in rules-124
const TERRAIN_WATER: i32 = 1;
const TERRAIN_OCEAN: i32 = 2;
const TERRAIN_FIELD: i32 = 3;
const TERRAIN_MOUNTAIN: i32 = 4;
const TERRAIN_FOREST: i32 = 5;

/// Belief-sampled hidden state arrays for one determinized world.
pub struct DeterminizeSpec<'a> {
    pub terrain: &'a [i16],
    pub resource: &'a [i16],
    pub improvement: &'a [i16],
    pub owner: &'a [i16],
    pub unit_kind: &'a [i16],
    pub unit_owner: &'a [i16],
    pub unit_health: &'a [i16],
    pub city_level: &'a [i16],
    pub opp_tech: &'a [u8],
    pub opp_stars: i32,
    pub opp_score: i64,
    pub rng_seed: i64,
}

fn valid_terrain(raw: i16) -> i32 {
    let t = i32::from(raw);
    match t {
        TERRAIN_WATER | TERRAIN_OCEAN | TERRAIN_FIELD | TERRAIN_MOUNTAIN | TERRAIN_FOREST => t,
        _ => TERRAIN_FIELD,
    }
}

/// The sampled resource `raw` if the catalog lets its kind sit on `terrain`.
fn valid_resource_for_terrain(tables: &Tables, raw: i16, terrain: i32) -> Option<i32> {
    let r = i32::from(raw);
    if r <= 0 {
        return None;
    }
    let allowed = &tables
        .resources
        .get(r as usize)?
        .resource_terrain_requirements;
    allowed
        .iter()
        .any(|name| tables.terrain.id(name).is_ok_and(|id| id as i32 == terrain))
        .then_some(r)
}

fn valid_improvement_for_terrain(imp: i32, terrain: i32) -> bool {
    match imp {
        5 | 6 => terrain == TERRAIN_FIELD,                 // Farm, Windmill
        12 | 13 => terrain == TERRAIN_FOREST,              // LumberHut, Sawmill
        16 | 17 => terrain == TERRAIN_MOUNTAIN,            // Mine, Forge
        8 => terrain == TERRAIN_WATER,                     // Port
        _ => false,
    }
}

fn make_improvement(kind: i32, owner: i32, level: i32) -> Improvement {
    let lvl = level.max(1);
    // Give sampled cities at least their level's base cumulative population so losing/destroying
    // an improvement inside a determinized world cannot drive city_population negative (< 0).
    let base_pop = if kind == CITY {
        (lvl * (lvl + 1)) / 2 + 1
    } else {
        0
    };
    Improvement {
        kind,
        owner,
        founder: owner,
        level: lvl,
        founded: 0,
        xp: 0,
        population: base_pop,
        production: if kind == CITY { lvl } else { 0 },
        base_score: if kind == CITY { 100 } else { 0 },
        border_size: if kind == CITY { 1 } else { 0 },
        upgrade: 0,
        connected_to_capital_of_player: 0,
        named: false,
        rewards: Counts::default(),
        effects: Inline::new(),
    }
}

fn blank_tile(c: Xy, terrain: i32) -> Tile {
    Tile {
        coordinates: c,
        terrain,
        climate: 1,
        altitude: if terrain == TERRAIN_MOUNTAIN {
            2
        } else if terrain == TERRAIN_WATER || terrain == TERRAIN_OCEAN {
            0
        } else {
            1
        },
        owner: 0,
        capital_of: 0,
        explorers: Inline::new(),
        ruling_city: NULL_XY,
        improvement: None,
        resource: None,
        unit: None,
        has_road: false,
        has_route: false,
        // none: an index into the board's recorded continents may name one that is not there
        continent: None,
        had_route: false,
        last_population_check: 0,
        available_population: 0,
        skin: 0,
        effects: Inline::new(),
    }
}

/// Build a fully sanitized, engine-valid determinized `Game` from `src` strictly preserving
/// `seat`'s public view and overwriting every hidden part from `spec`.
pub fn determinize_game(
    src: &Game,
    tables: &Tables,
    seat: i32,
    spec: &DeterminizeSpec<'_>,
) -> Result<Game, String> {
    let playable = src
        .players
        .iter()
        .filter(|p| p.action.id != 0 && p.action.id != 255)
        .count();
    if playable > 2 {
        return Err(format!(
            "determinize knows one opponent: the game has {playable} seats (use load_view_of)"
        ));
    }
    let n = src.tiles.len();
    let width = src.width as usize;
    if width == 0 || n == 0 || n % width != 0 {
        return Err("invalid board dimensions".into());
    }
    if spec.terrain.len() != n
        || spec.resource.len() != n
        || spec.improvement.len() != n
        || spec.owner.len() != n
        || spec.unit_kind.len() != n
        || spec.unit_owner.len() != n
        || spec.unit_health.len() != n
        || spec.city_level.len() != n
    {
        return Err(format!("belief array length mismatch (expected {n})"));
    }

    let seat_player = src
        .players
        .iter()
        .find(|p| p.action.id == seat)
        .ok_or_else(|| format!("seat {seat} not in game"))?;

    // Compute seat's exact public view metadata (revealed resources mask & met players)
    let mut pub_view = View::default();
    view::write(src, tables, seat, &mut pub_view)?;
    let revealed_res = pub_view.revealed_resources;

    let opp_id = src
        .players
        .iter()
        .find(|p| p.action.id != seat && p.action.id != 0 && p.action.id != 255)
        .map(|p| p.action.id);
    let seat_met_opp = opp_id.is_some_and(|oid| seat_player.known_players.contains(&oid));
    let seat_rel_opp = opp_id
        .and_then(|oid| seat_player.relation(oid).copied())
        .unwrap_or(Relation::DEFAULT);

    let mut g = src.clone();

    // 1. Wipe all hidden global state, RNG seeds, display data, memory, and other players' triggers
    g.seeds = Seeds {
        gameplay_seed: spec.rng_seed,
        village_name_seed: spec.rng_seed.wrapping_add(1),
        random_hash: None,
        village_name_hash: None,
    };
    g.naming_seeds.clear();
    g.actions.clear();
    g.triggers.retain(|tr| tr.player == seat);
    g.memory = Arc::new(Memory::default());
    g.side = Arc::new(Side {
        names: vec![None; n],
        shorelines: vec![None; n],
        upgrade_tech: vec![serde_json::Value::Null; n],
        players: vec![PlayerSide::default(); g.players.len()],
    });
    g.needs_routes = true;

    // 2. Capture explored mask and visible units from src before wiping units/tiles
    let explored: Vec<bool> = (0..n).map(|i| src.tiles[i].explorers.contains(&seat)).collect();

    struct SavedUnit {
        tile_idx: usize,
        unit: Unit,
        effects: Inline<i64, 9>,
        passenger: Option<(Unit, Inline<i64, 9>)>,
    }
    let mut preserved_own: Vec<SavedUnit> = Vec::new();
    let mut preserved_enemy: Vec<SavedUnit> = Vec::new();

    for i in 0..n {
        if !explored[i] {
            continue;
        }
        let Some(node) = src.tiles[i].unit else {
            continue;
        };
        let Some(u) = src.units.get(node as usize) else {
            continue;
        };
        let fx = *src
            .effect_lists
            .get(u.effects as usize)
            .unwrap_or(&Inline::new());
        if u.owner == seat {
            let pass = u.passenger.and_then(|pn| {
                let pu = *src.units.get(pn as usize)?;
                let pfx = *src
                    .effect_lists
                    .get(pu.effects as usize)
                    .unwrap_or(&Inline::new());
                Some((pu, pfx))
            });
            preserved_own.push(SavedUnit {
                tile_idx: i,
                unit: *u,
                effects: fx,
                passenger: pass,
            });
        } else {
            // Strip an invisible unit unless the seat is at peace with that unit's own owner
            // (exact view.rs visibility rule; the owner need not be the opponent)
            let at_peace = u.owner != 0
                && seat_player
                    .relation(u.owner)
                    .is_some_and(|r| r.state == PEACE);
            if fx.contains(&INVISIBLE) && !at_peace {
                continue;
            }
            // Keep strictly public enemy unit fields (normalize sub-HP & hidden fields). The
            // health is the top of the displayed band, with no cap at the kind's maximum: a
            // veteran's is higher, and a carrier shows its (hidden) passenger's
            let disp_hp = ((u.health as u16).div_ceil(10) as i32) * 10;
            let mut clean = *u;
            clean.leader = 0;
            clean.follower = 0;
            clean.previous_turn_end_coordinates = clean.coordinates;
            clean.home = NULL_XY;
            clean.passenger = None;
            clean.health = disp_hp;
            clean.moved = false;
            clean.attacked = false;
            clean.direction = 0;
            clean.flipped = false;
            clean.created_turn = 0;
            clean.effects = 0;
            clean.is_temporary_explorer = false;
            clean.birth_climate = 0;
            clean.birth_climate_skin = 0;
            preserved_enemy.push(SavedUnit {
                tile_idx: i,
                unit: clean,
                effects: Inline::new(),
                passenger: None,
            });
        }
    }

    // 3. Sanitize explored tiles and completely rebuild unexplored tiles from belief spec
    let mut opp_visible_capital: Option<usize> = None;
    let mut seat_capital_xy = seat_player.start_tile;
    for i in 0..n {
        if explored[i] && src.tiles[i].capital_of == seat {
            seat_capital_xy = src.tiles[i].coordinates;
        }
        if let Some(oid) = opp_id {
            if explored[i] && src.tiles[i].capital_of == oid {
                opp_visible_capital = Some(i);
            }
        }
    }

    {
        let tiles = g.tiles_mut();
        for i in 0..n {
            let x = (i % width) as i32;
            let y = (i / width) as i32;
            let c = Xy { x, y };
            if explored[i] {
                let tile = &mut tiles[i];
                tile.unit = None;
                tile.explorers.clear();
                tile.explorers.push(seat);
                // What the seat sees on an explored tile without an improvement is a resource
                // of a kind its tech reveals, or nothing. Where it sees nothing the belief
                // alone decides, whether or not the real tile hides a resource; a belief of a
                // kind the seat would see there contradicts its view and counts as none.
                if tile.improvement.is_none() {
                    let shown = |r: i32| (0..32).contains(&r) && ((revealed_res >> r) & 1) == 1;
                    if !tile.resource.is_some_and(shown) {
                        tile.resource =
                            valid_resource_for_terrain(tables, spec.resource[i], tile.terrain)
                                .filter(|&r| !shown(r));
                    }
                } else {
                    // Resources under improvements are hidden from seat; strip to avoid Destroy leak
                    tile.resource = None;
                }
                // Sanitize enemy city internal fields not shown in public view
                if tile.owner != seat {
                    tile.last_population_check = 0;
                    tile.available_population = 0;
                    if let Some(ref mut m) = tile.improvement {
                        if m.kind == CITY {
                            let mut pub_rewards = Counts::default();
                            for _ in 0..m.rewards.count(CITY_WALL) {
                                pub_rewards.push(CITY_WALL);
                            }
                            for _ in 0..m.rewards.count(PARK) {
                                pub_rewards.push(PARK);
                            }
                            for _ in 0..m.rewards.count(SUPER_UNIT) {
                                pub_rewards.push(SUPER_UNIT);
                            }
                            m.founder = tile.owner;
                            m.founded = 0;
                            m.xp = 0;
                            m.population = (m.level.max(1) * (m.level.max(1) + 1)) / 2 + 1;
                            m.production = m.level.max(1);
                            m.base_score = 100;
                            m.border_size = 1;
                            m.upgrade = 0;
                            m.connected_to_capital_of_player = 0;
                            m.named = false;
                            m.rewards = pub_rewards;
                            m.effects.clear();
                        } else {
                            m.founder = tile.owner;
                            m.founded = 0;
                            m.xp = 0;
                            m.named = false;
                            m.effects.clear();
                        }
                    }
                }
            } else {
                // Unexplored tile: 100% wiped and rebuilt strictly from belief sample
                let terr = valid_terrain(spec.terrain[i]);
                let mut tile = blank_tile(c, terr);
                let imp_raw = i32::from(spec.improvement[i]);
                let is_enemy_owned = opp_id.is_some() && spec.owner[i] >= 2;
                if let Some(oid) = opp_id {
                    if imp_raw == CITY && terr >= TERRAIN_FIELD {
                        let lvl = i32::from(spec.city_level[i]).clamp(1, 7);
                        tile.owner = oid;
                        tile.ruling_city = c;
                        tile.improvement = Some(make_improvement(CITY, oid, lvl));
                    } else if imp_raw == RUIN && !is_enemy_owned {
                        tile.improvement = Some(make_improvement(RUIN, 0, 1));
                    } else if is_enemy_owned {
                        tile.owner = oid;
                        if valid_improvement_for_terrain(imp_raw, terr) {
                            tile.improvement = Some(make_improvement(imp_raw, oid, 1));
                        }
                    }
                } else if imp_raw == RUIN {
                    tile.improvement = Some(make_improvement(RUIN, 0, 1));
                }
                if tile.improvement.is_none() {
                    tile.resource = valid_resource_for_terrain(tables, spec.resource[i], terr);
                }
                tiles[i] = tile;
            }
        }
    }

    // 4. Ensure opponent has a valid capital and consistent city borders on unexplored tiles
    let mut opp_capital_xy = NULL_XY;
    if let Some(oid) = opp_id {
        if let Some(cap_i) = opp_visible_capital {
            opp_capital_xy = g.tiles[cap_i].coordinates;
        } else {
            // Find highest-level unexplored sampled city, or farthest unexplored tile from seat capital
            let mut best_city: Option<(i32, usize)> = None;
            for i in 0..n {
                if !explored[i]
                    && g.tiles[i].owner == oid
                    && g.tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
                {
                    let lvl = g.tiles[i].improvement.as_ref().map_or(1, |m| m.level);
                    if best_city.is_none_or(|(bl, _)| lvl > bl) {
                        best_city = Some((lvl, i));
                    }
                }
            }
            let cap_idx = if let Some((_, idx)) = best_city {
                Some(idx)
            } else {
                // Pick farthest unexplored tile from seat's capital
                (0..n)
                    .filter(|&i| !explored[i])
                    .max_by_key(|&i| {
                        let c = g.tiles[i].coordinates;
                        (c.x - seat_capital_xy.x).abs() + (c.y - seat_capital_xy.y).abs()
                    })
            };
            if let Some(ci) = cap_idx {
                let t = g.tile_mut(ci);
                if t.terrain < TERRAIN_FIELD {
                    t.terrain = TERRAIN_FIELD;
                    t.altitude = 1;
                }
                t.owner = oid;
                t.capital_of = oid;
                t.ruling_city = t.coordinates;
                t.resource = None;
                let lvl = t
                    .improvement
                    .as_ref()
                    .filter(|m| m.kind == CITY)
                    .map_or(1, |m| m.level.max(1));
                t.improvement = Some(make_improvement(CITY, oid, lvl));
                opp_capital_xy = t.coordinates;
            }
        }

        // Assign unexplored 3x3 territory around each sampled opponent city cleanly
        let opp_cities: Vec<Xy> = (0..n)
            .filter(|&i| {
                g.tiles[i].owner == oid
                    && g.tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
            })
            .map(|i| g.tiles[i].coordinates)
            .collect();
        let tiles = g.tiles_mut();
        for city_xy in &opp_cities {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nx = city_xy.x + dx;
                    let ny = city_xy.y + dy;
                    if nx < 0 || ny < 0 || nx >= width as i32 || ny >= (n / width) as i32 {
                        continue;
                    }
                    let ni = (ny as usize) * width + (nx as usize);
                    if !explored[ni] && tiles[ni].owner == 0 {
                        tiles[ni].owner = oid;
                        tiles[ni].ruling_city = *city_xy;
                    }
                }
            }
        }
        // Any remaining unexplored enemy-owned tile without a ruling_city gets nearest opp city
        for i in 0..n {
            if !explored[i] && tiles[i].owner == oid && tiles[i].ruling_city == NULL_XY {
                if let Some(&nearest) = opp_cities.iter().min_by_key(|c| {
                    (c.x - tiles[i].coordinates.x).abs() + (c.y - tiles[i].coordinates.y).abs()
                }) {
                    tiles[i].ruling_city = nearest;
                } else {
                    tiles[i].owner = 0;
                    tiles[i].improvement = None;
                }
            }
        }
    }

    // 5. Rebuild units and effect_lists cleanly from scratch (zero leaked unit IDs)
    let mut new_units: Vec<Unit> = Vec::new();
    let mut new_effects: Vec<Inline<i64, 9>> = vec![Inline::new()];
    let mut next_uid: u32 = 1;

    let mut alloc_fx = |fx: Inline<i64, 9>| -> u32 {
        if fx.is_empty() {
            0
        } else {
            let idx = new_effects.len() as u32;
            new_effects.push(fx);
            idx
        }
    };

    // 5a. Re-insert seat's own units
    for su in preserved_own {
        let pass_node = su.passenger.map(|(mut pu, pfx)| {
            pu.id = next_uid;
            next_uid += 1;
            pu.leader = 0;
            pu.follower = 0;
            pu.passenger = None;
            pu.effects = alloc_fx(pfx);
            let pn = new_units.len() as u32;
            new_units.push(pu);
            pn
        });
        let mut u = su.unit;
        u.id = next_uid;
        next_uid += 1;
        u.leader = 0;
        u.follower = 0;
        u.passenger = pass_node;
        u.effects = alloc_fx(su.effects);
        let node = new_units.len() as u32;
        new_units.push(u);
        g.set_unit_at(su.tile_idx, Some(node));
    }

    // 5b. Re-insert visible enemy units on explored tiles
    for su in preserved_enemy {
        let mut u = su.unit;
        u.id = next_uid;
        next_uid += 1;
        u.home = opp_capital_xy;
        let node = new_units.len() as u32;
        new_units.push(u);
        g.set_unit_at(su.tile_idx, Some(node));
    }

    // 5c. Spawn belief-sampled hidden enemy units on unexplored tiles
    if let Some(oid) = opp_id {
        for i in 0..n {
            if explored[i] || g.tiles[i].unit.is_some() {
                continue;
            }
            let uk = i32::from(spec.unit_kind[i]);
            if uk <= 0 {
                continue;
            }
            let Some(udata) = tables.units.get(uk as usize) else {
                continue;
            };
            if udata.hidden
                || udata.unit_abilities.has("carry")
                || udata.unit_abilities.has("water")
            {
                continue;
            }
            if g.tiles[i].terrain < TERRAIN_FIELD {
                continue;
            }
            let hp = (i32::from(spec.unit_health[i]).max(1) * 10).clamp(10, udata.health.max(10));
            let c = g.tiles[i].coordinates;
            let u = Unit {
                id: next_uid,
                leader: 0,
                follower: 0,
                owner: oid,
                kind: uk,
                previous_turn_end_coordinates: c,
                coordinates: c,
                home: opp_capital_xy,
                passenger: None,
                health: hp,
                promotion_level: 0,
                xp: 0,
                moved: false,
                attacked: false,
                direction: 0,
                flipped: false,
                created_turn: 0,
                effects: 0,
                is_temporary_explorer: false,
                birth_climate: 0,
                birth_climate_skin: 0,
            };
            next_uid += 1;
            let node = new_units.len() as u32;
            new_units.push(u);
            g.set_unit_at(i, Some(node));
        }
    }

    g.current_unit_id = next_uid;
    g.units = new_units.into();
    g.effect_lists = new_effects.into();

    // 6. Rebuild opponent explored mask deterministically from determinized opponent cities/units
    if let Some(oid) = opp_id {
        let opp_vision_centers: Vec<Xy> = (0..n)
            .filter(|&i| {
                g.tiles[i].owner == oid
                    || g.tiles[i]
                        .unit
                        .and_then(|u| g.units.get(u as usize))
                        .is_some_and(|u| u.owner == oid)
            })
            .map(|i| g.tiles[i].coordinates)
            .collect();
        let tiles = g.tiles_mut();
        for center in &opp_vision_centers {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nx = center.x + dx;
                    let ny = center.y + dy;
                    if nx < 0 || ny < 0 || nx >= width as i32 || ny >= (n / width) as i32 {
                        continue;
                    }
                    let ni = (ny as usize) * width + (nx as usize);
                    if !tiles[ni].explorers.contains(&oid) {
                        let _ = tiles[ni].explorers.try_push(oid);
                    }
                }
            }
        }
    }

    // 7. Sanitize opponent Player struct from belief spec + public relations
    if let Some(oid) = opp_id {
        let opp_city_count = (0..n)
            .filter(|&i| {
                g.tiles[i].owner == oid
                    && g.tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
            })
            .count() as i32;
        let opp_cap_count = (0..n)
            .filter(|&i| g.tiles[i].capital_of == oid)
            .count() as i64;
        if let Some(p) = g.players.iter_mut().find(|p| p.action.id == oid) {
            p.action.currency = spec.opp_stars.max(0);
            p.action.tasks.clear();
            p.action.opinions_dirty = false;
            p.available_tech.clear();
            // Always include tribe starting techs
            if let Some(td) = tables.tribes.get(p.tribe as usize) {
                for tname in &td.starting_tech {
                    if let Some(&tid) = tables.techs.id_of.get(tname) {
                        let tid = tid as i32;
                        if !p.available_tech.contains(&tid) {
                            let _ = p.available_tech.try_push(tid);
                        }
                    }
                }
            }
            // Add belief-sampled opponent techs
            for (tid, &flag) in spec.opp_tech.iter().enumerate() {
                if flag != 0 && tables.techs.get(tid).is_some() {
                    let tid = tid as i32;
                    if !p.available_tech.contains(&tid) {
                        let _ = p.available_tech.try_push(tid);
                    }
                }
            }
            p.unlocked_tech_cache = Some(p.available_tech);
            p.cities = opp_city_count;
            p.capital_count_cache = opp_cap_count;
            p.start_tile = opp_capital_xy;
            p.kills = 0;
            p.casualties = 0;
            p.built_unique_improvements.clear();
            p.messages.clear();
            p.block_train_units = false;
            if !seat_met_opp {
                p.score = spec.opp_score.max(0);
            }
            p.known_players.clear();
            p.relations.clear();
            if seat_met_opp {
                let _ = p.known_players.try_push(seat);
                let _ = p.relations.try_push((seat, seat_rel_opp));
            }
        }
    }

    g.tiles.forget_kept();
    Ok(g)
}
