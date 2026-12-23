//! Leak-free belief determinization and pure public-view world construction for Slice 3b search.
//!
//! Two entry points share the same naval/invisible unit, terrain/resource/improvement validation,
//! and multi-opponent world-building machinery:
//! - `determinize_game`: clones a 2-player source `Game`, preserves `seat`'s exact public view,
//!   and wipes and replaces every hidden part strictly from `DeterminizeSpec`.
//! - `build_game_from_view` / `build_game_from_view_with_limit`: constructs a completely fresh,
//!   engine-valid `Game` **purely from `PublicViewSpec` + `WorldBeliefSpec`** without ever reading
//!   a source `Game` (2–4 players, naval `water`/`carry` ships with valid passengers, invisible
//!   Cloaks/Dinghies on explored or unexplored tiles, and custom opponent explored masks).
//!
//! `DeterminizeSpec` describes one opponent, so `determinize_game` refuses a game of more than two
//! seats: its other seats would keep their real hidden state.

use std::collections::VecDeque;
use std::sync::Arc;

use engine_fast::inline::{Counts, Inline};
use engine_fast::mapgen::candidate::cleared_tile;
use engine_fast::state::{
    Fixed, Game, Improvement, Memory, Message, Player, PlayerAction, PlayerSide, Relation, Seeds,
    Side, Task, TaskFlags, TaskKind, Tile, Trigger, Unit, Xy, COOL_DOWN, PEACE,
};
use engine_fast::tables::{ImprovementData, Tables};
use engine_fast::view::{self, View, TILE_PLANES};
use serde_json::json;

use crate::outputs::{progression_len, LIGHTHOUSES, PLAYER_FIELDS, ROOM, SCALAR_FIELDS};
use engine_fast::inline::{seats_admitted, Seats, MAX_SEATS};

const _: () = assert!(TILE_PLANES.len() == 29);

// Tile plane indices matching engine_fast::view::TILE_PLANES
const P_EXPLORED: usize = 0;
const P_TERRAIN: usize = 1;
const P_CLIMATE: usize = 2;
const P_RESOURCE: usize = 3;
const P_IMPROVEMENT: usize = 4;
const P_IMP_LEVEL: usize = 5;
const P_OWNER: usize = 6;
const P_CAPITAL: usize = 7;
const P_RULING: usize = 8;
const P_ROAD: usize = 9;
const P_ROUTE: usize = 10;
const P_EFFECTS: usize = 11;
const P_RUIN_HINT: usize = 12;
const P_UNIT_KIND: usize = 13;
const P_UNIT_OWNER: usize = 14;
const P_UNIT_HEALTH: usize = 15;
const P_UNIT_VETERAN: usize = 16;
const P_UNIT_EFFECTS: usize = 17;
const P_UNIT_PASSENGER: usize = 18;
const P_UNIT_MOVED: usize = 19;
const P_UNIT_ATTACKED: usize = 20;
const P_UNIT_KILLS: usize = 21;
const P_UNIT_HOME: usize = 22;
const P_CITY_POP: usize = 23;
const P_CITY_CONN: usize = 24;
const P_CITY_PROG: usize = 25;
const P_CITY_WALL: usize = 26;
const P_CITY_PARKS: usize = 27;
const P_CITY_SUPER: usize = 28;

// Core rules-124 IDs
const CITY: i32 = 1;
const RUIN: i32 = 2;
const ROAD: i32 = 3;
const ICE_BANK: i32 = 34;
const LIGHTHOUSE: i32 = 47;
const BRIDGE: i32 = 48;
const MARKET: i32 = 50;

const CITY_WALL: i32 = 1;
const PARK: i32 = 2;
const SUPER_UNIT: i32 = 6;

const INVISIBLE: i64 = 3; // engine-fast/src/view.rs unit effect id for Invisible
const ROBBED: i32 = 1; // city improvement effect id for Cloak-robbed city
const FLOODED: i32 = 1; // tile effect id for Flooded
const ALGAE: i32 = 4; // tile effect id for Algae

const CITY_LEVEL_UP: i64 = 1;
const PEACE_REQUEST: i64 = 2;
const PEACE_REQUEST_MESSAGE: i64 = 1;

const NATURE: i32 = 255;
const DEFAULT_TRIBE: i32 = 7; // Imperius
const POLARIS_TRIBE: i32 = 16; // Polaris tribe & climate id (polaris.rs:27)
const STARTED: i64 = 2;
const PERFECTION: i32 = 1;
const DOMINATION: i32 = 2;
const GLORY: i32 = 3;
const MIGHT: i32 = 4;
const NULL_XY: Xy = Xy { x: -1, y: -1 };

// Unit kind IDs (rules-124)
const UNIT_SCOUT: i32 = 1;
const UNIT_WARRIOR: i32 = 2;
const UNIT_DEFENDER: i32 = 5;
const UNIT_GIANT: i32 = 12;
const UNIT_BUNNY: i32 = 13;
const UNIT_SEGMENT: i32 = 34;
const UNIT_DAGGER: i32 = 37;
const UNIT_CLOAK: i32 = 38;
const UNIT_CLOAK_BOAT: i32 = 39;
const UNIT_PIRATE: i32 = 40;
const UNIT_JUGGERNAUT: i32 = 45;

// Valid physical terrains in rules-124 (wetland is represented via FLOODED/ALGAE tile effects)
const TERRAIN_WATER: i32 = 1;
const TERRAIN_OCEAN: i32 = 2;
const TERRAIN_FIELD: i32 = 3;
const TERRAIN_MOUNTAIN: i32 = 4;
const TERRAIN_FOREST: i32 = 5;
const TERRAIN_ICE: i32 = 6;

// Border-edge bit definitions matching engine_fast::queries::SIDES
const BORDER_SIDES: [(i16, i32, i32); 4] = [(1, 0, 1), (2, 0, -1), (4, 1, 0), (8, -1, 0)];

const DEFAULT_ACTION_LIMIT: i32 = 1200;

/// Belief-sampled hidden state arrays for one determinized world (`determinize_game`).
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

/// Strictly public view arrays for one game slot (matching `Batch::views` / Arena `Turn`).
pub struct PublicViewSpec<'a> {
    pub width: i32,
    pub height: i32,
    pub map_type: i32,
    pub mode: i32,
    /// 1-based viewer seat id (1..=6).
    pub seat: i32,
    /// Flattened `[TILE_PLANES.len(), width * height]` plane-major int16 tile planes.
    pub tiles: &'a [i16],
    /// `[viewer, turn, stars]` (len 3), or optionally extended with `[..., pending_kind,
    /// pending_tile]` (len 5) or `[..., pending_kind, pending_tile, pending_opponent]` (len 6).
    pub scalars: &'a [i32],
    /// Flattened `[max_players, PLAYER_FIELDS.len()]` row-major int64 player rows
    /// (`[seat, tribe, relation, score]`, unused rows `-1`).
    pub players: &'a [i64],
    /// Viewer's researched tech IDs (entries `< 0` are padding, matching `Batch::views().tech`
    /// and `View::tech`).
    pub tech: &'a [i16],
    /// Optional public per-tile outputs (each len `width * height` when `Some`).
    pub city_work: Option<&'a [i16]>,
    pub city_units: Option<&'a [i16]>,
    pub city_siege: Option<&'a [i16]>,
    pub border_edges: Option<&'a [i16]>,
    pub hidden_enemy_nearby: Option<&'a [i16]>,
    /// Optional `progression` row (len `outputs::progression_len` of 4, 5 or 6 seats) for
    /// monuments, tasks, lighthouses, and embassies.
    pub progression: Option<&'a [i32]>,
    /// Optional explicit pending choice trigger (overrides `scalars[3..]` when `Some`).
    /// `pending_kind`: 1 = city level-up (`pending_tile` = city tile index),
    /// 2 = peace request (`pending_opponent` = opponent seat id, or `pending_tile`).
    pub pending_kind: Option<i32>,
    pub pending_tile: Option<i32>,
    pub pending_opponent: Option<i32>,
    /// Opponents the viewer has offered peace to and who have not had a turn since. The caller
    /// keeps track of its offers: a PeaceTreaty missing from the legal moves can have other causes.
    pub peace_offers: &'a [i32],
}

/// Belief-sampled hidden world arrays for `build_game_from_view` (2–6 players, naval & invisible
/// units, and optional custom opponent explored masks).
pub struct WorldBeliefSpec<'a> {
    /// Per-tile unexplored belief arrays (each length `width * height`).
    pub terrain: &'a [i16],
    pub resource: &'a [i16],
    pub improvement: &'a [i16],
    pub owner: &'a [i16],
    pub unit_kind: &'a [i16],
    pub unit_owner: &'a [i16],
    pub unit_health: &'a [i16],
    pub city_level: &'a [i16],
    /// Optional invisible enemy unit placement on explored OR unexplored empty tiles (each len
    /// `width * height`).
    pub hidden_unit_kind: Option<&'a [i16]>,
    pub hidden_unit_owner: Option<&'a [i16]>,
    pub hidden_unit_health: Option<&'a [i16]>,
    /// 1-based opponent seat IDs (1..=5 distinct opponents, none equal to viewer `seat`).
    pub opp_seats: &'a [i32],
    /// Tribe ID per opponent (len `opp_seats.len()`). Met opponents always use their public tribe
    /// from `pub_view.players`; unmet opponents with invalid/`<= 0` tribe default to Imperius `7`.
    pub opp_tribes: &'a [i32],
    /// Flattened `[num_opps, tech_len]` multi-hot opponent researched techs (`!= 0` means known).
    pub opp_tech: &'a [u8],
    /// Opponent star counts (len `opp_seats.len()`).
    pub opp_stars: &'a [i32],
    /// Opponent score beliefs (len `opp_seats.len()`; met opponents use public `players` score).
    pub opp_score: &'a [i64],
    /// Optional flattened `[num_opps, width * height]` opponent explored masks (`!= 0` means
    /// explored), always augmented with 3×3 vision around each opponent's own tiles/units/capital.
    pub opp_explored: Option<&'a [u8]>,
    /// Fresh RNG seed for gameplay, ruins, village names, and deterministic naming queue.
    pub rng_seed: i64,
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn make_naming_seeds(rng_seed: i64) -> VecDeque<i64> {
    let mut s = (rng_seed as u64) ^ 0xA5A5_5A5A_1234_5678;
    let mut out = VecDeque::with_capacity(64);
    for _ in 0..64 {
        let v = (splitmix64(&mut s) & 0x7FFF_FFFF) as i64;
        out.push_back(if v == 0 { 1 } else { v });
    }
    out
}

fn valid_terrain(raw: i16) -> i32 {
    match i32::from(raw) {
        TERRAIN_WATER | TERRAIN_OCEAN | TERRAIN_FIELD | TERRAIN_MOUNTAIN | TERRAIN_FOREST
        | TERRAIN_ICE => i32::from(raw),
        _ => TERRAIN_FIELD,
    }
}

fn altitude_for_terrain(terrain: i32) -> i32 {
    if terrain == TERRAIN_MOUNTAIN {
        2
    } else if terrain == TERRAIN_WATER || terrain == TERRAIN_OCEAN {
        0
    } else {
        1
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

fn resource_name_matches_terrain(name: &str, terrain: i32) -> bool {
    match name {
        "game" => terrain == TERRAIN_FOREST,
        "crop" | "fruit" => terrain == TERRAIN_FIELD,
        "fish" | "starfish" | "aquacrop" => terrain == TERRAIN_WATER || terrain == TERRAIN_OCEAN,
        "whale" => terrain == TERRAIN_OCEAN,
        "metal" => terrain == TERRAIN_MOUNTAIN,
        "spores" => terrain == TERRAIN_FIELD || terrain == TERRAIN_FOREST,
        _ => false,
    }
}

fn valid_improvement_for_terrain(tables: &Tables, imp: i32, terrain: i32) -> bool {
    if imp <= 0 || imp == CITY || imp == RUIN || imp == ROAD || imp == BRIDGE || imp == LIGHTHOUSE {
        return false;
    }
    let Some(d) = tables.improvements.get(imp as usize) else {
        return false;
    };
    if d.hidden
        || d.improvement_abilities.has("consumed")
        || d.improvement_abilities.has("discrete")
        || d.improvement_abilities.has("unique")
        || d.improvement_abilities.has("limited")
        || d.terrain_requirements.is_empty()
    {
        return false;
    }
    for req in &d.terrain_requirements {
        if let Some(tname) = &req.terrain {
            if tables.terrain.id(tname).ok() == Some(terrain as usize) {
                return true;
            }
        }
        if let Some(rname) = &req.resource {
            if resource_name_matches_terrain(rname, terrain) {
                return true;
            }
        }
    }
    false
}

fn is_spawnable_sampled_unit(tables: &Tables, kind: i32) -> bool {
    if kind <= 0 || kind == UNIT_SCOUT || kind == UNIT_BUNNY || kind == UNIT_SEGMENT {
        return false;
    }
    tables
        .units
        .get(kind as usize)
        .is_some_and(|d| d.health > 0 && !d.unit_abilities.has("consumed"))
}

fn unit_terrain_compatible(tables: &Tables, kind: i32, terrain: i32, tile_effects: &[i32]) -> bool {
    let Some(d) = tables.units.get(kind as usize) else {
        return false;
    };
    let is_water = terrain == TERRAIN_WATER || terrain == TERRAIN_OCEAN;
    let has_algae = tile_effects.contains(&ALGAE);
    let is_wetland = tile_effects.contains(&FLOODED) || has_algae;
    if d.unit_abilities.has("fly") || d.unit_abilities.has("amphibious") {
        return true;
    }
    if d.unit_abilities.has("water") || d.unit_abilities.has("carry") {
        return is_water || is_wetland;
    }
    !is_water || has_algae
}

fn default_passenger_kind(tables: &Tables, carrier_kind: i32, disp_hp: i32) -> i32 {
    let preferred = match carrier_kind {
        UNIT_CLOAK_BOAT => UNIT_CLOAK,
        UNIT_JUGGERNAUT => UNIT_GIANT,
        UNIT_PIRATE => UNIT_DAGGER,
        _ if disp_hp > 20 => UNIT_GIANT,
        _ if disp_hp > 10 => UNIT_DEFENDER,
        _ => UNIT_WARRIOR,
    };
    if tables.units.get(preferred as usize).is_some() {
        preferred
    } else {
        UNIT_WARRIOR
    }
}

fn unpack_tile_effects(mask: i16) -> Inline<i32, 5> {
    let mut out = Inline::new();
    if mask > 0 {
        for bit in 0..15i32 {
            if (mask >> bit) & 1 != 0 {
                let _ = out.try_push(bit);
            }
        }
    }
    out
}

fn unpack_unit_effects(mask: i16) -> Inline<i64, 9> {
    let mut out = Inline::new();
    if mask > 0 {
        for bit in 0..15i64 {
            if (mask >> bit) & 1 != 0 {
                let _ = out.try_push(bit);
            }
        }
    }
    out
}

fn make_city_improvement(owner: i32, level: i32, named: bool) -> Improvement {
    let lvl = level.max(1);
    let is_neutral = owner == 0;
    let base_pop = if is_neutral {
        0
    } else {
        (lvl * (lvl + 1)) / 2 + 1
    };
    Improvement {
        kind: CITY,
        owner,
        founder: owner,
        level: lvl,
        founded: 0,
        xp: 0,
        population: base_pop,
        production: 1,
        base_score: if is_neutral { 0 } else { 100 },
        border_size: 1,
        upgrade: 0,
        connected_to_capital_of_player: 0,
        named,
        rewards: Counts::default(),
        effects: Inline::new(),
    }
}

fn make_other_improvement(
    tables: &Tables,
    kind: i32,
    owner: i32,
    current_turn: i32,
) -> Improvement {
    let d = tables.improvements.get(kind as usize);
    let base_score: i32 = d
        .map(|d| d.rewards.iter().map(|r| r.score.max(0)).sum())
        .unwrap_or(0);
    let border_size = d.and_then(|d| d.border_size).unwrap_or(0);
    let patina = d.is_some_and(|d| d.improvement_abilities.has("patina"));
    Improvement {
        kind,
        owner,
        founder: owner,
        level: 0,
        founded: if patina { current_turn } else { 0 },
        xp: 0,
        population: 0,
        production: if kind == RUIN || kind == LIGHTHOUSE {
            0
        } else {
            1
        },
        base_score,
        border_size,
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
        altitude: altitude_for_terrain(terrain),
        owner: 0,
        capital_of: 0,
        explorers: Inline::new(),
        ruling_city: NULL_XY,
        improvement: None,
        resource: None,
        unit: None,
        has_road: false,
        has_route: false,
        // the world records no continents, so a tile must not name one
        continent: None,
        had_route: false,
        last_population_check: 0,
        available_population: 0,
        skin: 0,
        effects: Inline::new(),
    }
}

fn valid_tribe(tables: &Tables, raw: i32) -> i32 {
    if (2..=17).contains(&raw) && tables.tribes.get(raw as usize).is_some() {
        raw
    } else {
        DEFAULT_TRIBE
    }
}

fn resolve_opp_owner(raw: i16, seat: i32, opp_seats: &[i32]) -> Option<i32> {
    let v = i32::from(raw);
    if v <= 0 {
        return None;
    }
    if opp_seats.contains(&v) {
        return Some(v);
    }
    // Single-opponent compatibility: 2p belief heads emit owner == 2 for "enemy" even when
    // viewer seat == 2 and the opponent is seat 1. Never treat `raw == seat` (when seat != 2)
    // as an opponent.
    if opp_seats.len() == 1 && v == 2 && seat == 2 {
        return Some(opp_seats[0]);
    }
    None
}

fn relation_with_state(state: i32, embassy_level: i32, current_turn: i32) -> Relation {
    Relation {
        state,
        embassy_level,
        last_peace_broken_turn: if state == COOL_DOWN {
            current_turn
        } else {
            Relation::DEFAULT.last_peace_broken_turn
        },
        ..Relation::DEFAULT
    }
}

struct UnitPool {
    units: Vec<Unit>,
    effects: Vec<Inline<i64, 9>>,
    next_uid: u32,
}

struct SpawnUnitParams {
    kind: i32,
    owner: i32,
    coords: Xy,
    home: Xy,
    disp_hp: i32,
    veteran: bool,
    xp: i32,
    moved: bool,
    attacked: bool,
    effects: Inline<i64, 9>,
    explicit_passenger: Option<i32>,
    force_invisible: bool,
    current_turn: i32,
}

impl UnitPool {
    fn new() -> Self {
        Self {
            units: Vec::new(),
            // Slot 0 stays an unused empty sentinel; every unit gets its own fresh mutable slot
            // via `alloc_fx` because engine-fast mutates `g.effects_mut(u.effects)` in place.
            effects: vec![Inline::new()],
            next_uid: 1,
        }
    }

    /// Always allocate a fresh mutable effect-list slot (never share index 0 across units).
    fn alloc_fx(&mut self, fx: Inline<i64, 9>) -> u32 {
        let idx = self.effects.len() as u32;
        self.effects.push(fx);
        idx
    }

    /// Spawn a unit and return
    /// its node index in `self.units`.
    fn spawn_unit(&mut self, tables: &Tables, p: SpawnUnitParams) -> Option<u32> {
        let udata = tables.units.get(p.kind as usize)?;
        if udata.health <= 0 {
            return None;
        }
        let mut fx = p.effects;
        if p.force_invisible && !fx.contains(&INVISIBLE) {
            let _ = fx.try_push(INVISIBLE);
        }
        let is_independent = udata.unit_abilities.has("independent");
        let carrier_home = if is_independent { NULL_XY } else { p.home };
        // One fresh effect-list slot shared between carrier and passenger
        let fx_idx = self.alloc_fx(fx);

        let (pass_node, max_hp) = if udata.unit_abilities.has("carry") {
            let pass_kind = p
                .explicit_passenger
                .filter(|&k| k > 0 && tables.units.get(k as usize).is_some())
                .unwrap_or_else(|| default_passenger_kind(tables, p.kind, p.disp_hp));
            let pdata = tables.units.get(pass_kind as usize)?;
            let pass_static = pdata.unit_abilities.has("static");
            let pass_promo = if p.veteran
                || (p.disp_hp * 10 > pdata.health
                    && p.disp_hp * 10 <= pdata.health + 50
                    && !pass_static)
            {
                1
            } else {
                0
            };
            let pass_max_hp = (pdata.health + pass_promo * 50).max(10);
            let eff_max_hp = if udata.unit_abilities.has("protect") {
                udata.health.max(10)
            } else {
                pass_max_hp
            };
            let pass_hp = (p.disp_hp.max(1) * 10).clamp(10, eff_max_hp);
            let pass_home = if pdata.unit_abilities.has("independent") {
                NULL_XY
            } else {
                carrier_home
            };
            let pass_uid = self.next_uid;
            self.next_uid += 1;
            let pass_created_turn = if pdata.unit_abilities.has("grow") || (p.moved && p.attacked) {
                p.current_turn
            } else {
                0
            };
            let passenger = Unit {
                id: pass_uid,
                leader: 0,
                follower: 0,
                owner: p.owner,
                kind: pass_kind,
                previous_turn_end_coordinates: p.coords,
                coordinates: p.coords,
                home: pass_home,
                passenger: None,
                health: pass_hp,
                promotion_level: pass_promo,
                xp: p.xp,
                moved: p.moved,
                attacked: p.attacked,
                direction: 0,
                flipped: false,
                created_turn: pass_created_turn,
                effects: fx_idx,
                is_temporary_explorer: false,
                birth_climate: 0,
                birth_climate_skin: 0,
            };
            let pn = self.units.len() as u32;
            self.units.push(passenger);
            (Some(pn), eff_max_hp)
        } else {
            let promo = i32::from(p.veteran);
            let eff_max_hp = (udata.health + promo * 50).max(10);
            (None, eff_max_hp)
        };

        let hp = (p.disp_hp.max(1) * 10).clamp(10, max_hp);
        let uid = self.next_uid;
        self.next_uid += 1;
        let unit_created_turn = if udata.unit_abilities.has("grow") || (p.moved && p.attacked) {
            p.current_turn
        } else {
            0
        };
        let unit = Unit {
            id: uid,
            leader: 0,
            follower: 0,
            owner: p.owner,
            kind: p.kind,
            previous_turn_end_coordinates: p.coords,
            coordinates: p.coords,
            home: carrier_home,
            passenger: pass_node,
            health: hp,
            promotion_level: i32::from(p.veteran),
            xp: p.xp,
            moved: p.moved,
            attacked: p.attacked,
            direction: 0,
            flipped: false,
            created_turn: unit_created_turn,
            effects: fx_idx,
            is_temporary_explorer: false,
            birth_climate: 0,
            birth_climate_skin: 0,
        };
        let node = self.units.len() as u32;
        self.units.push(unit);
        Some(node)
    }
}

/// Assign an opponent unit to the nearest owned city with available population slots (`used <= level`),
/// falling back to `fallback` (or `NULL_XY` when the opponent has no cities).
fn assign_home_city(cities: &[(Xy, i32)], used: &mut [i32], unit_xy: Xy, fallback: Xy) -> Xy {
    if cities.is_empty() {
        return NULL_XY;
    }
    let mut best: Option<(usize, i32)> = None;
    for (idx, &(cxy, lvl)) in cities.iter().enumerate() {
        if used[idx] > lvl {
            continue;
        }
        let dist = (cxy.x - unit_xy.x).abs() + (cxy.y - unit_xy.y).abs();
        if best.is_none_or(|(_, bd)| dist < bd) {
            best = Some((idx, dist));
        }
    }
    if let Some((idx, _)) = best {
        used[idx] += 1;
        cities[idx].0
    } else {
        fallback
    }
}

/// Ensure that if any explored tile owned by an opponent `oid` has `ruling_city` pointing to an
/// unexplored tile `ri`, `tiles[ri]` holds a valid land city owned by `oid`.
fn repair_ruling_city_fog(
    tiles: &mut [Tile],
    explored: &[bool],
    width: usize,
    seat: i32,
    opp_seats: &[i32],
    belief_city_level: &[i16],
) {
    let n = tiles.len();
    for i in 0..n {
        if !explored[i] {
            continue;
        }
        let oid = tiles[i].owner;
        if oid == 0 || oid == seat || !opp_seats.contains(&oid) {
            continue;
        }
        let rc = tiles[i].ruling_city;
        if rc == NULL_XY || rc.x < 0 || rc.y < 0 {
            continue;
        }
        let ri = (rc.y as usize) * width + (rc.x as usize);
        if ri < n && !explored[ri] {
            let needs_city = tiles[ri].owner != oid
                || !tiles[ri]
                    .improvement
                    .as_ref()
                    .is_some_and(|m| m.kind == CITY);
            if needs_city {
                if tiles[ri].terrain == TERRAIN_WATER || tiles[ri].terrain == TERRAIN_OCEAN {
                    tiles[ri].terrain = TERRAIN_FIELD;
                    tiles[ri].altitude = 1;
                }
                let lvl = i32::from(belief_city_level[ri]).clamp(1, 7);
                tiles[ri].owner = oid;
                tiles[ri].ruling_city = rc;
                tiles[ri].resource = None;
                tiles[ri].improvement = Some(make_city_improvement(oid, lvl, true));
            }
        }
    }
}

fn compute_adjacency_level(
    tiles: &[Tile],
    width: i32,
    height: i32,
    tables: &Tables,
    idx: usize,
    d: &ImprovementData,
) -> i32 {
    let unique = d.improvement_abilities.has("picky");
    let per_tile = d.improvement_abilities.has("simple");
    let c = tiles[idx].coordinates;
    let owner = tiles[idx].owner;
    let mut seen: Vec<i32> = Vec::new();
    let mut total = 0i32;
    for nx in (c.x - 1).max(0)..=(c.x + 1).min(width - 1) {
        for ny in (c.y - 1).max(0)..=(c.y + 1).min(height - 1) {
            if nx == c.x && ny == c.y {
                continue;
            }
            let o = &tiles[(ny * width + nx) as usize];
            if o.owner != owner {
                continue;
            }
            for e in &d.adjacency_improvements {
                let mut add = |id: i32, level: i32| {
                    if unique {
                        if !seen.contains(&id) {
                            seen.push(id);
                            total += 1;
                        }
                    } else {
                        total += if per_tile { 1 } else { level.max(1) };
                    }
                };
                if let Some(n) = &e.improvement {
                    if let Ok(id) = tables.improvements.id(n) {
                        let id = id as i32;
                        if let Some(m) = &o.improvement {
                            if m.kind != 0 && m.kind == id {
                                add(id, m.level);
                            }
                        }
                    }
                }
                if let Some(n) = &e.resource {
                    if let Ok(id) = tables.resources.id(n) {
                        let id = id as i32;
                        if o.improvement.is_none() && o.resource == Some(id) {
                            add(id, 1);
                        }
                    }
                }
            }
        }
    }
    let raw_cap = d.max_level.unwrap_or(0);
    if raw_cap > 0 {
        total.min(raw_cap)
    } else {
        total
    }
}

/// Set accurate `border_size` for every city (from tiles whose `ruling_city` points to it) and
/// accurate `level` for bridges, lighthouses, ice banks, non-Market adjacency improvements (Pass 1),
/// and Market (Pass 2, reading updated Sawmill/Windmill/Forge levels).
fn reconcile_improvement_levels_and_borders(
    tiles: &mut [Tile],
    width: i32,
    height: i32,
    tables: &Tables,
) {
    let n = tiles.len();
    // 1. Infer city border_size from all tiles ruled by each city
    let mut city_radii: Vec<(usize, i32)> = Vec::new();
    for (i, t) in tiles.iter().enumerate() {
        if t.improvement.as_ref().is_some_and(|m| m.kind == CITY) {
            let c = t.coordinates;
            let mut max_r = 1i32;
            for other in tiles.iter() {
                if other.ruling_city == c {
                    let r = (other.coordinates.x - c.x)
                        .abs()
                        .max((other.coordinates.y - c.y).abs());
                    if r > max_r {
                        max_r = r;
                    }
                }
            }
            city_radii.push((i, max_r.clamp(1, 5)));
        }
    }
    for (i, r) in city_radii {
        if let Some(m) = tiles[i].improvement.as_mut() {
            m.border_size = r;
        }
    }

    // Precompute ice bank level once if any ice bank exists (exact polaris.rs:466 formula)
    let ice_bank_lvl = if tiles
        .iter()
        .any(|t| t.improvement.as_ref().is_some_and(|m| m.kind == ICE_BANK))
    {
        let cap = tables
            .improvements
            .get(ICE_BANK as usize)
            .and_then(|d| d.max_level)
            .unwrap_or(0);
        let frozen_count = tiles
            .iter()
            .filter(|x| {
                x.terrain == TERRAIN_ICE
                    || (x.terrain != TERRAIN_WATER
                        && x.terrain != TERRAIN_OCEAN
                        && x.climate == POLARIS_TRIBE)
            })
            .count();
        let raw = (frozen_count as f32 / 20.0_f32).floor() as i32;
        if cap > 0 { raw.min(cap) } else { raw }
    } else {
        0
    };

    // 2a. Pass 1: Lighthouse, Bridge, ice bank, and non-Market adjacency improvements
    let mut updates: Vec<(usize, i32)> = Vec::new();
    for i in 0..n {
        let Some(m) = tiles[i].improvement.as_ref() else {
            continue;
        };
        if m.kind == CITY || m.kind == RUIN || m.kind == MARKET {
            continue;
        }
        let Some(d) = tables.improvements.get(m.kind as usize) else {
            continue;
        };
        if m.kind == LIGHTHOUSE {
            updates.push((i, tiles[i].explorers.len() as i32 + 1));
        } else if m.kind == ICE_BANK {
            updates.push((i, ice_bank_lvl));
        } else if m.kind == BRIDGE {
            let c = tiles[i].coordinates;
            let anchor = |dx: i32, dy: i32| -> bool {
                let (nx, ny) = (c.x + dx, c.y + dy);
                if nx < 0 || ny < 0 || nx >= width || ny >= height {
                    return false;
                }
                let terr = tiles[(ny * width + nx) as usize].terrain;
                terr != TERRAIN_WATER && terr != TERRAIN_OCEAN
            };
            let horizontal = !(anchor(0, -1) && anchor(0, 1)) && anchor(1, 0) && anchor(-1, 0);
            updates.push((i, i32::from(horizontal)));
        } else if !d.adjacency_improvements.is_empty() {
            let lvl = compute_adjacency_level(tiles, width, height, tables, i, d);
            updates.push((i, lvl));
        }
    }
    for (i, lvl) in updates {
        if let Some(m) = tiles[i].improvement.as_mut() {
            m.level = lvl;
        }
    }

    // 2b. Pass 2: Market (depends on adjacent Sawmill/Windmill/Forge levels from Pass 1)
    let mut market_updates: Vec<(usize, i32)> = Vec::new();
    if let Some(md) = tables.improvements.get(MARKET as usize) {
        for (i, t) in tiles.iter().enumerate() {
            if t.improvement.as_ref().is_some_and(|m| m.kind == MARKET) {
                let lvl = compute_adjacency_level(tiles, width, height, tables, i, md);
                market_updates.push((i, lvl));
            }
        }
    }
    for (i, lvl) in market_updates {
        if let Some(m) = tiles[i].improvement.as_mut() {
            m.level = lvl;
        }
    }
}

/// Give the fungi of every owner but `keep` the level they stop at. Growing gives the ruling city
/// population, which a city's own numbers already count, and the view does not show the level: a
/// fungus that starts at 0 would give it again.
fn settle_fungi(g: &mut Game, tables: &Tables, keep: Option<i32>) {
    let turn = g.current_turn;
    for i in 0..g.tiles.len() {
        let owner = g.tiles[i].owner;
        let Some(d) = g.tiles[i]
            .improvement
            .and_then(|m| tables.improvements.get(m.kind as usize))
        else {
            continue;
        };
        if Some(owner) == keep
            || !d.improvement_abilities.has("patina")
            || d.growth_rewards.iter().all(|r| r.population == 0)
        {
            continue;
        }
        // one level more with Microbes, as in economy.rs `level_for`
        let microbes = g.player(owner).is_some_and(|p| {
            p.available_tech.iter().any(|&k| {
                tables
                    .techs
                    .get(k as usize)
                    .is_some_and(|x| x.ability_unlocks.has("microbes"))
            })
        });
        let level = d.max_level.unwrap_or(0) + i32::from(microbes);
        if let Some(m) = g.tile_mut(i).improvement.as_mut() {
            m.level = level;
            m.founded = turn - level * d.growth_rate.unwrap_or(0);
        }
    }
}

/// Build a valid `Arc<Fixed>` (without touching private `Fixed::rest`) by importing a synthetic
/// checkpoint of a cleared `width` x `height` board. It states the world's own board, and in its
/// `config` the board's side and the tribes (one per seat, by seat): a world's exported state
/// must load again, and `from_view::ViewConfig::of` reads the `config` for a shadow of the world.
fn build_fixed(
    version: i32,
    mode: i32,
    map_type: i32,
    (width, height): (i32, i32),
    tribes: &[i32],
    action_limit: u64,
) -> Result<Arc<Fixed>, String> {
    let seats = tribes.len();
    if ![PERFECTION, DOMINATION, GLORY, MIGHT].contains(&mode) {
        return Err(format!("game mode {mode} outside scope (expected 1..=4)"));
    }
    if !seats_admitted(seats) {
        return Err(format!("seat count {seats} outside 2..={MAX_SEATS}"));
    }
    let checkpoint = json!({
        "schema": "engine-fast-v1",
        "config": {
            "rules": version,
            "seed": 0,
            "size": width,
            "map": map_type,
            "mode": mode,
            "tribes": tribes,
            "action_limit": action_limit,
        },
        "game": {
            "schema": 2,
            "state": {
                "naming_case": "Common",
                "naming_random_seeds": [],
                "game_skin": {"skin": 0},
                "achievements": {"active": false, "last_violent_action": [], "kill_streak": []},
                "version": version,
                "seeds": {
                    "gameplay_seed": 0,
                    "village_name_seed": 1,
                    "random_hash": null,
                    "village_name_hash": null,
                },
                "current_turn": 0,
                "current_player_index": 0,
                "current_unit_id": 1,
                "current_state": STARTED,
                "settings": {
                    "base_mode": mode,
                    "rules_mode": mode,
                    "game_type": 2,
                    "map_preset": map_type,
                    "map_size": width,
                    "difficulty": 0,
                    "opponent_count": seats - 1,
                    "disabled_tribes": [],
                    "unlocked_tribes": [],
                    "selected_skins": [],
                    "rules": {
                        "turn_limit": if mode == PERFECTION { 30 } else { 0 },
                        "score_limit": if mode == GLORY { 10000 } else { 0 },
                        "win_by_capital": mode == MIGHT,
                        "win_by_extermination": mode == MIGHT || mode == DOMINATION,
                        "allow_mirror_pick": false,
                        "allow_special_tribes": true,
                        "allow_tech_sharing": true,
                        "death_condition": 0,
                    },
                },
                "board": {"width": width, "height": height, "tiles": [], "continents": []},
                "unit_graph": {"units": [], "effect_lists": [[]]},
                "players": [],
                "current_command": 0,
                "pending_triggers": {"entries": []},
                "needs_routes": true,
            },
            "commands": 0,
            "actions": {"entries": []},
        },
        "decisions": 0,
    });
    let tiles = (0..width * height)
        .map(|i| {
            cleared_tile(Xy {
                x: i % width,
                y: i / width,
            })
        })
        .collect();
    Ok(Game::import_cleared(checkpoint, tiles)?.fixed)
}

fn make_player(id: i32, tribe: i32, tables: &Tables) -> Player {
    let color = tables
        .tribes
        .get(tribe as usize)
        .map_or(0x00FF_FFFF, |d| d.color);
    Player {
        action: PlayerAction {
            id,
            currency: 0,
            tasks: Inline::new(),
            opinions_dirty: false,
        },
        tribe,
        available_tech: Inline::new(),
        known_players: Inline::new(),
        score: 0,
        cities: 0,
        kills: 0,
        casualties: 0,
        relations: Inline::new(),
        unlocked_tech_cache: Some(Inline::new()),
        start_tile: NULL_XY,
        handicap: if id == NATURE { 0 } else { 1 },
        auto_play: id == NATURE,
        resigned_at_command: -1,
        wiped_at_command: -1,
        messages: Inline::new(),
        built_unique_improvements: Inline::new(),
        block_train_units: false,
        skin: 0,
        end_score: 0,
        color,
        tribe_mix: 0,
        climate: if id == NATURE { 0 } else { tribe },
        has_chosen_tribe: tribe != 0,
        resigned_turn: -1,
        wipe_outs: 0,
        killer_id: 0,
        killed_turn: 0,
        capital_count_cache: 0,
    }
}

fn add_starting_techs(p: &mut Player, tables: &Tables) {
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
    if !p.available_tech.contains(&0) && tables.techs.get(0).is_some() {
        let _ = p.available_tech.try_push(0);
    }
}

/// Compute `seat`'s exact `revealed_resources` bitmask via `view::write` on a 1-tile temporary
/// game (uses the engine's exact tribe-override tech tree logic).
fn compute_revealed_resources(
    fixed: &Arc<Fixed>,
    tables: &Tables,
    seat_player: &Player,
) -> Result<u32, String> {
    let mut probe_player = *seat_player;
    probe_player.start_tile = Xy { x: 0, y: 0 };
    let tmp = Game {
        width: 1,
        tiles: vec![blank_tile(Xy { x: 0, y: 0 }, TERRAIN_FIELD)].into(),
        units: Vec::new().into(),
        players: vec![probe_player],
        current_turn: 0,
        current_player_index: 0,
        current_unit_id: 1,
        current_state: STARTED,
        current_command: 0,
        needs_routes: false,
        decisions: 0,
        commands: 0,
        actions: Vec::new(),
        triggers: Vec::new(),
        effect_lists: vec![Inline::new()].into(),
        memory: Arc::new(Memory::default()),
        seeds: Seeds {
            gameplay_seed: 0,
            village_name_seed: 1,
            random_hash: None,
            village_name_hash: None,
        },
        naming_seeds: VecDeque::new(),
        fixed: Arc::clone(fixed),
        side: Arc::new(Side {
            names: vec![None],
            shorelines: vec![None],
            upgrade_tech: vec![serde_json::Value::Null],
            players: vec![PlayerSide::default()],
        }),
    };
    let mut v = View::default();
    view::write(&tmp, tables, seat_player.action.id, &mut v)?;
    Ok(v.revealed_resources)
}

/// Pick a distinct on-board dummy `start_tile` for an eliminated opponent on a 100%-explored
/// board without aliasing `seat`'s capital or crediting `seat` with an extra capital in
/// `turns::winner`.
fn pick_eliminated_start_tile(tiles: &[Tile], seat: i32, placed_capitals: &[Xy]) -> Xy {
    tiles
        .iter()
        .find(|t| t.owner == 0 && !placed_capitals.contains(&t.coordinates))
        .or_else(|| tiles.iter().find(|t| t.owner == 0))
        .or_else(|| {
            tiles
                .iter()
                .find(|t| t.owner != seat && !placed_capitals.contains(&t.coordinates))
        })
        .or_else(|| tiles.iter().find(|t| t.owner != seat))
        .or_else(|| tiles.iter().find(|t| !placed_capitals.contains(&t.coordinates)))
        .map_or(Xy { x: 0, y: 0 }, |t| t.coordinates)
}

/// Build a fully sanitized, engine-valid determinized `Game` from a 2-player `src`, strictly
/// preserving `seat`'s public view and overwriting every hidden part from `spec`.
pub fn determinize_game(
    src: &Game,
    tables: &Tables,
    seat: i32,
    spec: &DeterminizeSpec<'_>,
) -> Result<Game, String> {
    let playable = src
        .players
        .iter()
        .filter(|p| p.action.id != 0 && p.action.id != NATURE)
        .count();
    if playable != 2 {
        return Err(format!(
            "determinize_slot supports 2-player games: the game has {playable} seats (use \
             build_world_from_view or load_view_of)"
        ));
    }
    let n = src.tiles.len();
    let width = src.width as usize;
    if width == 0 || n == 0 || !n.is_multiple_of(width) {
        return Err("invalid board dimensions".into());
    }
    let height = (n / width) as i32;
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

    let mut pub_view = View::default();
    view::write(src, tables, seat, &mut pub_view)?;
    let revealed_res = pub_view.revealed_resources;
    let rainbow = tables
        .tribes
        .get(seat_player.tribe as usize)
        .is_some_and(|d| d.tribe_abilities.has("rainbowvision"));

    let opp_id = src
        .players
        .iter()
        .find(|p| p.action.id != seat && p.action.id != 0 && p.action.id != NATURE)
        .map(|p| p.action.id)
        .ok_or("opponent not found in 2-player game")?;
    let opp_seats = [opp_id];
    let seat_met_opp = seat_player.known_players.contains(&opp_id);
    let seat_rel_opp = seat_player
        .relation(opp_id)
        .copied()
        .unwrap_or(Relation::DEFAULT);
    let opp_embassy_ours = src
        .player(opp_id)
        .and_then(|p| p.relation(seat))
        .map_or(0, |r| r.embassy_level);

    let mut g = src.clone();

    // 1. Wipe all hidden global state, command/decision counts, Fixed/continents, RNG seeds,
    // display data, memory, and other players' triggers
    // (the map type is public; an unmet opponent's tribe is not, see step 7)
    let map_type = src.start_config()["map"].as_i64().map_or(2, |m| m as i32);
    let mut seat_tribes = [
        (seat, seat_player.tribe),
        (
            opp_id,
            src.player(opp_id)
                .filter(|_| seat_met_opp)
                .map_or(DEFAULT_TRIBE, |p| p.tribe),
        ),
    ];
    seat_tribes.sort_unstable();
    g.fixed = build_fixed(
        src.fixed.version,
        src.fixed.rules_mode as i32,
        map_type,
        (src.width, height),
        &seat_tribes.map(|(_, tribe)| tribe),
        src.fixed.action_limit,
    )?;
    g.commands = 0;
    g.current_command = 0;
    g.decisions = 0;
    g.seeds = Seeds {
        gameplay_seed: spec.rng_seed,
        village_name_seed: spec.rng_seed.wrapping_add(1),
        random_hash: None,
        village_name_hash: None,
    };
    g.naming_seeds = make_naming_seeds(spec.rng_seed);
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

    struct SavedOwnUnit {
        tile_idx: usize,
        unit: Unit,
        effects: Inline<i64, 9>,
        passenger: Option<(Unit, Inline<i64, 9>, bool)>, // (unit, fx, shared_fx_slot)
    }
    struct SavedEnemyUnit {
        tile_idx: usize,
        kind: i32,
        owner: i32,
        coords: Xy,
        disp_hp: i32,
        veteran: bool,
        xp: i32,
    }
    let mut preserved_own: Vec<SavedOwnUnit> = Vec::new();
    let mut preserved_enemy: Vec<SavedEnemyUnit> = Vec::new();

    for (i, &is_exp) in explored.iter().enumerate() {
        if !is_exp {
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
                Some((pu, pfx, u.effects == pu.effects))
            });
            preserved_own.push(SavedOwnUnit {
                tile_idx: i,
                unit: *u,
                effects: fx,
                passenger: pass,
            });
        } else {
            // as view.rs shows it: at peace with the unit's own owner, who need not be the opponent
            let at_peace = u.owner != 0
                && seat_player
                    .relation(u.owner)
                    .is_some_and(|r| r.state == PEACE);
            if fx.contains(&INVISIBLE) && !at_peace {
                continue;
            }
            let disp_hp = ((u.health as u16).div_ceil(10) as i32).max(1);
            preserved_enemy.push(SavedEnemyUnit {
                tile_idx: i,
                kind: u.kind,
                owner: u.owner,
                coords: u.coordinates,
                disp_hp,
                veteran: u.promotion_level != 0,
                xp: u.xp,
            });
        }
    }

    // 3. Sanitize explored tiles and completely rebuild unexplored tiles from belief spec
    let mut opp_visible_capital: Option<usize> = None;
    let mut seat_capital_xy = seat_player.start_tile;
    for (i, &is_exp) in explored.iter().enumerate() {
        if is_exp && src.tiles[i].capital_of == seat {
            seat_capital_xy = src.tiles[i].coordinates;
        }
        if is_exp && src.tiles[i].capital_of == opp_id {
            opp_visible_capital = Some(i);
        }
    }

    {
        let current_turn = g.current_turn;
        let tiles = g.tiles_mut();
        for i in 0..n {
            let x = (i % width) as i32;
            let y = (i / width) as i32;
            let c = Xy { x, y };
            if explored[i] {
                let tile = &mut tiles[i];
                tile.unit = None;
                // an index into the real board's continents, which the world does not record
                tile.continent = None;
                tile.explorers.clear();
                let _ = tile.explorers.try_push(seat);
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
                    tile.resource = None;
                }
                if tile.owner != seat {
                    tile.last_population_check = 0;
                    tile.available_population = 0;
                    if let Some(ref mut m) = tile.improvement {
                        if m.kind == CITY {
                            let mut pub_rewards = Counts::default();
                            for _ in 0..m.rewards.count(CITY_WALL) {
                                let _ = pub_rewards.try_push(CITY_WALL);
                            }
                            for _ in 0..m.rewards.count(PARK) {
                                let _ = pub_rewards.try_push(PARK);
                            }
                            for _ in 0..m.rewards.count(SUPER_UNIT) {
                                let _ = pub_rewards.try_push(SUPER_UNIT);
                            }
                            let parks = pub_rewards.count(PARK) as i32;
                            // Preserve public ROBBED city effect so Cloaks cannot infiltrate twice
                            let was_robbed = m.effects.contains(&ROBBED);
                            m.founder = tile.owner;
                            m.founded = 0;
                            m.xp = 0;
                            m.population = if tile.owner == 0 {
                                0
                            } else {
                                (m.level.max(1) * (m.level.max(1) + 1)) / 2 + 1
                            };
                            m.production = 1 + parks;
                            m.base_score = if tile.owner == 0 { 0 } else { 100 };
                            m.border_size = 1;
                            m.upgrade = 0;
                            m.connected_to_capital_of_player = 0;
                            m.named = tile.owner != 0;
                            m.rewards = pub_rewards;
                            m.effects.clear();
                            if was_robbed {
                                let _ = m.effects.try_push(ROBBED);
                            }
                        } else {
                            m.founder = tile.owner;
                            // the view shows no temple level: one that starts now, as
                            // `make_other_improvement` builds it (`settle_fungi` does the fungi)
                            let patina = tables
                                .improvements
                                .get(m.kind as usize)
                                .is_some_and(|d| d.improvement_abilities.has("patina"));
                            m.founded = if patina { current_turn } else { 0 };
                            if patina {
                                m.level = 0;
                            }
                            m.xp = 0;
                            m.named = false;
                            m.effects.clear();
                        }
                    }
                }
            } else {
                let terr = valid_terrain(spec.terrain[i]);
                let mut tile = blank_tile(c, terr);
                let imp_raw = i32::from(spec.improvement[i]);
                let belief_oid = resolve_opp_owner(spec.owner[i], seat, &opp_seats);
                let has_ruin_hint = rainbow
                    && src.tiles[i]
                        .improvement
                        .as_ref()
                        .is_some_and(|m| m.kind == RUIN);
                if has_ruin_hint {
                    tile.improvement = Some(make_other_improvement(tables, RUIN, 0, current_turn));
                } else if imp_raw == CITY && terr != TERRAIN_WATER && terr != TERRAIN_OCEAN {
                    if let Some(oid) = belief_oid {
                        let lvl = i32::from(spec.city_level[i]).clamp(1, 7);
                        tile.owner = oid;
                        tile.ruling_city = c;
                        tile.improvement = Some(make_city_improvement(oid, lvl, true));
                    } else {
                        tile.owner = 0;
                        tile.ruling_city = NULL_XY;
                        tile.improvement = Some(make_city_improvement(0, 1, false));
                    }
                } else if imp_raw == RUIN && belief_oid.is_none() && !rainbow {
                    tile.improvement = Some(make_other_improvement(tables, RUIN, 0, current_turn));
                } else if let Some(oid) = belief_oid {
                    tile.owner = oid;
                    if imp_raw == ROAD && (terr == TERRAIN_FIELD || terr == TERRAIN_FOREST) {
                        tile.has_road = true;
                    } else if valid_improvement_for_terrain(tables, imp_raw, terr) {
                        tile.improvement =
                            Some(make_other_improvement(tables, imp_raw, oid, current_turn));
                    }
                }
                if tile.improvement.is_none() {
                    tile.resource = valid_resource_for_terrain(tables, spec.resource[i], terr);
                }
                tiles[i] = tile;
            }
        }
    }

    // 4. Repair visible ruling_city pointers into fog + ensure opponent capital and borders
    repair_ruling_city_fog(
        g.tiles_mut(),
        &explored,
        width,
        seat,
        &opp_seats,
        spec.city_level,
    );

    let mut opp_eliminated = false;
    let opp_capital_xy = if let Some(cap_i) = opp_visible_capital {
        g.tiles[cap_i].coordinates
    } else {
        let mut best_city: Option<(i32, usize)> = None;
        for (i, &is_exp) in explored.iter().enumerate() {
            if !is_exp
                && g.tiles[i].owner == opp_id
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
            (0..n).filter(|&i| !explored[i]).max_by_key(|&i| {
                let c = g.tiles[i].coordinates;
                let no_ruin = i32::from(!(rainbow && g.tiles[i].improvement.as_ref().is_some_and(|m| m.kind == RUIN)));
                let dist = (c.x - seat_capital_xy.x).abs() + (c.y - seat_capital_xy.y).abs();
                (no_ruin, dist)
            })
        };
        if let Some(ci) = cap_idx {
            let t = g.tile_mut(ci);
            if t.terrain == TERRAIN_WATER || t.terrain == TERRAIN_OCEAN {
                t.terrain = TERRAIN_FIELD;
                t.altitude = 1;
            }
            t.owner = opp_id;
            t.capital_of = opp_id;
            t.ruling_city = t.coordinates;
            t.resource = None;
            let lvl = t
                .improvement
                .as_ref()
                .filter(|m| m.kind == CITY)
                .map_or(1, |m| m.level.max(1));
            t.improvement = Some(make_city_improvement(opp_id, lvl, true));
            t.coordinates
        } else if let Some(ci) = (0..n).find(|&i| {
            g.tiles[i].owner == opp_id
                && g.tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
        }) {
            g.tiles[ci].coordinates
        } else {
            opp_eliminated = true;
            pick_eliminated_start_tile(&g.tiles, seat, &[seat_capital_xy])
        }
    };

    let opp_cities: Vec<Xy> = (0..n)
        .filter(|&i| {
            g.tiles[i].owner == opp_id
                && g.tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
        })
        .map(|i| g.tiles[i].coordinates)
        .collect();
    {
        let tiles = g.tiles_mut();
        for city_xy in &opp_cities {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nx = city_xy.x + dx;
                    let ny = city_xy.y + dy;
                    if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height {
                        continue;
                    }
                    let ni = (ny as usize) * width + (nx as usize);
                    if !explored[ni] && tiles[ni].owner == 0 {
                        tiles[ni].owner = opp_id;
                        tiles[ni].ruling_city = *city_xy;
                    }
                }
            }
        }
        for i in 0..n {
            if !explored[i] && tiles[i].owner == opp_id && tiles[i].ruling_city == NULL_XY {
                if let Some(&nearest) = opp_cities.iter().min_by_key(|c| {
                    (c.x - tiles[i].coordinates.x).abs() + (c.y - tiles[i].coordinates.y).abs()
                }) {
                    tiles[i].ruling_city = nearest;
                } else {
                    tiles[i].owner = 0;
                    if tiles[i]
                        .improvement
                        .as_ref()
                        .is_some_and(|m| m.kind != RUIN)
                    {
                        tiles[i].improvement = None;
                    }
                }
            }
        }
    }

    reconcile_improvement_levels_and_borders(g.tiles_mut(), width as i32, height, tables);

    // 5. Rebuild units and effect_lists cleanly from scratch (zero leaked unit IDs, unique
    // mutable effect slots per unit, remapped leader/follower chains for preserved own units)
    let mut pool = UnitPool::new();

    // 5a. Re-insert seat's own units with remapped leader/follower unit IDs
    let mut id_map: Vec<(u32, u32)> = Vec::with_capacity(preserved_own.len());
    let mut own_nodes: Vec<usize> = Vec::with_capacity(preserved_own.len());
    for su in preserved_own {
        let fx_idx = pool.alloc_fx(su.effects);
        let pass_node = su.passenger.map(|(mut pu, pfx, shared_fx)| {
            pu.id = pool.next_uid;
            pool.next_uid += 1;
            pu.leader = 0;
            pu.follower = 0;
            pu.passenger = None;
            pu.effects = if shared_fx { fx_idx } else { pool.alloc_fx(pfx) };
            let pn = pool.units.len() as u32;
            pool.units.push(pu);
            pn
        });
        let mut u = su.unit;
        let old_id = u.id;
        let new_id = pool.next_uid;
        pool.next_uid += 1;
        id_map.push((old_id, new_id));
        u.id = new_id;
        u.passenger = pass_node;
        u.effects = fx_idx;
        let node = pool.units.len();
        pool.units.push(u);
        own_nodes.push(node);
        g.set_unit_at(su.tile_idx, Some(node as u32));
    }
    let remap_id = |old: u32| -> u32 {
        if old == 0 {
            0
        } else {
            id_map
                .iter()
                .find_map(|&(o, new)| (o == old).then_some(new))
                .unwrap_or(0)
        }
    };
    for node in own_nodes {
        let l = remap_id(pool.units[node].leader);
        let f = remap_id(pool.units[node].follower);
        pool.units[node].leader = l;
        pool.units[node].follower = f;
    }

    let opp_city_cap: Vec<(Xy, i32)> = (0..n)
        .filter(|&i| {
            g.tiles[i].owner == opp_id
                && g.tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
        })
        .map(|i| {
            (
                g.tiles[i].coordinates,
                g.tiles[i].improvement.as_ref().map_or(1, |m| m.level),
            )
        })
        .collect();
    let mut opp_city_used = vec![0i32; opp_city_cap.len()];
    let opp_home_fallback = if opp_city_cap.is_empty() {
        NULL_XY
    } else {
        opp_capital_xy
    };

    // 5b. Re-insert visible enemy units on explored tiles (attaching passengers to carriers!)
    for su in preserved_enemy {
        let home = if su.owner == opp_id {
            assign_home_city(&opp_city_cap, &mut opp_city_used, su.coords, opp_home_fallback)
        } else {
            NULL_XY
        };
        if let Some(node) = pool.spawn_unit(
            tables,
            SpawnUnitParams {
                kind: su.kind,
                owner: su.owner,
                coords: su.coords,
                home,
                disp_hp: su.disp_hp,
                veteran: su.veteran,
                xp: su.xp,
                moved: false,
                attacked: false,
                effects: Inline::new(),
                explicit_passenger: None,
                force_invisible: false,
                current_turn: g.current_turn,
            },
        ) {
            g.set_unit_at(su.tile_idx, Some(node));
        }
    }

    // 5c. Spawn belief-sampled hidden enemy units on unexplored tiles (skip if opp eliminated)
    if !opp_eliminated {
        for (i, &is_exp) in explored.iter().enumerate() {
            if is_exp || g.tiles[i].unit.is_some() {
                continue;
            }
            let uk = i32::from(spec.unit_kind[i]);
            if !is_spawnable_sampled_unit(tables, uk) {
                continue;
            }
            if !unit_terrain_compatible(tables, uk, g.tiles[i].terrain, &g.tiles[i].effects) {
                continue;
            }
            let resolved_owner = if spec.unit_owner[i] > 0 {
                resolve_opp_owner(spec.unit_owner[i], seat, &opp_seats)
            } else {
                Some(opp_id)
            };
            let Some(oid) = resolved_owner else {
                continue;
            };
            let udata = tables.units.get(uk as usize).unwrap();
            let is_hide = udata.unit_abilities.has("hide");
            if udata.unit_abilities.has("infiltrate")
                && g.tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
                && g.tiles[i].owner != 0
                && g.tiles[i].owner != oid
            {
                continue;
            }
            let c = g.tiles[i].coordinates;
            let home = assign_home_city(&opp_city_cap, &mut opp_city_used, c, opp_home_fallback);
            let disp_hp = i32::from(spec.unit_health[i]).max(1);
            if let Some(node) = pool.spawn_unit(
                tables,
                SpawnUnitParams {
                    kind: uk,
                    owner: oid,
                    coords: c,
                    home,
                    disp_hp,
                    veteran: false,
                    xp: 0,
                    moved: false,
                    attacked: false,
                    effects: Inline::new(),
                    explicit_passenger: None,
                    force_invisible: is_hide,
                    current_turn: g.current_turn,
                },
            ) {
                g.set_unit_at(i, Some(node));
            }
        }
    }

    g.current_unit_id = pool.next_uid;
    g.units = pool.units.into();
    g.effect_lists = pool.effects.into();

    // 6. Rebuild opponent explored mask deterministically from determinized opponent cities/units
    let mut opp_vision_centers: Vec<Xy> = (0..n)
        .filter(|&i| {
            g.tiles[i].owner == opp_id
                || g.tiles[i]
                    .unit
                    .and_then(|u| g.units.get(u as usize))
                    .is_some_and(|u| u.owner == opp_id)
        })
        .map(|i| g.tiles[i].coordinates)
        .collect();
    if !opp_eliminated {
        opp_vision_centers.push(opp_capital_xy);
    }
    {
        let tiles = g.tiles_mut();
        for center in &opp_vision_centers {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nx = center.x + dx;
                    let ny = center.y + dy;
                    if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height {
                        continue;
                    }
                    let ni = (ny as usize) * width + (nx as usize);
                    if !tiles[ni].explorers.contains(&opp_id) {
                        let _ = tiles[ni].explorers.try_push(opp_id);
                    }
                }
            }
        }
    }

    // 7. Sanitize opponent Player struct (and seat's relation cooldown) from belief + public state
    let opp_city_count = (0..n)
        .filter(|&i| {
            g.tiles[i].owner == opp_id
                && g.tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
        })
        .count() as i32;
    let opp_cap_count = (0..n)
        .filter(|&i| {
            g.tiles[i].capital_of != 0 && g.tiles[i].capital_of != NATURE && g.tiles[i].owner == opp_id
        })
        .count() as i64;
    let current_turn = g.current_turn;

    if let Some(sp) = g.players.iter_mut().find(|p| p.action.id == seat) {
        if seat_met_opp {
            sp.relations.clear();
            let _ = sp.relations.try_push((
                opp_id,
                relation_with_state(seat_rel_opp.state, seat_rel_opp.embassy_level, current_turn),
            ));
        } else {
            sp.relations.clear();
        }
    }

    if let Some(p) = g.players.iter_mut().find(|p| p.action.id == opp_id) {
        // When opponent is unmet, wipe its hidden tribe/climate/color so starting techs never leak!
        if !seat_met_opp {
            p.tribe = DEFAULT_TRIBE;
            p.climate = DEFAULT_TRIBE;
            p.color = tables
                .tribes
                .get(DEFAULT_TRIBE as usize)
                .map_or(0x00FF_FFFF, |d| d.color);
            p.score = spec.opp_score.max(0);
        }
        p.action.currency = spec.opp_stars.max(0);
        p.action.tasks.clear();
        p.action.opinions_dirty = false;
        p.available_tech.clear();
        add_starting_techs(p, tables);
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
        // the seat knows what it sent, and the menu does not let it offer peace twice
        p.messages.retain(|m| m.sender == seat);
        p.block_train_units = false;
        p.wiped_at_command = if opp_eliminated || opp_city_count == 0 {
            0
        } else {
            -1
        };
        p.known_players.clear();
        p.relations.clear();
        if seat_met_opp {
            let _ = p.known_players.try_push(seat);
            // Keep opponent's embassy_level = seat's embassy in opp capital (NOT seat's embassy_level!)
            let _ = p.relations.try_push((
                seat,
                relation_with_state(seat_rel_opp.state, opp_embassy_ours, current_turn),
            ));
        }
    }

    g.set_teams(engine_fast::from_view::teams(src).as_deref())?;
    settle_fungi(&mut g, tables, Some(seat));
    g.tiles.forget_kept();
    Ok(g)
}

/// Build a fresh, engine-valid `Game` **purely from `pub_view` + `belief`** (never reading any
/// source `Game`), using the default `action_limit` (1200).
pub fn build_game_from_view(
    tables: &Tables,
    pub_view: &PublicViewSpec<'_>,
    belief: &WorldBeliefSpec<'_>,
) -> Result<Game, String> {
    build_game_from_view_with_limit(tables, pub_view, belief, DEFAULT_ACTION_LIMIT)
}

/// Build a fresh, engine-valid `Game` **purely from `pub_view` + `belief`** with an explicit
/// decision `action_limit`.
pub fn build_game_from_view_with_limit(
    tables: &Tables,
    pub_view: &PublicViewSpec<'_>,
    belief: &WorldBeliefSpec<'_>,
    action_limit: i32,
) -> Result<Game, String> {
    // -------------------------------------------------------------------------
    // 1. Validate dimensions, seats, and array lengths (with checked arithmetic)
    // -------------------------------------------------------------------------
    if pub_view.width <= 0 || pub_view.height <= 0 {
        return Err("invalid board dimensions".into());
    }
    if action_limit <= 0 {
        return Err("action_limit must be positive".into());
    }
    let width = pub_view.width as usize;
    let height = pub_view.height as usize;
    let n = width
        .checked_mul(height)
        .ok_or("board dimensions overflow")?;
    if n > i16::MAX as usize {
        return Err(format!("board tile count {n} exceeds i16::MAX"));
    }
    let expected_tiles = TILE_PLANES
        .len()
        .checked_mul(n)
        .ok_or("tiles buffer size overflow")?;
    if pub_view.tiles.len() != expected_tiles {
        return Err(format!(
            "tiles length mismatch (got {}, expected {expected_tiles})",
            pub_view.tiles.len()
        ));
    }
    if !matches!(pub_view.scalars.len(), 3 | 5 | 6) {
        return Err(format!(
            "scalars length {} must be 3, 5, or 6 (SCALAR_FIELDS = {})",
            pub_view.scalars.len(),
            SCALAR_FIELDS.len()
        ));
    }
    if !pub_view.players.len().is_multiple_of(PLAYER_FIELDS.len()) {
        return Err(format!(
            "players length {} is not a multiple of {}",
            pub_view.players.len(),
            PLAYER_FIELDS.len()
        ));
    }
    let check_opt_plane = |name: &str, opt: Option<&[i16]>| -> Result<(), String> {
        if let Some(a) = opt {
            if a.len() != n {
                return Err(format!(
                    "{name} length mismatch (got {}, expected {n})",
                    a.len()
                ));
            }
        }
        Ok(())
    };
    check_opt_plane("city_work", pub_view.city_work)?;
    check_opt_plane("city_units", pub_view.city_units)?;
    check_opt_plane("city_siege", pub_view.city_siege)?;
    check_opt_plane("border_edges", pub_view.border_edges)?;
    check_opt_plane("hidden_enemy_nearby", pub_view.hidden_enemy_nearby)?;
    // (the seats the progression row has room for, which its layout follows)
    let mut prog_seats = 0;
    if let Some(prog) = pub_view.progression {
        let fits = ROOM.into_iter().find(|&s| progression_len(s) == prog.len());
        prog_seats = fits.ok_or_else(|| {
            format!(
                "progression length mismatch (got {}, expected {:?} for {ROOM:?} seats)",
                prog.len(),
                ROOM.map(progression_len).collect::<Vec<_>>()
            )
        })?;
    }

    if belief.terrain.len() != n
        || belief.resource.len() != n
        || belief.improvement.len() != n
        || belief.owner.len() != n
        || belief.unit_kind.len() != n
        || belief.unit_owner.len() != n
        || belief.unit_health.len() != n
        || belief.city_level.len() != n
    {
        return Err(format!("belief array length mismatch (expected {n})"));
    }
    check_opt_plane("hidden_unit_kind", belief.hidden_unit_kind)?;
    check_opt_plane("hidden_unit_owner", belief.hidden_unit_owner)?;
    check_opt_plane("hidden_unit_health", belief.hidden_unit_health)?;

    let seat = pub_view.seat;
    let seat_ids = 1..=MAX_SEATS as i32;
    if !seat_ids.contains(&seat) {
        return Err(format!("viewer seat {seat} out of range {seat_ids:?}"));
    }
    if pub_view.scalars[0] > 0 && pub_view.scalars[0] != seat {
        return Err(format!(
            "scalars[0] viewer ({}) disagrees with seat ({seat})",
            pub_view.scalars[0]
        ));
    }

    let num_opps = belief.opp_seats.len();
    if !seats_admitted(num_opps + 1) {
        return Err(format!(
            "opp_seats count {num_opps} out of range 1..=5 (2–6 player games)"
        ));
    }
    for (idx, &oid) in belief.opp_seats.iter().enumerate() {
        if !seat_ids.contains(&oid) || oid == seat {
            return Err(format!("invalid opponent seat {oid} for viewer {seat}"));
        }
        if belief.opp_seats[..idx].contains(&oid) {
            return Err(format!("duplicate opponent seat {oid}"));
        }
    }
    if belief.opp_tribes.len() != num_opps
        || belief.opp_stars.len() != num_opps
        || belief.opp_score.len() != num_opps
    {
        return Err(format!(
            "opponent scalar arrays must match opp_seats length ({num_opps})"
        ));
    }
    if !belief.opp_tech.is_empty() && !belief.opp_tech.len().is_multiple_of(num_opps) {
        return Err(format!(
            "opp_tech length {} not divisible by num_opps ({num_opps})",
            belief.opp_tech.len()
        ));
    }
    let opp_tech_stride = belief.opp_tech.len() / num_opps;
    if let Some(oe) = belief.opp_explored {
        let expected_oe = num_opps
            .checked_mul(n)
            .ok_or("opp_explored buffer size overflow")?;
        if oe.len() != expected_oe {
            return Err(format!(
                "opp_explored length mismatch (got {}, expected {expected_oe})",
                oe.len()
            ));
        }
    }

    let valid_seat_id = |id: i32| -> bool {
        id == 0 || id == NATURE || id == seat || belief.opp_seats.contains(&id)
    };

    let current_turn = pub_view.scalars[1].max(0);
    let own_stars = pub_view.scalars[2].max(0);

    let plane = |p: usize| -> &[i16] { &pub_view.tiles[p * n..(p + 1) * n] };
    let p_explored = plane(P_EXPLORED);
    let p_terrain = plane(P_TERRAIN);
    let p_climate = plane(P_CLIMATE);
    let p_resource = plane(P_RESOURCE);
    let p_imp = plane(P_IMPROVEMENT);
    let p_imp_level = plane(P_IMP_LEVEL);
    let p_owner = plane(P_OWNER);
    let p_capital = plane(P_CAPITAL);
    let p_ruling = plane(P_RULING);
    let p_road = plane(P_ROAD);
    let p_route = plane(P_ROUTE);
    let p_effects = plane(P_EFFECTS);
    let p_ruin_hint = plane(P_RUIN_HINT);
    let p_unit_kind = plane(P_UNIT_KIND);
    let p_unit_owner = plane(P_UNIT_OWNER);
    let p_unit_health = plane(P_UNIT_HEALTH);
    let p_unit_vet = plane(P_UNIT_VETERAN);
    let p_unit_effects = plane(P_UNIT_EFFECTS);
    let p_unit_pass = plane(P_UNIT_PASSENGER);
    let p_unit_moved = plane(P_UNIT_MOVED);
    let p_unit_attacked = plane(P_UNIT_ATTACKED);
    let p_unit_kills = plane(P_UNIT_KILLS);
    let p_unit_home = plane(P_UNIT_HOME);
    let p_city_pop = plane(P_CITY_POP);
    let p_city_conn = plane(P_CITY_CONN);
    let p_city_prog = plane(P_CITY_PROG);
    let p_city_wall = plane(P_CITY_WALL);
    let p_city_parks = plane(P_CITY_PARKS);
    let p_city_super = plane(P_CITY_SUPER);

    // -------------------------------------------------------------------------
    // 2. Parse & validate public player rows (own seat + met opponents)
    // -------------------------------------------------------------------------
    #[derive(Clone, Copy)]
    struct MetOpponent {
        seat: i32,
        tribe: i32,
        relation: i32,
        score: i64,
        row_idx: usize,
    }
    let mut own_tribe = DEFAULT_TRIBE;
    let mut own_score = 0i64;
    let mut met_opps: Vec<MetOpponent> = Vec::new();
    for (row_idx, row) in pub_view
        .players
        .as_chunks::<{ PLAYER_FIELDS.len() }>()
        .0
        .iter()
        .enumerate()
    {
        let r_seat = row[0] as i32;
        if r_seat <= 0 || r_seat == NATURE {
            continue;
        }
        if !valid_seat_id(r_seat) {
            return Err(format!(
                "pub_view.players row {row_idx} names seat {r_seat}, which is not in {{seat={seat}}} U opp_seats {:?}",
                belief.opp_seats
            ));
        }
        let r_tribe = valid_tribe(tables, row[1] as i32);
        let r_rel = row[2] as i32;
        let r_score = row[3].max(0);
        if r_seat == seat {
            own_tribe = r_tribe;
            own_score = r_score;
        } else if !met_opps.iter().any(|m| m.seat == r_seat) {
            met_opps.push(MetOpponent {
                seat: r_seat,
                tribe: r_tribe,
                relation: r_rel,
                score: r_score,
                row_idx,
            });
        }
    }

    met_opps.sort_by_key(|m| m.seat);
    let met_of = |oid: i32| -> Option<MetOpponent> {
        met_opps.iter().copied().find(|m| m.seat == oid)
    };
    let at_peace_with = |oid: i32| -> bool { met_of(oid).is_some_and(|m| m.relation == PEACE) };
    let opp_tribe = |k: usize| -> i32 {
        met_of(belief.opp_seats[k])
            .map_or_else(|| valid_tribe(tables, belief.opp_tribes[k]), |m| m.tribe)
    };
    let mut seat_tribes: Vec<(i32, i32)> = (0..num_opps)
        .map(|k| (belief.opp_seats[k], opp_tribe(k)))
        .collect();
    seat_tribes.push((seat, own_tribe));
    seat_tribes.sort_unstable();
    let fixed = build_fixed(
        124,
        pub_view.mode,
        pub_view.map_type,
        (pub_view.width, pub_view.height),
        &seat_tribes
            .iter()
            .map(|&(_, tribe)| tribe)
            .collect::<Vec<_>>(),
        action_limit as u64,
    )?;
    if let Some(&to) = pub_view
        .peace_offers
        .iter()
        .find(|&&to| met_of(to).is_none() || at_peace_with(to))
    {
        return Err(format!(
            "peace offer to seat {to}, which is not a met opponent out of peace"
        ));
    }

    let mut seat_player = make_player(seat, own_tribe, tables);
    seat_player.action.currency = own_stars;
    seat_player.score = own_score;
    for &raw_tid in pub_view.tech {
        if raw_tid < 0 {
            continue;
        }
        let tid = i32::from(raw_tid);
        if tables.techs.get(tid as usize).is_some() && !seat_player.available_tech.contains(&tid) {
            let _ = seat_player.available_tech.try_push(tid);
        }
    }
    if seat_player.available_tech.is_empty() {
        add_starting_techs(&mut seat_player, tables);
    }
    seat_player.unlocked_tech_cache = Some(seat_player.available_tech);

    let revealed_res = compute_revealed_resources(&fixed, tables, &seat_player)?;
    let rainbow = tables
        .tribes
        .get(own_tribe as usize)
        .is_some_and(|d| d.tribe_abilities.has("rainbowvision"));

    // -------------------------------------------------------------------------
    // 3. Build tiles (explored strictly from pub_view, unexplored strictly from belief)
    // -------------------------------------------------------------------------
    let explored: Vec<bool> = (0..n).map(|i| p_explored[i] > 0).collect();
    let mut tiles: Vec<Tile> = Vec::with_capacity(n);

    for i in 0..n {
        let x = (i % width) as i32;
        let y = (i / width) as i32;
        let c = Xy { x, y };
        if explored[i] {
            let tile_owner = i32::from(p_owner[i]).max(0);
            let tile_cap = i32::from(p_capital[i]).max(0);
            let unit_own = i32::from(p_unit_owner[i]).max(0);
            if !valid_seat_id(tile_owner) {
                return Err(format!(
                    "explored tile {i} has owner {tile_owner} outside roster {{seat={seat}}} U {:?}",
                    belief.opp_seats
                ));
            }
            if !valid_seat_id(tile_cap) {
                return Err(format!(
                    "explored tile {i} has capital_of {tile_cap} outside roster {{seat={seat}}} U {:?}",
                    belief.opp_seats
                ));
            }
            if i32::from(p_unit_kind[i]) > 0 && !valid_seat_id(unit_own) {
                return Err(format!(
                    "explored tile {i} has unit_owner {unit_own} outside roster {{seat={seat}}} U {:?}",
                    belief.opp_seats
                ));
            }

            let terr = valid_terrain(p_terrain[i]);
            let mut tile = blank_tile(c, terr);
            tile.climate = i32::from(p_climate[i]).max(0);
            tile.owner = tile_owner;
            tile.capital_of = tile_cap;
            let r_idx = i32::from(p_ruling[i]);
            if r_idx >= 0 && (r_idx as usize) < n {
                tile.ruling_city = Xy {
                    x: r_idx % pub_view.width,
                    y: r_idx / pub_view.width,
                };
            }
            tile.has_road = p_road[i] > 0;
            tile.has_route = p_route[i] > 0;
            tile.had_route = tile.has_route;
            tile.effects = unpack_tile_effects(p_effects[i]);
            let _ = tile.explorers.try_push(seat);

            let imp_kind = i32::from(p_imp[i]);
            if imp_kind > 0 && tables.improvements.get(imp_kind as usize).is_some() {
                if imp_kind == CITY {
                    let lvl = i32::from(p_imp_level[i]).max(1);
                    let mut m = make_city_improvement(tile.owner, lvl, tile.owner != 0);
                    let mut pub_rewards = Counts::default();
                    if p_city_wall[i] > 0 {
                        pub_rewards.try_push(CITY_WALL)?;
                    }
                    let parks_cnt = i32::from(p_city_parks[i]).clamp(0, 255);
                    if i32::from(p_city_parks[i]) > 255 {
                        return Err(format!(
                            "city_parks[{i}] = {} exceeds maximum 255",
                            p_city_parks[i]
                        ));
                    }
                    for _ in 0..parks_cnt {
                        pub_rewards.try_push(PARK)?;
                    }
                    let super_cnt = i32::from(p_city_super[i]).clamp(0, 255);
                    if i32::from(p_city_super[i]) > 255 {
                        return Err(format!(
                            "city_super_units[{i}] = {} exceeds maximum 255",
                            p_city_super[i]
                        ));
                    }
                    for _ in 0..super_cnt {
                        pub_rewards.try_push(SUPER_UNIT)?;
                    }
                    let parks = pub_rewards.count(PARK) as i32;
                    m.rewards = pub_rewards;
                    m.production = 1 + parks;
                    if tile.owner == seat && p_city_conn[i] >= 0 {
                        m.population = i32::from(p_city_pop[i]);
                        m.xp = i32::from(p_city_prog[i]);
                        m.connected_to_capital_of_player = i32::from(p_city_conn[i]);
                    }
                    if tile.ruling_city == NULL_XY && tile.owner != 0 {
                        tile.ruling_city = c;
                    }
                    tile.improvement = Some(m);
                } else {
                    let mut m =
                        make_other_improvement(tables, imp_kind, tile.owner, current_turn);
                    if p_imp_level[i] >= 0 {
                        m.level = i32::from(p_imp_level[i]);
                        if let Some(d) = tables.improvements.get(imp_kind as usize) {
                            if d.improvement_abilities.has("patina") {
                                if let Some(rate) = d.growth_rate.filter(|&r| r > 0) {
                                    m.founded = current_turn - m.level * rate;
                                }
                            }
                        }
                    }
                    tile.improvement = Some(m);
                    // Only infer built_unique_improvements from board tiles when progression is absent
                    if pub_view.progression.is_none()
                        && tile.owner == seat
                        && tables
                            .improvements
                            .get(imp_kind as usize)
                            .is_some_and(|d| d.improvement_abilities.has("unique"))
                        && !seat_player.built_unique_improvements.contains(&imp_kind)
                    {
                        let _ = seat_player.built_unique_improvements.try_push(imp_kind);
                    }
                }
            } else {
                let vis_res = i32::from(p_resource[i]);
                if vis_res > 0 {
                    tile.resource = Some(vis_res);
                } else {
                    tile.resource = valid_resource_for_terrain(tables, belief.resource[i], terr)
                        .filter(|&r| (0..32).contains(&r) && ((revealed_res >> r) & 1) == 0);
                }
            }
            tiles.push(tile);
        } else {
            let terr = valid_terrain(belief.terrain[i]);
            let mut tile = blank_tile(c, terr);
            let imp_raw = i32::from(belief.improvement[i]);
            let belief_oid = resolve_opp_owner(belief.owner[i], seat, belief.opp_seats);
            let ruin_hint = rainbow && p_ruin_hint[i] > 0;

            if ruin_hint {
                tile.improvement = Some(make_other_improvement(tables, RUIN, 0, current_turn));
            } else if imp_raw == CITY && terr != TERRAIN_WATER && terr != TERRAIN_OCEAN {
                if let Some(oid) = belief_oid {
                    let lvl = i32::from(belief.city_level[i]).clamp(1, 7);
                    tile.owner = oid;
                    tile.ruling_city = c;
                    tile.improvement = Some(make_city_improvement(oid, lvl, true));
                } else {
                    tile.owner = 0;
                    tile.ruling_city = NULL_XY;
                    tile.improvement = Some(make_city_improvement(0, 1, false));
                }
            } else if imp_raw == RUIN && belief_oid.is_none() && !rainbow {
                tile.improvement = Some(make_other_improvement(tables, RUIN, 0, current_turn));
            } else if let Some(oid) = belief_oid {
                tile.owner = oid;
                if imp_raw == ROAD && (terr == TERRAIN_FIELD || terr == TERRAIN_FOREST) {
                    tile.has_road = true;
                } else if valid_improvement_for_terrain(tables, imp_raw, terr) {
                    tile.improvement = Some(make_other_improvement(
                        tables,
                        imp_raw,
                        oid,
                        current_turn,
                    ));
                }
            }
            if tile.improvement.is_none() {
                tile.resource = valid_resource_for_terrain(tables, belief.resource[i], terr);
            }
            tiles.push(tile);
        }
    }

    // -------------------------------------------------------------------------
    // 4. Reconcile visible ruling_city pointers into fog + border_edges + capitals & borders
    // -------------------------------------------------------------------------
    repair_ruling_city_fog(
        &mut tiles,
        &explored,
        width,
        seat,
        belief.opp_seats,
        belief.city_level,
    );

    // 4b. Apply optional public `border_edges` constraints to adjacent unexplored tiles.
    let mut forbidden_owner = vec![0u8; n];
    if let Some(be) = pub_view.border_edges {
        for i in 0..n {
            if !explored[i] || be[i] < 0 {
                continue;
            }
            let own = tiles[i].owner;
            if own <= 0 || own == NATURE || own > MAX_SEATS as i32 {
                continue;
            }
            let c = tiles[i].coordinates;
            let rc = tiles[i].ruling_city;
            for &(bit, dx, dy) in &BORDER_SIDES {
                let (nx, ny) = (c.x + dx, c.y + dy);
                if nx < 0 || ny < 0 || nx >= pub_view.width || ny >= pub_view.height {
                    continue;
                }
                let ni = (ny as usize) * width + (nx as usize);
                if explored[ni] {
                    continue;
                }
                if (be[i] & bit) == 0 {
                    // Neighbor has the SAME owner as explored tile i; never silently absorb a
                    // neutral village or another player's city.
                    let blocks_reassign = tiles[ni]
                        .improvement
                        .as_ref()
                        .is_some_and(|m| m.kind == CITY && tiles[ni].owner != own);
                    if !blocks_reassign {
                        tiles[ni].owner = own;
                        if rc != NULL_XY {
                            tiles[ni].ruling_city = rc;
                        }
                        if let Some(m) = tiles[ni].improvement.as_mut() {
                            if m.kind != RUIN && m.kind != CITY {
                                m.owner = own;
                                m.founder = own;
                            }
                        }
                    }
                } else {
                    // Explicit border edge: neighbor MUST NOT have owner `own`
                    forbidden_owner[ni] |= 1u8 << own;
                    if tiles[ni].owner == own {
                        tiles[ni].owner = 0;
                        tiles[ni].ruling_city = NULL_XY;
                        if tiles[ni]
                            .improvement
                            .as_ref()
                            .is_some_and(|m| m.kind == CITY)
                        {
                            tiles[ni].improvement = Some(make_city_improvement(0, 1, false));
                        } else if tiles[ni]
                            .improvement
                            .as_ref()
                            .is_some_and(|m| m.kind != RUIN)
                        {
                            tiles[ni].improvement = None;
                        }
                    }
                }
            }
        }
    }

    // 4c. Determine seat's start_tile (original capital)
    let mut seat_capital_xy = (0..n)
        .find(|&i| explored[i] && tiles[i].capital_of == seat)
        .or_else(|| {
            (0..n).find(|&i| {
                explored[i]
                    && tiles[i].owner == seat
                    && tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
            })
        })
        .or_else(|| (0..n).find(|&i| explored[i] && tiles[i].owner == seat))
        .map_or(Xy { x: 0, y: 0 }, |i| tiles[i].coordinates);

    if let Some(prog) = pub_view.progression {
        let st = prog[1];
        if st >= 0 && (st as usize) < n {
            seat_capital_xy = tiles[st as usize].coordinates;
        }
    }
    seat_player.start_tile = seat_capital_xy;

    // 4d. Ensure every opponent has a valid distinct on-board start_tile (capital)
    let mut placed_capitals: Vec<Xy> = vec![seat_capital_xy];
    let mut opp_capitals: Vec<Xy> = vec![NULL_XY; num_opps];
    let mut opp_eliminated: Vec<bool> = vec![false; num_opps];

    for (k, &oid) in belief.opp_seats.iter().enumerate() {
        if let Some(ci) = (0..n).find(|&i| explored[i] && tiles[i].capital_of == oid) {
            let xy = tiles[ci].coordinates;
            opp_capitals[k] = xy;
            placed_capitals.push(xy);
        }
    }
    for (k, &oid) in belief.opp_seats.iter().enumerate() {
        if opp_capitals[k] != NULL_XY {
            continue;
        }
        let best_own_city = (0..n)
            .filter(|&i| {
                !explored[i]
                    && tiles[i].owner == oid
                    && tiles[i].capital_of == 0
                    && tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
            })
            .max_by_key(|&i| tiles[i].improvement.as_ref().map_or(1, |m| m.level));

        let cap_idx = best_own_city
            .or_else(|| {
                (0..n)
                    .filter(|&i| {
                        !explored[i]
                            && tiles[i].owner == 0
                            && tiles[i].capital_of == 0
                            && (forbidden_owner[i] & (1u8 << oid)) == 0
                            && tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
                    })
                    .max_by_key(|&i| {
                        let c = tiles[i].coordinates;
                        placed_capitals
                            .iter()
                            .map(|p| (c.x - p.x).abs() + (c.y - p.y).abs())
                            .min()
                            .unwrap_or(0)
                    })
            })
            .or_else(|| {
                (0..n)
                    .filter(|&i| {
                        !explored[i]
                            && tiles[i].capital_of == 0
                            && !(tiles[i].owner != 0
                                && tiles[i].owner != oid
                                && tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY))
                    })
                    .max_by_key(|&i| {
                        let c = tiles[i].coordinates;
                        let min_d = placed_capitals
                            .iter()
                            .map(|p| (c.x - p.x).abs() + (c.y - p.y).abs())
                            .min()
                            .unwrap_or(0);
                        let ok_border = i32::from((forbidden_owner[i] & (1u8 << oid)) == 0);
                        let unowned = i32::from(tiles[i].owner == 0 || tiles[i].owner == oid);
                        let no_ruin_hint = i32::from(!(rainbow && p_ruin_hint[i] > 0));
                        (no_ruin_hint, ok_border, unowned, min_d)
                    })
            });

        if let Some(ci) = cap_idx {
            let t = &mut tiles[ci];
            if t.terrain == TERRAIN_WATER || t.terrain == TERRAIN_OCEAN {
                t.terrain = TERRAIN_FIELD;
                t.altitude = 1;
            }
            let lvl = t
                .improvement
                .as_ref()
                .filter(|m| m.kind == CITY)
                .map_or(1, |m| m.level.max(1));
            t.owner = oid;
            t.capital_of = oid;
            t.ruling_city = t.coordinates;
            t.resource = None;
            t.improvement = Some(make_city_improvement(oid, lvl, true));
            opp_capitals[k] = t.coordinates;
            placed_capitals.push(t.coordinates);
        } else if let Some(ci) = (0..n).find(|&i| {
            tiles[i].owner == oid && tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
        }) {
            opp_capitals[k] = tiles[ci].coordinates;
            placed_capitals.push(tiles[ci].coordinates);
        } else {
            // Board is 100% explored and this opponent has 0 cities -> eliminated player.
            // Pick a distinct non-seat tile so turns::winner never double-counts seat's capital!
            opp_eliminated[k] = true;
            let dummy = pick_eliminated_start_tile(&tiles, seat, &placed_capitals);
            opp_capitals[k] = dummy;
            placed_capitals.push(dummy);
        }
    }

    // Also mark any opponent whose original capital was visible & captured and has 0 cities anywhere
    for (k, &oid) in belief.opp_seats.iter().enumerate() {
        let has_city = tiles
            .iter()
            .any(|t| t.owner == oid && t.improvement.as_ref().is_some_and(|m| m.kind == CITY));
        if !has_city {
            opp_eliminated[k] = true;
        }
    }

    // 4e. Assign unexplored 3×3 territory around every opponent city (respecting border_edges)
    for &oid in belief.opp_seats {
        let opp_cities: Vec<Xy> = (0..n)
            .filter(|&i| {
                tiles[i].owner == oid && tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
            })
            .map(|i| tiles[i].coordinates)
            .collect();
        for city_xy in &opp_cities {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny) = (city_xy.x + dx, city_xy.y + dy);
                    if nx < 0 || ny < 0 || nx >= pub_view.width || ny >= pub_view.height {
                        continue;
                    }
                    let ni = (ny as usize) * width + (nx as usize);
                    if !explored[ni]
                        && tiles[ni].owner == 0
                        && (forbidden_owner[ni] & (1u8 << oid)) == 0
                    {
                        tiles[ni].owner = oid;
                        tiles[ni].ruling_city = *city_xy;
                    }
                }
            }
        }
        for i in 0..n {
            if !explored[i] && tiles[i].owner == oid && tiles[i].ruling_city == NULL_XY {
                if let Some(&nearest) = opp_cities.iter().min_by_key(|c| {
                    (c.x - tiles[i].coordinates.x).abs() + (c.y - tiles[i].coordinates.y).abs()
                }) {
                    tiles[i].ruling_city = nearest;
                } else {
                    tiles[i].owner = 0;
                    if tiles[i]
                        .improvement
                        .as_ref()
                        .is_some_and(|m| m.kind != RUIN)
                    {
                        tiles[i].improvement = None;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 5. Build units (own, visible enemies, belief unexplored, and optional hidden invisible units)
    // -------------------------------------------------------------------------
    let mut pool = UnitPool::new();

    let mut opp_cities_by_idx: Vec<Vec<(Xy, i32)>> = Vec::with_capacity(num_opps);
    let mut opp_used_by_idx: Vec<Vec<i32>> = Vec::with_capacity(num_opps);
    for &oid in belief.opp_seats {
        let list: Vec<(Xy, i32)> = (0..n)
            .filter(|&i| {
                tiles[i].owner == oid && tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
            })
            .map(|i| {
                (
                    tiles[i].coordinates,
                    tiles[i].improvement.as_ref().map_or(1, |m| m.level),
                )
            })
            .collect();
        opp_used_by_idx.push(vec![0i32; list.len()]);
        opp_cities_by_idx.push(list);
    }

    let opp_pos = |oid: i32| belief.opp_seats.iter().position(|&s| s == oid);

    // 5a. Explored tiles: own units and visible foreign units from pub_view.tiles
    for (i, &is_exp) in explored.iter().enumerate() {
        if !is_exp {
            continue;
        }
        let uk = i32::from(p_unit_kind[i]);
        let uo = i32::from(p_unit_owner[i]);
        if uk <= 0 || uo <= 0 {
            continue;
        }
        let coords = tiles[i].coordinates;
        let disp_hp = i32::from(p_unit_health[i]).max(1);
        let veteran = p_unit_vet[i] > 0;
        let xp = i32::from(p_unit_kills[i]).max(0);
        if uo == seat {
            let home_idx = i32::from(p_unit_home[i]);
            let home = if home_idx >= 0 && (home_idx as usize) < n {
                tiles[home_idx as usize].coordinates
            } else {
                NULL_XY
            };
            let explicit_passenger = (p_unit_pass[i] > 0).then(|| i32::from(p_unit_pass[i]));
            let fx = unpack_unit_effects(p_unit_effects[i]);
            if let Some(node) = pool.spawn_unit(
                tables,
                SpawnUnitParams {
                    kind: uk,
                    owner: seat,
                    coords,
                    home,
                    disp_hp,
                    veteran,
                    xp,
                    moved: p_unit_moved[i] > 0,
                    attacked: p_unit_attacked[i] > 0,
                    effects: fx,
                    explicit_passenger,
                    force_invisible: false,
                    current_turn,
                },
            ) {
                tiles[i].unit = Some(node);
            }
        } else {
            let home = if let Some(k) = opp_pos(uo) {
                let fb = if opp_cities_by_idx[k].is_empty() {
                    NULL_XY
                } else {
                    opp_capitals[k]
                };
                assign_home_city(&opp_cities_by_idx[k], &mut opp_used_by_idx[k], coords, fb)
            } else {
                NULL_XY
            };
            if let Some(node) = pool.spawn_unit(
                tables,
                SpawnUnitParams {
                    kind: uk,
                    owner: uo,
                    coords,
                    home,
                    disp_hp,
                    veteran,
                    xp,
                    moved: false,
                    attacked: false,
                    effects: Inline::new(),
                    explicit_passenger: None,
                    force_invisible: false,
                    current_turn,
                },
            ) {
                tiles[i].unit = Some(node);
            }
        }
    }

    let blocked_by_hidden_enemy_nearby = |c: Xy| -> bool {
        let Some(hen) = pub_view.hidden_enemy_nearby else {
            return false;
        };
        (-1..=1).any(|dy| {
            (-1..=1).any(|dx| {
                if dx == 0 && dy == 0 {
                    return false;
                }
                let (nx, ny) = (c.x + dx, c.y + dy);
                if nx < 0 || ny < 0 || nx >= pub_view.width || ny >= pub_view.height {
                    return false;
                }
                hen[(ny as usize) * width + (nx as usize)] == 0
            })
        })
    };

    // 5b. Unexplored tiles: belief-sampled opponent units (skip eliminated opponents)
    for i in 0..n {
        if explored[i] || tiles[i].unit.is_some() {
            continue;
        }
        let uk = i32::from(belief.unit_kind[i]);
        if !is_spawnable_sampled_unit(tables, uk) {
            continue;
        }
        if !unit_terrain_compatible(tables, uk, tiles[i].terrain, &tiles[i].effects) {
            continue;
        }
        let Some(oid) =
            resolve_opp_owner(belief.unit_owner[i], seat, belief.opp_seats).or_else(|| {
                if num_opps == 1 && belief.unit_owner[i] <= 0 {
                    Some(belief.opp_seats[0])
                } else if belief.unit_owner[i] <= 0 && belief.opp_seats.contains(&tiles[i].owner) {
                    Some(tiles[i].owner)
                } else {
                    None
                }
            })
        else {
            continue;
        };
        let k = opp_pos(oid).unwrap();
        if opp_eliminated[k] {
            continue;
        }
        let udata = tables.units.get(uk as usize).unwrap();
        let is_hide = udata.unit_abilities.has("hide");
        if is_hide && !at_peace_with(oid) && blocked_by_hidden_enemy_nearby(tiles[i].coordinates) {
            continue;
        }
        if udata.unit_abilities.has("infiltrate")
            && tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
            && tiles[i].owner != 0
            && tiles[i].owner != oid
        {
            continue;
        }
        let coords = tiles[i].coordinates;
        let fb = if opp_cities_by_idx[k].is_empty() {
            NULL_XY
        } else {
            opp_capitals[k]
        };
        let home = assign_home_city(&opp_cities_by_idx[k], &mut opp_used_by_idx[k], coords, fb);
        let disp_hp = i32::from(belief.unit_health[i]).max(1);
        if let Some(node) = pool.spawn_unit(
            tables,
            SpawnUnitParams {
                kind: uk,
                owner: oid,
                coords,
                home,
                disp_hp,
                veteran: false,
                xp: 0,
                moved: false,
                attacked: false,
                effects: Inline::new(),
                explicit_passenger: None,
                force_invisible: is_hide,
                current_turn,
            },
        ) {
            tiles[i].unit = Some(node);
        }
    }

    // 5c. Optional invisible enemy units on explored OR unexplored empty tiles (respecting
    // hidden_enemy_nearby == 0 clearance around own panel units, peace visibility, and elimination)
    if let Some(hk) = belief.hidden_unit_kind {
        for i in 0..n {
            if tiles[i].unit.is_some() {
                continue;
            }
            let uk = i32::from(hk[i]);
            if !is_spawnable_sampled_unit(tables, uk) {
                continue;
            }
            let Some(udata) = tables.units.get(uk as usize) else {
                continue;
            };
            if !udata.unit_abilities.has("hide") {
                continue;
            }
            if !unit_terrain_compatible(tables, uk, tiles[i].terrain, &tiles[i].effects) {
                continue;
            }
            let raw_owner = belief.hidden_unit_owner.map_or(0, |ho| ho[i]);
            let Some(oid) = resolve_opp_owner(raw_owner, seat, belief.opp_seats).or_else(|| {
                if num_opps == 1 && raw_owner <= 0 {
                    Some(belief.opp_seats[0])
                } else {
                    None
                }
            }) else {
                continue;
            };
            let k = opp_pos(oid).unwrap();
            if opp_eliminated[k] {
                continue;
            }
            if explored[i] && at_peace_with(oid) {
                continue;
            }
            // If `hidden_enemy_nearby` is given and ANY adjacent tile has `hen == 0` (meaning an
            // own panel unit stands there with no adjacent hostile invisible unit), block placement!
            if !at_peace_with(oid) && blocked_by_hidden_enemy_nearby(tiles[i].coordinates) {
                continue;
            }
            if udata.unit_abilities.has("infiltrate")
                && tiles[i].improvement.as_ref().is_some_and(|m| m.kind == CITY)
                && tiles[i].owner != 0
                && tiles[i].owner != oid
            {
                continue;
            }
            let coords = tiles[i].coordinates;
            let fb = if opp_cities_by_idx[k].is_empty() {
                NULL_XY
            } else {
                opp_capitals[k]
            };
            let home =
                assign_home_city(&opp_cities_by_idx[k], &mut opp_used_by_idx[k], coords, fb);
            let disp_hp = belief.hidden_unit_health.map_or(0, |hh| i32::from(hh[i]));
            let disp_hp = if disp_hp > 0 {
                disp_hp
            } else {
                let pass_hp = if udata.unit_abilities.has("carry") {
                    let pk = default_passenger_kind(tables, uk, 10);
                    tables.units.get(pk as usize).map_or(udata.health, |d| d.health)
                } else {
                    udata.health
                };
                (pass_hp / 10).max(1)
            };
            if let Some(node) = pool.spawn_unit(
                tables,
                SpawnUnitParams {
                    kind: uk,
                    owner: oid,
                    coords,
                    home,
                    disp_hp,
                    veteran: false,
                    xp: 0,
                    moved: false,
                    attacked: false,
                    effects: Inline::new(),
                    explicit_passenger: None,
                    force_invisible: true,
                    current_turn,
                },
            ) {
                tiles[i].unit = Some(node);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 6. Populate opponent explored masks (custom opp_explored + 3×3 vision around own assets),
    //    preserving recorded progression lighthouse explorer lists verbatim.
    // -------------------------------------------------------------------------
    let mut recorded_lighthouses: Vec<usize> = Vec::new();
    if let Some(prog) = pub_view.progression {
        for row in prog[41..].chunks(2 + prog_seats).take(LIGHTHOUSES) {
            let ti = row[0];
            if ti < 0 || (ti as usize) >= n {
                continue;
            }
            let ti = ti as usize;
            let mut ordered: Seats<i32> = Inline::new();
            for &e in &row[1..] {
                if e > 0 && valid_seat_id(e) && !ordered.contains(&e) {
                    let _ = ordered.try_push(e);
                }
            }
            if !ordered.contains(&seat) && explored[ti] {
                let _ = ordered.try_push(seat);
            }
            tiles[ti].explorers = ordered;
            recorded_lighthouses.push(ti);
        }
    }

    for (k, &oid) in belief.opp_seats.iter().enumerate() {
        if let Some(oe) = belief.opp_explored {
            let mask = &oe[k * n..(k + 1) * n];
            for (i, &flag) in mask.iter().enumerate() {
                if flag != 0
                    && !recorded_lighthouses.contains(&i)
                    && !tiles[i].explorers.contains(&oid)
                {
                    let _ = tiles[i].explorers.try_push(oid);
                }
            }
        }
        let mut centers: Vec<Xy> = (0..n)
            .filter(|&i| {
                tiles[i].owner == oid
                    || tiles[i]
                        .unit
                        .and_then(|u| pool.units.get(u as usize))
                        .is_some_and(|u| u.owner == oid)
            })
            .map(|i| tiles[i].coordinates)
            .collect();
        if !opp_eliminated[k] && opp_capitals[k] != NULL_XY {
            centers.push(opp_capitals[k]);
        }
        for center in &centers {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny) = (center.x + dx, center.y + dy);
                    if nx < 0 || ny < 0 || nx >= pub_view.width || ny >= pub_view.height {
                        continue;
                    }
                    let ni = (ny as usize) * width + (nx as usize);
                    if !recorded_lighthouses.contains(&ni) && !tiles[ni].explorers.contains(&oid) {
                        let _ = tiles[ni].explorers.try_push(oid);
                    }
                }
            }
        }
    }

    reconcile_improvement_levels_and_borders(&mut tiles, pub_view.width, pub_view.height, tables);

    // -------------------------------------------------------------------------
    // 7. Build Player structs in canonical ascending seat order + Nature (255)
    // -------------------------------------------------------------------------
    let mut embassies_by_row = [(0, 0); MAX_SEATS];
    if let Some(prog) = pub_view.progression {
        if prog[0] >= 0 {
            seat_player.casualties = prog[0];
        }
        for &m in &prog[3..11] {
            if m >= 0 && !seat_player.built_unique_improvements.contains(&m) {
                let _ = seat_player.built_unique_improvements.try_push(m);
            }
        }
        for row in prog[11..41].as_chunks::<3>().0 {
            let kind_id = row[0];
            // Task id 0 is "None"; valid task kinds are 1..crate::outputs::TASKS
            if kind_id <= 0 || (kind_id as usize) >= crate::outputs::TASKS {
                continue;
            }
            let kind_u8 = kind_id as u8;
            if seat_player.action.tasks.iter().any(|t| t.kind.0 == kind_u8) {
                continue;
            }
            let kind = TaskKind(kind_u8);
            let completed = row[1] > 0;
            let raw_counter = (row[2] >= 0).then_some(i64::from(row[2]));
            let mut task = Task {
                kind,
                flags: TaskFlags {
                    started: true,
                    completed,
                },
                peaceful_turns: None,
                kills: None,
                conversions: None,
                explored_tiles: None,
            };
            match kind.name() {
                "Pacifist" => {
                    task.peaceful_turns = raw_counter.or(if completed { None } else { Some(0) })
                }
                "Killer" => task.kills = raw_counter.or(if completed { None } else { Some(0) }),
                "Convert" => {
                    task.conversions = raw_counter.or(if completed { None } else { Some(0) })
                }
                _ => {}
            }
            let _ = seat_player.action.tasks.try_push(task);
        }
        let embassies = &prog[prog.len() - 2 * prog_seats..];
        for (idx, row) in embassies.as_chunks::<2>().0.iter().enumerate() {
            embassies_by_row[idx] = (row[0].max(0), row[1].max(0));
        }
    }

    for m in &met_opps {
        let _ = seat_player.known_players.try_push(m.seat);
        let embassy_theirs = embassies_by_row.get(m.row_idx).map_or(0, |e| e.0);
        let _ = seat_player.relations.try_push((
            m.seat,
            relation_with_state(m.relation, embassy_theirs, current_turn),
        ));
    }

    seat_player.cities = tiles
        .iter()
        .filter(|t| t.owner == seat && t.improvement.as_ref().is_some_and(|m| m.kind == CITY))
        .count() as i32;
    seat_player.capital_count_cache = tiles
        .iter()
        .filter(|t| t.capital_of != 0 && t.capital_of != NATURE && t.owner == seat)
        .count() as i64;

    // Reconstruct own city production (and robbed flag) from optional `city_work`
    if let Some(cw) = pub_view.city_work {
        let base_embassy = tables.embassy_income.unwrap_or(2) as i32;
        let seat_cap_embassy_inc: i32 = met_opps
            .iter()
            .map(|m| {
                let lvl = seat_player
                    .relation(m.seat)
                    .map_or(0, |r| r.embassy_level);
                if lvl > 0 {
                    base_embassy * if m.relation == PEACE { 2 } else { 1 } * lvl
                } else {
                    0
                }
            })
            .sum();
        for i in 0..n {
            if !explored[i] || tiles[i].owner != seat {
                continue;
            }
            let has_visible_enemy = tiles[i]
                .unit
                .and_then(|u| pool.units.get(u as usize))
                .is_some_and(|u| {
                    u.owner != seat && !pool.effects[u.effects as usize].contains(&INVISIBLE)
                });
            let is_besieged =
                has_visible_enemy || pub_view.city_siege.is_some_and(|cs| cs[i] > 0);
            let is_cap = tiles[i].coordinates == seat_capital_xy;
            if let Some(m) = tiles[i].improvement.as_mut().filter(|m| m.kind == CITY) {
                let cap_bonus = if is_cap {
                    seat_player.handicap + seat_cap_embassy_inc
                } else {
                    0
                };
                let w = i32::from(cw[i]);
                if w > 0 && !is_besieged {
                    m.production = (w - m.level + 1 - cap_bonus - m.xp.min(0)).max(1);
                } else if w == 0 && !is_besieged {
                    let base_work = m.level + m.production - 1 + cap_bonus + m.xp.min(0);
                    if base_work > 0 {
                        let _ = m.effects.try_push(ROBBED);
                    }
                }
            }
        }
    }

    let mut all_playable: Vec<Player> = Vec::with_capacity(1 + num_opps);
    all_playable.push(seat_player);

    for (k, &oid) in belief.opp_seats.iter().enumerate() {
        let met = met_of(oid);
        let tribe = opp_tribe(k);
        let mut p = make_player(oid, tribe, tables);
        p.action.currency = belief.opp_stars[k].max(0);
        p.score = met.map_or_else(|| belief.opp_score[k].max(0), |m| m.score);
        p.start_tile = opp_capitals[k];
        add_starting_techs(&mut p, tables);
        if opp_tech_stride > 0 {
            let tech_slice = &belief.opp_tech[k * opp_tech_stride..(k + 1) * opp_tech_stride];
            for (tid, &flag) in tech_slice.iter().enumerate() {
                if flag != 0 && tables.techs.get(tid).is_some() {
                    let tid = tid as i32;
                    if !p.available_tech.contains(&tid) {
                        let _ = p.available_tech.try_push(tid);
                    }
                }
            }
        }
        p.unlocked_tech_cache = Some(p.available_tech);
        p.cities = tiles
            .iter()
            .filter(|t| t.owner == oid && t.improvement.as_ref().is_some_and(|m| m.kind == CITY))
            .count() as i32;
        p.capital_count_cache = tiles
            .iter()
            .filter(|t| t.capital_of != 0 && t.capital_of != NATURE && t.owner == oid)
            .count() as i64;
        if opp_eliminated[k] || p.cities == 0 {
            p.wiped_at_command = 0;
        }
        if let Some(m) = met {
            let _ = p.known_players.try_push(seat);
            let embassy_ours = embassies_by_row.get(m.row_idx).map_or(0, |e| e.1);
            let _ = p.relations.try_push((
                seat,
                relation_with_state(m.relation, embassy_ours, current_turn),
            ));
        }
        if pub_view.peace_offers.contains(&oid) {
            p.messages.try_push(Message {
                kind: PEACE_REQUEST_MESSAGE,
                sender: seat,
            })?;
        }
        all_playable.push(p);
    }

    all_playable.sort_by_key(|p| p.action.id);
    let current_player_index = all_playable
        .iter()
        .position(|p| p.action.id == seat)
        .ok_or("viewer seat missing from players")? as i32;

    let mut nature = make_player(NATURE, 1, tables);
    add_starting_techs(&mut nature, tables);
    nature.unlocked_tech_cache = Some(nature.available_tech);
    all_playable.push(nature);

    // -------------------------------------------------------------------------
    // 8. Reconstruct optional pending trigger (city level-up or peace request)
    // -------------------------------------------------------------------------
    let mut triggers: Vec<Trigger> = Vec::new();
    let (pk, pt, po) = if let Some(kind) = pub_view.pending_kind {
        (
            kind,
            pub_view.pending_tile.unwrap_or(-1),
            pub_view.pending_opponent.unwrap_or(0),
        )
    } else if pub_view.scalars.len() >= 5 {
        (
            pub_view.scalars[3],
            pub_view.scalars[4],
            pub_view.scalars.get(5).copied().unwrap_or(0),
        )
    } else {
        (0, -1, 0)
    };
    if pk > 0 {
        match i64::from(pk) {
            CITY_LEVEL_UP => {
                if pt < 0 || (pt as usize) >= n {
                    return Err(format!("pending city reward tile {pt} out of range"));
                }
                let t = &tiles[pt as usize];
                let ok = t.owner == seat
                    && t.improvement
                        .as_ref()
                        .is_some_and(|m| m.kind == CITY && m.level >= 2);
                if !ok {
                    return Err(format!(
                        "pending city level-up at tile {pt} requires own city of level >= 2"
                    ));
                }
                triggers.push(Trigger {
                    player: seat,
                    opponent: 0,
                    kind: CITY_LEVEL_UP,
                    coordinates: t.coordinates,
                });
            }
            PEACE_REQUEST => {
                let opp = if po > 0 { po } else { pt };
                if !belief.opp_seats.contains(&opp) {
                    return Err(format!("pending peace request opponent {opp} not in game"));
                }
                triggers.push(Trigger {
                    player: seat,
                    opponent: opp,
                    kind: PEACE_REQUEST,
                    coordinates: NULL_XY,
                });
            }
            other => return Err(format!("unsupported pending trigger kind {other}")),
        }
    }

    // -------------------------------------------------------------------------
    // 9. Assemble fresh engine-valid Game
    // -------------------------------------------------------------------------
    let player_count = all_playable.len();
    let mut g = Game {
        width: pub_view.width,
        tiles: tiles.into(),
        units: pool.units.into(),
        players: all_playable,
        current_turn,
        current_player_index,
        current_unit_id: pool.next_uid,
        current_state: STARTED,
        current_command: 0,
        needs_routes: true,
        decisions: 0,
        commands: 0,
        actions: Vec::new(),
        triggers,
        effect_lists: pool.effects.into(),
        memory: Arc::new(Memory::default()),
        seeds: Seeds {
            gameplay_seed: belief.rng_seed,
            village_name_seed: belief.rng_seed.wrapping_add(1),
            random_hash: None,
            village_name_hash: None,
        },
        naming_seeds: make_naming_seeds(belief.rng_seed),
        fixed,
        side: Arc::new(Side {
            names: vec![None; n],
            shorelines: vec![None; n],
            upgrade_tech: vec![serde_json::Value::Null; n],
            players: vec![PlayerSide::default(); player_count],
        }),
    };
    g.set_teams(None)?;
    settle_fungi(&mut g, tables, None);
    g.tiles.forget_kept();
    Ok(g)
}
