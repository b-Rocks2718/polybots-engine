//! The shadow game: a playable `Game` built from one seat's view (`view::View`), for search.
//!
//! What the view shows is copied exactly: the explored tiles (terrain, climate, the resources
//! the viewer's tech reveals, improvements, borders, roads, effects), the units the viewer sees,
//! the cities, the viewer's own stars, technologies, tasks, monuments, start tile, score, the
//! players it has met with their relations and embassies. What it hides comes from a `Fill`, a
//! belief the caller supplies; every part of it is optional and has a fixed default, so the
//! same view and fill always give the same game. `Extras` carries the parts of the seat's
//! public screen that the `View` struct leaves out and the legal list needs.
//!
//! What the shadow gets right: the legal list of the viewer equals the real game's wherever
//! the list reads only what the view and the extras show and the fill states (see the gate in
//! `tests/from_view.rs`). What it cannot know without a fill: the terrain of an unexplored
//! tile next to an explored one (a bridge's far bank, which makes a BuildBridge legal or
//! not), a hidden unit on an unexplored tile next to an explored one (it ends a move there,
//! zone of control), the resource under an improvement or of a kind the viewer's tech does
//! not reveal, a unit's health inside the band its displayed health covers, the other
//! players' stars and technologies. Without `Extras::moves` it also cannot know a pending
//! choice, the final turn, or the row-inferred facts listed there.
//!
//! Centipede chains are not in the view: a head is linked to an adjacent free segment of its
//! owner (greedily, row-major), using the move rows when given to tell a head capped by a
//! follower (no move beyond one tile) from a free one (moves two tiles).
//!
//! The unit graph is synthetic: unit ids and node order follow the tiles, row-major, carriers
//! before their passengers. The random seeds are the template's (`Fill::seed`); no legal list
//! reads them, but a step that draws (a ruin, a name) draws from them, not from the real game's.

use crate::inline::{Counts, Inline};
use crate::reset::{self, Config};
use crate::state::{
    Game, Improvement, Relation, Task, TaskFlags, TaskKind, Tile, Trigger, Unit, Xy,
};
use crate::tables::Tables;
use crate::view::{View, TILE_PLANES};

const NATURE: i32 = 255;
const CITY: i32 = 1;
const RUIN: i32 = 2;
const OCEAN: i32 = 2;
const NULL: Xy = Xy { x: -1, y: -1 };
/// trigger kinds (`menu::pending_choice`)
const CITY_LEVEL_UP: i64 = 1;
const PEACE_REQUEST: i64 = 2;
/// command kinds of the legal rows (`batch::KINDS`)
const K_CITY_REWARD: i32 = 11;
const K_PEACE_REPLY: i32 = 28;
const K_END_MATCH: i32 = 22;
const K_RECOVER: i32 = 3;
const K_PROMOTE: i32 = 13;
const K_MOVE: i32 = 6;
const K_EXPLODE: i32 = 24;
const K_DECOMPOSE: i32 = 26;
const K_PEACE_TREATY: i32 = 27;
/// message kind of a peace request (`menu::diplomacy`)
const PEACE_REQUEST_MESSAGE: i64 = 1;
/// unit effect ids (`menu.rs`, `movement.rs`)
const POISONED: i64 = 1;
/// improvement effect of a decomposing improvement (`menu::improvement_abilities_into`)
const DECOMPOSING: i32 = 0;

/// The match conditions a seat is told: the board, the map type and mode, every seat's tribe
/// (seat `k + 1` has `tribes[k]`; two to six seats), and the decision limit.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewConfig {
    /// board side (the board is square)
    pub size: i32,
    pub map: i32,
    pub mode: i32,
    pub tribes: Vec<i32>,
    pub action_limit: u32,
}

impl ViewConfig {
    /// The conditions `game` was started with (its checkpoint's `config`), as its seats are
    /// told them; None for a state that does not record them.
    pub fn of(game: &Game) -> Option<ViewConfig> {
        let c = game.start_config();
        let int = |k: &str| c[k].as_i64().and_then(|v| i32::try_from(v).ok());
        Some(ViewConfig {
            size: int("size")?,
            map: int("map")?,
            mode: int("mode")?,
            tribes: c["tribes"]
                .as_array()?
                .iter()
                .map(|t| t.as_i64().and_then(|v| i32::try_from(v).ok()))
                .collect::<Option<_>>()?,
            action_limit: u32::try_from(c["action_limit"].as_u64()?).ok()?,
        })
    }
}

/// The teams `game` was started with, as `Fill::teams` takes them (None without teams).
pub fn teams(game: &Game) -> Option<Vec<i32>> {
    serde_json::from_value(game.start_config().get("teams")?.clone()).ok()
}

/// The embassy rows `Extras::embassies` takes, as the viewer of `view` is shown them in `game`
/// (the `progression` output's "embassy" rows): per seat the view has met, that seat's embassy
/// level with the viewer and the viewer's with it.
pub fn embassies(game: &Game, view: &View) -> Vec<(i32, i32, i32)> {
    let level = |of: i32, other: i32| {
        game.player(of)
            .and_then(|p| p.relation(other))
            .map_or(0, |r| r.embassy_level)
    };
    let me = i32::from(view.viewer);
    view.players
        .iter()
        .skip(1)
        .map(|p| {
            let s = i32::from(p.seat);
            (s, level(me, s), level(s, me))
        })
        .collect()
}

/// Parts of the seat's public screen the `View` struct does not hold. Each is optional.
#[derive(Clone, Copy, Debug, Default)]
pub struct Extras<'a> {
    /// The legal rows the seat was given (`batch::Move`, six fields each, any order). Used
    /// only for what the screen shows besides the board and the view leaves out:
    /// - a pending choice (a city reward or a peace request to answer): its rows are the
    ///   whole list; the trigger is rebuilt from them;
    /// - the final turn (the list is EndMatch and Resign);
    /// - which of the viewer's units can still Recover (the health inside the displayed
    ///   band), which can Explode (a unit trained this turn cannot), which of its
    ///   improvements can Decompose (one already decomposing cannot), and to whom it has
    ///   offered peace (no PeaceTreaty row while an offer waits).
    ///
    /// Without it the shadow has no pending choice, is not in its final turn, and takes the
    /// defaults of `Fill` for the rest.
    pub moves: Option<&'a [[i32; 6]]>,
    /// The embassy rows of `progression` (`batch::outputs::PROGRESSION` "embassy"): per met
    /// seat, `(seat, theirs, ours)` — that seat's embassy level in the viewer's capital (the
    /// viewer's record of it) and the viewer's in that seat's (its record of the viewer). The
    /// embassy price and EstablishEmbassy read them. Default: no embassies.
    pub embassies: &'a [(i32, i32, i32)],
}

/// One tile the view does not show (unexplored), as the belief has it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TileFill {
    pub terrain: i32,
    pub climate: i32,
    /// a resource kind, 0 for none
    pub resource: i32,
    /// improvement kind, 0 for none; a city gets `level` and the tile's owner
    pub improvement: i32,
    pub level: i32,
    pub owner: i32,
    pub capital_of: i32,
    pub road: bool,
    /// tile effects, bits by id (as the `effects` plane)
    pub effects: i16,
}

/// One unit the view does not show: on an unexplored tile, or invisible on an explored one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UnitFill {
    pub tile: usize,
    pub kind: i32,
    pub owner: i32,
    /// in tenths, as the game stores it (0: the kind's full health)
    pub health: i32,
    pub veteran: bool,
    /// unit effects, bits by id (as the `unit_effects` plane)
    pub effects: i16,
}

/// The belief for what the view hides. Every field is optional; the default is stated on it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fill {
    /// The template's seed (the shadow's random streams). Default 0.
    pub seed: Option<i32>,
    /// Per other seat, its stars. Default 0.
    pub stars: Vec<(i32, i32)>,
    /// Per other seat, its technologies. Default: its tribe's starting technologies.
    pub techs: Vec<(i32, Vec<i32>)>,
    /// Per tile index of the board: the belief for that tile when the view does not show it
    /// (ignored for explored tiles). Default for each unexplored tile: ocean of no climate,
    /// no resource, no improvement, no owner (a ruin where the view's `ruin_hint` shows one).
    /// Ocean is measured better than field here: on 200 Arena games it makes 96.1% of the
    /// fogged lists exact against 91.9% for field (no bridge to an unknown bank).
    pub tiles: Option<Vec<TileFill>>,
    /// Units the view does not show. Default none.
    pub units: Vec<UnitFill>,
    /// Exact health (tenths) of the viewer's units by tile, where known better than the
    /// displayed band. Default: the top of the band (displayed health times ten), capped at
    /// the unit's maximum.
    pub health: Vec<(usize, i32)>,
    /// The seats the viewer has offered peace to, still unanswered. Default none (or what
    /// `Extras::moves` shows).
    pub peace_offered: Vec<i32>,
    /// Seats that are out of the game (no city left). Default: every seat is alive; a met
    /// seat whose cities are all out of sight keeps one on an unexplored tile. A dead seat
    /// whose original capital is not in sight (nor in `tiles`) has its start tile put on an
    /// unowned, unexplored tile, which is left as it is.
    pub dead: Vec<i32>,
    /// Each seat's team (`reset::Match::teams`), which every seat of a team game is told and the
    /// view does not carry. Default: every seat for itself.
    pub teams: Option<Vec<i32>>,
    /// Decisions taken so far in the game (the batch's truncation counter). Default 0.
    pub decisions: Option<u64>,
}

fn plane<'a>(v: &'a View, name: &str) -> Result<&'a [i16], String> {
    let p = TILE_PLANES
        .iter()
        .position(|p| *p == name)
        .ok_or("view plane")?;
    let n = v.width as usize * v.height as usize;
    v.tiles
        .get(p * n..(p + 1) * n)
        .ok_or_else(|| "view planes".into())
}

fn bit_list<T: Copy + Default + From<u8>, const N: usize>(
    bits: i16,
) -> Result<Inline<T, N>, String> {
    let mut out = Inline::new();
    for k in 0..15u8 {
        if bits >> k & 1 == 1 {
            out.try_push(T::from(k))?;
        }
    }
    Ok(out)
}

impl Game {
    /// A playable game whose player to move is `view`'s viewer, built from what the view
    /// shows (`View`, from `view::write`), the extra screen parts in `extras` and the belief
    /// `fill` for what it hides. `catalog` is the rule text `tables` were compiled from. Errs
    /// on a view that does not fit the conditions in `config`.
    pub fn from_view(
        view: &View,
        config: &ViewConfig,
        extras: &Extras,
        fill: &Fill,
        catalog: &str,
        tables: &Tables,
    ) -> Result<Game, String> {
        build(view, config, extras, fill, catalog, tables)
    }
}

fn build(
    view: &View,
    config: &ViewConfig,
    extras: &Extras,
    fill: &Fill,
    catalog: &str,
    t: &Tables,
) -> Result<Game, String> {
    let (w, h) = (i32::from(view.width), i32::from(view.height));
    if w != config.size || h != config.size {
        return Err("the view's board is not the configuration's".into());
    }
    let viewer = i32::from(view.viewer);
    let seats = config.tribes.len() as i32;
    if !(1..=seats).contains(&viewer) {
        return Err("the viewer is not a seat of the configuration".into());
    }
    let template = Config {
        rules: 124,
        seed: fill.seed.unwrap_or(0),
        size: config.size,
        map: config.map,
        mode: config.mode,
        tribes: config.tribes.clone(),
        action_limit: config.action_limit,
    };
    let (mut g, _) = reset::skeleton(&template, fill.teams.as_deref(), catalog, t)?;
    if i32::from(view.rules) != g.fixed.version || i64::from(view.mode) != g.fixed.rules_mode {
        return Err("the view's rules or mode are not the configuration's".into());
    }
    let n = (w * h) as usize;
    let p = |name: &str| plane(view, name);
    let (explored, terrain, climate, resource) =
        (p("explored")?, p("terrain")?, p("climate")?, p("resource")?);
    let (improvement, level, owner, capital) = (
        p("improvement")?,
        p("improvement_level")?,
        p("owner")?,
        p("capital_of")?,
    );
    let (ruling, road, route, effects, ruin_hint) = (
        p("ruling_city")?,
        p("road")?,
        p("route")?,
        p("effects")?,
        p("ruin_hint")?,
    );
    let (unit_kind, unit_owner, unit_health, unit_veteran, unit_effects) = (
        p("unit_kind")?,
        p("unit_owner")?,
        p("unit_health")?,
        p("unit_veteran")?,
        p("unit_effects")?,
    );
    let (unit_passenger, unit_moved, unit_attacked, unit_kills, unit_home) = (
        p("unit_passenger")?,
        p("unit_moved")?,
        p("unit_attacked")?,
        p("unit_kills")?,
        p("unit_home")?,
    );
    let (city_population, city_connected, city_progress, city_wall, city_parks, city_super) = (
        p("city_population")?,
        p("city_connected")?,
        p("city_progress")?,
        p("city_wall")?,
        p("city_parks")?,
        p("city_super_units")?,
    );
    let xy = |i: usize| Xy {
        x: i as i32 % w,
        y: i as i32 / w,
    };
    let at = |k: i16| {
        if k < 0 || (k as usize) >= n {
            NULL
        } else {
            xy(k as usize)
        }
    };
    let rows: &[[i32; 6]] = extras.moves.unwrap_or(&[]);
    // a row of `kind` whose field `field` (1 source, 2 target) is tile `i`
    let row = |kind: i32, field: usize, i: i32| rows.iter().any(|r| r[0] == kind && r[field] == i);
    // row-absence inferences only hold during a normal turn (not a pending choice or final turn)
    let normal_turn = extras.moves.is_some()
        && !rows
            .iter()
            .any(|r| matches!(r[0], K_CITY_REWARD | K_PEACE_REPLY | K_END_MATCH));
    let relation_of = |seat: i32| {
        view.players
            .iter()
            .find(|p| i32::from(p.seat) == seat)
            .map_or(0, |p| i32::from(p.relation))
    };
    if let Some(ft) = &fill.tiles {
        if ft.len() != n {
            return Err("the filled tiles do not match the board".into());
        }
    }
    for (s, techs) in &fill.techs {
        if !(1..=seats).contains(s) {
            return Err("filled tech seat is out of range".into());
        }
        for &tk in techs {
            if usize::try_from(tk)
                .ok()
                .and_then(|k| t.techs.get(k))
                .is_none()
            {
                return Err("unknown tech in fill".into());
            }
        }
    }
    for &tk in &view.tech {
        if usize::try_from(tk)
            .ok()
            .and_then(|k| t.techs.get(k))
            .is_none()
        {
            return Err("unknown tech in view".into());
        }
    }
    let decisions = fill.decisions.unwrap_or(0);
    if decisions > u64::from(config.action_limit) {
        return Err("filled decisions exceed action_limit".into());
    }

    // ---- tiles ----
    let mut tiles: Vec<Tile> = (0..n)
        .map(|i| crate::mapgen::candidate::cleared_tile(xy(i)))
        .collect();
    let city = |kind: i32, level: i32, owner: i32| Improvement {
        kind,
        owner: if kind == CITY { owner } else { 0 },
        founder: owner,
        level,
        founded: 0,
        xp: 0,
        population: 0,
        production: 1,
        base_score: 0,
        border_size: if kind == CITY { 1 } else { 0 },
        upgrade: 0,
        connected_to_capital_of_player: 0,
        named: false,
        rewards: Counts::default(),
        effects: Inline::new(),
    };
    for (i, x) in tiles.iter_mut().enumerate() {
        if explored[i] == 1 {
            x.explorers.try_push(viewer)?;
            x.terrain = i32::from(terrain[i]);
            if x.terrain == 8 {
                return Err("mangrove terrain not implemented".into());
            }
            x.climate = i32::from(climate[i]);
            x.resource = (resource[i] > 0).then_some(i32::from(resource[i]));
            x.owner = i32::from(owner[i]);
            x.capital_of = i32::from(capital[i]);
            x.ruling_city = at(ruling[i]);
            x.has_road = road[i] == 1;
            x.has_route = route[i] == 1;
            x.effects = bit_list(effects[i])?;
            if improvement[i] > 0 {
                let kind = i32::from(improvement[i]);
                let mut m = city(kind, i32::from(level[i]), x.owner);
                if kind == CITY {
                    for _ in 0..city_parks[i].max(0) {
                        m.rewards.try_push(2)?;
                    }
                    for _ in 0..city_super[i].max(0) {
                        m.rewards.try_push(6)?;
                    }
                    if city_wall[i] == 1 {
                        m.rewards.try_push(1)?;
                    }
                    if x.owner == viewer {
                        m.population = i32::from(city_population[i]);
                        m.xp = i32::from(city_progress[i]);
                        m.connected_to_capital_of_player = i32::from(city_connected[i]);
                    }
                } else if x.owner == viewer
                    && normal_turn
                    && !row(K_DECOMPOSE, 2, i as i32)
                    && decomposable(t, &view.tech)
                    && !(kind <= 47 && (0x7fff_ffff_fff9_u64 >> (kind as u32 & 63)) & 1 == 0)
                    && t.improvements.get(kind as usize).is_some_and(|d| {
                        !(unit_kind[i] > 0 && d.improvement_abilities.has("bridge"))
                    })
                    && !(unit_kind[i] > 0
                        && i32::from(unit_owner[i]) != viewer
                        && relation_of(i32::from(unit_owner[i])) != crate::state::PEACE)
                {
                    // the viewer could decompose it but the list does not offer it: it is
                    // decomposing already
                    m.effects.try_push(DECOMPOSING)?;
                }
                x.improvement = Some(m);
            }
        } else {
            let f = fill.tiles.as_ref().and_then(|f| f.get(i)).copied();
            let f = f.unwrap_or(TileFill {
                terrain: OCEAN,
                improvement: if ruin_hint[i] == 1 { RUIN } else { 0 },
                ..TileFill::default()
            });
            if f.terrain == 8
                || usize::try_from(f.terrain)
                    .ok()
                    .and_then(|k| t.terrain.get(k))
                    .is_none()
            {
                return Err("unknown or unsupported terrain in fill".into());
            }
            if f.resource != 0
                && usize::try_from(f.resource)
                    .ok()
                    .and_then(|k| t.resources.get(k))
                    .is_none()
            {
                return Err("unknown resource in fill".into());
            }
            if f.improvement != 0
                && usize::try_from(f.improvement)
                    .ok()
                    .and_then(|k| t.improvements.get(k))
                    .is_none()
            {
                return Err("unknown improvement in fill".into());
            }
            x.terrain = f.terrain;
            x.climate = f.climate;
            x.resource = (f.resource > 0).then_some(f.resource);
            x.owner = f.owner;
            x.capital_of = f.capital_of;
            x.has_road = f.road;
            x.effects = bit_list(f.effects)?;
            if f.improvement > 0 {
                x.improvement = Some(city(f.improvement, f.level, f.owner));
            }
        }
    }
    // a lighthouse's explorers, in the order they explored it
    for l in &view.lighthouses {
        let ti = usize::try_from(l.tile).map_err(|_| "lighthouse tile out of range")?;
        if ti >= n {
            return Err("lighthouse tile out of range".into());
        }
        let x = &mut tiles[ti];
        x.explorers.clear();
        for &e in l.explorers.iter().filter(|&&e| e > 0) {
            x.explorers.try_push(i32::from(e))?;
        }
        if !x.explorers.contains(&viewer) {
            x.explorers.try_push(viewer)?;
        }
    }

    // ---- units ----
    let mut units: Vec<Unit> = Vec::new();
    let mut lists: Vec<Inline<i64, 9>> = vec![Inline::new()];
    let mut list_of = |fx: Inline<i64, 9>| -> u32 {
        if fx.is_empty() {
            return 0;
        }
        lists.push(fx);
        (lists.len() - 1) as u32
    };
    let unit = |kind: i32, owner: i32, c: Xy| Unit {
        id: 0,
        leader: 0,
        follower: 0,
        owner,
        kind,
        previous_turn_end_coordinates: Xy { x: 0, y: 0 },
        coordinates: c,
        home: NULL,
        passenger: None,
        health: 0,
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
    let full = |kind: i32, veteran: bool| -> Result<i32, String> {
        let k = usize::try_from(kind).map_err(|_| "unknown unit kind")?;
        let d = t.units.get(k).ok_or("unknown unit kind")?;
        Ok(d.health + if veteran { 50 } else { 0 })
    };
    let mut on_tile: Vec<Option<usize>> = vec![None; n];
    let mut passengers: Vec<(usize, Unit)> = Vec::new();
    for i in 0..n {
        if explored[i] != 1 || unit_kind[i] <= 0 {
            continue;
        }
        let (kind, who) = (i32::from(unit_kind[i]), i32::from(unit_owner[i]));
        let mut u = unit(kind, who, xy(i));
        let veteran = unit_veteran[i] == 1;
        u.promotion_level = i32::from(veteran);
        u.xp = i32::from(unit_kills[i]);
        if who == viewer {
            let fx: Inline<i64, 9> = bit_list(unit_effects[i])?;
            let carried = i32::from(unit_passenger[i]);
            let protect = carried > 0 && unit_has(t, kind, "protect");
            // the maximum the health is capped at: the passenger's unless the carrier protects
            // a passenger's promotion shows only in the health its carrier displays above
            // the passenger kind's unpromoted maximum
            let carried_veteran =
                carried > 0 && !protect && i32::from(unit_health[i]) * 10 > full(carried, false)?;
            let (cap_kind, cap_veteran) = if carried > 0 && !protect {
                (carried, carried_veteran)
            } else {
                (kind, veteran)
            };
            let max = full(cap_kind, cap_veteran)?;
            let mut health = (i32::from(unit_health[i]) * 10).min(max);
            if let Some(&(_, exact)) = fill.health.iter().find(|(k, _)| *k == i) {
                health = exact;
            } else if extras.moves.is_some()
                && health == max
                && row(K_RECOVER, 1, i as i32)
                && !fx.contains(&POISONED)
            {
                // it can recover at full displayed health: below its maximum
                health = max - 1;
            }
            u.health = health;
            u.moved = unit_moved[i] == 1;
            u.attacked = unit_attacked[i] == 1;
            u.home = at(unit_home[i]);
            u.created_turn = view.turn - 1;
            if normal_turn
                && !row(K_EXPLODE, 1, i as i32)
                && unit_has(t, kind, "explode")
                && !fx.contains(&0)
            {
                // an Explode unit that cannot explode was trained this turn
                u.created_turn = view.turn;
            }
            u.effects = list_of(fx);
            if carried > 0 {
                let mut q = unit(carried, who, xy(i));
                q.promotion_level = i32::from(carried_veteran);
                q.health = if protect {
                    full(carried, false)?
                } else {
                    health
                };
                // the passenger's kills show only in a Promote row (it is the unit promoted)
                if row(K_PROMOTE, 1, i as i32) {
                    q.xp = 3;
                }
                q.home = u.home;
                q.moved = true;
                q.attacked = true;
                q.created_turn = u.created_turn;
                passengers.push((i, q));
            }
        } else {
            // the top of the displayed band: a carrier's passenger (whose kind sets the
            // maximum) is not shown, so no cap
            u.health = i32::from(unit_health[i]) * 10;
            u.moved = true;
            u.attacked = true;
        }
        on_tile[i] = Some(units.len());
        units.push(u);
    }
    for f in &fill.units {
        if f.tile >= n || on_tile[f.tile].is_some() {
            return Err("a filled unit on a tile that holds one".into());
        }
        if !(1..=seats).contains(&f.owner) {
            return Err("filled unit owner is not a seat".into());
        }
        let max_hp = full(f.kind, f.veteran)?;
        let mut u = unit(f.kind, f.owner, xy(f.tile));
        u.promotion_level = i32::from(f.veteran);
        u.health = if f.health > 0 { f.health } else { max_hp };
        u.moved = true;
        u.attacked = true;
        u.effects = list_of(bit_list(f.effects)?);
        on_tile[f.tile] = Some(units.len());
        units.push(u);
    }
    for (i, q) in passengers {
        let carrier = on_tile[i].ok_or("passenger without carrier")?;
        units[carrier].passenger = Some(units.len() as u32);
        units.push(q);
    }
    for (k, u) in units.iter_mut().enumerate() {
        u.id = k as u32 + 1;
    }
    for (i, node) in on_tile.iter().enumerate() {
        tiles[i].unit = node.map(|k| k as u32);
    }
    link_chains(t, w, h, &on_tile, rows, &mut units)?;

    // ---- players ----
    let me = g
        .players
        .iter()
        .position(|p| p.action.id == viewer)
        .ok_or("the viewer has no seat")?;
    let met: Vec<i32> = view
        .players
        .iter()
        .map(|p| i32::from(p.seat))
        .filter(|&s| s != viewer)
        .collect();
    // offers of peace the viewer has made: from the fill, and from the legal rows where a met
    // living player gets no PeaceTreaty row although the viewer could offer one
    let mut offered: Vec<i32> = Vec::new();
    for &other in &fill.peace_offered {
        if !offered.contains(&other) {
            offered.push(other);
        }
    }
    let cities_of = |who: i32| {
        (0..n)
            .any(|i| tiles[i].owner == who && tiles[i].improvement.is_some_and(|m| m.kind == CITY))
    };
    let mut lost_capitals: Vec<(i32, usize)> = Vec::new();
    for (k, pl) in g.players.iter_mut().enumerate() {
        let id = pl.action.id;
        if id == NATURE {
            continue;
        }
        if let Some(c) = view.colors.iter().find(|(s, _)| i32::from(*s) == id) {
            pl.color = c.1;
        }
        let start = (0..n).find(|&i| tiles[i].capital_of == id);
        pl.start_tile = start.map_or(NULL, xy);
        if k == me {
            pl.action.currency = view.stars;
            pl.available_tech = Inline::new();
            for &tk in &view.tech {
                pl.available_tech.try_push(i32::from(tk))?;
            }
            pl.start_tile = at(view.start_tile);
            pl.casualties = view.units_lost;
            pl.built_unique_improvements = Inline::new();
            for &mk in &view.monuments {
                pl.built_unique_improvements.try_push(i32::from(mk))?;
            }
            pl.action.tasks = Inline::new();
            for task in &view.tasks {
                let ti = usize::try_from(task.kind).map_err(|_| "unknown task kind")?;
                if ti >= crate::step::TASKS.len() {
                    return Err("unknown task kind".into());
                }
                let kind = TaskKind(ti as u8);
                let counter =
                    |of: &str| (kind.name() == of).then_some(i64::from(task.counter.max(0)));
                let explored_tiles = (kind.name() == "Explorer")
                    .then(|| explored.iter().filter(|&&e| e == 1).count() as i64);
                pl.action.tasks.try_push(Task {
                    kind,
                    flags: TaskFlags {
                        started: true,
                        completed: task.completed,
                    },
                    peaceful_turns: counter("Pacifist"),
                    kills: counter("Killer"),
                    conversions: counter("Convert"),
                    explored_tiles,
                })?;
            }
            pl.known_players = Inline::new();
            for &s in &met {
                pl.known_players.try_push(s)?;
            }
        } else {
            pl.action.currency = fill.stars.iter().find(|(s, _)| *s == id).map_or(0, |x| x.1);
            pl.available_tech = match fill.techs.iter().find(|(s, _)| *s == id) {
                Some((_, techs)) => {
                    let mut list = Inline::new();
                    for &tk in techs {
                        list.try_push(tk)?;
                    }
                    list
                }
                None => starting_tech(t, pl.tribe)?,
            };
            if met.contains(&id) {
                pl.known_players = Inline::new();
                pl.known_players.try_push(viewer)?;
            }
            if !fill.dead.contains(&id) && (start.is_none() || !cities_of(id)) {
                lost_capitals.push((id, k));
            }
        }
        // a step refuses a null cache; every tech above is one the catalog knows, so the list
        // is its own refreshed cache (`step::refresh_tech_cache`)
        pl.unlocked_tech_cache = Some(pl.available_tech);
        let score = view.players.iter().find(|p| i32::from(p.seat) == id);
        if let Some(s) = score {
            pl.score = s.score;
        }
    }
    // relations both ways, with the embassy levels of `extras`
    let ids: Vec<i32> = g.players.iter().map(|p| p.action.id).collect();
    for &other in &met {
        let state = relation_of(other);
        let (theirs, ours) = extras
            .embassies
            .iter()
            .find(|e| e.0 == other)
            .map_or((0, 0), |e| (e.1, e.2));
        let mine = Relation {
            state,
            embassy_level: theirs,
            ..Relation::DEFAULT
        };
        let its = Relation {
            state,
            embassy_level: ours,
            ..Relation::DEFAULT
        };
        if let Some(oi) = ids.iter().position(|&x| x == other) {
            g.players[me].relations.try_push((other, mine))?;
            g.players[oi].relations.try_push((viewer, its))?;
        }
    }
    // a met player whose capital or every city is out of sight still lives: it keeps a city
    // on an unexplored tile (prefer one not adjacent to any explored tile, so it never alters
    // fog-edge movement or bridge rules)
    let adj_explored = |i: usize| {
        let c = xy(i);
        (-1..=1).any(|dy| {
            (-1..=1).any(|dx| {
                let (nx, ny) = (c.x + dx, c.y + dy);
                (0..w).contains(&nx)
                    && (0..h).contains(&ny)
                    && explored[(ny * w + nx) as usize] == 1
            })
        })
    };
    let hidden_ok = |i: usize, tiles: &[Tile]| {
        explored[i] != 1
            && tiles[i].unit.is_none()
            && tiles[i].improvement.is_none()
            && !view.lighthouses.iter().any(|l| l.tile as usize == i)
    };
    for (id, k) in lost_capitals {
        let hidden = (0..n)
            .find(|&i| hidden_ok(i, &tiles) && !adj_explored(i))
            .or_else(|| (0..n).find(|&i| hidden_ok(i, &tiles)));
        let Some(i) = hidden else { continue };
        let x = &mut tiles[i];
        x.owner = id;
        x.terrain = 3;
        x.ruling_city = x.coordinates;
        x.improvement = Some(city(CITY, 1, id));
        if g.players[k].start_tile == NULL {
            x.capital_of = id;
            g.players[k].start_tile = x.coordinates;
        }
    }
    // a seat whose original capital is still not on the board: one that is out (`Fill::dead`),
    // its capital under the fog, or one for whose city no hidden tile was left. The rules read
    // the owner of every seat's start tile at each EndTurn (`turns::winner`), dead or not, so
    // it needs one on the board. Best is a tile that says nothing: nobody's (so no seat is
    // credited with the capital), unexplored (the view would show a capital it can see), not
    // another seat's start tile, empty, away from the explored tiles. Only the player's start
    // tile is set: the tile keeps what the view and the fill say of it.
    for k in 0..g.players.len() {
        let id = g.players[k].action.id;
        if k == me || id == NATURE || g.players[k].start_tile != NULL {
            continue;
        }
        let tile = (0..n).min_by_key(|&i| {
            (
                tiles[i].owner != 0,
                explored[i] == 1,
                g.players.iter().any(|p| p.start_tile == xy(i)),
                !hidden_ok(i, &tiles),
                adj_explored(i),
            )
        });
        g.players[k].start_tile = xy(tile.ok_or("an empty board")?);
    }
    // every seat's city count, after placing any hidden cities for out-of-sight living seats
    for pl in &mut g.players {
        let id = pl.action.id;
        if id == NATURE {
            continue;
        }
        pl.cities = tiles
            .iter()
            .filter(|x| x.owner == id && x.improvement.is_some_and(|m| m.kind == CITY))
            .count() as i32;
    }
    // peace offers seen in the rows: a met, living opponent with no PeaceTreaty row although the
    // viewer has the tech and is not at peace with it
    if normal_turn && player_has(t, &view.tech, "peacetreaty") {
        for &other in &met {
            if relation_of(other) != crate::state::PEACE
                && !fill.dead.contains(&other)
                && !rows.iter().any(|r| r[0] == K_PEACE_TREATY && r[4] == other)
                && !offered.contains(&other)
            {
                offered.push(other);
            }
        }
    }
    for other in offered {
        if let Some(o) = g.players.iter_mut().find(|p| p.action.id == other) {
            if !o
                .messages
                .iter()
                .any(|m| m.kind == PEACE_REQUEST_MESSAGE && m.sender == viewer)
            {
                o.messages.try_push(crate::state::Message {
                    kind: PEACE_REQUEST_MESSAGE,
                    sender: viewer,
                })?;
            }
        }
    }

    g.width = w;
    g.tiles = tiles.into();
    g.units = units.into();
    g.effect_lists = lists.into();
    g.current_unit_id = g.units.len() as u32;
    g.current_turn = view.turn;
    g.current_player_index = me as i32;
    g.current_state = crate::menu::STARTED;
    g.commands = 1;
    g.current_command = 1;
    g.decisions = decisions;
    g.actions.clear();
    g.triggers.clear();
    g.needs_routes = false;
    settle_patina(&mut g, t);
    // what the screen shows besides the board: a choice to make, or the final turn
    for r in rows {
        match r[0] {
            K_CITY_REWARD if r[2] >= 0 && (r[2] as usize) < n => {
                let c = xy(r[2] as usize);
                if !g.triggers.iter().any(|x| x.coordinates == c) {
                    g.triggers.push(Trigger {
                        player: viewer,
                        opponent: 0,
                        kind: CITY_LEVEL_UP,
                        coordinates: c,
                    });
                }
            }
            K_PEACE_REPLY if !g.triggers.iter().any(|x| x.opponent == r[4]) => {
                g.triggers.push(Trigger {
                    player: viewer,
                    opponent: r[4],
                    kind: PEACE_REQUEST,
                    coordinates: Xy { x: 0, y: 0 },
                });
            }
            K_END_MATCH => g.current_state = crate::menu::FINAL_TURN,
            _ => {}
        }
    }
    Ok(g)
}

/// Date the improvements whose level grows with age ("patina": the temples and the fungi), for
/// every owner. The view shows neither their level nor the turn they were built, and a level is
/// worked out from that turn (`economy::level_for`): one dated turn 0 would catch up on all its
/// levels at its owner's next turn, and hand out every level's reward again.
///
/// - Fungi give their city population as they grow, which the city's own numbers already count:
///   they are fully grown (a level more for an owner with Microbes, as `level_for` has it).
/// - Temples give score, which the owner's score already counts: they grow on from the level they
///   have here (0 where only the view speaks, else the fill's), a level each `growth_rate` turns.
fn settle_patina(g: &mut Game, t: &Tables) {
    let turn = g.current_turn;
    for i in 0..g.tiles.len() {
        let owner = g.tiles[i].owner;
        let Some(m) = g.tiles[i].improvement else {
            continue;
        };
        let Some(d) = t.improvements.get(m.kind as usize) else {
            continue;
        };
        if !d.improvement_abilities.has("patina") {
            continue;
        }
        let level = if d.growth_rewards.iter().any(|r| r.population != 0) {
            let microbes = crate::menu::player_ability(g, t, owner, "microbes");
            d.max_level.unwrap_or(0) + i32::from(microbes)
        } else {
            m.level
        };
        if let Some(m) = g.tile_mut(i).improvement.as_mut() {
            m.level = level;
            m.founded = turn - level * d.growth_rate.unwrap_or(0);
        }
    }
}

/// Centipede chains (`linked.rs`): the view does not link a head to its segments. A segment
/// always has a leader (a follower whose head dies is upgraded to a head, with no leader); a
/// head's follower caps its moves at the follower's. Each head (row-major) takes the first free
/// segment of its owner next to it (neighbours in row-major order), that segment the next, and
/// so on; a segment left over leads a chain of its own under a leader out of sight. A head that
/// the legal rows show moving two tiles has no follower (a creeping head moves a tile a step,
/// and a follower caps it at the segment's one), so it takes none.
fn link_chains(
    t: &Tables,
    w: i32,
    h: i32,
    on_tile: &[Option<usize>],
    rows: &[[i32; 6]],
    units: &mut [Unit],
) -> Result<(), String> {
    let far = |c: Xy| {
        let i = c.y * w + c.x;
        rows.iter().any(|r| {
            r[0] == K_MOVE
                && r[1] == i
                && ((r[2] % w - c.x).abs() >= 2 || (r[2] / w - c.y).abs() >= 2)
        })
    };
    let (Ok(head), Ok(segment)) = (t.units.id("centipede"), t.units.id("segment")) else {
        return Ok(());
    };
    let (head, segment) = (head as i32, segment as i32);
    let mut used = vec![false; units.len()];
    let next = |units: &[Unit], used: &[bool], k: usize| {
        let c = units[k].coordinates;
        (-1..=1)
            .flat_map(|dy| (-1..=1).map(move |dx| (c.x + dx, c.y + dy)))
            .filter(|&(x, y)| (0..w).contains(&x) && (0..h).contains(&y) && (x, y) != (c.x, c.y))
            .filter_map(|(x, y)| on_tile[(y * w + x) as usize])
            .find(|&j| !used[j] && units[j].kind == segment && units[j].owner == units[k].owner)
    };
    let moves = |c: Xy| rows.iter().any(|r| r[0] == K_MOVE && r[1] == c.y * w + c.x);
    // the tiles' units in row-major order: heads first (those the rows show capped, moving
    // but never two tiles, before those the rows say nothing of), then segments left over
    let mut order: Vec<usize> = on_tile.iter().flatten().copied().collect();
    order.sort_by_key(|&k| {
        let c = units[k].coordinates;
        !(moves(c) && !far(c))
    });
    for pass_kind in [head, segment] {
        for &k in &order {
            if units[k].kind != pass_kind || used[k] {
                continue;
            }
            used[k] = true;
            if pass_kind == head && far(units[k].coordinates) {
                continue;
            }
            if pass_kind == segment {
                // its leader is out of sight: an id no unit has
                units[k].leader = u32::MAX - k as u32;
            }
            let mut cur = k;
            while let Some(j) = next(units, &used, cur) {
                used[j] = true;
                units[cur].follower = units[j].id;
                units[j].leader = units[cur].id;
                cur = j;
            }
        }
    }
    Ok(())
}

fn unit_has(t: &Tables, kind: i32, ability: &str) -> bool {
    t.units
        .get(kind as usize)
        .is_some_and(|d| d.unit_abilities.has(ability))
}

fn player_has(t: &Tables, techs: &[i16], ability: &str) -> bool {
    let techs: Vec<i32> = techs.iter().map(|&k| i32::from(k)).collect();
    crate::tables::unlocks(t.abilities(&techs), ability)
}

/// whether the viewer's techs let it decompose (Decompose offered on its improvements)
fn decomposable(t: &Tables, techs: &[i16]) -> bool {
    player_has(t, techs, "decompose")
}

/// A tribe's starting technologies (`reset::start_match`).
fn starting_tech(t: &Tables, tribe: i32) -> Result<Inline<i32, 56>, String> {
    let Some(d) = t.tribes.get(tribe as usize) else {
        return Ok(Inline::new());
    };
    let mut out = Inline::new();
    for name in &d.starting_tech {
        out.try_push(t.techs.id(name)? as i32)?;
    }
    Ok(out)
}
