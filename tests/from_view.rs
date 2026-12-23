//! The M3 gate for `Game::from_view`: a shadow game built from a seat's view gives that seat's
//! legal list row for row.
//!
//! (a) fully explored: at every decision of seeded random games, a copy of the game in which
//!     the mover has explored every tile; its view, with the other seats' stars and techs
//!     known, rebuilds the copy's legal list exactly.
//! (b) fogged: the real view, with the other seats' stars and techs known and the rest at the
//!     fill's defaults; the decisions whose list depends on what the view hides are counted
//!     by cause; with the true unexplored tiles and hidden units (an oracle belief) every
//!     decision matches.
//! (c) the same on replayed Arena games (`#[ignore]`: needs the records file).
//!
//! Every check also passes the legal rows the seat was shown (`Extras::moves`), as the Arena
//! does; the counts without them are reported beside.

use engine_fast::from_view::{embassies, Extras, Fill, TileFill, UnitFill, ViewConfig};
use engine_fast::menu;
use engine_fast::reset::{reset, Config};
use engine_fast::state::Game;
use engine_fast::tables::Tables;
use engine_fast::view::{self, View};
use std::collections::BTreeMap;

const CATALOG: &str = include_str!("../rules/rules-124.json");

type Row = [i32; 6];

fn tile(width: i32, c: Option<engine_fast_frame::Xy>) -> i32 {
    c.map_or(-1, |c| c.y * width + c.x)
}

/// The legal list as the batch hands it out: rows of six integers, sorted by the first five.
fn rows(g: &Game, t: &Tables) -> Result<(Vec<Row>, Vec<menu::Cand>), String> {
    let mut cands = menu::menu(g, t)?;
    let key = |c: &menu::Cand| {
        let a = &c.action;
        [
            a.kind,
            tile(g.width, a.source),
            tile(g.width, a.target),
            a.option.or(a.accept.map(i32::from)).unwrap_or(-1),
            a.opponent.unwrap_or(-1),
            c.details.price.unwrap_or(-1),
        ]
    };
    cands.sort_by_cached_key(|c| {
        let r = key(c);
        [r[0], r[1], r[2], r[3], r[4]]
    });
    Ok((cands.iter().map(key).collect(), cands))
}

fn mover(g: &Game) -> i32 {
    g.players[g.current_player_index as usize].action.id
}

/// The other seats' stars and techs, as a fill knows them.
fn known_fill(g: &Game, viewer: i32) -> Fill {
    let others = g
        .players
        .iter()
        .filter(|p| p.action.id != viewer && p.action.id != 255);
    Fill {
        stars: others
            .clone()
            .map(|p| (p.action.id, p.action.currency))
            .collect(),
        techs: others
            .clone()
            .map(|p| (p.action.id, p.available_tech.to_vec()))
            .collect(),
        dead: others
            .filter(|p| {
                !g.tiles
                    .iter()
                    .any(|x| x.owner == p.action.id && x.improvement.is_some_and(|m| m.kind == 1))
            })
            .map(|p| p.action.id)
            .collect(),
        ..Fill::default()
    }
}

fn bits(ids: impl Iterator<Item = i64>) -> i16 {
    ids.fold(
        0i16,
        |b, k| if (0..15).contains(&k) { b | 1 << k } else { b },
    )
}

/// The oracle belief: the true unexplored tiles and every unit the viewer does not see.
fn oracle_fill(g: &Game, viewer: i32) -> Fill {
    let mut f = known_fill(g, viewer);
    f.tiles = Some(
        g.tiles
            .iter()
            .map(|x| TileFill {
                terrain: x.terrain,
                climate: x.climate,
                resource: x.resource.unwrap_or(0),
                improvement: x.improvement.map_or(0, |m| m.kind),
                level: x.improvement.map_or(0, |m| m.level),
                owner: x.owner,
                capital_of: x.capital_of,
                road: x.has_road,
                effects: bits(x.effects.iter().map(|&e| i64::from(e))),
            })
            .collect(),
    );
    for (i, x) in g.tiles.iter().enumerate() {
        let Some(node) = x.unit else { continue };
        if menu::visible_unit(g, x, viewer).is_some() {
            continue;
        }
        let u = g.units[node as usize];
        let fx = g
            .effect_lists
            .get(u.effects as usize)
            .map_or(0, |e| bits(e.iter().copied()));
        f.units.push(UnitFill {
            tile: i,
            kind: u.kind,
            owner: u.owner,
            health: u.health,
            veteran: u.promotion_level != 0,
            effects: fx,
        });
    }
    f
}

#[derive(Default, Debug)]
struct Tally {
    decisions: usize,
    exact: usize,
    view_differs: usize,
    /// first differing row kind -> count
    causes: BTreeMap<String, usize>,
    examples: Vec<String>,
}

impl Tally {
    fn record(&mut self, what: &str, truth: &[Row], shadow: &Result<Vec<Row>, String>) {
        self.decisions += 1;
        let Ok(shadow) = shadow else {
            *self
                .causes
                .entry(format!("{what}: error {}", shadow.as_ref().unwrap_err()))
                .or_default() += 1;
            return;
        };
        if shadow == truth {
            self.exact += 1;
            return;
        }
        let missing: Vec<&Row> = truth.iter().filter(|r| !shadow.contains(r)).collect();
        let extra: Vec<&Row> = shadow.iter().filter(|r| !truth.contains(r)).collect();
        let kind = missing
            .first()
            .map(|r| format!("missing kind {}", r[0]))
            .or_else(|| extra.first().map(|r| format!("extra kind {}", r[0])))
            .unwrap_or_else(|| "order".into());
        *self.causes.entry(format!("{what}: {kind}")).or_default() += 1;
        if self.examples.len() < 12 {
            self.examples.push(format!(
                "{what}: missing {:?} extra {:?}",
                &missing[..missing.len().min(4)],
                &extra[..extra.len().min(4)]
            ));
        }
    }
}

/// One decision's checks on `g` (the truth, mover to play) into the tallies.
fn check(g: &Game, t: &Tables, config: &ViewConfig, tallies: &mut [Tally; 6]) {
    let [full, fog, oracle, full0, fog0, oracle0] = tallies;
    let viewer = mover(g);
    let shadow_rows = |v: &View, fill: &Fill, moves: Option<&[Row]>, truth: &Game| {
        let e = embassies(truth, v);
        let extras = Extras {
            moves,
            embassies: &e,
        };
        let s = Game::from_view(v, config, &extras, fill, CATALOG, t)?;
        rows(&s, t).map(|r| (r.0, s))
    };
    // (a) fully explored
    let mut open = g.clone();
    for i in 0..open.tiles.len() {
        if !open.tiles[i].explorers.contains(&viewer) {
            open.tile_mut(i).explorers.push(viewer);
        }
    }
    let mut v = View::default();
    view::write(&open, t, viewer, &mut v).unwrap();
    let truth = rows(&open, t).unwrap().0;
    let fill = known_fill(&open, viewer);
    let with = shadow_rows(&v, &fill, Some(&truth), &open);
    if let Ok((_, s)) = &with {
        let mut back = View::default();
        if view::write(s, t, viewer, &mut back).is_err() || back != v {
            full.view_differs += 1;
            if full.examples.len() < 20 {
                let d = view_difference(&v, &back);
                let extra = d
                    .split("tile ")
                    .nth(1)
                    .and_then(|x| x.split(':').next())
                    .and_then(|x| x.parse::<usize>().ok())
                    .and_then(|i| open.tiles[i].unit)
                    .map(|n| {
                        let u = open.units[n as usize];
                        let p = u.passenger.map(|p| open.units[p as usize]);
                        format!(
                            " truth {:?} passenger {:?}",
                            (u.kind, u.owner, u.health, u.promotion_level),
                            p.map(|p| (p.kind, p.health, p.promotion_level))
                        )
                    })
                    .unwrap_or_default();
                full.examples.push(d + &extra);
            }
        }
    }
    full.record("full", &truth, &with.map(|x| x.0));
    full0.record(
        "full, no rows",
        &truth,
        &shadow_rows(&v, &fill, None, &open).map(|x| x.0),
    );
    // (b) fogged, and with the oracle belief
    let mut v = View::default();
    view::write(g, t, viewer, &mut v).unwrap();
    let truth = rows(g, t).unwrap().0;
    let fill = known_fill(g, viewer);
    let with = shadow_rows(&v, &fill, Some(&truth), g).map(|x| x.0);
    if with.as_ref().is_ok_and(|r| *r != truth) {
        // the cause: fixed by the true unexplored tiles alone, or by the hidden units alone
        let oracle = oracle_fill(g, viewer);
        let tiles_only = Fill {
            tiles: oracle.tiles.clone(),
            ..fill.clone()
        };
        let units_only = Fill {
            units: oracle.units.clone(),
            ..fill.clone()
        };
        let fixed = |f: &Fill| shadow_rows(&v, f, Some(&truth), g).is_ok_and(|x| x.0 == truth);
        let cause = match (fixed(&tiles_only), fixed(&units_only)) {
            (true, false) => "unexplored tiles (terrain/improvements under the fog)",
            (false, true) => "units the view hides",
            (true, true) => "either",
            (false, false) => "both together",
        };
        *fog.causes.entry(format!("fog cause: {cause}")).or_default() += 1;
    }
    // the same with a belief of field (not ocean) under every unexplored tile
    let field = Fill {
        tiles: Some(vec![
            TileFill {
                terrain: 3,
                ..TileFill::default()
            };
            g.tiles.len()
        ]),
        ..fill.clone()
    };
    if shadow_rows(&v, &field, Some(&truth), g).is_ok_and(|x| x.0 == truth) {
        *fog.causes
            .entry("fog exact with a field belief".into())
            .or_default() += 1;
    }
    fog.record("fog", &truth, &with);
    fog0.record(
        "fog, no rows",
        &truth,
        &shadow_rows(&v, &fill, None, g).map(|x| x.0),
    );
    let fill = oracle_fill(g, viewer);
    let with = shadow_rows(&v, &fill, Some(&truth), g).map(|x| x.0);
    oracle.record("oracle", &truth, &with);
    oracle0.record(
        "oracle, no rows",
        &truth,
        &shadow_rows(&v, &fill, None, g).map(|x| x.0),
    );
}

/// Where two views differ, for a report.
fn view_difference(a: &View, b: &View) -> String {
    let n = a.width as usize * a.height as usize;
    if a.tiles != b.tiles && a.tiles.len() == b.tiles.len() {
        for (k, (x, y)) in a.tiles.iter().zip(&b.tiles).enumerate() {
            if x != y {
                return format!(
                    "view plane {} tile {}: {x} vs {y}",
                    view::TILE_PLANES[k / n],
                    k % n
                );
            }
        }
    }
    let fields = [
        ("stars", a.stars != b.stars),
        ("tech", a.tech != b.tech),
        ("revealed", a.revealed_resources != b.revealed_resources),
        ("start", a.start_tile != b.start_tile),
        ("lost", a.units_lost != b.units_lost),
        ("monuments", a.monuments != b.monuments),
        ("tasks", a.tasks != b.tasks),
        ("lighthouses", a.lighthouses != b.lighthouses),
        ("players", a.players != b.players),
        ("colors", a.colors != b.colors),
    ];
    let names: Vec<&str> = fields.iter().filter(|f| f.1).map(|f| f.0).collect();
    format!("view fields {names:?}: {:?} vs {:?}", a.players, b.players)
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// Plays `config` with a seeded random policy (never Resign) for up to `decisions`, checking
/// every decision.
fn play(config: &Config, decisions: usize, t: &Tables, tallies: &mut [Tally; 6]) {
    let mut g = reset(config, CATALOG, t).unwrap();
    let vc = ViewConfig {
        size: config.size,
        map: config.map,
        mode: config.mode,
        tribes: config.tribes.clone(),
        action_limit: config.action_limit,
    };
    assert_eq!(
        ViewConfig::of(&g).as_ref(),
        Some(&vc),
        "the state's own conditions"
    );
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ config.seed as u64);
    for _ in 0..decisions {
        if engine_fast::queries::winner(&g).unwrap().is_some() {
            break;
        }
        check(&g, t, &vc, tallies);
        let (_, cands) = rows(&g, t).unwrap();
        let keep: Vec<&menu::Cand> = cands.iter().filter(|c| c.action.kind != 35).collect();
        if keep.is_empty() {
            break;
        }
        let pick = keep[rng.below(keep.len())].action.clone();
        if engine_fast::step::advance(&mut g, t, &pick).is_err() {
            break;
        }
    }
}

fn report(name: &str, t: &Tally) {
    eprintln!(
        "{name}: {} decisions, {} exact, {} views differ",
        t.decisions, t.exact, t.view_differs
    );
    for (cause, n) in &t.causes {
        eprintln!("  {n:6}  {cause}");
    }
    for e in &t.examples {
        eprintln!("    {e}");
    }
}

fn seeded_configs() -> Vec<(Config, usize)> {
    let mut out = Vec::new();
    for k in 0..16i32 {
        let size = [8, 11, 16][k as usize % 3];
        out.push((
            Config {
                rules: 124,
                seed: 1000 + k * 37,
                size,
                map: 1 + k % 6,
                mode: if k % 4 == 3 { 3 } else { 4 },
                tribes: vec![2 + k, 2 + (k + 7) % 16],
                action_limit: 10_000,
            },
            if size == 16 { 220 } else { 300 },
        ));
    }
    for (k, tribes) in [vec![3, 9, 12], vec![5, 14, 16, 17]]
        .into_iter()
        .enumerate()
    {
        out.push((
            Config {
                rules: 124,
                seed: 77 + k as i32,
                size: 11,
                map: 2 + k as i32,
                mode: 4,
                tribes,
                action_limit: 10_000,
            },
            300,
        ));
    }
    out
}

#[test]
fn a_shadow_rebuilds_the_legal_list_of_seeded_games() {
    let t = Tables::compile(CATALOG).unwrap();
    let mut tallies: [Tally; 6] = Default::default();
    for (config, n) in seeded_configs() {
        play(&config, n, &t, &mut tallies);
    }
    for (name, tally) in [
        "full",
        "fog",
        "oracle",
        "full, no rows",
        "fog, no rows",
        "oracle, no rows",
    ]
    .iter()
    .zip(&tallies)
    {
        report(name, tally);
    }
    let [full, _fog, oracle, ..] = &tallies;
    assert!(full.decisions > 4000);
    assert_eq!(full.exact, full.decisions, "fully explored views");
    assert_eq!(full.view_differs, 0, "the shadow's own view");
    assert_eq!(
        oracle.exact, oracle.decisions,
        "fogged views, oracle belief"
    );
}

/// What `select_records` in bot/pba/src/pba/bench_m0.py keeps, before its numpy shuffle:
/// sizes 11, 14 and 16, two seats, 1 to 1 500 moves, sorted by game id.
fn arena_records() -> Option<Vec<serde_json::Value>> {
    let dir = std::env::var("POLYBOT_DATA").unwrap_or("/home/brooks/polyhedria-bot-data".into());
    let text = std::fs::read_to_string(format!("{dir}/arena/records.jsonl")).ok()?;
    let mut recs: Vec<serde_json::Value> = text
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .filter(|r: &serde_json::Value| {
            let moves = r["moves"].as_array().map_or(0, Vec::len);
            [11, 14, 16].contains(&r["size"].as_i64().unwrap_or(0))
                && moves > 0
                && moves <= 1500
                && r["tribes"].as_array().map_or(0, Vec::len) == 2
        })
        .collect();
    recs.sort_by(|a, b| a["game"].as_str().cmp(&b["game"].as_str()));
    Some(recs)
}

/// (c): 200 Arena games, stratified over sizes in turn (11, 14, 16) by sorted game id, replayed
/// move by move with every decision checked. Run with `-- --ignored`.
#[test]
#[ignore]
fn a_shadow_rebuilds_the_legal_list_of_arena_games() {
    let Some(recs) = arena_records() else {
        eprintln!("no Arena records: skipped");
        return;
    };
    let mut per: BTreeMap<i64, Vec<&serde_json::Value>> = BTreeMap::new();
    for r in &recs {
        per.entry(r["size"].as_i64().unwrap()).or_default().push(r);
    }
    let mut chosen = Vec::new();
    let mut k = 0;
    while chosen.len() < 200 && per.values().any(|v| k / 3 < v.len()) {
        let size = [11, 14, 16][k % 3];
        if let Some(r) = per.get(&size).and_then(|v| v.get(k / 3)) {
            chosen.push(*r);
        }
        k += 1;
    }
    let t = Tables::compile(CATALOG).unwrap();
    let mut tallies: [Tally; 6] = Default::default();
    let mut games = 0;
    let mut tribes_seen = std::collections::BTreeSet::new();
    let mut maps_seen = std::collections::BTreeSet::new();
    for r in chosen {
        let int = |k: &str| r[k].as_i64().unwrap() as i32;
        let config = Config {
            rules: 124,
            seed: int("seed"),
            size: int("size"),
            map: int("map"),
            mode: int("mode"),
            tribes: r["tribes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect(),
            action_limit: int("action_limit") as u32,
        };
        tribes_seen.extend(config.tribes.iter().copied());
        maps_seen.insert(config.map);
        let vc = ViewConfig {
            size: config.size,
            map: config.map,
            mode: config.mode,
            tribes: config.tribes.clone(),
            action_limit: config.action_limit,
        };
        let mut g = reset(&config, CATALOG, &t).unwrap();
        for m in r["moves"].as_array().unwrap() {
            check(&g, &t, &vc, &mut tallies);
            let (_, cands) = rows(&g, &t).unwrap();
            let pick = cands[m.as_u64().unwrap() as usize].action.clone();
            engine_fast::step::advance(&mut g, &t, &pick).unwrap();
        }
        games += 1;
    }
    eprintln!("{games} Arena games, tribes {tribes_seen:?}, maps {maps_seen:?}");
    for (name, tally) in [
        "full",
        "fog",
        "oracle",
        "full, no rows",
        "fog, no rows",
        "oracle, no rows",
    ]
    .iter()
    .zip(&tallies)
    {
        report(name, tally);
    }
    let [full, _fog, oracle, ..] = &tallies;
    assert_eq!(games, 200);
    assert_eq!(full.exact, full.decisions);
    assert_eq!(oracle.exact, oracle.decisions);
}

fn base_view_game(t: &Tables) -> (Game, ViewConfig, View) {
    let config = Config {
        rules: 124,
        seed: 42,
        size: 11,
        map: 2,
        mode: 4,
        tribes: vec![17, 2],
        action_limit: 500,
    };
    let g = reset(&config, CATALOG, t).unwrap();
    let vc = ViewConfig::of(&g).unwrap();
    let mut v = View::default();
    view::write(&g, t, 1, &mut v).unwrap();
    (g, vc, v)
}

#[test]
fn pending_choice_and_ineligible_tiles_do_not_corrupt_inferred_state() {
    let t = Tables::compile(CATALOG).unwrap();
    let (_g, vc, mut v) = base_view_game(&t);
    let n = (v.width as usize) * (v.height as usize);
    let set_plane = |v: &mut View, name: &str, tile: usize, val: i16| {
        let p = view::plane(name).unwrap();
        v.tiles[p * n + tile] = val;
    };
    let explored_p = view::plane("explored").unwrap();
    let exp: Vec<usize> = (0..n)
        .filter(|&i| v.tiles[explored_p * n + i] == 1 && i != v.start_tile as usize)
        .collect();
    assert!(exp.len() >= 5);
    let farm_tile = exp[0];
    let ruin_tile = exp[1];
    let bridge_tile = exp[2];
    let hostile_farm_tile = exp[3];
    let doomux_tile = exp[4];

    v.turn = 5;
    // Give viewer Recycling (36: decompose) and Shields (7: peacetreaty)
    for tech in [7i16, 36] {
        if !v.tech.contains(&tech) {
            v.tech.push(tech);
        }
    }
    // Meet seat 2 (neutral, not at peace)
    if !v.players.iter().any(|p| p.seat == 2) {
        v.players.push(view::PlayerView {
            seat: 2,
            tribe: 2,
            relation: 0,
            score: 500,
        });
    }
    // Viewer farm (eligible to decompose on a normal turn)
    set_plane(&mut v, "owner", farm_tile, 1);
    set_plane(&mut v, "improvement", farm_tile, 5);
    set_plane(&mut v, "unit_kind", farm_tile, 0);
    // Viewer Ruin (non-destroyable kind 2)
    set_plane(&mut v, "owner", ruin_tile, 1);
    set_plane(&mut v, "improvement", ruin_tile, 2);
    set_plane(&mut v, "unit_kind", ruin_tile, 0);
    let start_tile = v.start_tile;
    // Viewer Bridge (48) occupied by own unit
    set_plane(&mut v, "owner", bridge_tile, 1);
    set_plane(&mut v, "improvement", bridge_tile, 48);
    set_plane(&mut v, "unit_kind", bridge_tile, 2);
    set_plane(&mut v, "unit_owner", bridge_tile, 1);
    set_plane(&mut v, "unit_health", bridge_tile, 10);
    set_plane(&mut v, "unit_effects", bridge_tile, 0);
    set_plane(&mut v, "unit_passenger", bridge_tile, 0);
    set_plane(&mut v, "unit_veteran", bridge_tile, 0);
    set_plane(&mut v, "unit_moved", bridge_tile, 0);
    set_plane(&mut v, "unit_attacked", bridge_tile, 0);
    set_plane(&mut v, "unit_kills", bridge_tile, 0);
    set_plane(&mut v, "unit_home", bridge_tile, start_tile);
    // Viewer farm occupied by hostile enemy unit
    set_plane(&mut v, "owner", hostile_farm_tile, 1);
    set_plane(&mut v, "improvement", hostile_farm_tile, 5);
    set_plane(&mut v, "unit_kind", hostile_farm_tile, 2);
    set_plane(&mut v, "unit_owner", hostile_farm_tile, 2);
    set_plane(&mut v, "unit_health", hostile_farm_tile, 10);
    // Viewer Doomux (29: explode)
    set_plane(&mut v, "unit_kind", doomux_tile, 29);
    set_plane(&mut v, "unit_owner", doomux_tile, 1);
    set_plane(&mut v, "unit_health", doomux_tile, 20);
    set_plane(&mut v, "unit_effects", doomux_tile, 0);
    set_plane(&mut v, "unit_passenger", doomux_tile, 0);
    set_plane(&mut v, "unit_veteran", doomux_tile, 0);
    set_plane(&mut v, "unit_moved", doomux_tile, 0);
    set_plane(&mut v, "unit_attacked", doomux_tile, 0);
    set_plane(&mut v, "unit_kills", doomux_tile, 0);
    set_plane(&mut v, "unit_home", doomux_tile, start_tile);

    // 1. Pending CityReward choice: legal list has ONLY K_CITY_REWARD (11), so absence of
    // Decompose / Explode / PeaceTreaty must NOT mark DECOMPOSING, created_turn==turn, or
    // bogus peace offers.
    let pending = [[11, -1, i32::from(v.start_tile), 2, -1, -1]];
    let extras_pending = Extras {
        moves: Some(&pending),
        embassies: &[],
    };
    let s_pending =
        Game::from_view(&v, &vc, &extras_pending, &Fill::default(), CATALOG, &t).unwrap();
    assert!(
        !s_pending.tiles[farm_tile]
            .improvement
            .unwrap()
            .effects
            .contains(&0),
        "pending choice must not mark farm DECOMPOSING"
    );
    let doomux_node = s_pending.tiles[doomux_tile].unit.unwrap() as usize;
    assert_eq!(
        s_pending.units[doomux_node].created_turn,
        v.turn - 1,
        "pending choice must not infer Explode unit was trained this turn"
    );
    let opp = s_pending.player(2).unwrap();
    assert!(
        opp.messages.is_empty(),
        "pending choice must not infer bogus peace offer message"
    );

    // 2. Normal turn with EndTurn only (no Decompose row): farm DOES get DECOMPOSING, while
    // Ruin, unit-occupied Bridge, and hostile-occupied farm must NOT get DECOMPOSING.
    let normal = [[18, -1, -1, -1, -1, -1]];
    let extras_normal = Extras {
        moves: Some(&normal),
        embassies: &[],
    };
    let s_normal = Game::from_view(&v, &vc, &extras_normal, &Fill::default(), CATALOG, &t).unwrap();
    assert!(
        s_normal.tiles[farm_tile]
            .improvement
            .unwrap()
            .effects
            .contains(&0),
        "eligible viewer farm missing K_DECOMPOSE on normal turn should be DECOMPOSING"
    );
    for (label, tile) in [
        ("ruin", ruin_tile),
        ("occupied bridge", bridge_tile),
        ("hostile-occupied farm", hostile_farm_tile),
    ] {
        assert!(
            !s_normal.tiles[tile]
                .improvement
                .unwrap()
                .effects
                .contains(&0),
            "{label} must not be marked DECOMPOSING"
        );
    }
}

#[test]
fn opponent_city_count_is_populated_and_hidden_city_avoids_fog_edge() {
    let t = Tables::compile(CATALOG).unwrap();
    let (_g, vc, v) = base_view_game(&t);
    let w = i32::from(v.width);
    let h = i32::from(v.height);
    let n = (w * h) as usize;
    let explored_p = view::plane("explored").unwrap();

    // Fogged view: seat 2 is alive and hidden, so lost_capitals places a hidden city.
    let s = Game::from_view(&v, &vc, &Extras::default(), &Fill::default(), CATALOG, &t).unwrap();
    assert_eq!(s.player(1).unwrap().cities, 1);
    assert_eq!(s.player(2).unwrap().cities, 1);
    let cap = s.player(2).unwrap().start_tile;
    assert!(cap.x >= 0 && cap.y >= 0);
    // Placed hidden capital must not be adjacent to any explored tile (when interior fog exists)
    let adj_explored = (-1..=1).any(|dy| {
        (-1..=1).any(|dx| {
            let (nx, ny) = (cap.x + dx, cap.y + dy);
            (0..w).contains(&nx)
                && (0..h).contains(&ny)
                && v.tiles[explored_p * n + (ny * w + nx) as usize] == 1
        })
    });
    assert!(
        !adj_explored,
        "hidden opponent capital at {cap:?} should prefer a tile not adjacent to explored tiles"
    );

    // Dead opponent in fill.dead -> 0 cities.
    let dead_fill = Fill {
        dead: vec![2],
        ..Fill::default()
    };
    let s_dead = Game::from_view(&v, &vc, &Extras::default(), &dead_fill, CATALOG, &t).unwrap();
    assert_eq!(s_dead.player(2).unwrap().cities, 0);
}

#[test]
fn malformed_view_and_fill_return_err_not_panic() {
    let t = Tables::compile(CATALOG).unwrap();
    let (_g, vc, v) = base_view_game(&t);
    let n = (v.width as usize) * (v.height as usize);
    let explored_p = view::plane("explored").unwrap();
    let unexp = (0..n).find(|&i| v.tiles[explored_p * n + i] == 0).unwrap();

    // Wrong fill.tiles length
    let f = Fill {
        tiles: Some(vec![TileFill::default(); 3]),
        ..Fill::default()
    };
    assert!(Game::from_view(&v, &vc, &Extras::default(), &f, CATALOG, &t).is_err());

    // Mangrove terrain in fill.tiles
    let mut ft = vec![
        TileFill {
            terrain: 2,
            ..TileFill::default()
        };
        n
    ];
    ft[unexp].terrain = 8;
    let f = Fill {
        tiles: Some(ft.clone()),
        ..Fill::default()
    };
    assert!(Game::from_view(&v, &vc, &Extras::default(), &f, CATALOG, &t).is_err());

    // Unknown resource & unknown improvement in fill.tiles
    ft[unexp].terrain = 3;
    ft[unexp].resource = 999;
    let f = Fill {
        tiles: Some(ft.clone()),
        ..Fill::default()
    };
    assert!(Game::from_view(&v, &vc, &Extras::default(), &f, CATALOG, &t).is_err());
    ft[unexp].resource = 0;
    ft[unexp].improvement = 999;
    let f = Fill {
        tiles: Some(ft),
        ..Fill::default()
    };
    assert!(Game::from_view(&v, &vc, &Extras::default(), &f, CATALOG, &t).is_err());

    // Invalid fill.units kind (even when health > 0) and invalid owner
    let f = Fill {
        units: vec![UnitFill {
            tile: unexp,
            kind: 999,
            owner: 2,
            health: 100,
            veteran: false,
            effects: 0,
        }],
        ..Fill::default()
    };
    assert!(Game::from_view(&v, &vc, &Extras::default(), &f, CATALOG, &t).is_err());
    let f = Fill {
        units: vec![UnitFill {
            tile: unexp,
            kind: 2,
            owner: 99,
            health: 100,
            veteran: false,
            effects: 0,
        }],
        ..Fill::default()
    };
    assert!(Game::from_view(&v, &vc, &Extras::default(), &f, CATALOG, &t).is_err());

    // Unknown tech in fill.techs
    let f = Fill {
        techs: vec![(2, vec![999])],
        ..Fill::default()
    };
    assert!(Game::from_view(&v, &vc, &Extras::default(), &f, CATALOG, &t).is_err());

    // Unknown tech in the view itself
    for tk in [999, -1] {
        let mut bad = v.clone();
        bad.tech.push(tk);
        let e = Game::from_view(&bad, &vc, &Extras::default(), &Fill::default(), CATALOG, &t);
        assert_eq!(e.err().as_deref(), Some("unknown tech in view"));
    }

    // decisions > action_limit
    let f = Fill {
        decisions: Some(u64::from(vc.action_limit) + 1),
        ..Fill::default()
    };
    assert!(Game::from_view(&v, &vc, &Extras::default(), &f, CATALOG, &t).is_err());

    // Duplicate peace_offered does not overflow Inline<Message, 5>
    let f = Fill {
        peace_offered: vec![2; 10],
        ..Fill::default()
    };
    let s = Game::from_view(&v, &vc, &Extras::default(), &f, CATALOG, &t).unwrap();
    assert_eq!(s.player(2).unwrap().messages.len(), 1);

    // Out-of-bounds lighthouse tile
    let mut bad = v.clone();
    bad.lighthouses.push(view::LighthouseView {
        tile: -1,
        explorers: [1, 0, 0, 0, 0, 0, 0],
    });
    assert!(Game::from_view(&bad, &vc, &Extras::default(), &Fill::default(), CATALOG, &t).is_err());

    // Out-of-range task kind
    let mut bad = v.clone();
    bad.tasks.push(view::TaskView {
        kind: 99,
        completed: false,
        counter: 0,
    });
    assert!(Game::from_view(&bad, &vc, &Extras::default(), &Fill::default(), CATALOG, &t).is_err());

    // >5 tile effect bits set -> Err instead of Inline::push panic
    let mut bad = v.clone();
    let fx_p = view::plane("effects").unwrap();
    bad.tiles[fx_p * n + bad.start_tile as usize] = 0x003F;
    assert!(Game::from_view(&bad, &vc, &Extras::default(), &Fill::default(), CATALOG, &t).is_err());

    // >255 city_parks -> Err instead of Counts::push panic
    let mut bad = v.clone();
    let parks_p = view::plane("city_parks").unwrap();
    bad.tiles[parks_p * n + bad.start_tile as usize] = 300;
    assert!(Game::from_view(&bad, &vc, &Extras::default(), &Fill::default(), CATALOG, &t).is_err());
}

/// A raw shadow (as `from_view` built it, nothing patched) plays `moves` decisions by itself:
/// a Research where one is offered, else Moves with an EndTurn every fourth decision. Counts
/// the kinds taken.
fn play_on(g: &mut Game, t: &Tables, moves: usize, at: &str, taken: &mut BTreeMap<i32, usize>) {
    for step in 0..moves {
        if engine_fast::queries::winner(g).unwrap().is_some() {
            break;
        }
        let (_, cands) = rows(g, t).unwrap_or_else(|e| panic!("{at}, step {step}: list: {e}"));
        let of = |kind: i32| cands.iter().find(|c| c.action.kind == kind);
        let end = of(15).filter(|_| step % 4 == 3);
        let pick = end
            .or_else(|| of(8))
            .or_else(|| of(6))
            .or_else(|| of(15))
            // a pending choice: its rows are the whole list
            .unwrap_or_else(|| cands.iter().find(|c| c.action.kind != 35).unwrap())
            .action
            .clone();
        engine_fast::step::advance(g, t, &pick)
            .unwrap_or_else(|e| panic!("{at}, step {step}, kind {}: {e}", pick.kind));
        *taken.entry(pick.kind).or_default() += 1;
    }
}

#[test]
fn a_raw_fogged_shadow_plays_on() {
    let t = Tables::compile(CATALOG).unwrap();
    let mut taken = BTreeMap::new();
    let mut shadows = 0;
    for (k, tribes) in [vec![7, 2], vec![3, 17], vec![9, 5, 16], vec![2, 12, 4, 7]]
        .into_iter()
        .enumerate()
    {
        let config = Config {
            rules: 124,
            seed: 70 + k as i32,
            size: 11 + k as i32,
            map: 1 + k as i32,
            mode: 4,
            tribes,
            action_limit: 500,
        };
        let mut g = reset(&config, CATALOG, &t).unwrap();
        let vc = ViewConfig::of(&g).unwrap();
        let mut rng = Rng(91 + k as u64);
        for decision in 0..120 {
            if engine_fast::queries::winner(&g).unwrap().is_some() {
                break;
            }
            let (truth, cands) = rows(&g, &t).unwrap();
            if decision % 10 == 0 {
                let viewer = mover(&g);
                let mut v = View::default();
                view::write(&g, &t, viewer, &mut v).unwrap();
                let e = embassies(&g, &v);
                let extras = Extras {
                    moves: Some(&truth),
                    embassies: &e,
                };
                for fill in [Fill::default(), known_fill(&g, viewer)] {
                    let mut s = Game::from_view(&v, &vc, &extras, &fill, CATALOG, &t).unwrap();
                    for p in s.players.iter().filter(|p| p.action.id != 255) {
                        assert_eq!(p.unlocked_tech_cache.as_ref(), Some(&p.available_tech));
                    }
                    let at = format!("game {k}, decision {decision}");
                    let turn = s.current_turn;
                    play_on(&mut s, &t, 20, &at, &mut taken);
                    assert!(
                        s.current_turn > turn
                            || engine_fast::queries::winner(&s).unwrap().is_some(),
                        "{at}: no turn passed"
                    );
                    shadows += 1;
                }
            }
            let keep: Vec<_> = cands.iter().filter(|c| c.action.kind != 35).collect();
            let pick = keep[rng.below(keep.len())].action.clone();
            engine_fast::step::advance(&mut g, &t, &pick).unwrap();
        }
    }
    eprintln!("{shadows} shadows, moves by kind {taken:?}");
    assert!(shadows > 60, "{shadows}");
    for kind in [6, 8, 15] {
        assert!(taken.get(&kind).is_some_and(|&n| n > 50), "{taken:?}");
    }
}

/// A seat that is out, its original capital never explored: its start tile is on the board, on
/// a tile nobody owns, so the first EndTurn (which reads the owner of every start tile) passes.
#[test]
fn a_dead_seat_with_an_unexplored_capital_survives_end_turn() {
    let t = Tables::compile(CATALOG).unwrap();
    let config = Config {
        rules: 124,
        seed: 42,
        size: 11,
        map: 2,
        mode: 4,
        tribes: vec![17, 2, 7, 9],
        action_limit: 500,
    };
    let g = reset(&config, CATALOG, &t).unwrap();
    let vc = ViewConfig::of(&g).unwrap();
    let mut v = View::default();
    view::write(&g, &t, 1, &mut v).unwrap();
    let n = v.width as usize * v.height as usize;
    let explored = view::plane("explored").unwrap() * n;
    let ended = |s: &mut Game, at: &str| {
        let (_, cands) = rows(s, &t).unwrap();
        let end = cands.iter().find(|c| c.action.kind == 15).unwrap();
        engine_fast::step::advance(s, &t, &end.action).unwrap_or_else(|e| panic!("{at}: {e}"));
    };
    for dead in [vec![2], vec![3], vec![2, 4], vec![3, 4]] {
        let at = format!("dead {dead:?}");
        let fill = Fill {
            dead: dead.clone(),
            ..Fill::default()
        };
        let mut s = Game::from_view(&v, &vc, &Extras::default(), &fill, CATALOG, &t).unwrap();
        let mut starts = Vec::new();
        for &id in &dead {
            let p = s.player(id).unwrap();
            assert_eq!(p.cities, 0, "{at}");
            let i = s.index(p.start_tile).expect("a start tile on the board");
            assert_eq!(s.tiles[i].owner, 0, "{at}: owned start tile");
            assert_eq!(s.tiles[i].capital_of, 0, "{at}: the tile is left as it was");
            assert_eq!(v.tiles[explored + i], 0, "{at}: a tile the viewer sees");
            starts.push(i);
        }
        starts.dedup();
        assert_eq!(starts.len(), dead.len(), "{at}: a tile each");
        // the view is the one it was built from
        let mut back = View::default();
        view::write(&s, &t, 1, &mut back).unwrap();
        assert!(back == v, "{at}: {}", view_difference(&v, &back));
        // two rounds: the dead seats get no turn and win nothing
        for turn in 0..2 * (4 - dead.len()) {
            assert!(!dead.contains(&mover(&s)), "{at}: a dead seat to move");
            ended(&mut s, &format!("{at}, turn {turn}"));
            assert_eq!(engine_fast::queries::winner(&s).unwrap(), None, "{at}");
            for &id in &dead {
                assert_eq!(s.player(id).unwrap().capital_count_cache, 0, "{at}");
            }
        }
        assert_eq!(mover(&s), 1, "{at}");
    }
    // with every other seat out, the EndTurn ends the game
    let fill = Fill {
        dead: vec![2, 3, 4],
        ..Fill::default()
    };
    let mut s = Game::from_view(&v, &vc, &Extras::default(), &fill, CATALOG, &t).unwrap();
    ended(&mut s, "all dead");
    assert_eq!(engine_fast::queries::winner(&s).unwrap(), Some(1));

    // no unowned tile under the fog, or none unexplored at all: still a tile of the board
    let claimed = Fill {
        dead: vec![2],
        tiles: Some(vec![
            TileFill {
                terrain: 3,
                owner: 3,
                ..TileFill::default()
            };
            n
        ]),
        ..Fill::default()
    };
    let mut s = Game::from_view(&v, &vc, &Extras::default(), &claimed, CATALOG, &t).unwrap();
    ended(&mut s, "every hidden tile owned");
    let mut open = v.clone();
    for i in (0..n).filter(|&i| v.tiles[explored + i] == 0) {
        for p in 0..view::TILE_PLANES.len() {
            open.tiles[p * n + i] = 0;
        }
        open.tiles[explored + i] = 1;
        open.tiles[view::plane("terrain").unwrap() * n + i] = 3;
        open.tiles[view::plane("ruling_city").unwrap() * n + i] = -1;
    }
    for dead in [vec![2], vec![]] {
        // (a seat called alive with no city to be seen and nowhere to hide one is out too)
        let fill = Fill {
            dead,
            ..Fill::default()
        };
        let mut s = Game::from_view(&open, &vc, &Extras::default(), &fill, CATALOG, &t).unwrap();
        for id in 2..=4 {
            let start = s.player(id).unwrap().start_tile;
            assert_eq!(s.tile(start).expect("on the board").owner, 0, "seat {id}");
        }
        ended(&mut s, "explored board");
    }
}

/// A game at turn 12 in which seat 1 sees the whole board, and beside each capital stands an
/// improvement of `kind` at `level`, as old as that level needs.
fn grown_improvements(t: &Tables, kind: &str, level: i32) -> (Game, ViewConfig, Vec<usize>) {
    let config = Config {
        rules: 124,
        seed: 42,
        size: 11,
        map: 1,
        mode: 4,
        tribes: vec![17, 2],
        action_limit: 500,
    };
    let mut g = reset(&config, CATALOG, t).unwrap();
    let vc = ViewConfig::of(&g).unwrap();
    g.current_turn = 12;
    // the seats have met: the view shows the other's score
    g.players[0].known_players.push(2);
    g.players[1].known_players.push(1);
    for i in 0..g.tiles.len() {
        if !g.tiles[i].explorers.contains(&1) {
            g.tile_mut(i).explorers.push(1);
        }
    }
    let kind = t.improvements.id(kind).unwrap();
    let rate = t.improvements.get(kind).unwrap().growth_rate.unwrap();
    let mut at = Vec::new();
    for seat in [1, 2] {
        let city = g.player(seat).unwrap().start_tile;
        let proto = g.tiles[g.index(city).unwrap()].improvement.unwrap();
        let i = (0..g.tiles.len())
            .find(|&i| {
                let x = &g.tiles[i];
                x.owner == seat && x.ruling_city == city && x.improvement.is_none()
            })
            .unwrap();
        let x = g.tile_mut(i);
        x.resource = None;
        x.improvement = Some(engine_fast::state::Improvement {
            kind: kind as i32,
            owner: 0,
            founder: seat,
            level,
            founded: 12 - level * rate,
            named: false,
            ..proto
        });
        at.push(i);
    }
    (g, vc, at)
}

fn end_turn(g: &mut Game, t: &Tables) {
    let (_, cands) = rows(g, t).unwrap();
    let end = cands.iter().find(|c| c.action.kind == 15).unwrap();
    engine_fast::step::advance(g, t, &end.action).unwrap();
}

/// Per seat, its capital's population and progress (level) and its score.
fn capitals(g: &Game) -> Vec<(i32, i32, i64)> {
    [1, 2]
        .into_iter()
        .map(|seat| {
            let p = g.player(seat).unwrap();
            let m = g.tile(p.start_tile).unwrap().improvement.unwrap();
            (m.population, m.level, p.score)
        })
        .collect()
}

/// A grown fungus has given its city its population already, and the city's numbers in the view
/// count it: in the shadow it gives neither seat anything at the next turns, with Microbes (which
/// lets it grow a level higher) or without. Without `settle_patina` both cities go from 0 to 1.
#[test]
fn a_grown_fungus_gives_its_city_nothing_twice() {
    let t = Tables::compile(CATALOG).unwrap();
    let microbes = (0..64)
        .find(|&k| {
            t.techs
                .get(k)
                .is_some_and(|x| x.ability_unlocks.has("microbes"))
        })
        .unwrap() as i32;
    for known in [false, true] {
        let level = 1 + i32::from(known);
        let (mut g, vc, at) = grown_improvements(&t, "fungi", level);
        if known {
            for p in g.players.iter_mut().filter(|p| p.action.id != 255) {
                p.available_tech.push(microbes);
                p.unlocked_tech_cache = Some(p.available_tech);
            }
        }
        let mut v = View::default();
        view::write(&g, &t, 1, &mut v).unwrap();
        let fill = known_fill(&g, 1);
        let mut s = Game::from_view(&v, &vc, &Extras::default(), &fill, CATALOG, &t).unwrap();
        // the shadow and the real game alike: the levels stand, the cities gain nothing
        let (before, real) = (capitals(&s), capitals(&g));
        for turn in 0..6 {
            end_turn(&mut s, &t);
            end_turn(&mut g, &t);
            assert_eq!(capitals(&s), before, "known {known}, turn {turn}: shadow");
            for &i in &at {
                assert_eq!(s.tiles[i].improvement.unwrap().level, level, "turn {turn}");
            }
            assert_eq!(capitals(&g), real, "known {known}, turn {turn}: real");
        }
    }
}

/// An old enemy temple gave its score when it grew. Its level is not in the view, and in the
/// shadow it goes on growing a level each two turns from now; without `settle_patina` it caught up
/// on every level at its owner's next turn (level 3: a score of 630 became 930).
#[test]
fn an_old_enemy_temple_does_not_catch_up_on_its_score() {
    let t = Tables::compile(CATALOG).unwrap();
    for kind in ["temple", "foresttemple", "mountaintemple"] {
        let (g, vc, at) = grown_improvements(&t, kind, 3);
        let mut v = View::default();
        view::write(&g, &t, 1, &mut v).unwrap();
        let fill = known_fill(&g, 1);
        let mut s = Game::from_view(&v, &vc, &Extras::default(), &fill, CATALOG, &t).unwrap();
        let scores = |g: &Game| [1, 2].map(|k| g.player(k).unwrap().score);
        let before = scores(&s);
        assert_eq!(before, scores(&g), "{kind}: the view's scores");
        // the enemy's turn 12, then turn 13 for both: no temple is two turns older
        for turn in 0..3 {
            end_turn(&mut s, &t);
            assert_eq!(scores(&s), before, "{kind}, turn {turn}");
        }
        // turn 14: each grows its one level, at its owner's turn
        end_turn(&mut s, &t);
        assert_eq!(scores(&s), [before[0] + 100, before[1]], "{kind}");
        end_turn(&mut s, &t);
        assert_eq!(scores(&s), before.map(|x| x + 100), "{kind}");
        for &i in &at {
            assert_eq!(s.tiles[i].improvement.unwrap().founded, 12, "{kind}");
        }
    }
}

/// A temple the fill places under the fog has the level the fill gives it, and the age of that level.
#[test]
fn a_filled_temple_keeps_its_level() {
    let t = Tables::compile(CATALOG).unwrap();
    let (g, vc, mut v) = base_view_game(&t);
    v.turn = 9;
    let n = g.tiles.len();
    let explored = view::plane("explored").unwrap() * n;
    let at = (0..n).find(|&i| v.tiles[explored + i] == 0).unwrap();
    let mut tiles = vec![
        TileFill {
            terrain: 3,
            ..TileFill::default()
        };
        n
    ];
    tiles[at] = TileFill {
        terrain: 3,
        improvement: t.improvements.id("temple").unwrap() as i32,
        level: 2,
        owner: 2,
        ..TileFill::default()
    };
    let fill = Fill {
        tiles: Some(tiles),
        ..known_fill(&g, 1)
    };
    let mut s = Game::from_view(&v, &vc, &Extras::default(), &fill, CATALOG, &t).unwrap();
    let score = s.player(2).unwrap().score;
    end_turn(&mut s, &t);
    assert_eq!(s.tiles[at].improvement.unwrap().level, 2);
    assert_eq!(s.player(2).unwrap().score, score);
}
