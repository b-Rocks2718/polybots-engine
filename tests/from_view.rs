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

use engine_fast::from_view::{Extras, Fill, TileFill, UnitFill, ViewConfig};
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

fn embassies(g: &Game, v: &View) -> Vec<(i32, i32, i32)> {
    let level = |of: i32, other: i32| {
        g.player(of)
            .and_then(|p| p.relation(other))
            .map_or(0, |r| r.embassy_level)
    };
    let me = i32::from(v.viewer);
    v.players
        .iter()
        .skip(1)
        .map(|p| {
            let s = i32::from(p.seat);
            (s, level(me, s), level(s, me))
        })
        .collect()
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
