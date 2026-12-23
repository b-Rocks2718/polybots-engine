//! Upstream's `clone_slots`, `determinize_slot` and `build_world_from_view` beside this fork's
//! `clone_slot` and `load_view_of`: ways to a search root that do not disturb each other.

use engine_fast::contract;
use engine_fast::menu::menu;
use engine_fast::reset::{reset, Config};
use engine_fast::state::{Game, Improvement, Message, Relation, Xy, PEACE};
use engine_fast::step::advance;
use engine_fast::tables::Tables;
use engine_fast::view::{self, View, TILE_PLANES};
use engine_fast_batch::determinize::{determinize_game, DeterminizeSpec};
use engine_fast_batch::outputs::Plane;
use engine_fast_batch::{Applied, Batch, Status, SKIP};

const CATALOG: &str = include_str!("../../rules/rules-124.json");
const GAMES: usize = 6;
const EXAMINE_RUINS: i32 = 14;
const END_TURN: i32 = 15;
const PEACE_TREATY: i32 = 27;

fn config(k: usize) -> Config {
    Config {
        rules: 124,
        seed: 900 + k as i32,
        size: 11,
        map: 1 + k as i32,
        mode: 4,
        tribes: vec![[2, 3, 5][k % 3], [7, 9][k % 2]],
        action_limit: 500,
    }
}

/// The first legal move after a seeded offset that is not Resign.
fn choose(b: &Batch, k: usize, rng: &mut u64) -> i32 {
    *rng = rng
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let rows = b.moves(k);
    let from = (*rng >> 33) as usize;
    (0..rows.len())
        .map(|i| (from + i) % rows.len())
        .find(|&i| rows[i][0] != 35)
        .map_or(SKIP, |i| i as i32)
}

fn digest(b: &Batch, k: usize) -> Option<String> {
    b.export_state(k).map(|v| contract::digest(&v))
}

#[test]
fn clone_slots_is_clone_slot_with_lenient_destinations() {
    let mut b = Batch::new(CATALOG, 5, 1).unwrap();
    b.reset(&[(0, config(0)), (4, config(1))]).unwrap();
    let (root, other) = (digest(&b, 0), digest(&b, 4));
    // the source itself and a repeat are accepted; a slot out of range changes nothing
    assert!(b.clone_slots(0, &[1, 5]).is_err());
    assert!(b.clone_slots(5, &[]).is_err());
    assert_eq!(b.status(1), Status::Empty);
    b.clone_slots(0, &[1, 0, 2, 1]).unwrap();
    for k in [0, 1, 2] {
        assert_eq!(digest(&b, k), root, "slot {k}");
        assert_eq!((b.moves(k), b.view(k)), (b.moves(0), b.view(0)), "slot {k}");
    }
    assert_eq!(b.status(3), Status::Empty);
    assert_eq!(digest(&b, 4), other);
}

#[test]
fn a_determinized_slot_shows_the_seats_view_and_feeds_the_shadow_loader() {
    // 0..GAMES the games, then their determinized worlds, then shadows of those worlds
    let mut b = Batch::new(CATALOG, 3 * GAMES, 1).unwrap();
    let starts: Vec<(usize, Config)> = (0..GAMES).map(|k| (k, config(k))).collect();
    b.reset(&starts).unwrap();
    let techs = vec![0u8; b.tech_ids()];
    let n = 121;
    let (zero, field) = (vec![0i16; n], vec![3i16; n]);
    let mut rng = 5;
    let mut applied = vec![Applied::Skipped; 3 * GAMES];
    let mut checked = 0;
    for round in 0..10 {
        for k in 0..GAMES {
            if b.status(k) != Status::Playing {
                continue;
            }
            let at = format!("round {round}, game {k}");
            let (det, shadow) = (GAMES + k, 2 * GAMES + k);
            let g = b.game(k).unwrap();
            let seat = g.players[g.current_player_index as usize].action.id;
            let before = digest(&b, k);
            // the belief states the ruins the view hints at under fog (kind 2): `determinize_game`
            // does not add them, as `from_view` does
            let v = b.view(k).unwrap();
            let hint = TILE_PLANES.iter().position(|p| *p == "ruin_hint").unwrap();
            let ruins: Vec<i16> = (0..n).map(|i| v.tile_plane(hint)[i].max(0) * 2).collect();
            let spec = DeterminizeSpec {
                terrain: &field,
                resource: &zero,
                improvement: &ruins,
                owner: &zero,
                unit_kind: &zero,
                unit_owner: &zero,
                unit_health: &zero,
                city_level: &zero,
                opp_tech: &techs,
                opp_stars: 3,
                opp_score: 100,
                rng_seed: 42,
            };
            assert!(b.determinize_slot(k, 3 * GAMES, seat, &spec).is_err());
            b.determinize_slot(k, det, seat, &spec).unwrap();
            assert_eq!(digest(&b, k), before, "{at}: the source changed");
            assert_eq!(b.status(det), Status::Playing, "{at}: {}", b.reason(det));
            // the seat's view, but for the colour of a player it has not met (`met_colors`), and
            // for who explored a lighthouse: `determinize_game` rebuilds every tile's explorers
            // (`from_view` keeps a lighthouse's)
            let seen = |k: usize| {
                let mut v = met_colors(b.view(k).unwrap().clone());
                v.lighthouses
                    .iter_mut()
                    .for_each(|l| l.explorers = Default::default());
                v
            };
            assert_eq!(seen(det), seen(k), "{at}: view");
            // the new output is computed on a determinized world as on any game
            let near = b.plane(det, Plane::HiddenEnemyNearby).unwrap().unwrap();
            assert!(!near.contains(&1), "{at}: no invisible unit is kept");
            b.load_view_of(shadow, det, &Default::default()).unwrap();
            assert_eq!(
                b.status(shadow),
                Status::Playing,
                "{at}: {}",
                b.reason(shadow)
            );
            assert_eq!(b.view(shadow), b.view(det), "{at}: shadow's view");
            // and its exported state loads as the same game
            let state = b.export_state(det).unwrap();
            b.load_state(shadow, &state).unwrap();
            assert_eq!(b.export_state(shadow).unwrap(), state, "{at}: the state");
            assert_eq!(b.view(shadow), b.view(det), "{at}: the loaded world's view");
            checked += 1;
        }
        // the determinized worlds play on by themselves: none breaks an engine invariant
        for _ in 0..25 {
            let m: Vec<i32> = (0..3 * GAMES)
                .map(|k| {
                    if k < 2 * GAMES {
                        choose(&b, k, &mut rng)
                    } else {
                        SKIP
                    }
                })
                .collect();
            b.step(&m, &mut applied).unwrap();
            for k in GAMES..2 * GAMES {
                assert!(
                    !matches!(b.status(k), Status::Failed | Status::Refused),
                    "round {round}, slot {k}: {}",
                    b.reason(k)
                );
            }
        }
    }
    assert!(checked > 30, "{checked} decisions checked");
}

/// A belief of one board: everything empty but what a test sets.
#[derive(Clone)]
struct Belief {
    terrain: Vec<i16>,
    resource: Vec<i16>,
    zero: Vec<i16>,
    techs: Vec<u8>,
}

impl Belief {
    fn new(n: usize, terrain: i16) -> Belief {
        Belief {
            terrain: vec![terrain; n],
            resource: vec![0; n],
            zero: vec![0; n],
            techs: vec![0; 64],
        }
    }

    fn spec(&self) -> DeterminizeSpec<'_> {
        DeterminizeSpec {
            terrain: &self.terrain,
            resource: &self.resource,
            improvement: &self.zero,
            owner: &self.zero,
            unit_kind: &self.zero,
            unit_owner: &self.zero,
            unit_health: &self.zero,
            city_level: &self.zero,
            opp_tech: &self.techs,
            opp_stars: 3,
            opp_score: 100,
            rng_seed: 42,
        }
    }
}

fn started(tribes: Vec<i32>) -> (Tables, Game) {
    let t = Tables::compile(CATALOG).unwrap();
    let c = Config {
        tribes,
        ..config(0)
    };
    let g = reset(&c, CATALOG, &t).unwrap();
    (t, g)
}

fn view_of(g: &Game, t: &Tables, seat: i32) -> View {
    let mut v = View::default();
    view::write(g, t, seat, &mut v).unwrap();
    v
}

/// `v` with only the colours of the viewer, the players it has met and nature: since upstream
/// 0.4.0 `determinize_game` gives an unmet opponent the default tribe and its colour, for the
/// real colour tells the tribe.
fn met_colors(mut v: View) -> View {
    let met: Vec<i32> = v.players.iter().map(|p| i32::from(p.seat)).collect();
    v.colors
        .retain(|c| i32::from(c.0) == 255 || met.contains(&i32::from(c.0)));
    v
}

fn at(v: &View, plane: &str, i: usize) -> i16 {
    v.tile_plane(view::plane(plane).unwrap())[i]
}

#[test]
fn a_game_of_more_than_two_seats_is_refused() {
    for tribes in [vec![2, 7, 9], vec![2, 7, 9, 5]] {
        let seats = tribes.len();
        let mut b = Batch::new(CATALOG, 2, 1).unwrap();
        let c = Config {
            tribes,
            ..config(0)
        };
        b.reset(&[(0, c), (1, config(1))]).unwrap();
        let kept = digest(&b, 1);
        let belief = Belief::new(121, 3);
        for seat in 1..=seats as i32 {
            let e = b.determinize_slot(0, 1, seat, &belief.spec()).unwrap_err();
            assert!(e.contains(&format!("{seats} seats")), "{e}");
        }
        assert_eq!(digest(&b, 1), kept, "the destination changed");
    }
}

/// Two real games that differ only in resources the seat cannot see give the same world,
/// whatever the belief: neither their presence nor their absence shows. The seat's view is kept
/// too, under a belief that states kinds it would see.
#[test]
fn an_unrevealed_resource_does_not_leak_from_the_source() {
    let (t, g) = started(vec![9, 2]);
    let seat = 1;
    let v = view_of(&g, &t, seat);
    let n = g.tiles.len();
    let shown = |r: i32| v.revealed_resources >> r & 1 == 1;
    let allowed = |r: usize, terrain: i32| {
        let needs = &t.resources.get(r).unwrap().resource_terrain_requirements;
        needs
            .iter()
            .any(|name| t.terrain.id(name).unwrap() as i32 == terrain)
    };
    let kinds = 1..t.resources.len();
    // explored, no improvement, and nothing shown: what is there is the seat's question
    let open: Vec<usize> = (0..n)
        .filter(|&i| {
            at(&v, "explored", i) == 1
                && g.tiles[i].improvement.is_none()
                && at(&v, "resource", i) == 0
        })
        .collect();
    let (mut bare, mut rich) = (g.clone(), g.clone());
    let mut hidden = 0;
    for &i in &open {
        let kind = kinds
            .clone()
            .find(|&r| !shown(r as i32) && allowed(r, g.tiles[i].terrain));
        bare.tile_mut(i).resource = None;
        rich.tile_mut(i).resource = kind.map(|r| r as i32);
        hidden += usize::from(kind.is_some());
    }
    assert!(hidden > 0, "no tile can hold a hidden resource");
    assert_eq!(view_of(&bare, &t, seat), v);
    assert_eq!(view_of(&rich, &t, seat), v);

    let (mut placed, mut refused) = (0, 0);
    for stated in 0..kinds.end as i16 {
        let mut belief = Belief::new(n, 3);
        belief.resource = vec![stated; n];
        let a = determinize_game(&bare, &t, seat, &belief.spec()).unwrap();
        let b = determinize_game(&rich, &t, seat, &belief.spec()).unwrap();
        assert_eq!(
            contract::digest(&a.export()),
            contract::digest(&b.export()),
            "belief {stated}: the worlds differ"
        );
        assert_eq!(
            met_colors(view_of(&a, &t, seat)),
            met_colors(v.clone()),
            "belief {stated}: view"
        );
        for i in (0..n).filter(|&i| at(&v, "explored", i) == 1) {
            let got = a.tiles[i].resource;
            if a.tiles[i].improvement.is_some() {
                assert_eq!(got, None);
            } else if !open.contains(&i) {
                // a resource the seat sees stays, whatever the belief states
                assert_eq!(got, Some(i32::from(at(&v, "resource", i))), "tile {i}");
            } else {
                // else the belief's, if it is a hidden kind the terrain takes
                let r = i32::from(stated);
                let fits = r > 0 && allowed(r as usize, g.tiles[i].terrain);
                let want = (fits && !shown(r)).then_some(r);
                assert_eq!(got, want, "tile {i}, belief {stated}");
                placed += usize::from(want.is_some());
                refused += usize::from(fits && shown(r));
            }
        }
    }
    assert!(
        placed > 0 && refused > 0,
        "{placed} placed, {refused} refused"
    );
}

/// Puts the unit of `owner` on tile `to`, out of the way of every other.
fn move_unit(g: &mut Game, owner: i32, to: usize) -> usize {
    let from = (0..g.tiles.len())
        .find(|&i| {
            g.tiles[i]
                .unit
                .is_some_and(|u| g.units[u as usize].owner == owner)
        })
        .unwrap();
    let node = g.tiles[from].unit.unwrap();
    g.set_unit_at(from, None);
    g.set_unit_at(to, Some(node));
    g.unit_mut(node as usize).coordinates = g.tiles[to].coordinates;
    node as usize
}

/// A tile the seat sees, free of units and improvements.
fn free_tile(g: &Game, seat: i32) -> usize {
    (0..g.tiles.len())
        .find(|&i| {
            let x = &g.tiles[i];
            x.explorers.contains(&seat) && x.unit.is_none() && x.improvement.is_none()
        })
        .unwrap()
}

/// An invisible unit shows only at peace with its own owner: peace with the opponent does not
/// keep another owner's (nature's) in the world.
#[test]
fn an_invisible_unit_is_kept_only_at_peace_with_its_owner() {
    let seat = 1;
    let belief = Belief::new(121, 3);
    for (owner, peace) in [(2, false), (2, true), (255, false), (255, true), (0, true)] {
        let what = format!("owner {owner}, peace with the opponent {peace}");
        let (t, mut g) = started(vec![9, 2]);
        let to = free_tile(&g, seat);
        let node = move_unit(&mut g, 2, to);
        let mut invisible = engine_fast::inline::Inline::<i64, 9>::new();
        invisible.push(3);
        let list = g.push_effects(invisible);
        g.unit_mut(node).effects = list;
        g.unit_mut(node).owner = owner;
        if peace {
            for (me, other) in [(seat, 2), (2, seat)] {
                let p = g.players.iter_mut().find(|p| p.action.id == me).unwrap();
                p.known_players.push(other);
                let r = Relation {
                    state: PEACE,
                    ..Relation::DEFAULT
                };
                p.relations.push((other, r));
            }
        }
        let v = view_of(&g, &t, seat);
        let w = determinize_game(&g, &t, seat, &belief.spec()).unwrap();
        let kept = owner == 2 && peace;
        assert_eq!(at(&v, "unit_kind", to) > 0, kept, "{what}: the view");
        assert_eq!(w.tiles[to].unit.is_some(), kept, "{what}: the world");
        assert_eq!(
            met_colors(view_of(&w, &t, seat)),
            met_colors(v),
            "{what}"
        );
    }
}

/// The health the seat sees on an enemy unit is the world's, also above the kind's own maximum:
/// a veteran, and a carrier showing its passenger's.
#[test]
fn a_visible_enemys_displayed_health_is_kept() {
    let seat = 1;
    let belief = Belief::new(121, 3);
    let (t, start) = started(vec![9, 2]);
    let kind = |name: &str| t.units.id(name).unwrap() as i32;
    let warrior = kind("warrior");
    for (carrier, promoted, health) in [
        (None, 0, 100),
        (None, 0, 1),
        (None, 1, 150),
        (None, 1, 141),
        (Some(kind("transportship")), 0, 400),
        (Some(kind("transportship")), 0, 355),
    ] {
        let mut g = start.clone();
        let to = free_tile(&g, seat);
        let node = move_unit(&mut g, 2, to);
        let mut u = g.units[node];
        u.kind = carrier.unwrap_or(warrior);
        u.promotion_level = promoted;
        u.health = health;
        *g.unit_mut(node) = u;
        let v = view_of(&g, &t, seat);
        let w = determinize_game(&g, &t, seat, &belief.spec()).unwrap();
        let what = format!("{carrier:?}, promoted {promoted}, health {health}");
        let got = w.units[w.tiles[to].unit.unwrap() as usize];
        assert_eq!(got.health, (health + 9) / 10 * 10, "{what}");
        assert_eq!(
            met_colors(view_of(&w, &t, seat)),
            met_colors(v),
            "{what}"
        );
    }
}

/// A lost city rising beside tiles reads their continents, so a world must not name one it does
/// not record.
#[test]
fn a_lost_city_rises_beside_hidden_tiles_on_a_board_of_one_continent() {
    // Aquarion, whose ruins under the open ocean are lost cities
    let (t, mut g) = started(vec![3, 2]);
    let seat = 1;
    let one = g.continents().as_array().unwrap()[0].clone();
    g.set_continents(serde_json::json!([one]));
    let center = g.index(Xy { x: 5, y: 5 }).unwrap();
    for i in 0..g.tiles.len() {
        let c = g.tiles[i].coordinates;
        let (dx, dy) = ((c.x - 5).abs(), (c.y - 5).abs());
        let x = g.tile_mut(i);
        x.continent = x.continent.map(|_| 0);
        if dx.max(dy) <= 2 {
            // open ocean of nobody's, of which the seat has seen the middle nine tiles
            x.terrain = 2;
            x.owner = 0;
            x.capital_of = 0;
            x.improvement = None;
            x.resource = None;
            x.explorers.clear();
            if dx.max(dy) <= 1 {
                x.explorers.push(seat);
            }
        }
    }
    let node = move_unit(&mut g, seat, center);
    g.unit_mut(node).moved = false;
    let proto = g
        .tiles
        .iter()
        .find_map(|x| x.improvement.filter(|m| m.kind == 1))
        .unwrap();
    g.tile_mut(center).improvement = Some(Improvement {
        kind: 2,
        owner: 0,
        founder: 0,
        ..proto
    });

    let belief = Belief::new(g.tiles.len(), 2);
    let mut world = determinize_game(&g, &t, seat, &belief.spec()).unwrap();
    // the world records no continents, so no tile may name one: `ruins.rs` looks it up
    assert_eq!(world.continents(), &serde_json::json!([]));
    for x in world.tiles.iter() {
        assert_eq!(x.continent, None, "{:?}", x.coordinates);
    }
    let examine = menu(&world, &t)
        .unwrap()
        .into_iter()
        .find(|c| c.action.kind == EXAMINE_RUINS)
        .expect("ExamineRuins");
    advance(&mut world, &t, &examine.action).unwrap();
    let risen = world.tiles[center].improvement.unwrap();
    assert_eq!((risen.kind, world.tiles[center].owner), (1, seat));
    // the city's own continent is the world's first
    assert_eq!(world.continents().as_array().unwrap().len(), 1);
}

/// The view shows no level for a temple, so two games that differ only in an enemy temple's
/// give the same world.
#[test]
fn an_enemy_temples_level_does_not_leak() {
    let (t, g) = started(vec![9, 2]);
    let seat = 1;
    let to = free_tile(&g, seat);
    let proto = g
        .tiles
        .iter()
        .find_map(|x| x.improvement.filter(|m| m.kind == 1))
        .unwrap();
    let with_level = |level: i32| {
        let mut g = g.clone();
        let x = g.tile_mut(to);
        x.owner = 2;
        x.resource = None;
        x.improvement = Some(Improvement {
            kind: t.improvements.id("temple").unwrap() as i32,
            owner: 2,
            founder: 2,
            level,
            founded: 0,
            ..proto
        });
        g
    };
    let (young, old) = (with_level(1), with_level(5));
    assert_eq!(view_of(&young, &t, seat), view_of(&old, &t, seat));
    let belief = Belief::new(121, 3);
    let world = |g: &Game| determinize_game(g, &t, seat, &belief.spec()).unwrap();
    assert_eq!(world(&young).tiles[to].improvement.unwrap().level, 0);
    assert!(world(&young) == world(&old), "the worlds differ");
}

/// A fungus gives its city population as it grows. The view shows no level for it either, and the
/// city has that population already, so a world's enemy fungi are grown, by Microbes too, and give
/// nothing at the opponent's next turns.
#[test]
fn enemy_fungi_do_not_grow_again() {
    let (t, mut g) = started(vec![9, 17]);
    let seat = 1;
    let to = free_tile(&g, seat);
    let city = g.player(2).unwrap().start_tile;
    let proto = g.tiles[g.index(city).unwrap()].improvement.unwrap();
    let x = g.tile_mut(to);
    (x.owner, x.ruling_city, x.resource) = (2, city, None);
    x.improvement = Some(Improvement {
        kind: t.improvements.id("fungi").unwrap() as i32,
        level: 0,
        ..proto
    });
    let has_microbes = |k: usize| {
        let tech = t.techs.get(k);
        tech.is_some_and(|x| x.ability_unlocks.has("microbes"))
    };
    let microbes = (0..64).find(|&k| has_microbes(k)).unwrap();
    for (known, level) in [(0, 1), (1, 2)] {
        let mut belief = Belief::new(121, 3);
        belief.techs[microbes] = known;
        let mut w = determinize_game(&g, &t, seat, &belief.spec()).unwrap();
        let grown = |w: &Game| w.tiles[to].improvement.unwrap().level;
        assert_eq!(grown(&w), level);
        for _ in 0..4 {
            let end = menu(&w, &t).unwrap();
            let end = end.iter().find(|c| c.action.kind == END_TURN).unwrap();
            advance(&mut w, &t, &end.action).unwrap();
            assert_eq!(grown(&w), level);
        }
    }
}

/// A peace offer the seat has made waits with the opponent until its turn. The seat knows it, and
/// the game does not let it offer twice, so its world keeps it; the opponent's other messages are
/// not the seat's to know.
#[test]
fn the_seats_own_peace_offer_is_kept() {
    let (t, mut g) = started(vec![9, 2]);
    let seat = 1;
    let peace_tech = (0..t.techs.len())
        .find(|&k| {
            let mut g = g.clone();
            meet(&mut g);
            learn(&mut g, seat, k as i32);
            offers(&g, &t) == 1
        })
        .expect("a tech that allows PeaceTreaty");
    meet(&mut g);
    learn(&mut g, seat, peace_tech as i32);
    let belief = Belief::new(121, 3);
    let world = |g: &Game| determinize_game(g, &t, seat, &belief.spec()).unwrap();
    assert_eq!(offers(&world(&g), &t), 1, "before the offer");

    let offer = menu(&g, &t)
        .unwrap()
        .into_iter()
        .find(|c| c.action.kind == PEACE_TREATY)
        .unwrap();
    advance(&mut g, &t, &offer.action).unwrap();
    let theirs = |g: &Game| g.player(2).unwrap().messages.to_vec();
    let made = Message {
        kind: 1,
        sender: seat,
    };
    assert_eq!(theirs(&g), [made]);
    let other = g.players.iter_mut().find(|p| p.action.id == 2).unwrap();
    other.messages.push(Message { sender: 3, ..made });
    let w = world(&g);
    assert_eq!(theirs(&w), [made]);
    assert_eq!((offers(&g, &t), offers(&w, &t)), (0, 0), "after the offer");
}

fn offers(g: &Game, t: &Tables) -> usize {
    let rows = menu(g, t).unwrap();
    rows.iter()
        .filter(|c| c.action.kind == PEACE_TREATY)
        .count()
}

fn meet(g: &mut Game) {
    for (me, other) in [(1, 2), (2, 1)] {
        let p = g.players.iter_mut().find(|p| p.action.id == me).unwrap();
        p.known_players.push(other);
    }
}

fn learn(g: &mut Game, seat: i32, tech: i32) {
    let p = g.players.iter_mut().find(|p| p.action.id == seat).unwrap();
    p.available_tech.push(tech);
    p.unlocked_tech_cache = Some(p.available_tech);
}
