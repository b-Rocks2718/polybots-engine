//! `determinize_game` against the rules and the seat's own view: what a world keeps from the
//! real game, what it must not, and that it plays on where the real game would.

use engine_fast::menu::menu;
use engine_fast::reset::{reset, Config};
use engine_fast::state::{Game, Improvement, Message, Relation, Xy, PEACE};
use engine_fast::step::advance;
use engine_fast::tables::Tables;
use engine_fast::view::{self, View};
use engine_fast_batch::determinize::{determinize_game, DeterminizeSpec};

const CATALOG: &str = include_str!("../../rules/rules-124.json");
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

fn met_colors(mut v: View) -> View {
    let met: Vec<i32> = v.players.iter().map(|p| i32::from(p.seat)).collect();
    v.colors
        .retain(|c| i32::from(c.0) == 255 || met.contains(&i32::from(c.0)));
    v
}

fn at(v: &View, plane: &str, i: usize) -> i16 {
    v.tile_plane(view::plane(plane).unwrap())[i]
}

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
        assert_eq!(met_colors(view_of(&w, &t, seat)), met_colors(v), "{what}");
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
    assert!(world.tiles.iter().all(|x| x.continent.is_none()));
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
