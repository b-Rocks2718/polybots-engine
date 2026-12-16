//! The search primitives of the CPU batch: `copy_slots` / `clone_slot`, `snapshot` /
//! `restore`, and `load_state` / `export_state`. A copied, restored or loaded slot must be
//! the slot it came from in every observable (status, winner, reason, legal rows, view and
//! the whole state, by its canonical digest), and must play on in exact step with it when
//! both take the same moves; writing to a copy never changes its source.

use engine_fast::contract;
use engine_fast::from_view::{Fill, UnitFill};
use engine_fast::reset::Config;
use engine_fast_batch::outputs::Plane;
use engine_fast_batch::{Applied, Batch, Status, SKIP};

const CATALOG: &str = include_str!("../../rules/rules-124.json");

fn config(k: usize) -> Config {
    let seats = 2 + k % 3;
    Config {
        rules: 124,
        seed: 500 + k as i32,
        size: [8, 11, 16][k % 3],
        map: 1 + (k % 6) as i32,
        mode: 4,
        tribes: (0..seats)
            .map(|s| [2, 3, 5, 7, 9, 12][(k + s) % 6])
            .collect(),
        action_limit: 400,
    }
}

/// A seeded stream of move choices.
struct Rng(u64);

impl Rng {
    fn pick(&mut self, n: usize) -> i32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        if n == 0 {
            SKIP
        } else {
            ((self.0 >> 33) as usize % n) as i32
        }
    }
}

/// A move per slot, never Resign (kind 35) where another exists.
fn moves(b: &Batch, rng: &mut Rng) -> Vec<i32> {
    (0..b.len())
        .map(|k| {
            let rows = b.moves(k);
            let keep: Vec<usize> = (0..rows.len()).filter(|&i| rows[i][0] != 35).collect();
            if keep.is_empty() {
                rng.pick(rows.len())
            } else {
                keep[rng.pick(keep.len()) as usize] as i32
            }
        })
        .collect()
}

fn digest(b: &Batch, k: usize) -> Option<String> {
    b.export_state(k).map(|v| contract::digest(&v))
}

/// Everything a caller can read of slot `a` of `x` equals slot `b` of `y`.
fn same_slot(x: &Batch, a: usize, y: &Batch, b: usize, at: &str) {
    assert_eq!(x.status(a), y.status(b), "{at}: status");
    assert_eq!(x.reason(a), y.reason(b), "{at}: reason");
    assert_eq!(x.winner(a), y.winner(b), "{at}: winner");
    assert_eq!(x.moves(a), y.moves(b), "{at}: rows");
    assert_eq!(x.view(a), y.view(b), "{at}: view");
    assert_eq!(
        x.other_view(a).unwrap(),
        y.other_view(b).unwrap(),
        "{at}: other view"
    );
    assert_eq!(x.game(a), y.game(b), "{at}: state");
    assert_eq!(digest(x, a), digest(y, b), "{at}: digest");
}

/// A batch of `n` games stepped `steps` times at random.
fn played(n: usize, steps: usize, seed: u64) -> Batch {
    let mut b = Batch::new(CATALOG, n, 4).unwrap();
    let configs: Vec<(usize, Config)> = (0..n).map(|k| (k, config(k))).collect();
    b.reset(&configs).unwrap();
    let mut rng = Rng(seed);
    let mut applied = vec![Applied::Skipped; n];
    for _ in 0..steps {
        let m = moves(&b, &mut rng);
        b.step(&m, &mut applied).unwrap();
    }
    b
}

#[test]
fn a_cloned_slot_plays_as_its_source_and_never_changes_it() {
    for root in 0..6 {
        // a root mid-game, fanned out to every other slot
        let mut b = played(32, 0, 1);
        let configs: Vec<(usize, Config)> = (0..32).map(|k| (k, config(root))).collect();
        b.reset(&configs).unwrap();
        let mut rng = Rng(root as u64 + 11);
        let mut applied = vec![Applied::Skipped; 32];
        for _ in 0..(20 + 13 * root) {
            let mut m = vec![SKIP; 32];
            m[0] = moves(&b, &mut rng)[0];
            b.step(&m, &mut applied).unwrap();
        }
        if b.status(0) != Status::Playing {
            continue;
        }
        let dst: Vec<usize> = (1..32).collect();
        b.clone_slot(0, &dst).unwrap();
        for &k in &dst {
            same_slot(&b, 0, &b, k, &format!("root {root}, copy {k}"));
        }
        // the copies and the root take the same moves: identical to the end
        for step in 0..150 {
            let m0 = moves(&b, &mut rng)[0];
            let m = vec![m0; 32];
            b.step(&m, &mut applied).unwrap();
            assert!(applied.iter().all(|a| *a == applied[0]));
            for &k in &dst {
                same_slot(&b, 0, &b, k, &format!("root {root}, step {step}, copy {k}"));
            }
        }
        // a copy that alone takes moves leaves the root as it was
        b.reset(&[(0, config(root))]).unwrap();
        let root_state = b.export_state(0);
        let mut c = played(1, 0, 3);
        c.reset(&[(0, config(root))]).unwrap();
        b.clone_slot(0, &[5]).unwrap();
        for _ in 0..60 {
            let mut m = vec![SKIP; 32];
            m[5] = moves(&b, &mut rng)[5];
            b.step(&m, &mut applied).unwrap();
            assert_eq!(
                b.export_state(0),
                root_state,
                "root {root}: the source changed"
            );
        }
        same_slot(&b, 0, &c, 0, &format!("root {root}: the untouched root"));
    }
}

#[test]
fn copies_read_every_source_as_it_was_before_the_call() {
    let b0 = played(6, 40, 5);
    let mut b = played(6, 40, 5);
    // a swap and a rotation in one call: each destination gets its source's old state
    b.copy_slots(&[(0, 1), (1, 0), (2, 3), (3, 4), (4, 2)])
        .unwrap();
    for (d, s) in [(0, 1), (1, 0), (2, 3), (3, 4), (4, 2), (5, 5)] {
        same_slot(&b, d, &b0, s, &format!("slot {d} from {s}"));
    }
    // refused: a destination named twice, a slot out of range; nothing changes
    let mut c = played(6, 40, 5);
    assert!(c.copy_slots(&[(0, 1), (0, 2)]).is_err());
    assert!(c.copy_slots(&[(0, 6)]).is_err());
    assert!(c.copy_slots(&[(6, 0)]).is_err());
    for k in 0..6 {
        same_slot(&c, k, &b0, k, &format!("refused copy, slot {k}"));
    }
}

#[test]
fn a_restored_snapshot_replays_bit_for_bit() {
    let n = 12;
    let mut b = played(n, 25, 9);
    let snaps: Vec<_> = (0..n).map(|k| b.snapshot(k).unwrap()).collect();
    let start: Vec<Option<String>> = (0..n).map(|k| digest(&b, k)).collect();
    // a branch: N moves, recording every digest and row list on the way
    let mut applied = vec![Applied::Skipped; n];
    let mut seen = Vec::new();
    let mut taken = Vec::new();
    let mut rng = Rng(77);
    for _ in 0..80 {
        let m = moves(&b, &mut rng);
        b.step(&m, &mut applied).unwrap();
        seen.push(
            (0..n)
                .map(|k| (digest(&b, k), b.moves(k).to_vec(), b.status(k), b.winner(k)))
                .collect::<Vec<_>>(),
        );
        taken.push(m);
    }
    for round in 0..2 {
        for (k, snap) in snaps.iter().enumerate() {
            b.restore(k, snap).unwrap();
        }
        for (k, want) in start.iter().enumerate() {
            assert_eq!(&digest(&b, k), want, "round {round}, slot {k}: restored");
        }
        for (step, m) in taken.iter().enumerate() {
            b.step(m, &mut applied).unwrap();
            for (k, want) in seen[step].iter().enumerate() {
                let got = (digest(&b, k), b.moves(k).to_vec(), b.status(k), b.winner(k));
                assert_eq!(&got, want, "round {round}, step {step}, slot {k}: replay");
            }
        }
    }
    // a snapshot restores into another slot too: a copy by another route
    let mut c = played(n, 25, 9);
    c.restore(0, &snaps[3]).unwrap();
    let d = played(n, 25, 9);
    same_slot(&c, 0, &d, 3, "snapshot of slot 3 restored into slot 0");
    assert!(c.restore(n, &snaps[0]).is_err());
}

#[test]
fn a_loaded_state_plays_in_step_with_the_game_it_was_exported_from() {
    let n = 12;
    let mut a = played(n, 30, 21);
    let mut b = Batch::new(CATALOG, n, 2).unwrap();
    for k in 0..n {
        if let Some(state) = a.export_state(k) {
            // through text, as a caller stores it
            let text = serde_json::to_string(&state).unwrap();
            b.load_state(k, &serde_json::from_str(&text).unwrap())
                .unwrap();
        }
    }
    let mut rng = Rng(5);
    let (mut x, mut y) = (vec![Applied::Skipped; n], vec![Applied::Skipped; n]);
    for step in 0..120 {
        for k in 0..n {
            if a.game(k).is_some() {
                same_slot(&a, k, &b, k, &format!("step {step}, slot {k}"));
            }
        }
        let m = moves(&a, &mut rng);
        a.step(&m, &mut x).unwrap();
        b.step(&m, &mut y).unwrap();
        assert_eq!(x, y, "step {step}: applied");
    }
    // a state that is not a game is refused, and leaves the slot as it was
    let before = b.export_state(0);
    assert!(b.load_state(0, &serde_json::json!({"game": 1})).is_err());
    assert_eq!(b.export_state(0), before);
    assert!(b.load_state(n, &a.export_state(0).unwrap()).is_err());
}

/// What a seat may know of the other seats (their stars, techs and whether they are out),
/// as a belief for `load_view_of`.
fn known_fill(g: &engine_fast::state::Game) -> Fill {
    let viewer = g.players[g.current_player_index as usize].action.id;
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

#[test]
fn a_shadow_of_a_seats_view_offers_its_legal_list() {
    let n = 12;
    let mut b = played(n, 0, 41);
    // slots n.. hold the shadows of slots 0..n
    let mut c = Batch::new(CATALOG, 2 * n, 2).unwrap();
    let mut rng = Rng(43);
    let mut applied = vec![Applied::Skipped; n];
    let (mut checked, mut exact_fogged) = (0, 0);
    for round in 0..8 {
        for k in 0..n {
            if b.status(k) != Status::Playing {
                continue;
            }
            // fully explored: the shadow's list and view are the game's
            let mut open = b.game(k).unwrap().clone();
            let viewer = open.players[open.current_player_index as usize].action.id;
            for i in 0..open.tiles.len() {
                if !open.tiles[i].explorers.contains(&viewer) {
                    open.tile_mut(i).explorers.push(viewer);
                }
            }
            let fill = known_fill(&open);
            c.load_game(k, open).unwrap();
            c.load_view_of(n + k, k, &fill).unwrap();
            let at = format!("round {round}, slot {k}");
            assert_eq!(c.status(n + k), Status::Playing, "{at}");
            assert_eq!(c.moves(n + k), c.moves(k), "{at}: explored rows");
            assert_eq!(c.view(n + k), c.view(k), "{at}: explored view");
            // fogged: the shadow shows the same view; its list is the game's unless a hidden
            // tile or unit changes it (`tests/from_view.rs` measures how often)
            let fill = known_fill(b.game(k).unwrap());
            let state = b.export_state(k).unwrap();
            c.load_state(k, &state).unwrap();
            c.load_view_of(n + k, k, &fill).unwrap();
            assert_eq!(c.view(n + k), c.view(k), "{at}: fogged view");
            checked += 1;
            exact_fogged += usize::from(c.moves(n + k) == c.moves(k));
        }
        for _ in 0..15 {
            let m = moves(&b, &mut rng);
            b.step(&m, &mut applied).unwrap();
        }
    }
    assert!(checked > 50, "{checked} decisions checked");
    assert!(
        exact_fogged * 10 >= checked * 8,
        "{exact_fogged} of {checked} fogged lists exact"
    );
    eprintln!("{exact_fogged} of {checked} fogged lists exact");
    // refused: an empty source, a slot out of range; nothing changes
    let mut e = Batch::new(CATALOG, 2, 1).unwrap();
    assert!(e.load_view_of(0, 1, &Fill::default()).is_err());
    assert!(c.load_view_of(0, 2 * n, &Fill::default()).is_err());
    assert!(c.load_view_of(2 * n, 0, &Fill::default()).is_err());
}

/// `g` with every unit of a seat the mover is not at peace with made invisible, and those units
/// as a belief would state them.
fn with_hidden_enemies(g: &engine_fast::state::Game) -> (engine_fast::state::Game, Vec<UnitFill>) {
    let mut g = g.clone();
    let viewer = g.players[g.current_player_index as usize].action.id;
    let mut invisible = engine_fast::inline::Inline::<i64, 9>::new();
    invisible.push(3);
    let list = g.push_effects(invisible);
    let mut units = Vec::new();
    for tile in 0..g.tiles.len() {
        let Some(node) = g.tiles[tile].unit else {
            continue;
        };
        let u = g.units[node as usize];
        let peace = g
            .player(viewer)
            .unwrap()
            .relation(u.owner)
            .is_some_and(|r| r.state == engine_fast::state::PEACE);
        if u.owner == viewer || u.owner == 255 || peace {
            continue;
        }
        g.unit_mut(node as usize).effects = list;
        units.push(UnitFill {
            tile,
            kind: u.kind,
            owner: u.owner,
            effects: 1 << 3,
            ..UnitFill::default()
        });
    }
    (g, units)
}

/// `hidden_enemy_nearby` reads units the view does not show. A copied, restored or reloaded slot
/// keeps it; a shadow of the view holds no such unit, so its plane is 0 on the mover's units
/// whatever the source's says (nothing hidden reaches the shadow), until the fill states the
/// hidden units, which brings back the source's plane.
#[test]
fn the_hidden_enemy_warning_survives_copies_and_reaches_a_shadow_only_by_its_fill() {
    let n = 12;
    let mut b = played(n, 0, 61);
    let mut c = Batch::new(CATALOG, 4, 1).unwrap();
    let mut rng = Rng(67);
    let mut applied = vec![Applied::Skipped; n];
    let near = |c: &Batch, k: usize| c.plane(k, Plane::HiddenEnemyNearby).unwrap().unwrap();
    let mut warned = 0;
    for round in 0..16 {
        for k in 0..n {
            if b.status(k) != Status::Playing {
                continue;
            }
            let at = format!("round {round}, slot {k}");
            let (g, hidden) = with_hidden_enemies(b.game(k).unwrap());
            let base = known_fill(&g);
            c.load_game(0, g).unwrap();
            assert_eq!(c.status(0), Status::Playing, "{at}");
            let real = near(&c, 0);
            warned += real.iter().filter(|&&v| v == 1).count();

            c.clone_slot(0, &[1]).unwrap();
            assert_eq!(near(&c, 1), real, "{at}: copy");
            let saved = c.snapshot(0).unwrap();
            c.clear(1);
            c.restore(1, &saved).unwrap();
            assert_eq!(near(&c, 1), real, "{at}: restored");
            let state = c.export_state(0).unwrap();
            c.load_state(1, &state).unwrap();
            assert_eq!(near(&c, 1), real, "{at}: loaded state");

            c.load_view_of(2, 0, &base).unwrap();
            assert_eq!(c.status(2), Status::Playing, "{at}: {}", c.reason(2));
            let silent: Vec<i16> = real.iter().map(|&v| v.min(0)).collect();
            assert_eq!(near(&c, 2), silent, "{at}: shadow without the hidden units");
            let told = Fill {
                units: hidden,
                ..base
            };
            c.load_view_of(3, 0, &told).unwrap();
            assert_eq!(c.status(3), Status::Playing, "{at}: {}", c.reason(3));
            assert_eq!(near(&c, 3), real, "{at}: shadow told of the hidden units");
            assert_eq!(c.view(3), c.view(0), "{at}: the view stays the seat's");
        }
        for _ in 0..20 {
            let m = moves(&b, &mut rng);
            b.step(&m, &mut applied).unwrap();
        }
    }
    assert!(warned > 0, "no warning seen");
    eprintln!("{warned} warnings");
}

/// The move that makes the most of a short line: a Research where one is offered, else a Move,
/// with an EndTurn every fourth step.
fn line_move(rows: &[engine_fast_batch::Move], step: usize) -> i32 {
    let of = |kind: i32| rows.iter().position(|r| r[0] == kind);
    of(15)
        .filter(|_| step % 4 == 3)
        .or_else(|| of(8))
        .or_else(|| of(6))
        .or_else(|| of(15))
        .or_else(|| rows.iter().position(|r| r[0] != 35))
        .map_or(SKIP, |i| i as i32)
}

/// A shadow straight from `load_view_of`, with nothing patched, is stepped as any game: its
/// Moves, Researches and EndTurns are applied and no rule refuses it.
#[test]
fn a_raw_shadow_is_stepped_without_a_refusal() {
    let n = 12;
    let mut b = played(n, 0, 83);
    let mut c = Batch::new(CATALOG, n, 4).unwrap();
    let mut rng = Rng(89);
    let mut applied = vec![Applied::Skipped; n];
    let mut taken = std::collections::BTreeMap::new();
    for round in 0..10 {
        let playing: Vec<usize> = (0..n).filter(|&k| b.status(k) == Status::Playing).collect();
        for &k in &playing {
            let state = b.export_state(k).unwrap();
            c.load_state(k, &state).unwrap();
            // half with the default belief, half with the other seats' stars and techs
            let fill = if (round + k) % 2 == 0 {
                Fill::default()
            } else {
                known_fill(b.game(k).unwrap())
            };
            c.load_view_of(k, k, &fill).unwrap();
        }
        let turns: Vec<i32> = (0..n).map(|k| c.view(k).map_or(0, |v| v.turn)).collect();
        for step in 0..20 {
            let m: Vec<i32> = (0..n)
                .map(|k| match playing.contains(&k) {
                    true => line_move(c.moves(k), step),
                    false => SKIP,
                })
                .collect();
            for (k, &i) in m.iter().enumerate().filter(|(_, &i)| i != SKIP) {
                *taken.entry(c.moves(k)[i as usize][0]).or_insert(0) += 1;
            }
            c.step(&m, &mut applied).unwrap();
            for &k in &playing {
                assert!(
                    matches!(c.status(k), Status::Playing | Status::Ended),
                    "round {round}, step {step}, slot {k}: {:?}: {}",
                    c.status(k),
                    c.reason(k)
                );
                assert!(m[k] == SKIP || applied[k] == Applied::Stepped);
            }
        }
        for &k in playing.iter().filter(|&&k| c.status(k) == Status::Playing) {
            assert!(
                c.view(k).unwrap().turn > turns[k],
                "round {round}, slot {k}: no turn passed"
            );
        }
        for _ in 0..15 {
            let m = moves(&b, &mut rng);
            b.step(&m, &mut applied).unwrap();
        }
    }
    eprintln!("moves by kind {taken:?}");
    for kind in [6, 8, 15] {
        assert!(taken.get(&kind).is_some_and(|&n| n > 50), "{taken:?}");
    }
}
