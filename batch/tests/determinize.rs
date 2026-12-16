//! Upstream 0.3.0's `clone_slots` and `determinize_slot` beside this fork's `clone_slot` and
//! `load_view_of`: two ways to a search root that do not disturb each other.

use engine_fast::contract;
use engine_fast::reset::Config;
use engine_fast::view::TILE_PLANES;
use engine_fast_batch::determinize::DeterminizeSpec;
use engine_fast_batch::outputs::Plane;
use engine_fast_batch::{Applied, Batch, Status, SKIP};

const CATALOG: &str = include_str!("../../rules/rules-124.json");
const GAMES: usize = 6;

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
            // the seat's view, but for who explored a lighthouse: `determinize_game` rebuilds
            // every tile's explorers (`from_view` keeps a lighthouse's)
            let seen = |k: usize| {
                let mut v = b.view(k).unwrap().clone();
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
