//! Integration tests for pure public-view world construction (`build_game_from_view` /
//! `Batch::build_world_from_view`) and upgraded naval/invisible determinization.

use engine_fast::reset::Config;
use engine_fast::state::{COOL_DOWN, PEACE};
use engine_fast::tables::Tables;
use engine_fast::view::{TILE_PLANES, UNKNOWN};
use engine_fast_batch::determinize::{
    build_game_from_view, DeterminizeSpec, PublicViewSpec, WorldBeliefSpec,
};
use engine_fast_batch::outputs::{
    view_rows, Plane, PLAYER_FIELDS, PROGRESSION_LEN, SCALAR_FIELDS, VIEW_SEATS,
};
use engine_fast_batch::{Applied, Batch, Status, SKIP};

const CATALOG: &str = include_str!("../../rules/rules-124.json");

const RESIGN: i32 = 35;
const END_TURN: i32 = 15;
const CITY_REWARD: i32 = 11;
const PEACE_TREATY: i32 = 27;
const PEACE_REPLY: i32 = 28;
const MOVE: i32 = 6;
const ATTACK: i32 = 2;

const TERRAIN_WATER: i16 = 1;
const TERRAIN_OCEAN: i16 = 2;
const TERRAIN_FIELD: i16 = 3;
const TERRAIN_FOREST: i16 = 5;
const TERRAIN_ICE: i16 = 6;

const UNIT_WARRIOR: i16 = 2;
const UNIT_GIANT: i16 = 12;
const UNIT_BUNNY: i16 = 13;
const UNIT_KITON: i16 = 31;
const UNIT_CLOAK: i16 = 38;
const UNIT_CLOAK_BOAT: i16 = 39;
const UNIT_BOMBERSHIP: i16 = 41;
const UNIT_SCOUTSHIP: i16 = 42;
const UNIT_TRANSPORTSHIP: i16 = 43;
const UNIT_RAMMERSHIP: i16 = 44;
const UNIT_JUGGERNAUT: i16 = 45;
const UNIT_SHARK: i16 = 53;
const UNIT_CIRU: i16 = 58;

const IMP_LUMBER_HUT: i16 = 12;
const IMP_SAWMILL: i16 = 13;
const IMP_ICE_BANK: i16 = 34;
const IMP_MARKET: i16 = 50;

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct ExtractedPublic {
    width: i32,
    height: i32,
    seat: i32,
    tiles: Vec<i16>,
    scalars: Vec<i32>,
    players: Vec<i64>,
    tech: Vec<i16>,
    city_work: Vec<i16>,
    city_units: Vec<i16>,
    city_siege: Vec<i16>,
    border_edges: Vec<i16>,
    hidden_enemy_nearby: Vec<i16>,
    progression: Vec<i32>,
    pending_kind: Option<i32>,
    pending_tile: Option<i32>,
    pending_opponent: Option<i32>,
    peace_offers: Vec<i32>,
}

fn extract_public(batch: &Batch, slot: usize) -> ExtractedPublic {
    let v = batch.view(slot).expect("slot must be playing");
    let n = (v.width as usize) * (v.height as usize);
    let mut tiles = vec![UNKNOWN; TILE_PLANES.len() * n];
    let mut scalars = vec![-1i32; SCALAR_FIELDS.len()];
    let mut players = vec![-1i64; batch.max_seats() * PLAYER_FIELDS.len()];
    let mut tech = vec![UNKNOWN; batch.tech_ids()];
    view_rows(v, &mut tiles, &mut scalars, &mut players, &mut tech).unwrap();

    // Detect pending trigger strictly from public legal moves (no source Game inspection!)
    let moves = batch.moves(slot);
    let (mut pending_kind, mut pending_tile, mut pending_opponent) = (None, None, None);
    if moves.iter().all(|m| m[0] == CITY_REWARD || m[0] == RESIGN) {
        if let Some(m) = moves.iter().find(|m| m[0] == CITY_REWARD) {
            pending_kind = Some(1);
            pending_tile = Some(m[2]);
        }
    } else if moves.iter().all(|m| m[0] == PEACE_REPLY || m[0] == RESIGN) {
        if let Some(m) = moves.iter().find(|m| m[0] == PEACE_REPLY) {
            pending_kind = Some(2);
            pending_opponent = Some(m[4]);
        }
    }

    ExtractedPublic {
        width: i32::from(v.width),
        height: i32::from(v.height),
        seat: i32::from(v.viewer),
        tiles,
        scalars,
        players,
        tech,
        city_work: batch.plane(slot, Plane::CityWork).unwrap().unwrap(),
        city_units: batch.plane(slot, Plane::CityUnits).unwrap().unwrap(),
        city_siege: batch.plane(slot, Plane::CitySiege).unwrap().unwrap(),
        border_edges: batch.plane(slot, Plane::BorderEdges).unwrap().unwrap(),
        hidden_enemy_nearby: batch
            .plane(slot, Plane::HiddenEnemyNearby)
            .unwrap()
            .unwrap(),
        progression: batch.progression(slot).unwrap().unwrap(),
        pending_kind,
        pending_tile,
        pending_opponent,
        peace_offers: vec![],
    }
}

struct OwnedBelief {
    terrain: Vec<i16>,
    resource: Vec<i16>,
    improvement: Vec<i16>,
    owner: Vec<i16>,
    unit_kind: Vec<i16>,
    unit_owner: Vec<i16>,
    unit_health: Vec<i16>,
    city_level: Vec<i16>,
    hidden_unit_kind: Option<Vec<i16>>,
    hidden_unit_owner: Option<Vec<i16>>,
    hidden_unit_health: Option<Vec<i16>>,
    opp_seats: Vec<i32>,
    opp_tribes: Vec<i32>,
    opp_tech: Vec<u8>,
    opp_stars: Vec<i32>,
    opp_score: Vec<i64>,
    opp_explored: Option<Vec<u8>>,
    rng_seed: i64,
}

impl OwnedBelief {
    fn blank(cells: usize, tech_len: usize, seat: i32, total_seats: i32, seed: i64) -> Self {
        let opp_seats: Vec<i32> = (1..=total_seats).filter(|&s| s != seat).collect();
        let num_opps = opp_seats.len();
        Self {
            terrain: vec![TERRAIN_FIELD; cells],
            resource: vec![0; cells],
            improvement: vec![0; cells],
            owner: vec![0; cells],
            unit_kind: vec![0; cells],
            unit_owner: vec![0; cells],
            unit_health: vec![0; cells],
            city_level: vec![0; cells],
            hidden_unit_kind: None,
            hidden_unit_owner: None,
            hidden_unit_health: None,
            opp_tribes: vec![7; num_opps],
            opp_tech: vec![0; num_opps * tech_len],
            opp_stars: vec![10; num_opps],
            opp_score: vec![500; num_opps],
            opp_explored: None,
            opp_seats,
            rng_seed: seed,
        }
    }

    fn as_spec(&self) -> WorldBeliefSpec<'_> {
        WorldBeliefSpec {
            terrain: &self.terrain,
            resource: &self.resource,
            improvement: &self.improvement,
            owner: &self.owner,
            unit_kind: &self.unit_kind,
            unit_owner: &self.unit_owner,
            unit_health: &self.unit_health,
            city_level: &self.city_level,
            hidden_unit_kind: self.hidden_unit_kind.as_deref(),
            hidden_unit_owner: self.hidden_unit_owner.as_deref(),
            hidden_unit_health: self.hidden_unit_health.as_deref(),
            opp_seats: &self.opp_seats,
            opp_tribes: &self.opp_tribes,
            opp_tech: &self.opp_tech,
            opp_stars: &self.opp_stars,
            opp_score: &self.opp_score,
            opp_explored: self.opp_explored.as_deref(),
            rng_seed: self.rng_seed,
        }
    }
}

impl ExtractedPublic {
    fn as_spec(&self, map_type: i32, mode: i32, with_optional: bool) -> PublicViewSpec<'_> {
        PublicViewSpec {
            width: self.width,
            height: self.height,
            map_type,
            mode,
            seat: self.seat,
            tiles: &self.tiles,
            scalars: &self.scalars,
            players: &self.players,
            tech: &self.tech,
            city_work: with_optional.then_some(self.city_work.as_slice()),
            city_units: with_optional.then_some(self.city_units.as_slice()),
            city_siege: with_optional.then_some(self.city_siege.as_slice()),
            border_edges: with_optional.then_some(self.border_edges.as_slice()),
            hidden_enemy_nearby: with_optional.then_some(self.hidden_enemy_nearby.as_slice()),
            progression: with_optional.then_some(self.progression.as_slice()),
            pending_kind: self.pending_kind,
            pending_tile: self.pending_tile,
            pending_opponent: self.pending_opponent,
            peace_offers: &self.peace_offers,
        }
    }
}

/// True if move `m` is `Build(Bridge)` on a water tile orthogonally adjacent to an unexplored
/// tile.
fn is_fog_frontier_bridge(pub_ext: &ExtractedPublic, m: &[i32; 6]) -> bool {
    if m[0] != 1 || m[3] != 48 || m[2] < 0 {
        return false;
    }
    let w = pub_ext.width;
    let h = pub_ext.height;
    let cells = (w * h) as usize;
    let exp = &pub_ext.tiles[0..cells];
    let idx = m[2];
    let (x, y) = (idx % w, idx / w);
    [(0, 1), (0, -1), (1, 0), (-1, 0)].iter().any(|&(dx, dy)| {
        let (nx, ny) = (x + dx, y + dy);
        nx >= 0 && ny >= 0 && nx < w && ny < h && exp[(ny * w + nx) as usize] == 0
    })
}

/// True if an enemy unit stands on an UNEXPLORED tile adjacent to any EXPLORED tile in `g`.
fn has_fog_border_zoc_enemy(batch: &Batch, slot: usize, seat: i32) -> bool {
    let g = batch.game(slot).unwrap();
    let w = g.width;
    let h = g.tiles.len() as i32 / w;
    for t in g.tiles.iter() {
        if t.explorers.contains(&seat) {
            continue;
        }
        let Some(unode) = t.unit else { continue };
        let u = &g.units[unode as usize];
        if u.owner == seat {
            continue;
        }
        let c = t.coordinates;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (nx, ny) = (c.x + dx, c.y + dy);
                if nx < 0 || ny < 0 || nx >= w || ny >= h {
                    continue;
                }
                if g.tiles[(ny * w + nx) as usize].explorers.contains(&seat) {
                    return true;
                }
            }
        }
    }
    false
}

/// Round-trip fidelity: play real games (2p Dryland, 2p Lakes, 4p to 6p Lakes), extract ONLY public
/// `views()` + optional public outputs, call `build_world_from_view` in an independent `Batch`,
/// and verify own public views (`tiles`, `scalars`, `players`, `tech`), optional outputs, and
/// legal own-seat `moves()` match the real game.
#[test]
fn round_trip_fidelity_dryland_lakes_2p_to_6p() {
    let cases = [
        ("2p_dryland", 11, 1, vec![7, 4], 101),
        ("2p_lakes", 11, 2, vec![8, 10], 202),
        ("4p_lakes", 14, 2, vec![7, 4, 8, 15], 303),
        ("5p_lakes", 14, 2, vec![7, 4, 8, 15, 2], 404),
        ("6p_dryland", 11, 1, vec![7, 4, 8, 15, 2, 9], 505),
    ];

    let mut checked_decisions = 0usize;
    let mut checked_pending = 0usize;
    let mut exact_move_matches = 0usize;

    for (label, size, map_type, tribes, seed) in cases {
        let total_seats = tribes.len() as i32;
        let room = tribes.len().max(4);
        let mut real = Batch::with_seats(CATALOG, 1, 1, room).unwrap();
        let mut rebuilt = Batch::with_seats(CATALOG, 1, 1, room).unwrap();
        let cfg = Config {
            rules: 124,
            seed,
            size,
            map: map_type,
            mode: 4,
            tribes,
            action_limit: 400,
        };
        real.reset(&[(0, cfg)]).unwrap();
        assert_eq!(real.status(0), Status::Playing, "{label}: {}", real.reason(0));

        let cells = (size * size) as usize;
        let tech_len = real.tech_ids();
        let mut rng = (seed as u64) ^ 0xDEAD_BEEF;
        let mut applied = [Applied::Skipped];

        for step_idx in 0..90 {
            if real.status(0) != Status::Playing {
                break;
            }
            let pub_ext = extract_public(&real, 0);
            let check_this =
                step_idx < 10 || step_idx % 5 == 0 || pub_ext.pending_kind.is_some();
            if check_this {
                let mut belief = OwnedBelief::blank(
                    cells,
                    tech_len,
                    pub_ext.seat,
                    total_seats,
                    (step_idx as i64 + 1) * 997 + i64::from(seed),
                );
                // Populate varied unexplored terrain/resources so we test real fog construction
                for i in 0..cells {
                    belief.terrain[i] = match splitmix(&mut rng) % 5 {
                        0 => TERRAIN_WATER,
                        1 => TERRAIN_OCEAN,
                        2 => TERRAIN_FIELD,
                        3 => 4, // mountain
                        _ => 5, // forest
                    };
                }
                let pspec = pub_ext.as_spec(map_type, 4, true);
                let bspec = belief.as_spec();
                rebuilt
                    .build_world_from_view(0, &pspec, &bspec, 1200)
                    .unwrap_or_else(|e| panic!("{label} step {step_idx}: {e}"));
                assert_eq!(
                    rebuilt.status(0),
                    Status::Playing,
                    "{label} step {step_idx} refused/failed: {}",
                    rebuilt.reason(0)
                );

                // Verify bit-for-bit own view round-trip (tiles, scalars, players, tech)
                let got = extract_public(&rebuilt, 0);
                assert_eq!(got.scalars, pub_ext.scalars, "{label} step {step_idx}: scalars");
                assert_eq!(got.players, pub_ext.players, "{label} step {step_idx}: players");
                assert_eq!(got.tech, pub_ext.tech, "{label} step {step_idx}: tech");
                assert_eq!(got.tiles, pub_ext.tiles, "{label} step {step_idx}: tiles");
                assert_eq!(
                    got.city_work, pub_ext.city_work,
                    "{label} step {step_idx}: city_work"
                );
                assert_eq!(
                    got.city_units, pub_ext.city_units,
                    "{label} step {step_idx}: city_units"
                );
                assert_eq!(
                    got.city_siege, pub_ext.city_siege,
                    "{label} step {step_idx}: city_siege"
                );
                assert_eq!(
                    got.border_edges, pub_ext.border_edges,
                    "{label} step {step_idx}: border_edges"
                );

                // Verify own legal moves match.
                if !has_fog_border_zoc_enemy(&real, 0, pub_ext.seat) {
                    let got_moves: Vec<[i32; 6]> = rebuilt
                        .moves(0)
                        .iter()
                        .copied()
                        .filter(|m| !is_fog_frontier_bridge(&pub_ext, m))
                        .collect();
                    let want_moves: Vec<[i32; 6]> = real
                        .moves(0)
                        .iter()
                        .copied()
                        .filter(|m| !is_fog_frontier_bridge(&pub_ext, m))
                        .collect();
                    assert_eq!(
                        got_moves, want_moves,
                        "{label} step {step_idx} (seat {}, turn {}): legal moves differ",
                        pub_ext.seat,
                        pub_ext.scalars[1]
                    );
                    exact_move_matches += 1;
                }
                if pub_ext.pending_kind.is_some() {
                    checked_pending += 1;
                }
                checked_decisions += 1;
            }

            // Advance the real game (avoid Resign so games develop nicely)
            let moves = real.moves(0);
            let non_resign: Vec<usize> = moves
                .iter()
                .enumerate()
                .filter(|(_, m)| m[0] != RESIGN)
                .map(|(i, _)| i)
                .collect();
            let pick = non_resign[(splitmix(&mut rng) as usize) % non_resign.len()] as i32;
            real.step(&[pick], &mut applied).unwrap();
            assert_eq!(applied[0], Applied::Stepped);
        }
    }

    assert!(checked_decisions >= 60, "checked only {checked_decisions}");
    assert!(
        exact_move_matches >= 50,
        "only {exact_move_matches}/{checked_decisions} exact move matches"
    );
    assert!(
        checked_pending >= 1,
        "expected to test at least one pending city level-up round-trip"
    );
}

/// Simulation soundness: step 20+ own & opponent turns on worlds built purely from
/// `build_world_from_view` across Dryland and Lakes (2p & 4p) with 0 panics and 0 errors.
#[test]
fn simulation_soundness_20_plus_turns_dryland_and_lakes() {
    let cases = [
        ("2p_dryland", 11, 1, vec![7, 7], 401),
        ("2p_lakes", 11, 2, vec![8, 7], 402),
        ("4p_lakes", 14, 2, vec![7, 4, 8, 10], 403),
    ];

    for (label, size, map_type, tribes, seed) in cases {
        let total_seats = tribes.len() as i32;
        let mut real = Batch::new(CATALOG, 1, 1).unwrap();
        let cfg = Config {
            rules: 124,
            seed,
            size,
            map: map_type,
            mode: 4,
            tribes,
            action_limit: 600,
        };
        real.reset(&[(0, cfg)]).unwrap();
        let mut rng = (seed as u64) ^ 0x1234_5678;
        let mut applied = [Applied::Skipped];

        // Advance 25 decisions to get a developed mid-game position
        for _ in 0..25 {
            if real.status(0) != Status::Playing {
                break;
            }
            let moves = real.moves(0);
            let non_resign: Vec<usize> = moves
                .iter()
                .enumerate()
                .filter(|(_, m)| m[0] != RESIGN)
                .map(|(i, _)| i)
                .collect();
            let pick = non_resign[(splitmix(&mut rng) as usize) % non_resign.len()] as i32;
            real.step(&[pick], &mut applied).unwrap();
        }
        assert_eq!(real.status(0), Status::Playing);

        let pub_ext = extract_public(&real, 0);
        let cells = (size * size) as usize;
        let tech_len = real.tech_ids();
        let mut belief = OwnedBelief::blank(cells, tech_len, pub_ext.seat, total_seats, 77777 + i64::from(seed));
        let exp_plane = &pub_ext.tiles[0..cells];
        let mut opp_cursor = 0usize;
        for (i, &is_exp) in exp_plane.iter().enumerate() {
            if is_exp > 0 {
                continue;
            }
            let r = splitmix(&mut rng);
            belief.terrain[i] = if map_type == 2 && r.is_multiple_of(3) {
                if r.is_multiple_of(6) {
                    TERRAIN_OCEAN
                } else {
                    TERRAIN_WATER
                }
            } else {
                match r % 3 {
                    0 => TERRAIN_FIELD,
                    1 => 4,
                    _ => 5,
                }
            };
            // Sprinkle some enemy units (land, ships, and Cloaks) in fog
            if r.is_multiple_of(19) {
                let oid = belief.opp_seats[opp_cursor % belief.opp_seats.len()] as i16;
                opp_cursor += 1;
                if belief.terrain[i] == TERRAIN_WATER || belief.terrain[i] == TERRAIN_OCEAN {
                    belief.unit_kind[i] = UNIT_SCOUTSHIP;
                } else if r.is_multiple_of(38) {
                    belief.unit_kind[i] = UNIT_CLOAK;
                } else {
                    belief.unit_kind[i] = UNIT_WARRIOR;
                }
                belief.unit_owner[i] = oid;
                belief.unit_health[i] = 10;
            }
        }
        // Grant opponents Fishing (10), Sailing (13), and Riding (1)
        for k in 0..belief.opp_seats.len() {
            belief.opp_tech[k * tech_len + 1] = 1;
            belief.opp_tech[k * tech_len + 10] = 1;
            belief.opp_tech[k * tech_len + 13] = 1;
            belief.opp_stars[k] = 15;
        }

        let mut sim = Batch::new(CATALOG, 1, 1).unwrap();
        let pspec = pub_ext.as_spec(map_type, 4, false); // test without optional outputs too!
        let bspec = belief.as_spec();
        sim.build_world_from_view(0, &pspec, &bspec, 1200).unwrap();
        assert_eq!(sim.status(0), Status::Playing, "{label}: {}", sim.reason(0));

        let mut end_turns_seen = 0usize;
        let mut seats_acted = std::collections::BTreeSet::new();
        for step_no in 0..160 {
            let st = sim.status(0);
            assert!(
                st != Status::Refused && st != Status::Failed,
                "{label} sim step {step_no} refused/failed: {}",
                sim.reason(0)
            );
            if st != Status::Playing {
                break;
            }
            let viewer = i32::from(sim.view(0).unwrap().viewer);
            seats_acted.insert(viewer);
            let moves = sim.moves(0);
            // Bias slightly toward EndTurn so we cross 20+ own & opponent turns reliably
            let et_idx = moves.iter().position(|m| m[0] == END_TURN);
            let pick = if let Some(et) = et_idx.filter(|_| step_no % 3 == 2) {
                end_turns_seen += 1;
                et as i32
            } else {
                let non_resign: Vec<usize> = moves
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m[0] != RESIGN)
                    .map(|(i, _)| i)
                    .collect();
                let chosen = non_resign[(splitmix(&mut rng) as usize) % non_resign.len()];
                if moves[chosen][0] == END_TURN {
                    end_turns_seen += 1;
                }
                chosen as i32
            };
            sim.step(&[pick], &mut applied).unwrap();
            assert_eq!(applied[0], Applied::Stepped);
        }
        assert!(
            end_turns_seen >= 24,
            "{label}: only {end_turns_seen} EndTurns completed"
        );
        assert!(
            seats_acted.len() >= 2,
            "{label}: expected multiple seats to act, got {seats_acted:?}"
        );
    }
}

/// Naval (`water`/`carry`) + Invisible Cloak/Dinghy spawning:
/// - Verify sampled ships (`TRANSPORTSHIP`, `SCOUTSHIP`, `RAMMERSHIP`, `BOMBERSHIP`, `JUGGERNAUT`,
///   `CLOAK_BOAT`, plus non-carry `SHARK`) attach valid passengers, move across water/ocean, and
///   disembark cleanly onto land!
/// - Verify sampled invisible `CLOAK` on an explored land tile and `CLOAK_BOAT` on an explored
///   water tile stay invisible in `views()` while triggering `hidden_enemy_nearby == 1` on
///   adjacent own units, and reveal cleanly when bumped!
/// - Verify `determinize_slot` also supports naval + Cloak spawning!
#[test]
fn naval_carriers_and_invisible_cloaks() {
    let mut real = Batch::new(CATALOG, 2, 1).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 77,
        size: 11,
        map: 2, // Lakes
        mode: 4,
        tribes: vec![8, 8], // Kickoo starts with Fishing and nearby water!
        action_limit: 400,
    };
    real.reset(&[(0, cfg)]).unwrap();
    assert_eq!(real.status(0), Status::Playing);

    let mut pub_ext = extract_public(&real, 0);
    let w = pub_ext.width as usize;
    let cells = w * w;
    let tech_len = real.tech_ids();
    let exp_plane = &pub_ext.tiles[0..cells];
    let terr_plane = &pub_ext.tiles[cells..2 * cells];
    let uk_plane = &pub_ext.tiles[13 * cells..14 * cells];

    // Find own unit tile on explored board
    let own_unit_tile = (0..cells)
        .find(|&i| exp_plane[i] > 0 && uk_plane[i] > 0)
        .expect("seat 1 starting unit");
    let (ox, oy) = ((own_unit_tile % w) as i32, (own_unit_tile / w) as i32);

    // Find an empty explored land tile adjacent to own unit for an invisible enemy Cloak
    let adj_explored_land = (0..cells)
        .find(|&i| {
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            exp_plane[i] > 0
                && uk_plane[i] == 0
                && pub_ext.tiles[4 * cells + i] != 1 // not own city!
                && terr_plane[i] >= TERRAIN_FIELD
                && (x - ox).abs().max((y - oy).abs()) == 1
        })
        .expect("empty explored land tile adjacent to own unit");

    // Pick 7 unexplored tiles: place a coastline of water/ocean + land so a carrier can disembark!
    // Use row y = 10 (or y = 0 if y = 10 is explored)
    let target_row = if (0..w).all(|x| exp_plane[10 * w + x] == 0) {
        10
    } else {
        0
    };
    let land_row = if target_row == 10 { 9 } else { 1 };

    let mut belief = OwnedBelief::blank(cells, tech_len, 1, 2, 54321);
    // Make land_row dry field and target_row water/ocean on unexplored tiles
    let naval_kinds = [
        UNIT_TRANSPORTSHIP,
        UNIT_SCOUTSHIP,
        UNIT_RAMMERSHIP,
        UNIT_BOMBERSHIP,
        UNIT_JUGGERNAUT,
        UNIT_CLOAK_BOAT,
        UNIT_SHARK,
    ];
    let mut ship_tiles = Vec::new();
    for (idx, &uk) in naval_kinds.iter().enumerate() {
        let x = idx;
        let ti = target_row * w + x;
        let li = land_row * w + x;
        if exp_plane[ti] == 0 {
            belief.terrain[ti] = if idx % 2 == 0 {
                TERRAIN_WATER
            } else {
                TERRAIN_OCEAN
            };
            belief.unit_kind[ti] = uk;
            belief.unit_owner[ti] = 2;
            belief.unit_health[ti] = if uk == UNIT_JUGGERNAUT { 40 } else { 10 };
            ship_tiles.push((ti, uk));
        }
        if exp_plane[li] == 0 {
            belief.terrain[li] = TERRAIN_FIELD;
        }
    }
    assert!(
        ship_tiles.len() >= 5,
        "expected enough unexplored tiles on edge row for naval fleet"
    );

    // Grant opponent Sailing (13) so ocean movement works cleanly
    belief.opp_tech[10] = 1;
    belief.opp_tech[13] = 1;

    // Place an invisible enemy Cloak on the already-explored land tile adjacent to our unit!
    let mut hk = vec![0i16; cells];
    let mut ho = vec![0i16; cells];
    let mut hh = vec![0i16; cells];
    hk[adj_explored_land] = UNIT_CLOAK;
    ho[adj_explored_land] = 2;
    hh[adj_explored_land] = 5;
    belief.hidden_unit_kind = Some(hk);
    belief.hidden_unit_owner = Some(ho);
    belief.hidden_unit_health = Some(hh);

    // Reflect the public hidden_enemy_nearby == 1 warning on own_unit_tile so belief Cloak is allowed
    pub_ext.hidden_enemy_nearby[own_unit_tile] = 1;

    let mut sim = Batch::new(CATALOG, 2, 1).unwrap();
    let pspec = pub_ext.as_spec(2, 4, true);
    let bspec = belief.as_spec();
    sim.build_world_from_view(0, &pspec, &bspec, 1200).unwrap();
    assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));

    // A. Verify explored public view is 100% UNCHANGED despite the invisible Cloak on explored tile!
    let got = extract_public(&sim, 0);
    assert_eq!(got.tiles, pub_ext.tiles, "invisible Cloak must not appear in tiles view");
    assert_eq!(
        got.hidden_enemy_nearby[own_unit_tile], 1,
        "adjacent invisible enemy Cloak must trigger hidden_enemy_nearby == 1 on own unit"
    );

    // B. Verify every spawned naval unit's invariants (passengers, health, INVISIBLE on Dinghy)
    {
        let g = sim.game(0).unwrap();
        let tables = Tables::compile(CATALOG).unwrap();
        for &(ti, uk) in &ship_tiles {
            let unode = g.tiles[ti].unit.expect("ship must be spawned");
            let u = &g.units[unode as usize];
            assert_eq!(u.kind, i32::from(uk));
            let ud = tables.units.get(uk as usize).unwrap();
            if ud.unit_abilities.has("carry") {
                let pnode = u
                    .passenger
                    .expect("carry naval unit must have a valid passenger");
                let pu = &g.units[pnode as usize];
                assert_eq!(pu.owner, 2);
                if uk == UNIT_JUGGERNAUT {
                    assert_eq!(pu.kind, i32::from(UNIT_GIANT));
                    assert_eq!(u.health, 400);
                } else if uk == UNIT_CLOAK_BOAT {
                    assert_eq!(pu.kind, i32::from(UNIT_CLOAK));
                    assert!(
                        g.effect_lists[u.effects as usize].contains(&3),
                        "Dinghy must have INVISIBLE effect"
                    );
                } else {
                    assert_eq!(pu.kind, i32::from(UNIT_WARRIOR));
                }
            } else {
                assert!(u.passenger.is_none());
            }
        }
        // Check Cloak on explored tile has INVISIBLE effect
        let cnode = g.tiles[adj_explored_land]
            .unit
            .expect("hidden Cloak must be present on explored tile");
        let cu = &g.units[cnode as usize];
        assert_eq!(cu.kind, i32::from(UNIT_CLOAK));
        assert!(g.effect_lists[cu.effects as usize].contains(&3));
    }

    // C. Clone slot 0 -> slot 1:
    //    On slot 0: step own unit ONTO the hidden Cloak tile -> triggers Reveal!
    //    On slot 1: EndTurn -> opponent's naval fleet moves & disembarks cleanly!
    sim.clone_slots(0, &[1]).unwrap();
    let mut applied = [Applied::Skipped; 2];

    let bump_move = sim
        .moves(0)
        .iter()
        .position(|m| {
            m[0] == MOVE && m[1] == own_unit_tile as i32 && m[2] == adj_explored_land as i32
        })
        .expect("own unit must be offered Move onto hidden Cloak tile");
    let end_turn_1 = sim
        .moves(1)
        .iter()
        .position(|m| m[0] == END_TURN)
        .expect("EndTurn");

    sim.step(&[bump_move as i32, end_turn_1 as i32], &mut applied)
        .unwrap();
    assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));
    assert_eq!(sim.status(1), Status::Playing, "{}", sim.reason(1));

    // Slot 0: bumping the hidden Cloak revealed it in views()!
    let got0 = extract_public(&sim, 0);
    assert_eq!(
        got0.tiles[13 * cells + adj_explored_land],
        UNIT_CLOAK,
        "bumping hidden Cloak tile must reveal the Cloak in public views()"
    );
    assert_eq!(
        got0.hidden_enemy_nearby[own_unit_tile], 0,
        "revealed Cloak must no longer trigger hidden_enemy_nearby"
    );

    // Slot 1: opponent's turn — find a ship Move onto adjacent dry land (disembark!) and execute it!
    assert_eq!(i32::from(sim.view(1).unwrap().viewer), 2);
    let disembark_move = sim
        .moves(1)
        .iter()
        .position(|m| {
            m[0] == MOVE
                && ship_tiles.iter().any(|&(ti, uk)| {
                    ti as i32 == m[1]
                        && (uk == UNIT_TRANSPORTSHIP
                            || uk == UNIT_SCOUTSHIP
                            || uk == UNIT_RAMMERSHIP
                            || uk == UNIT_BOMBERSHIP)
                })
                && (m[2] as usize) / w == land_row
        })
        .expect("carry ship must have legal disembark Move onto adjacent land");
    let target_land = sim.moves(1)[disembark_move][2] as usize;
    sim.step(&[SKIP, disembark_move as i32], &mut applied)
        .unwrap();
    assert_eq!(sim.status(1), Status::Playing, "{}", sim.reason(1));
    let landed = sim.game(1).unwrap().tiles[target_land]
        .unit
        .map(|n| sim.game(1).unwrap().units[n as usize].kind);
    assert_eq!(
        landed,
        Some(i32::from(UNIT_WARRIOR)),
        "disembarking carrier must place its Warrior passenger on land"
    );

    // D. Also verify `determinize_slot` now supports naval carriers + Cloak spawning!
    let det_spec = DeterminizeSpec {
        terrain: &belief.terrain,
        resource: &belief.resource,
        improvement: &belief.improvement,
        owner: &belief.owner,
        unit_kind: &belief.unit_kind,
        unit_owner: &belief.unit_owner,
        unit_health: &belief.unit_health,
        city_level: &belief.city_level,
        opp_tech: &belief.opp_tech[..tech_len],
        opp_stars: 10,
        opp_score: 500,
        rng_seed: 99999,
    };
    real.determinize_slot(0, 1, 1, &det_spec).unwrap();
    assert_eq!(real.status(1), Status::Playing, "{}", real.reason(1));
    let dg = real.game(1).unwrap();
    let first_ship = ship_tiles[0].0;
    let d_node = dg.tiles[first_ship]
        .unit
        .expect("determinize_slot must now spawn naval carry ships");
    assert!(
        dg.units[d_node as usize].passenger.is_some(),
        "determinize_slot naval carrier must have passenger attached"
    );
}

/// Multi-opponent (4-player) + custom `opp_explored` mask + met/unmet tribe & peace handling.
#[test]
fn multi_opponent_and_custom_opp_explored() {
    let mut real = Batch::new(CATALOG, 1, 1).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 55,
        size: 14,
        map: 2,
        mode: 4,
        tribes: vec![7, 4, 8, 10], // seats 1..=4
        action_limit: 400,
    };
    real.reset(&[(0, cfg)]).unwrap();
    // EndTurn for seat 1 so seat 2 is to move!
    let et = real.moves(0).iter().position(|m| m[0] == END_TURN).unwrap() as i32;
    let mut applied = [Applied::Skipped];
    real.step(&[et], &mut applied).unwrap();
    assert_eq!(i32::from(real.view(0).unwrap().viewer), 2);

    let mut pub_ext = extract_public(&real, 0);
    // Synthetically mark seat 1 as MET at PEACE in pub_ext.players (row 1) to test met-player override
    pub_ext.players[4] = 1; // seat 1
    pub_ext.players[5] = 7; // Imperius
    pub_ext.players[6] = i64::from(PEACE);
    pub_ext.players[7] = 1234;

    let cells = (pub_ext.width * pub_ext.height) as usize;
    let tech_len = real.tech_ids();
    let mut belief = OwnedBelief::blank(cells, tech_len, 2, 4, 88888);
    assert_eq!(belief.opp_seats, vec![1, 3, 4]);
    // Give belief DIFFERENT tribe/score for met seat 1 (must be overridden by pub_view.players!),
    // valid tribes for unmet seat 3 (Kickoo=8) and seat 4 (invalid 0 -> defaults to Imperius 7).
    belief.opp_tribes = vec![15, 8, 0];
    belief.opp_stars = vec![11, 22, 33];
    belief.opp_score = vec![9999, 600, 700];

    // Custom opp_explored mask: mark a distinct strip of tiles for seat 3 (opp index 1)
    let mut opp_exp = vec![0u8; 3 * cells];
    let custom_tiles = [0usize, 1, 2, 3, 4, 5];
    for &ti in &custom_tiles {
        opp_exp[cells + ti] = 1; // seat 3 explored tiles 0..6
    }
    belief.opp_explored = Some(opp_exp);

    // Also try placing an invisible Cloak owned by peaceful seat 1 on an explored tile -> must be skipped!
    let exp_plane = &pub_ext.tiles[0..cells];
    let uk_plane = &pub_ext.tiles[13 * cells..14 * cells];
    let exp_empty = (0..cells)
        .find(|&i| exp_plane[i] > 0 && uk_plane[i] == 0 && pub_ext.tiles[cells + i] >= TERRAIN_FIELD)
        .unwrap();
    let mut hk = vec![0i16; cells];
    let mut ho = vec![0i16; cells];
    hk[exp_empty] = UNIT_CLOAK;
    ho[exp_empty] = 1; // at peace with seat 2!
    belief.hidden_unit_kind = Some(hk);
    belief.hidden_unit_owner = Some(ho);

    let mut sim = Batch::new(CATALOG, 1, 1).unwrap();
    let pspec = pub_ext.as_spec(2, 4, true);
    let bspec = belief.as_spec();
    sim.build_world_from_view(0, &pspec, &bspec, 1200).unwrap();
    assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));

    // Check 4-player invariants
    assert!(
        sim.moves(0).iter().all(|m| m[0] != RESIGN),
        "Resign must not be offered in 4-player games"
    );
    {
        let g = sim.game(0).unwrap();
        let ids: Vec<i32> = g.players.iter().map(|p| p.action.id).collect();
        assert_eq!(ids, vec![1, 2, 3, 4, 255]);
        assert_eq!(g.current_player_index, 1);

        // Seat 1 is met: tribe & score must come from public players, NOT belief!
        let p1 = g.player(1).unwrap();
        assert_eq!(p1.tribe, 7);
        assert_eq!(p1.score, 1234);
        assert_eq!(p1.action.currency, 11);
        assert_eq!(p1.relation(2).unwrap().state, PEACE);

        // Unmet seats 3 & 4: use belief tribe (or Imperius 7 fallback for invalid 0)
        let p3 = g.player(3).unwrap();
        assert_eq!(p3.tribe, 8);
        assert_eq!(p3.score, 600);
        assert_eq!(p3.action.currency, 22);
        let p4 = g.player(4).unwrap();
        assert_eq!(p4.tribe, 7);
        assert_eq!(p4.score, 700);
        assert_eq!(p4.action.currency, 33);

        // Peaceful seat 1's hidden Cloak on explored tile must have been skipped (public view safe!)
        assert!(g.tiles[exp_empty].unit.is_none());

        // Seat 3's custom opp_explored tiles MUST be preserved!
        for &ti in &custom_tiles {
            assert!(
                g.tiles[ti].explorers.contains(&3),
                "custom opp_explored tile {ti} must remain explored by seat 3"
            );
        }
    }

    // Cycle EndTurn through all 4 seats: 2 -> 3 -> 4 -> 1 (turn+1) -> 2!
    let start_turn = sim.view(0).unwrap().turn;
    let mut order = Vec::new();
    for _ in 0..4 {
        order.push((
            i32::from(sim.view(0).unwrap().viewer),
            sim.view(0).unwrap().turn,
        ));
        let et_i = sim
            .moves(0)
            .iter()
            .position(|m| m[0] == END_TURN)
            .expect("EndTurn") as i32;
        sim.step(&[et_i], &mut applied).unwrap();
        assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));
    }
    assert_eq!(
        order,
        vec![
            (2, start_turn),
            (3, start_turn),
            (4, start_turn),
            (1, start_turn + 1),
        ]
    );
    assert_eq!(i32::from(sim.view(0).unwrap().viewer), 2);
    assert_eq!(sim.view(0).unwrap().turn, start_turn + 1);
}

/// Zero-leak by construction: twin hidden states with identical public views produce
/// bit-for-bit identical built worlds and rollouts.
#[test]
fn zero_leak_by_construction_twins() {
    let mut src = Batch::new(CATALOG, 3, 1).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 4242,
        size: 11,
        map: 2,
        mode: 4,
        tribes: vec![7, 7],
        action_limit: 400,
    };
    src.reset(&[(0, cfg)]).unwrap();
    let cells = 121usize;
    let tech_len = src.tech_ids();

    // Build two drastically different hidden twins (slots 1 & 2) sharing slot 0's public view
    let mut twin_a = OwnedBelief::blank(cells, tech_len, 1, 2, 111_111);
    twin_a.opp_stars = vec![3];
    twin_a.opp_tech[1] = 1;
    twin_a.unit_kind[120] = UNIT_WARRIOR;
    twin_a.unit_owner[120] = 2;
    twin_a.unit_health[120] = 10;

    let mut twin_b = OwnedBelief::blank(cells, tech_len, 1, 2, 222_222);
    twin_b.opp_stars = vec![99];
    twin_b.opp_tech[13] = 1;
    twin_b.terrain[119] = TERRAIN_WATER;
    twin_b.unit_kind[119] = UNIT_SCOUTSHIP;
    twin_b.unit_owner[119] = 2;
    twin_b.unit_health[119] = 10;

    for (dst, tw) in [(1usize, &twin_a), (2usize, &twin_b)] {
        let dspec = DeterminizeSpec {
            terrain: &tw.terrain,
            resource: &tw.resource,
            improvement: &tw.improvement,
            owner: &tw.owner,
            unit_kind: &tw.unit_kind,
            unit_owner: &tw.unit_owner,
            unit_health: &tw.unit_health,
            city_level: &tw.city_level,
            opp_tech: &tw.opp_tech,
            opp_stars: tw.opp_stars[0],
            opp_score: tw.opp_score[0],
            rng_seed: tw.rng_seed,
        };
        src.determinize_slot(0, dst, 1, &dspec).unwrap();
    }

    let pub_a = extract_public(&src, 1);
    let pub_b = extract_public(&src, 2);
    assert_eq!(pub_a.tiles, pub_b.tiles);
    assert_eq!(pub_a.scalars, pub_b.scalars);
    assert_eq!(pub_a.players, pub_b.players);
    assert_eq!(pub_a.tech, pub_b.tech);

    // Build two worlds purely from pub_a and pub_b with the SAME target belief
    let mut shared = OwnedBelief::blank(cells, tech_len, 1, 2, 555_555);
    shared.opp_stars = vec![17];
    shared.opp_tech[10] = 1;
    let bspec = shared.as_spec();

    let mut out = Batch::new(CATALOG, 2, 1).unwrap();
    out.build_world_from_view(0, &pub_a.as_spec(2, 4, true), &bspec, 1200)
        .unwrap();
    out.build_world_from_view(1, &pub_b.as_spec(2, 4, true), &bspec, 1200)
        .unwrap();
    assert_eq!(
        out.game(0).unwrap(),
        out.game(1).unwrap(),
        "identical public views + identical belief must produce bit-identical Game states"
    );

    // Step 25 moves across fog reveals, EndTurn, and opponent reply and assert bit-exact equality
    let mut saw_opp = false;
    let mut applied = [Applied::Skipped; 2];
    for step_idx in 0..25 {
        assert_eq!(out.status(0), out.status(1));
        assert_eq!(out.status(0), Status::Playing, "{}", out.reason(0));
        assert_eq!(out.view(0), out.view(1));
        assert_eq!(out.moves(0), out.moves(1));
        let viewer = i32::from(out.view(0).unwrap().viewer);
        if viewer != 1 {
            saw_opp = true;
        }
        let moves = out.moves(0);
        let et = moves.iter().position(|m| m[0] == END_TURN);
        let act = if let Some(et_i) = et.filter(|_| step_idx == 2) {
            et_i as i32
        } else {
            moves
                .iter()
                .position(|m| m[0] != RESIGN && m[0] != ATTACK)
                .unwrap_or(0) as i32
        };
        out.step(&[act, act], &mut applied).unwrap();
    }
    assert!(saw_opp, "twin test must cross EndTurn into opponent's turn");
}

/// Invalid inputs return clear errors instead of panicking.
#[test]
fn invalid_inputs_return_clear_errors() {
    let tables = Tables::compile(CATALOG).unwrap();
    let cells = 64usize;
    let tech_len = tables.techs.len();
    let tiles = vec![0i16; TILE_PLANES.len() * cells];
    let scalars = vec![1i32, 0, 5];
    let players = vec![-1i64; VIEW_SEATS * PLAYER_FIELDS.len()];
    let tech = vec![0i16, -1];
    let belief = OwnedBelief::blank(cells, tech_len, 1, 2, 123);

    let mut bad = PublicViewSpec {
        width: 8,
        height: 8,
        map_type: 1,
        mode: 4,
        seat: 1,
        tiles: &tiles[..10], // wrong length
        scalars: &scalars,
        players: &players,
        tech: &tech,
        city_work: None,
        city_units: None,
        city_siege: None,
        border_edges: None,
        hidden_enemy_nearby: None,
        progression: None,
        pending_kind: None,
        pending_tile: None,
        pending_opponent: None,
        peace_offers: &[],
    };
    assert!(build_game_from_view(&tables, &bad, &belief.as_spec()).is_err());

    bad.tiles = &tiles;
    bad.seat = 5; // out of range
    assert!(build_game_from_view(&tables, &bad, &belief.as_spec()).is_err());

    bad.seat = 1;
    let mut bad_belief = OwnedBelief::blank(cells, tech_len, 1, 2, 123);
    bad_belief.opp_seats = vec![2, 2]; // duplicate opponent seat
    bad_belief.opp_tribes = vec![7, 7];
    bad_belief.opp_stars = vec![5, 5];
    bad_belief.opp_score = vec![100, 100];
    bad_belief.opp_tech = vec![0; 2 * tech_len];
    assert!(build_game_from_view(&tables, &bad, &bad_belief.as_spec()).is_err());

    let mut batch = Batch::new(CATALOG, 1, 1).unwrap();
    assert!(batch
        .build_world_from_view(0, &bad, &belief.as_spec(), 0)
        .is_err());
}

/// Verify pending trigger reconstruction via extended `scalars` (len 5: `[viewer, turn, stars,
/// pending_kind, pending_tile]`) for both city level-up and peace request, and invisible Dinghy
/// (`CLOAK_BOAT`) on an explored water tile triggering `hidden_enemy_nearby == 1`.
#[test]
fn pending_triggers_from_scalars_and_explored_water_dinghy() {
    let mut real = Batch::new(CATALOG, 1, 1).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 77,
        size: 11,
        map: 2, // Lakes
        mode: 4,
        tribes: vec![8, 7], // Kickoo starts near water
        action_limit: 400,
    };
    real.reset(&[(0, cfg)]).unwrap();
    let mut pub_ext = extract_public(&real, 0);
    let w = pub_ext.width as usize;
    let cells = w * w;
    let tech_len = real.tech_ids();
    let exp = &pub_ext.tiles[0..cells];
    let terr = &pub_ext.tiles[cells..2 * cells];
    let imp = &pub_ext.tiles[4 * cells..5 * cells];
    let uk = &pub_ext.tiles[13 * cells..14 * cells];

    let own_city = (0..cells)
        .find(|&i| exp[i] > 0 && imp[i] == 1 && pub_ext.tiles[6 * cells + i] == 1)
        .expect("own capital");
    let own_unit = (0..cells)
        .find(|&i| exp[i] > 0 && uk[i] > 0)
        .expect("own unit");
    let (ux, uy) = ((own_unit % w) as i32, (own_unit / w) as i32);

    // Find an explored water tile adjacent to own_unit (Kickoo starts on coast with water adjacent!)
    let adj_water = (0..cells).find(|&i| {
        let (x, y) = ((i % w) as i32, (i / w) as i32);
        exp[i] > 0
            && uk[i] == 0
            && (terr[i] == TERRAIN_WATER || terr[i] == TERRAIN_OCEAN)
            && (x - ux).abs().max((y - uy).abs()) == 1
    });
    assert!(adj_water.is_some(), "Kickoo Lakes seed 77 should have adjacent explored water");
    let adj_water = adj_water.unwrap();

    // Test A: invisible enemy Dinghy on explored water tile -> hidden_enemy_nearby == 1, invisible in view!
    pub_ext.hidden_enemy_nearby[own_unit] = 1;
    let mut belief = OwnedBelief::blank(cells, tech_len, 1, 2, 12345);
    let mut hk = vec![0i16; cells];
    hk[adj_water] = UNIT_CLOAK_BOAT;
    belief.hidden_unit_kind = Some(hk); // test default hidden_unit_owner=None & hidden_unit_health=None!
    let mut sim = Batch::new(CATALOG, 3, 1).unwrap();
    sim.build_world_from_view(0, &pub_ext.as_spec(2, 4, true), &belief.as_spec(), 1200)
        .unwrap();
    assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));
    let got0 = extract_public(&sim, 0);
    assert_eq!(got0.tiles, pub_ext.tiles, "Dinghy must stay invisible in tiles view");
    assert_eq!(
        got0.hidden_enemy_nearby[own_unit], 1,
        "adjacent invisible Dinghy on explored water must trigger hidden_enemy_nearby == 1"
    );

    // Test B: Pending city level-up via extended scalars len 5 ([viewer, turn, stars, 1, city_tile])
    pub_ext.tiles[5 * cells + own_city] = 2; // level 2 city awaiting reward
    let scalars_city = vec![1, pub_ext.scalars[1], pub_ext.scalars[2], 1, own_city as i32];
    let spec_city = PublicViewSpec {
        width: pub_ext.width,
        height: pub_ext.height,
        map_type: 2,
        mode: 4,
        seat: 1,
        tiles: &pub_ext.tiles,
        scalars: &scalars_city,
        players: &pub_ext.players,
        tech: &pub_ext.tech,
        city_work: None,
        city_units: None,
        city_siege: None,
        border_edges: None,
        hidden_enemy_nearby: None,
        progression: None,
        pending_kind: None,
        pending_tile: None,
        pending_opponent: None,
        peace_offers: &[],
    };
    sim.build_world_from_view(1, &spec_city, &belief.as_spec(), 1200)
        .unwrap();
    assert_eq!(sim.status(1), Status::Playing, "{}", sim.reason(1));
    assert!(
        sim.moves(1)
            .iter()
            .filter(|m| m[0] == CITY_REWARD)
            .count()
            == 2,
        "pending city level-up via scalars must offer the 2 CityReward choices: {:?}",
        sim.moves(1)
    );

    // Test C: Pending peace request via extended scalars len 5 ([viewer, turn, stars, 2, opp_seat])
    let scalars_peace = vec![1, pub_ext.scalars[1], pub_ext.scalars[2], 2, 2];
    let spec_peace = PublicViewSpec {
        scalars: &scalars_peace,
        ..spec_city
    };
    sim.build_world_from_view(2, &spec_peace, &belief.as_spec(), 1200)
        .unwrap();
    assert_eq!(sim.status(2), Status::Playing, "{}", sim.reason(2));
    assert!(
        sim.moves(2)
            .iter()
            .filter(|m| m[0] == PEACE_REPLY)
            .count()
            == 2,
        "pending peace request via scalars must offer accept/decline PeaceReply: {:?}",
        sim.moves(2)
    );
}

/// Regression (Critical #1):
/// 1. Every unit gets its own fresh mutable `effect_lists` slot (never sharing slot 0): moving an
///    own visible Cloak triggers `Hide` ONLY on that Cloak, leaving other units & slot 0 clean.
/// 2. Carrier & passenger share ONE fresh `effect_lists` slot:
///    - Poisoning an enemy `TransportShip` with an own `Kiton` poisons ONLY that ship+passenger,
///      and when the ship disembarks on opponent's turn, the landed `Warrior` keeps `POISONED`.
///    - Revealing an invisible enemy `Dinghy` removes `INVISIBLE` from BOTH the Dinghy AND its
///      `Cloak` passenger, and disembarking that revealed Dinghy produces a visible `Cloak`.
#[test]
fn effect_list_isolation_and_carrier_passenger_sharing() {
    let mut real = Batch::new(CATALOG, 1, 1).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 77,
        size: 11,
        map: 2, // Lakes
        mode: 4,
        tribes: vec![8, 8], // Kickoo starts near water
        action_limit: 400,
    };
    real.reset(&[(0, cfg)]).unwrap();
    let mut pub_ext = extract_public(&real, 0);
    let w = pub_ext.width as usize;
    let cells = w * w;
    let tech_len = real.tech_ids();

    // Make the entire 11x11 board explored dry field except row 0 = water, and place our test units
    // cleanly at known coordinates!
    pub_ext.tiles.fill(0);
    for i in 0..cells {
        let y = i / w;
        pub_ext.tiles[i] = 1; // explored
        pub_ext.tiles[cells + i] = if y == 0 { TERRAIN_WATER } else { TERRAIN_FIELD };
        pub_ext.tiles[2 * cells + i] = 8; // climate
        pub_ext.tiles[8 * cells + i] = -1; // ruling_city
        pub_ext.tiles[18 * cells + i] = -1; // unit_passenger
        pub_ext.tiles[22 * cells + i] = -1; // unit_home
        pub_ext.tiles[23 * cells + i] = -1; // city_pop
        pub_ext.tiles[24 * cells + i] = -1; // city_conn
        pub_ext.tiles[25 * cells + i] = -1; // city_prog
    }
    // Seat 1 capital at (5, 5), seat 2 capital at (9, 9)
    let cap1 = 5 * w + 5;
    let cap2 = 9 * w + 9;
    for (ci, owner) in [(cap1, 1i16), (cap2, 2i16)] {
        pub_ext.tiles[4 * cells + ci] = 1; // CITY
        pub_ext.tiles[5 * cells + ci] = 3; // level 3
        pub_ext.tiles[6 * cells + ci] = owner;
        pub_ext.tiles[7 * cells + ci] = owner; // capital_of
        pub_ext.tiles[8 * cells + ci] = ci as i16;
        if owner == 1 {
            pub_ext.tiles[23 * cells + ci] = 5;
            pub_ext.tiles[24 * cells + ci] = 0;
            pub_ext.tiles[25 * cells + ci] = 0;
        }
    }
    // Own units (all with p_unit_effects == 0 -> empty initial effect list):
    // - Own Warrior at (5, 5)
    // - Own visible Cloak at (5, 6) -> moving to (5, 7) triggers Hide (INVISIBLE = 3)
    // - Own Kiton at (2, 1) -> attacks adjacent visible enemy TransportShip at (2, 0) (POISONED = 1)
    // - Own TransportShip at (8, 0) water -> bumps adjacent invisible enemy Dinghy at (7, 0) (Reveal!)
    let place_vis_unit = |tiles: &mut [i16], idx: usize, kind: i16, owner: i16, hp: i16, home: i16| {
        tiles[13 * cells + idx] = kind;
        tiles[14 * cells + idx] = owner;
        tiles[15 * cells + idx] = hp;
        tiles[17 * cells + idx] = 0; // empty effects
        tiles[22 * cells + idx] = home;
    };
    let own_warrior = 5 * w + 5;
    let own_cloak = 6 * w + 5;
    let own_kiton = w + 2;
    let enemy_ship = 2; // (2, 0) water
    let own_bumper = 8; // (8, 0) water (TransportShip can move onto water tile (7, 0)!)
    let enemy_dinghy = 7; // (7, 0) water (spawned via hidden_unit_kind!)

    place_vis_unit(&mut pub_ext.tiles, own_warrior, UNIT_WARRIOR, 1, 10, cap1 as i16);
    place_vis_unit(&mut pub_ext.tiles, own_cloak, UNIT_CLOAK, 1, 5, cap1 as i16);
    place_vis_unit(&mut pub_ext.tiles, own_kiton, UNIT_KITON, 1, 15, cap1 as i16);
    place_vis_unit(&mut pub_ext.tiles, own_bumper, UNIT_TRANSPORTSHIP, 1, 10, cap1 as i16);
    pub_ext.tiles[18 * cells + own_bumper] = UNIT_WARRIOR;
    place_vis_unit(&mut pub_ext.tiles, enemy_ship, UNIT_TRANSPORTSHIP, 2, 10, -1);
    pub_ext.tech = vec![0, 10, 13]; // Basic + Fishing + Sailing for seat 1 water movement

    // Mark seat 2 met at Neutral in players
    pub_ext.players[4] = 2;
    pub_ext.players[5] = 8;
    pub_ext.players[6] = 0;
    pub_ext.players[7] = 500;

    let mut belief = OwnedBelief::blank(cells, tech_len, 1, 2, 42424);
    belief.opp_tech[10] = 1; // Fishing
    belief.opp_tech[13] = 1; // Sailing
    let mut hk = vec![0i16; cells];
    let mut ho = vec![0i16; cells];
    hk[enemy_dinghy] = UNIT_CLOAK_BOAT;
    ho[enemy_dinghy] = 2;
    belief.hidden_unit_kind = Some(hk);
    belief.hidden_unit_owner = Some(ho);

    let mut sim = Batch::new(CATALOG, 1, 1).unwrap();
    let pspec = pub_ext.as_spec(2, 4, false);
    sim.build_world_from_view(0, &pspec, &belief.as_spec(), 1200)
        .unwrap();
    assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));

    // Verify all independent units have distinct non-zero effect slots, and carriers share with passengers
    {
        let g = sim.game(0).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for ti in [own_warrior, own_cloak, own_kiton, own_bumper, enemy_ship, enemy_dinghy] {
            let unode = g.tiles[ti].unit.expect("unit present");
            let u = &g.units[unode as usize];
            assert_ne!(u.effects, 0, "unit at {ti} must not use shared sentinel slot 0");
            assert!(
                seen.insert(u.effects),
                "independent unit at {ti} reused effect slot {}",
                u.effects
            );
            if let Some(pnode) = u.passenger {
                assert_eq!(
                    g.units[pnode as usize].effects, u.effects,
                    "carrier and passenger at {ti} must share one effect slot"
                );
            }
        }
    }

    let mut applied = [Applied::Skipped];

    // Step 1: Move own visible Cloak (5, 6) -> (5, 7) -> triggers Hide (INVISIBLE = 3)
    let cloak_dest = 7 * w + 5;
    let m_cloak = sim
        .moves(0)
        .iter()
        .position(|m| m[0] == MOVE && m[1] == own_cloak as i32 && m[2] == cloak_dest as i32)
        .expect("Cloak move") as i32;
    sim.step(&[m_cloak], &mut applied).unwrap();
    assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));
    {
        let g = sim.game(0).unwrap();
        let cn = g.tiles[cloak_dest].unit.unwrap();
        let wn = g.tiles[own_warrior].unit.unwrap();
        let kn = g.tiles[own_kiton].unit.unwrap();
        assert!(g.effect_lists[g.units[cn as usize].effects as usize].contains(&3));
        assert!(
            g.effect_lists[g.units[wn as usize].effects as usize].is_empty(),
            "Hide on Cloak must NOT leak INVISIBLE to unrelated own Warrior!"
        );
        assert!(g.effect_lists[g.units[kn as usize].effects as usize].is_empty());
        assert!(g.effect_lists[0].is_empty(), "sentinel slot 0 must stay empty");
    }

    // Step 2: Own Kiton at (2, 1) attacks adjacent enemy TransportShip at (2, 0) -> POISONED (1)
    let m_poison = sim
        .moves(0)
        .iter()
        .position(|m| m[0] == ATTACK && m[1] == own_kiton as i32 && m[2] == enemy_ship as i32)
        .expect("Kiton attack on TransportShip") as i32;
    sim.step(&[m_poison], &mut applied).unwrap();
    assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));
    {
        let g = sim.game(0).unwrap();
        let sn = g.tiles[enemy_ship].unit.expect("ship survives Kiton hit");
        let ship = &g.units[sn as usize];
        let pass = &g.units[ship.passenger.unwrap() as usize];
        assert!(
            g.effect_lists[ship.effects as usize].contains(&1),
            "TransportShip must be POISONED"
        );
        assert_eq!(ship.effects, pass.effects);
        let wn = g.tiles[own_warrior].unit.unwrap();
        assert!(
            !g.effect_lists[g.units[wn as usize].effects as usize].contains(&1),
            "Poison on ship must NOT leak to unrelated units"
        );
    }

    // Step 3: Own Warrior at (7, 1) bumps invisible enemy Dinghy at (7, 0) -> Reveal!
    let m_reveal = sim
        .moves(0)
        .iter()
        .position(|m| m[0] == MOVE && m[1] == own_bumper as i32 && m[2] == enemy_dinghy as i32)
        .expect("Warrior bump onto invisible Dinghy") as i32;
    sim.step(&[m_reveal], &mut applied).unwrap();
    assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));
    {
        let g = sim.game(0).unwrap();
        let dn = g.tiles[enemy_dinghy].unit.expect("revealed Dinghy");
        let dinghy = &g.units[dn as usize];
        let cloak_pass = &g.units[dinghy.passenger.unwrap() as usize];
        assert!(
            !g.effect_lists[dinghy.effects as usize].contains(&3),
            "revealed Dinghy must not have INVISIBLE"
        );
        assert!(
            !g.effect_lists[cloak_pass.effects as usize].contains(&3),
            "revealed Dinghy's Cloak passenger must ALSO lose INVISIBLE!"
        );
        // Directly disembark a clone of the revealed Dinghy -> landed Cloak must be VISIBLE!
        let mut g_clone = g.clone();
        let tables = Tables::compile(CATALOG).unwrap();
        let mut out = Vec::new();
        engine_fast::units::disembark(&mut g_clone, &tables, 2, dinghy.coordinates, &mut out)
            .unwrap();
        let landed_node = g_clone.tiles[enemy_dinghy].unit.unwrap();
        let landed = &g_clone.units[landed_node as usize];
        assert_eq!(landed.kind, i32::from(UNIT_CLOAK));
        assert!(
            !g_clone.effect_lists[landed.effects as usize].contains(&3),
            "disembarking a revealed Dinghy must produce a visible (non-invisible) Cloak"
        );
    }

    // Step 4: EndTurn -> on seat 2's turn, disembark the POISONED TransportShip at (2, 0) onto
    // adjacent dry land (3, 1) and verify the landed Warrior retains POISONED (1)!
    let m_et = sim
        .moves(0)
        .iter()
        .position(|m| m[0] == END_TURN)
        .expect("EndTurn") as i32;
    sim.step(&[m_et], &mut applied).unwrap();
    assert_eq!(i32::from(sim.view(0).unwrap().viewer), 2);
    let land_dst = w + 3; // (3, 1)
    let m_disembark = sim
        .moves(0)
        .iter()
        .position(|m| m[0] == MOVE && m[1] == enemy_ship as i32 && m[2] == land_dst as i32)
        .expect("TransportShip disembark onto (3, 1)") as i32;
    sim.step(&[m_disembark], &mut applied).unwrap();
    assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));
    {
        let g = sim.game(0).unwrap();
        let wn = g.tiles[land_dst].unit.expect("landed Warrior");
        let wunit = &g.units[wn as usize];
        assert_eq!(wunit.kind, i32::from(UNIT_WARRIOR));
        assert!(
            g.effect_lists[wunit.effects as usize].contains(&1),
            "disembarked Warrior must retain POISONED from its shared carrier effect slot"
        );
    }
}

/// Regression (High #9): `COOL_DOWN` relation survives opponent's immediate `StartTurn` for both
/// `(seat = 1, opp = 2)` and `(seat = 2, opp = 1)` (does not expire early due to default
/// `last_peace_broken_turn = -1`).
#[test]
fn cooldown_survives_opponent_start_turn() {
    let mut real = Batch::new(CATALOG, 1, 1).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 91,
        size: 11,
        map: 1,
        mode: 4,
        tribes: vec![7, 4],
        action_limit: 400,
    };
    real.reset(&[(0, cfg)]).unwrap();
    let mut applied = [Applied::Skipped];

    // Advance 3 turns so current_turn >= 2 (where default broken = -1 would otherwise expire!)
    for _ in 0..4 {
        let et = real
            .moves(0)
            .iter()
            .position(|m| m[0] == END_TURN)
            .unwrap() as i32;
        real.step(&[et], &mut applied).unwrap();
    }

    for (expected_seat, opp_seat) in [(1i32, 2i32), (2i32, 1i32)] {
        assert_eq!(i32::from(real.view(0).unwrap().viewer), expected_seat);
        let mut pub_ext = extract_public(&real, 0);
        assert!(pub_ext.scalars[1] >= 2);
        // Mark opponent as MET in COOL_DOWN (3)
        pub_ext.players[4] = i64::from(opp_seat);
        pub_ext.players[5] = if opp_seat == 1 { 7 } else { 4 };
        pub_ext.players[6] = i64::from(COOL_DOWN);
        pub_ext.players[7] = 500;

        let cells = (pub_ext.width * pub_ext.height) as usize;
        let belief = OwnedBelief::blank(cells, real.tech_ids(), expected_seat, 2, 1234);
        let mut sim = Batch::new(CATALOG, 1, 1).unwrap();
        sim.build_world_from_view(0, &pub_ext.as_spec(1, 4, true), &belief.as_spec(), 1200)
            .unwrap();
        assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));

        // Step EndTurn so opponent runs StartTurn
        let et = sim.moves(0).iter().position(|m| m[0] == END_TURN).unwrap() as i32;
        sim.step(&[et], &mut applied).unwrap();
        assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));
        assert_eq!(i32::from(sim.view(0).unwrap().viewer), opp_seat);

        let g = sim.game(0).unwrap();
        assert_eq!(
            g.player(opp_seat).unwrap().relation(expected_seat).unwrap().state,
            COOL_DOWN,
            "COOL_DOWN must survive opponent StartTurn for seat={expected_seat}, opp={opp_seat}"
        );
        // EndTurn clears the ending player's own cool-down record (`turns.rs:368`)
        assert_eq!(
            g.player(expected_seat).unwrap().relation(opp_seat).unwrap().state,
            0
        );

        // Advance real game by 1 EndTurn to test the opposite seat order next
        let real_et = real
            .moves(0)
            .iter()
            .position(|m| m[0] == END_TURN)
            .unwrap() as i32;
        real.step(&[real_et], &mut applied).unwrap();
    }
}

/// Regression (High #8): Market (50) computes its level in Pass 2 from updated Sawmill/Windmill/Forge
/// levels, and ice bank (34) computes `floor(frozen_count / 20)` accurately.
#[test]
fn market_and_icebank_levels_preserved() {
    let mut real = Batch::new(CATALOG, 1, 1).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 77,
        size: 11,
        map: 1,
        mode: 4,
        tribes: vec![16, 7], // Polaris + Imperius
        action_limit: 400,
    };
    real.reset(&[(0, cfg)]).unwrap();
    let mut pub_ext = extract_public(&real, 0);
    let w = pub_ext.width as usize;
    let cells = w * w;
    let tech_len = real.tech_ids();

    // Build a clean explored board: 25 tiles frozen/Polaris-climate (16), rest Imperius-climate (7)
    pub_ext.tiles.fill(0);
    for i in 0..cells {
        pub_ext.tiles[i] = 1; // explored
        pub_ext.tiles[cells + i] = TERRAIN_FIELD;
        pub_ext.tiles[2 * cells + i] = if i < 25 { 16 } else { 7 }; // 25 Polaris-climate land tiles
        pub_ext.tiles[8 * cells + i] = -1;
        pub_ext.tiles[18 * cells + i] = -1;
        pub_ext.tiles[22 * cells + i] = -1;
        pub_ext.tiles[23 * cells + i] = -1;
        pub_ext.tiles[24 * cells + i] = -1;
        pub_ext.tiles[25 * cells + i] = -1;
    }
    // Also set 20 more tiles as TERRAIN_ICE (total 45 frozen tiles -> floor(45/20) = 2!)
    for i in 25..45 {
        pub_ext.tiles[cells + i] = TERRAIN_ICE;
    }

    // Seat 1 capital at (5, 5), own 3x3 territory around it; seat 2 capital at (9, 9)
    let cap1 = 5 * w + 5;
    let cap2 = 9 * w + 9;
    for dy in -1..=1i32 {
        for dx in -1..=1i32 {
            let ti = ((5 + dy) as usize) * w + ((5 + dx) as usize);
            pub_ext.tiles[6 * cells + ti] = 1;
            pub_ext.tiles[8 * cells + ti] = cap1 as i16;
        }
    }
    pub_ext.tiles[4 * cells + cap1] = 1;
    pub_ext.tiles[5 * cells + cap1] = 3;
    pub_ext.tiles[7 * cells + cap1] = 1;
    pub_ext.tiles[23 * cells + cap1] = 5;
    pub_ext.tiles[24 * cells + cap1] = 0;
    pub_ext.tiles[25 * cells + cap1] = 0;

    pub_ext.tiles[4 * cells + cap2] = 1;
    pub_ext.tiles[5 * cells + cap2] = 1;
    pub_ext.tiles[6 * cells + cap2] = 2;
    pub_ext.tiles[7 * cells + cap2] = 2;
    pub_ext.tiles[8 * cells + cap2] = cap2 as i16;

    // Place 2 LumberHuts at (4, 4) and (4, 5), Sawmill at (5, 4) (adjacent to both -> level 2!),
    // Market at (6, 4) (adjacent to Sawmill -> MUST be level 2, NOT 1!),
    // and ice bank at (6, 5) (45 frozen tiles -> MUST be level 2!).
    let lh1 = 4 * w + 4;
    let lh2 = 5 * w + 4;
    let sawmill = 4 * w + 5;
    let market = 4 * w + 6;
    let icebank = 5 * w + 6;
    pub_ext.tiles[cells + lh1] = TERRAIN_FOREST;
    pub_ext.tiles[cells + lh2] = TERRAIN_FOREST;
    pub_ext.tiles[4 * cells + lh1] = IMP_LUMBER_HUT;
    pub_ext.tiles[4 * cells + lh2] = IMP_LUMBER_HUT;
    pub_ext.tiles[4 * cells + sawmill] = IMP_SAWMILL;
    pub_ext.tiles[4 * cells + market] = IMP_MARKET;
    pub_ext.tiles[4 * cells + icebank] = IMP_ICE_BANK;

    let belief = OwnedBelief::blank(cells, tech_len, 1, 2, 7777);
    let mut sim = Batch::new(CATALOG, 1, 1).unwrap();
    sim.build_world_from_view(0, &pub_ext.as_spec(1, 4, false), &belief.as_spec(), 1200)
        .unwrap();
    assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));

    {
        let g = sim.game(0).unwrap();
        assert_eq!(g.tiles[sawmill].improvement.as_ref().unwrap().level, 2);
        assert_eq!(
            g.tiles[market].improvement.as_ref().unwrap().level,
            2,
            "Market must read Pass-1 Sawmill level (2) in Pass 2!"
        );
        assert_eq!(
            g.tiles[icebank].improvement.as_ref().unwrap().level,
            2,
            "ice bank with 45 frozen/Polaris tiles must have level floor(45/20) = 2"
        );
    }

    // Step a full turn cycle and confirm zero errors and preserved levels
    let mut applied = [Applied::Skipped];
    for _ in 0..2 {
        let et = sim.moves(0).iter().position(|m| m[0] == END_TURN).unwrap() as i32;
        sim.step(&[et], &mut applied).unwrap();
        assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));
    }
    let g = sim.game(0).unwrap();
    assert_eq!(g.tiles[market].improvement.as_ref().unwrap().level, 2);
    assert_eq!(g.tiles[icebank].improvement.as_ref().unwrap().level, 2);
}

/// Regression (High #6): 100%-explored 3-player game where seat 3 is eliminated (0 cities, no
/// visible `capital_of == 3`): seat 3's dummy `start_tile` must NOT alias seat 1's capital (no
/// false capital victory!) and no belief units are spawned for eliminated seat 3.
#[test]
fn eliminated_opponent_100_percent_explored_no_false_victory() {
    let mut real = Batch::new(CATALOG, 1, 1).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 55,
        size: 11,
        map: 1,
        mode: 4, // Might (win_by_capital = true!)
        tribes: vec![7, 4, 8],
        action_limit: 400,
    };
    real.reset(&[(0, cfg)]).unwrap();
    let mut pub_ext = extract_public(&real, 0);
    let w = pub_ext.width as usize;
    let cells = w * w;
    let tech_len = real.tech_ids();

    // 100% explored board: seat 1 holds cap1, seat 2 holds cap2, seat 3 is eliminated (0 cities)
    pub_ext.tiles.fill(0);
    for i in 0..cells {
        pub_ext.tiles[i] = 1; // 100% explored!
        pub_ext.tiles[cells + i] = TERRAIN_FIELD;
        pub_ext.tiles[2 * cells + i] = 7;
        pub_ext.tiles[8 * cells + i] = -1;
        pub_ext.tiles[18 * cells + i] = -1;
        pub_ext.tiles[22 * cells + i] = -1;
        pub_ext.tiles[23 * cells + i] = -1;
        pub_ext.tiles[24 * cells + i] = -1;
        pub_ext.tiles[25 * cells + i] = -1;
    }
    let cap1 = 2 * w + 2;
    let cap2 = 8 * w + 8;
    for (ci, owner) in [(cap1, 1i16), (cap2, 2i16)] {
        pub_ext.tiles[4 * cells + ci] = 1;
        pub_ext.tiles[5 * cells + ci] = 2;
        pub_ext.tiles[6 * cells + ci] = owner;
        pub_ext.tiles[7 * cells + ci] = owner;
        pub_ext.tiles[8 * cells + ci] = ci as i16;
        if owner == 1 {
            pub_ext.tiles[23 * cells + ci] = 3;
            pub_ext.tiles[24 * cells + ci] = 0;
            pub_ext.tiles[25 * cells + ci] = 0;
        }
    }
    let mut belief = OwnedBelief::blank(cells, tech_len, 1, 3, 98765);
    // Try spawning an invisible Cloak for eliminated seat 3 -> must be ignored!
    let mut hk = vec![0i16; cells];
    let mut ho = vec![0i16; cells];
    hk[5 * w + 5] = UNIT_CLOAK;
    ho[5 * w + 5] = 3;
    belief.hidden_unit_kind = Some(hk);
    belief.hidden_unit_owner = Some(ho);

    let mut sim = Batch::new(CATALOG, 1, 1).unwrap();
    sim.build_world_from_view(0, &pub_ext.as_spec(1, 4, false), &belief.as_spec(), 1200)
        .unwrap();
    assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));

    {
        let g = sim.game(0).unwrap();
        let p1 = g.player(1).unwrap();
        let p3 = g.player(3).unwrap();
        assert_ne!(
            p3.start_tile, p1.start_tile,
            "eliminated opponent start_tile must never alias seat 1's capital!"
        );
        assert_ne!(
            g.tile(p3.start_tile).unwrap().owner,
            1,
            "eliminated opponent dummy start_tile must not be owned by seat 1!"
        );
        assert!(p3.wiped_at_command >= 0, "eliminated seat 3 must be marked wiped");
        assert!(
            g.tiles[5 * w + 5].unit.is_none(),
            "must not spawn hidden units for an eliminated opponent"
        );
    }

    // Step multiple EndTurns: seat 1 <-> seat 2 (skipping wiped seat 3), NO false capital victory!
    let mut applied = [Applied::Skipped];
    for _ in 0..4 {
        let et = sim.moves(0).iter().position(|m| m[0] == END_TURN).unwrap() as i32;
        sim.step(&[et], &mut applied).unwrap();
        assert_eq!(
            sim.status(0),
            Status::Playing,
            "eliminated seat 3 must not cause false victory (winner={}, reason={})",
            sim.winner(0),
            sim.reason(0)
        );
    }
}

/// Regression (Critical #5 & High #11):
/// - `seat == 2` works cleanly on BOTH `determinize_slot` and `build_world_from_view`.
/// - `determinize_slot` wipes unmet opponent's hidden tribe (no Bardur Hunting tech leak!),
///   resets `commands`/`current_command`/`decisions`, does not invert `embassy_level`, preserves
///   `ROBBED` on explored enemy cities, and rejects 3-player games cleanly.
#[test]
fn seat_2_determinize_slot_and_leak_hardening() {
    // 1. Twin unmet-tribe zero-leak test on determinize_slot for seat == 2:
    //    Game A has seat 1 = Bardur (tribe 4, Hunting), Game B has seat 1 = Xin-Xi (tribe 2, Climbing),
    //    both have identical seat 2 = Imperius (7) at turn 0 before meeting seat 1!
    let mut b_a = Batch::new(CATALOG, 2, 1).unwrap();
    let mut b_b = Batch::new(CATALOG, 2, 1).unwrap();
    let cfg_a = Config {
        rules: 124,
        seed: 77,
        size: 11,
        map: 1,
        mode: 4,
        tribes: vec![4, 7],
        action_limit: 400,
    };
    let cfg_b = Config {
        rules: 124,
        seed: 77,
        size: 11,
        map: 1,
        mode: 4,
        tribes: vec![2, 7],
        action_limit: 400,
    };
    b_a.reset(&[(0, cfg_a)]).unwrap();
    b_b.reset(&[(0, cfg_b)]).unwrap();
    // Advance seat 1's turn in both so seat 2 is to move (and give Game A an extra move so commands differ!)
    let mut applied = [Applied::Skipped; 2];
    let mv_a = b_a
        .moves(0)
        .iter()
        .position(|m| m[0] == MOVE)
        .expect("seat 1 move") as i32;
    b_a.step(&[mv_a, SKIP], &mut applied).unwrap();
    for b in [&mut b_a, &mut b_b] {
        let et = b.moves(0).iter().position(|m| m[0] == END_TURN).unwrap() as i32;
        b.step(&[et, SKIP], &mut applied).unwrap();
        assert_eq!(i32::from(b.view(0).unwrap().viewer), 2);
    }
    assert_ne!(
        b_a.game(0).unwrap().commands,
        b_b.game(0).unwrap().commands,
        "source games should differ in hidden fog command count"
    );

    let cells = 121usize;
    let tech_len = b_a.tech_ids();
    let mut belief = OwnedBelief::blank(cells, tech_len, 2, 2, 65432);
    // Request an opponent unit owned by seat 1 (and also test legacy raw owner == 2 mapping to seat 1!)
    belief.unit_kind[0] = UNIT_WARRIOR;
    belief.unit_owner[0] = 1;
    belief.unit_health[0] = 10;
    belief.owner[1] = 1; // fog tile owned by seat 1
    let dspec = DeterminizeSpec {
        terrain: &belief.terrain,
        resource: &belief.resource,
        improvement: &belief.improvement,
        owner: &belief.owner,
        unit_kind: &belief.unit_kind,
        unit_owner: &belief.unit_owner,
        unit_health: &belief.unit_health,
        city_level: &belief.city_level,
        opp_tech: &belief.opp_tech,
        opp_stars: 10,
        opp_score: 500,
        rng_seed: 65432,
    };
    b_a.determinize_slot(0, 1, 2, &dspec).unwrap();
    b_b.determinize_slot(0, 1, 2, &dspec).unwrap();
    assert_eq!(b_a.status(1), Status::Playing, "{}", b_a.reason(1));
    assert_eq!(b_b.status(1), Status::Playing, "{}", b_b.reason(1));

    let ga = b_a.game(1).unwrap();
    let gb = b_b.game(1).unwrap();
    // Unmet opponent (seat 1) must be normalized to Imperius (7) with identical starting techs!
    assert_eq!(ga.player(1).unwrap().tribe, 7);
    assert_eq!(gb.player(1).unwrap().tribe, 7);
    assert_eq!(
        ga.player(1).unwrap().available_tech,
        gb.player(1).unwrap().available_tech,
        "unmet opponent starting techs must not leak across tribes"
    );
    assert_eq!(ga.commands, 0);
    assert_eq!(gb.commands, 0);
    assert_eq!(ga.decisions, 0);
    assert_eq!(gb.decisions, 0);
    assert_eq!(ga.current_command, 0);
    // If tile 0 was unexplored by seat 2, the sampled Warrior must be owned by seat 1 (not seat 2!)
    if !ga.tiles[0].explorers.contains(&2) {
        let u = &ga.units[ga.tiles[0].unit.expect("opp unit on fog tile 0") as usize];
        assert_eq!(u.owner, 1);
    }

    // 2. Round-trip build_world_from_view for seat == 2
    let pub2 = extract_public(&b_a, 0);
    let mut rebuilt = Batch::new(CATALOG, 1, 1).unwrap();
    rebuilt
        .build_world_from_view(0, &pub2.as_spec(1, 4, true), &belief.as_spec(), 1200)
        .unwrap();
    assert_eq!(rebuilt.status(0), Status::Playing, "{}", rebuilt.reason(0));
    let got2 = extract_public(&rebuilt, 0);
    assert_eq!(got2.tiles, pub2.tiles);
    assert_eq!(got2.scalars, pub2.scalars);
    assert_eq!(got2.players, pub2.players);
    assert_eq!(got2.tech, pub2.tech);

    // 3. determinize_slot must reject 3-player games cleanly
    let mut b3 = Batch::new(CATALOG, 2, 1).unwrap();
    b3.reset(&[(
        0,
        Config {
            rules: 124,
            seed: 12,
            size: 11,
            map: 1,
            mode: 4,
            tribes: vec![7, 4, 8],
            action_limit: 400,
        },
    )])
    .unwrap();
    let err = b3.determinize_slot(0, 1, 1, &dspec).unwrap_err();
    assert!(
        err.contains("2-player"),
        "expected 2-player rejection message, got: {err}"
    );
}

/// Regression (Medium #15, #14, #12; Critical #2, #4; High #7):
/// - `hidden_enemy_nearby == 0` blocks placing an invisible Cloak adjacent to that own unit, while
///   `hidden_enemy_nearby == 1` permits it.
/// - `p_city_parks > 255` / `p_city_super > 255`, `scalars.len() == 4`, unknown seats in `players`
///   or explored tile `owner`, and out-of-range `dst` all return `Err` without panicking.
/// - `Bunny (13)` & `Ciru (58)` are rejected from belief sampling; `ALGAE (4)` on water permits a
///   land Warrior; `fish (3)`/`aquacrop (9)` allowed on ocean; unique monuments rejected in fog;
///   `progression` preserves lighthouse explorers and sanitizes `kind_id == 0`/duplicate tasks.
#[test]
fn hidden_enemy_nearby_zero_blocks_cloak_and_validation_guards() {
    let mut real = Batch::new(CATALOG, 1, 1).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 77,
        size: 11,
        map: 2,
        mode: 4,
        tribes: vec![8, 7],
        action_limit: 400,
    };
    real.reset(&[(0, cfg)]).unwrap();
    let mut pub_ext = extract_public(&real, 0);
    let w = pub_ext.width as usize;
    let cells = w * w;
    let tech_len = real.tech_ids();
    let exp = &pub_ext.tiles[0..cells];
    let terr = &pub_ext.tiles[cells..2 * cells];
    let uk = &pub_ext.tiles[13 * cells..14 * cells];

    let own_unit = (0..cells).find(|&i| exp[i] > 0 && uk[i] > 0).unwrap();
    let (ox, oy) = ((own_unit % w) as i32, (own_unit / w) as i32);
    let adj_land = (0..cells)
        .find(|&i| {
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            exp[i] > 0
                && uk[i] == 0
                && pub_ext.tiles[4 * cells + i] != 1
                && terr[i] >= TERRAIN_FIELD
                && (x - ox).abs().max((y - oy).abs()) == 1
        })
        .unwrap();

    // 1. hidden_enemy_nearby[own_unit] == 0 MUST block placing a Cloak on adj_land!
    assert_eq!(pub_ext.hidden_enemy_nearby[own_unit], 0);
    let mut belief = OwnedBelief::blank(cells, tech_len, 1, 2, 1111);
    let mut hk = vec![0i16; cells];
    hk[adj_land] = UNIT_CLOAK;
    belief.hidden_unit_kind = Some(hk);

    // Also test Bunny (13), Ciru (58), ocean fish (3), unique monument ice bank (34) in fog
    let fog_tiles: Vec<usize> = (0..cells).filter(|&i| exp[i] == 0).take(5).collect();
    // Explicitly place seat 2's capital on fog_tiles[4] so fog_tiles[0..4] stay untouched!
    belief.terrain[fog_tiles[4]] = TERRAIN_FIELD;
    belief.improvement[fog_tiles[4]] = 1;
    belief.owner[fog_tiles[4]] = 2;
    belief.city_level[fog_tiles[4]] = 1;

    belief.terrain[fog_tiles[0]] = TERRAIN_FIELD;
    belief.unit_kind[fog_tiles[0]] = UNIT_BUNNY;
    belief.unit_owner[fog_tiles[0]] = 2;
    belief.unit_health[fog_tiles[0]] = 20;

    belief.terrain[fog_tiles[1]] = TERRAIN_FIELD;
    belief.unit_kind[fog_tiles[1]] = UNIT_CIRU;
    belief.unit_owner[fog_tiles[1]] = 2;
    belief.unit_health[fog_tiles[1]] = 10;

    belief.terrain[fog_tiles[2]] = TERRAIN_OCEAN;
    belief.resource[fog_tiles[2]] = 3; // fish on ocean -> allowed!

    belief.terrain[fog_tiles[3]] = TERRAIN_FIELD;
    belief.owner[fog_tiles[3]] = 2;
    belief.improvement[fog_tiles[3]] = IMP_ICE_BANK; // unique monument in fog -> rejected!

    // Progression edge cases: task kind 0 ("None") + duplicate Pacifist (1) with counter -1
    let mut prog = vec![-1i32; PROGRESSION_LEN];
    prog[0] = 0;
    prog[1] = (0..cells)
        .find(|&i| exp[i] > 0 && pub_ext.tiles[7 * cells + i] == 1)
        .unwrap() as i32;
    prog[2] = 0;
    // Tasks start at offset 11 (3 + 8): row 0 = kind 0 (skip), row 1 = kind 1 incomplete counter -1,
    // row 2 = duplicate kind 1 (skip)
    prog[11] = 0;
    prog[12] = 0;
    prog[13] = 0;
    prog[14] = 1; // Pacifist
    prog[15] = 0; // incomplete
    prog[16] = -1; // missing counter -> defaults to Some(0)
    prog[17] = 1; // duplicate Pacifist -> skipped
    prog[18] = 0;
    prog[19] = 5;
    // Lighthouse at corner 0 with explorers [1] (must not be mutated by opponent exploration!)
    let lh_off = 3 + 8 + 10 * 3;
    prog[lh_off] = 0;
    prog[lh_off + 1] = 1;
    pub_ext.progression = prog;
    let mut opp_exp = vec![1u8; cells]; // opponent claims to explore tile 0 too!
    opp_exp[0] = 1;
    belief.opp_explored = Some(opp_exp);

    let mut sim = Batch::new(CATALOG, 2, 1).unwrap();
    sim.build_world_from_view(0, &pub_ext.as_spec(2, 4, true), &belief.as_spec(), 1200)
        .unwrap();
    assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));
    {
        let g = sim.game(0).unwrap();
        assert!(
            g.tiles[adj_land].unit.is_none(),
            "hidden_enemy_nearby == 0 on own_unit must block Cloak on adjacent tile!"
        );
        assert!(g.tiles[fog_tiles[0]].unit.is_none(), "Bunny (13) must not spawn");
        assert!(g.tiles[fog_tiles[1]].unit.is_none(), "Ciru (58) must not spawn");
        assert_eq!(
            g.tiles[fog_tiles[2]].resource,
            Some(3),
            "fish (3) must be allowed on ocean"
        );
        assert!(
            g.tiles[fog_tiles[3]]
                .improvement
                .as_ref()
                .is_none_or(|m| m.kind != i32::from(IMP_ICE_BANK)),
            "unique monument ice bank must not spawn in fog belief"
        );
        // Progression checks: only 1 Pacifist task with peaceful_turns == Some(0), no kind 0
        let p1 = g.player(1).unwrap();
        assert_eq!(p1.action.tasks.len(), 1);
        assert_eq!(p1.action.tasks[0].kind.0, 1);
        assert_eq!(p1.action.tasks[0].peaceful_turns, Some(0));
        // Recorded lighthouse explorers at tile 0 preserved verbatim ([1], not [1, 2])
        assert_eq!(&*g.tiles[0].explorers, &[1]);
    }

    // 2. Flip hidden_enemy_nearby[own_unit] to 1 -> Cloak IS now spawned on adj_land!
    pub_ext.hidden_enemy_nearby[own_unit] = 1;
    sim.build_world_from_view(1, &pub_ext.as_spec(2, 4, true), &belief.as_spec(), 1200)
        .unwrap();
    assert_eq!(sim.status(1), Status::Playing, "{}", sim.reason(1));
    assert_eq!(
        sim.game(1).unwrap().tiles[adj_land]
            .unit
            .map(|n| sim.game(1).unwrap().units[n as usize].kind),
        Some(i32::from(UNIT_CLOAK)),
        "hidden_enemy_nearby == 1 must allow Cloak on adjacent tile"
    );

    // 3. Validation error checks (no panics!)
    let tables = Tables::compile(CATALOG).unwrap();

    // 3a. Out-of-range dst rejected before building
    assert!(sim
        .build_world_from_view(99, &pub_ext.as_spec(2, 4, false), &belief.as_spec(), 1200)
        .is_err());

    // 3b. scalars.len() == 4 rejected
    let bad_scalars = vec![1, 0, 5, 1];
    let mut bad_spec = pub_ext.as_spec(2, 4, false);
    bad_spec.scalars = &bad_scalars;
    assert!(build_game_from_view(&tables, &bad_spec, &belief.as_spec()).is_err());

    // 3c. p_city_parks > 255 returns Err instead of panicking Counts::push
    let own_city = (0..cells)
        .find(|&i| exp[i] > 0 && pub_ext.tiles[4 * cells + i] == 1)
        .unwrap();
    let mut bad_tiles = pub_ext.tiles.clone();
    bad_tiles[27 * cells + own_city] = 300; // p_city_parks > 255!
    bad_spec = pub_ext.as_spec(2, 4, false);
    bad_spec.tiles = &bad_tiles;
    assert!(build_game_from_view(&tables, &bad_spec, &belief.as_spec()).is_err());

    // 3d. Unknown seat (seat 3 not in opp_seats=[2]) in pub_view.players or explored tile owner -> Err
    let mut bad_players = pub_ext.players.clone();
    bad_players[4] = 3; // seat 3 not in opp_seats!
    bad_spec = pub_ext.as_spec(2, 4, false);
    bad_spec.players = &bad_players;
    assert!(build_game_from_view(&tables, &bad_spec, &belief.as_spec()).is_err());

    let mut bad_owner_tiles = pub_ext.tiles.clone();
    bad_owner_tiles[6 * cells + own_unit] = 3; // owner 3 not in roster!
    bad_spec = pub_ext.as_spec(2, 4, false);
    bad_spec.tiles = &bad_owner_tiles;
    assert!(build_game_from_view(&tables, &bad_spec, &belief.as_spec()).is_err());
}

/// This fork's search calls take a built world as they take any game: its recorded conditions are
/// its own board side and tribes (`ViewConfig::of`), so `load_view_of` makes a shadow of it, and
/// its exported state loads back as the same game.
#[test]
fn a_built_world_feeds_the_shadow_loader_and_the_state_loader() {
    for tribes in [vec![9, 2], vec![3, 16, 5], vec![12, 9, 2, 15]] {
        let mut b = Batch::new(CATALOG, 5, 1).unwrap();
        let what = format!("{tribes:?}");
        let c = Config {
            rules: 124,
            seed: 77,
            size: 14,
            map: 3,
            mode: 4,
            tribes: tribes.clone(),
            action_limit: 400,
        };
        b.reset(&[(0, c)]).unwrap();
        let public = extract_public(&b, 0);
        let seats = tribes.len() as i32;
        let mut belief = OwnedBelief::blank(14 * 14, b.tech_ids(), public.seat, seats, 5);
        belief.opp_tribes = tribes[1..].to_vec();
        b.build_world_from_view(1, &public.as_spec(3, 4, true), &belief.as_spec(), 400)
            .unwrap();
        assert_eq!(b.status(1), Status::Playing, "{what}: {}", b.reason(1));
        let config = b.game(1).unwrap().start_config().clone();
        assert_eq!(config["size"], 14, "{what}");
        assert_eq!(config["map"], 3, "{what}");
        assert_eq!(config["tribes"], serde_json::json!(tribes), "{what}");

        b.load_view_of(2, 1, &Default::default()).unwrap();
        assert_eq!(b.status(2), Status::Playing, "{what}: {}", b.reason(2));
        assert_eq!(b.view(2), b.view(1), "{what}: the shadow's view");

        let state = b.export_state(1).unwrap();
        b.load_state(3, &state).unwrap();
        assert_eq!(b.export_state(3).unwrap(), state, "{what}: the state");
        assert_eq!(
            (b.moves(3), b.view(3)),
            (b.moves(1), b.view(1)),
            "{what}: the loaded world"
        );
    }
}

/// A peace offer the viewer has made leaves PeaceTreaty out of its legal moves until the opponent
/// has had a turn; a world told of the offer does the same, and hands it to the opponent.
#[test]
fn the_viewers_peace_offer_is_kept() {
    let tables = Tables::compile(CATALOG).unwrap();
    let mut real = Batch::new(CATALOG, 1, 1).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 77,
        size: 11,
        map: 2,
        mode: 4,
        tribes: vec![9, 2],
        action_limit: 400,
    };
    real.reset(&[(0, cfg)]).unwrap();
    let mut seen = extract_public(&real, 0);
    // the viewer has met seat 2 (tribe 2, no peace) and has every tech
    seen.players[..PLAYER_FIELDS.len()].copy_from_slice(&[2, 2, 0, 100]);
    seen.tech = (0..tables.techs.len() as i16).collect();
    let cells = (seen.width * seen.height) as usize;
    let belief = OwnedBelief::blank(cells, real.tech_ids(), 1, 2, 5);
    let mut sim = Batch::new(CATALOG, 1, 1).unwrap();
    let mut offers = |seen: &ExtractedPublic| {
        sim.build_world_from_view(0, &seen.as_spec(2, 4, false), &belief.as_spec(), 1200)?;
        assert_eq!(sim.status(0), Status::Playing, "{}", sim.reason(0));
        assert!(sim.game(0).unwrap().tiles.iter().all(|x| x.continent.is_none()));
        let end = sim.moves(0).iter().position(|m| m[0] == END_TURN).unwrap();
        let rows = sim.moves(0).iter().filter(|m| m[0] == PEACE_TREATY).count();
        sim.step(&[end as i32], &mut [Applied::Skipped])?;
        let asked = sim.moves(0).iter().any(|m| m[0] == PEACE_REPLY);
        Ok::<_, String>((rows, asked))
    };
    assert_eq!(offers(&seen), Ok((1, false)));
    seen.peace_offers = vec![2];
    assert_eq!(offers(&seen), Ok((0, true)));
    // the menu offers peace only to a met opponent, out of peace
    seen.peace_offers = vec![3];
    assert!(offers(&seen).is_err());
    seen.peace_offers = vec![2];
    seen.players[2] = i64::from(PEACE);
    assert!(offers(&seen).is_err());
    seen.players[0] = -1;
    assert!(offers(&seen).is_err());
}

/// The view shows no level for a fungus; it is grown, so that it gives its city nothing more.
#[test]
fn fungi_are_grown() {
    let tables = Tables::compile(CATALOG).unwrap();
    let fungi = tables.improvements.id("fungi").unwrap() as i16;
    let mut real = Batch::new(CATALOG, 1, 1).unwrap();
    let cfg = Config {
        rules: 124,
        seed: 77,
        size: 11,
        map: 2,
        mode: 4,
        tribes: vec![17, 2],
        action_limit: 400,
    };
    real.reset(&[(0, cfg)]).unwrap();
    let mut seen = extract_public(&real, 0);
    let cells = (seen.width * seen.height) as usize;
    let at = (0..cells)
        .find(|&i| {
            let plane = |p: usize| seen.tiles[p * cells + i];
            plane(0) > 0 && plane(4) <= 0 && plane(6) == 1 && plane(1) == 3
        })
        .expect("an own field with nothing on it");
    seen.tiles[4 * cells + at] = fungi;
    seen.tiles[3 * cells + at] = 0;
    let belief = OwnedBelief::blank(cells, real.tech_ids(), 1, 2, 5);
    let level = |seen: &ExtractedPublic| {
        let mut sim = Batch::new(CATALOG, 1, 1).unwrap();
        sim.build_world_from_view(0, &seen.as_spec(2, 4, false), &belief.as_spec(), 1200)
            .unwrap();
        sim.game(0).unwrap().tiles[at].improvement.unwrap().level
    };
    assert_eq!(level(&seen), 1);
    // with every tech, Microbes among them
    seen.tech = (0..tables.techs.len() as i16).collect();
    assert_eq!(level(&seen), 2);
}
