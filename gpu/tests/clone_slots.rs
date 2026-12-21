//! Integration tests for direct GPU VRAM `GpuBatch::clone_slots(src, dsts)`:
//! - bit-for-bit equality of every exported device array (`Exports`) right after cloning,
//! - zero D2H host round-trip traffic and minimal H2D index traffic,
//! - lockstep determinism when cloned slots take identical actions (including across turns/RNG),
//! - clean divergence with zero cross-slot corruption when cloned slots take different actions,
//! - terminal (`Ended`, `Truncated`), `Empty`, and `Refused` source slots,
//! - optional output combinations (all, partial, default/none),
//! - edge cases (`dst == src`, duplicate `dsts`, empty `dsts`, out-of-bounds, `in_flight` guard).
#![cfg(feature = "cuda")]

use engine_fast::reset::Config;
use engine_fast_batch::outputs::{Plane, PROGRESSION_LEN, SCOREBOARD_LEN};
use engine_fast_batch::{Batch, Status, SKIP};
use engine_fast_gpu::batch::GpuBatch;
use engine_fast_gpu::device::{peek, Buffer, Exports, Outputs};
use engine_fast_gpu::state as device;

const CATALOG: &str = include_str!("../../rules/rules-124.json");
const RESIGN: i32 = 35;

fn config(seed: i32, tribes: Vec<i32>, action_limit: u32) -> Config {
    Config {
        rules: 124,
        seed,
        size: 11,
        map: 2,
        mode: 4,
        tribes,
        action_limit,
    }
}

/// Snapshot of every exported device array for a single slot.
#[derive(PartialEq, Eq, Debug)]
struct SlotExports {
    status: i32,
    winner: i32,
    count: i32,
    applied: i32,
    rows: Vec<[i32; 6]>,
    tiles: Vec<i16>,
    scalars: [i32; 3],
    players: [i64; 16],
    tech: Vec<i16>,
    previews: Option<Vec<[i16; 4]>>,
    planes: Vec<Option<Vec<i16>>>,
    income: Option<i32>,
    city_score: Option<Vec<i32>>,
    progression: Option<Vec<i32>>,
    scoreboard: Option<Vec<i64>>,
    other_tiles: Option<Vec<i16>>,
    other_scalars: Option<[i32; 3]>,
    other_players: Option<[i64; 16]>,
    other_tech: Option<Vec<i16>>,
}

fn read_slot_exports(x: &Exports, slot: usize) -> SlotExports {
    let g = slot as u64;
    let cells = x.cells as usize;
    let techs = x.techs as usize;

    let mut status = [0i32; 1];
    let mut winner = [0i32; 1];
    let mut count = [0i32; 1];
    let mut applied = [0i32; 1];
    peek(x.status + 4 * g, &mut status).unwrap();
    peek(x.winners + 4 * g, &mut winner).unwrap();
    peek(x.counts + 4 * g, &mut count).unwrap();
    peek(x.applied + 4 * g, &mut applied).unwrap();

    let mut rows = vec![[0i32; 6]; x.max_rows as usize];
    peek(x.rows + g * x.menu_stride, &mut rows).unwrap();

    let mut tiles = vec![0i16; (x.planes * x.cells) as usize];
    peek(x.tiles + g * x.view_stride, &mut tiles).unwrap();

    let mut scalars = [[0i32; 3]; 1];
    let mut players = [[0i64; 16]; 1];
    let mut tech = vec![0i16; techs];
    peek(x.scalars + 12 * g, &mut scalars).unwrap();
    peek(x.players + 128 * g, &mut players).unwrap();
    if techs > 0 {
        peek(x.tech + 2 * g * techs as u64, &mut tech).unwrap();
    }

    let previews = (x.previews != 0).then(|| {
        let mut pv = vec![[0i16; 4]; x.max_rows as usize];
        peek(x.previews + g * x.max_rows as u64 * 8, &mut pv).unwrap();
        pv
    });

    let planes = Plane::ALL
        .iter()
        .map(|&p| {
            let base = x.plane_outputs[p as usize];
            (base != 0).then(|| {
                let mut out = vec![0i16; cells];
                peek(base + g * cells as u64 * 2, &mut out).unwrap();
                out
            })
        })
        .collect();

    let income = (x.income != 0).then(|| {
        let mut out = [0i32; 1];
        peek(x.income + 4 * g, &mut out).unwrap();
        out[0]
    });

    let city_score = (x.city_score != 0).then(|| {
        let mut out = vec![0i32; cells];
        peek(x.city_score + g * cells as u64 * 4, &mut out).unwrap();
        out
    });

    let progression = (x.progression != 0).then(|| {
        let mut out = vec![0i32; PROGRESSION_LEN];
        peek(x.progression + g * PROGRESSION_LEN as u64 * 4, &mut out).unwrap();
        out
    });

    let scoreboard = (x.scoreboard != 0).then(|| {
        let mut out = vec![0i64; SCOREBOARD_LEN];
        peek(x.scoreboard + g * SCOREBOARD_LEN as u64 * 8, &mut out).unwrap();
        out
    });

    let (other_tiles, other_scalars, other_players, other_tech) = if x.other_tiles != 0 {
        let mut ot = vec![0i16; (x.planes * x.cells) as usize];
        let mut os = [[0i32; 3]; 1];
        let mut op = [[0i64; 16]; 1];
        let mut ote = vec![0i16; techs];
        peek(x.other_tiles + g * x.view_stride, &mut ot).unwrap();
        peek(x.other_scalars + 12 * g, &mut os).unwrap();
        peek(x.other_players + 128 * g, &mut op).unwrap();
        if techs > 0 {
            peek(x.other_tech + 2 * g * techs as u64, &mut ote).unwrap();
        }
        (Some(ot), Some(os[0]), Some(op[0]), Some(ote))
    } else {
        (None, None, None, None)
    };

    SlotExports {
        status: status[0],
        winner: winner[0],
        count: count[0],
        applied: applied[0],
        rows,
        tiles,
        scalars: scalars[0],
        players: players[0],
        tech,
        previews,
        planes,
        income,
        city_score,
        progression,
        scoreboard,
        other_tiles,
        other_scalars,
        other_players,
        other_tech,
    }
}

/// Pick a non-resign legal row index for `slot` from its exported rows, or `SKIP` if not playing.
fn pick_legal(s: &SlotExports, rng: &mut u64) -> i32 {
    if s.status != Status::Playing as i32 || s.count <= 0 {
        return SKIP;
    }
    *rng = rng
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let kept: Vec<i32> = (0..s.count)
        .filter(|&k| s.rows[k as usize][0] != RESIGN)
        .collect();
    if kept.is_empty() {
        0
    } else {
        kept[((*rng >> 33) as usize) % kept.len()]
    }
}

fn find_resign(s: &SlotExports) -> Option<i32> {
    (0..s.count).find(|&k| s.rows[k as usize][0] == RESIGN)
}

#[test]
fn clone_slots_copies_all_device_arrays_bit_for_bit_and_diverges_cleanly() {
    let mut gpu = GpuBatch::with_outputs(CATALOG, 4, 2, 11, Outputs::all()).unwrap();
    let mut cpu = Batch::new(CATALOG, 4, 2).unwrap();
    let starts = vec![
        (0, config(42, vec![7, 2], 400)),
        (1, config(101, vec![4, 7], 400)),
        (2, config(202, vec![2, 4], 400)),
        (3, config(303, vec![7, 7], 400)),
    ];
    gpu.reset(&starts).unwrap();
    cpu.reset(&starts).unwrap();

    let x = gpu.exports().unwrap();
    let mut actions = Buffer::new(16).unwrap();
    let mut rng = 0x1234_5678_9abc_def0u64;

    // Advance all 4 slots differently on the device (leaving `stale == true`) so slots 1..3 hold
    // completely different non-zero game states, menus, and optional outputs before cloning.
    let mut cpu_applied = vec![engine_fast_batch::Applied::Skipped; 4];
    for _ in 0..12 {
        let moves: Vec<i32> = (0..4)
            .map(|k| pick_legal(&read_slot_exports(&x, k), &mut rng))
            .collect();
        actions.write(&moves).unwrap();
        gpu.step_device(actions.ptr, actions.bytes).unwrap();
        cpu.step(&moves, &mut cpu_applied).unwrap();
    }

    // Confirm slots 1, 2, 3 genuinely differ from slot 0 before cloning.
    let before0 = read_slot_exports(&x, 0);
    for dst in 1..4 {
        assert_ne!(
            read_slot_exports(&x, dst),
            before0,
            "slot {dst} should differ from slot 0 before clone_slots"
        );
    }

    // Clone slot 0 into [1, 2, 3] directly in VRAM while `stale == true`.
    let (h2d_before, d2h_before) = gpu.traffic();
    gpu.clone_slots(0, &[1, 2, 3]).unwrap();
    cpu.clone_slots(0, &[1, 2, 3]).unwrap();
    let (h2d_after, d2h_after) = gpu.traffic();

    // Pure VRAM copy: 3 pairs * (4B src + 4B dst) = 24 bytes H2D, 0 bytes D2H.
    assert_eq!(d2h_after - d2h_before, 0, "clone_slots must not copy D2H");
    assert_eq!(
        h2d_after - h2d_before,
        24,
        "clone_slots should copy only the pair slot indices H2D"
    );

    // Every exported device array must be bit-for-bit identical across slots 0, 1, 2, 3.
    let s0 = read_slot_exports(&x, 0);
    assert_eq!(s0, before0, "src slot 0 must be untouched");
    assert_eq!(s0.status, Status::Playing as i32);
    assert!(s0.count > 0);
    for dst in 1..4 {
        let sd = read_slot_exports(&x, dst);
        assert_eq!(
            sd, s0,
            "slot {dst} device_arrays must be bit-for-bit identical to slot 0 right after clone"
        );
    }

    // Step slots 0 and 1 with identical legal actions for 25 steps, slot 2 with different legal
    // actions, and resign slot 3 on step 5 so it ends cleanly without affecting 0, 1, or 2.
    let mut diverged = false;
    for step_idx in 0..25 {
        let e0 = read_slot_exports(&x, 0);
        let e1 = read_slot_exports(&x, 1);
        let e2 = read_slot_exports(&x, 2);
        let e3 = read_slot_exports(&x, 3);
        assert_eq!(e0, e1, "step {step_idx}: slots 0 and 1 diverged unexpectedly");

        let a01 = pick_legal(&e0, &mut rng);
        // Pick a different legal action for slot 2 whenever >= 2 non-resign moves exist.
        let a2 = if e2.status == Status::Playing as i32 && e2.count > 0 {
            let kept: Vec<i32> = (0..e2.count)
                .filter(|&k| e2.rows[k as usize][0] != RESIGN)
                .collect();
            kept.iter()
                .copied()
                .find(|&k| k != a01)
                .or_else(|| kept.first().copied())
                .unwrap_or(0)
        } else {
            SKIP
        };
        let a3 = if step_idx == 5 {
            find_resign(&e3).unwrap_or(a01)
        } else {
            pick_legal(&e3, &mut rng)
        };

        let moves = [a01, a01, a2, a3];
        actions.write(&moves).unwrap();
        gpu.step_device(actions.ptr, actions.bytes).unwrap();
        cpu.step(&moves, &mut cpu_applied).unwrap();

        let after0 = read_slot_exports(&x, 0);
        let after1 = read_slot_exports(&x, 1);
        let after2 = read_slot_exports(&x, 2);
        assert_eq!(
            after0, after1,
            "step {step_idx}: slots 0 and 1 must stay bit-for-bit identical on identical actions"
        );
        if after2 != after0 {
            diverged = true;
        }
    }
    assert!(diverged, "slot 2 must diverge from slot 0 on different actions");

    // Sync and verify host-side APIs match across slots 0 & 1 and against CPU Batch for all 4 slots.
    gpu.sync().unwrap();
    assert_eq!(gpu.status(3), Status::Ended);
    assert_ne!(gpu.winner(3), 0);
    for k in 0..4 {
        assert_eq!(gpu.status(k), cpu.status(k), "slot {k}: status");
        assert_eq!(gpu.winner(k), cpu.winner(k), "slot {k}: winner");
        assert_eq!(gpu.reason(k), cpu.reason(k), "slot {k}: reason");
        assert_eq!(gpu.moves(k), cpu.moves(k), "slot {k}: moves");
        assert_eq!(gpu.view(k).unwrap(), cpu.view(k), "slot {k}: view");
        assert_eq!(
            gpu.other_view(k).unwrap().cloned(),
            cpu.other_view(k).unwrap(),
            "slot {k}: other_view"
        );
        assert_eq!(gpu.previews(k).unwrap(), cpu.previews(k), "slot {k}: previews");
        assert_eq!(gpu.income(k).unwrap(), cpu.income(k).unwrap(), "slot {k}: income");
        assert_eq!(gpu.city_score(k).unwrap(), cpu.city_score(k), "slot {k}: city_score");
        assert_eq!(
            gpu.progression(k).unwrap(),
            cpu.progression(k).unwrap(),
            "slot {k}: progression"
        );
        assert_eq!(
            gpu.scoreboard(k).unwrap(),
            cpu.scoreboard(k).unwrap(),
            "slot {k}: scoreboard"
        );
        for p in Plane::ALL {
            assert_eq!(
                gpu.plane(k, p).unwrap(),
                cpu.plane(k, p).unwrap(),
                "slot {k}: plane {p:?}"
            );
        }
        let g_cpu = cpu.game(k).map(|g| device::canonical(g).unwrap());
        let g_gpu = gpu
            .game(k)
            .unwrap()
            .map(|g| device::canonical(&g).unwrap());
        assert_eq!(g_gpu.is_some(), g_cpu.is_some(), "slot {k}: game presence");
        if let (Some(want), Some(mut got)) = (g_cpu, g_gpu) {
            got.side = want.side.clone();
            got.memory = want.memory.clone();
            assert!(got == want, "slot {k}: rebuilt game state differs from CPU");
        }
    }
    // Canonical game state of slot 0 and slot 1 must match, while slot 2 differs.
    let g0 = device::canonical(&gpu.game(0).unwrap().unwrap()).unwrap();
    let g1 = device::canonical(&gpu.game(1).unwrap().unwrap()).unwrap();
    let g2 = device::canonical(&gpu.game(2).unwrap().unwrap()).unwrap();
    assert!(g0 == g1, "slot 0 and slot 1 games must be identical");
    assert!(g0 != g2, "slot 2 game must have diverged from slot 0");
}

#[test]
fn clone_slots_handles_default_and_partial_outputs() {
    for outputs in [
        Outputs::default(),
        Outputs::named(&["income", "hidden_enemy_nearby", "scoreboard", "other_view"]).unwrap(),
    ] {
        let mut gpu = GpuBatch::with_outputs(CATALOG, 3, 1, 11, outputs).unwrap();
        gpu.reset(&[(0, config(77, vec![7, 2], 200)), (1, config(88, vec![4, 2], 200))])
            .unwrap();
        gpu.clone_slots(0, &[1, 2]).unwrap();
        let x = gpu.exports().unwrap();
        let s0 = read_slot_exports(&x, 0);
        assert_eq!(read_slot_exports(&x, 1), s0);
        assert_eq!(read_slot_exports(&x, 2), s0);
        assert_eq!(gpu.status(1), Status::Playing);
        assert_eq!(gpu.status(2), Status::Playing);
        assert_eq!(gpu.moves(1), gpu.moves(0));
        assert_eq!(gpu.moves(2), gpu.moves(0));
    }
}

#[test]
fn clone_slots_handles_terminal_empty_and_refused_slots() {
    let mut gpu = GpuBatch::with_outputs(CATALOG, 8, 1, 11, Outputs::all()).unwrap();
    // slot 0: normal playing (will resign -> Ended on device while stale)
    // slot 1: action_limit = 1 (1 step -> Truncated on device while stale)
    // slot 2: invalid tribe -> Refused (host reason)
    // slot 3: never reset -> Empty (never touched on device)
    // slots 4..8: active playing targets, overwritten simultaneously with NO intervening sync/reset
    gpu.reset(&[
        (0, config(10, vec![7, 2], 200)),
        (1, config(11, vec![7, 2], 1)),
        (2, config(12, vec![999, 999], 200)),
        (4, config(14, vec![4, 2], 200)),
        (5, config(15, vec![4, 7], 200)),
        (6, config(16, vec![2, 7], 200)),
        (7, config(17, vec![7, 7], 200)),
    ])
    .unwrap();
    assert_eq!(gpu.status(2), Status::Refused);
    assert!(!gpu.reason(2).is_empty());
    assert_eq!(gpu.status(3), Status::Empty);

    let x = gpu.exports().unwrap();
    let resign0 = find_resign(&read_slot_exports(&x, 0)).expect("resign row in slot 0");
    let non_resign1 = (0..gpu.moves(1).len())
        .find(|&k| gpu.moves(1)[k][0] != RESIGN)
        .expect("non-resign row in slot 1") as i32;
    let mut actions = Buffer::new(32).unwrap();
    actions
        .write(&[resign0, non_resign1, SKIP, SKIP, SKIP, SKIP, SKIP, SKIP])
        .unwrap();
    gpu.step_device(actions.ptr, actions.bytes).unwrap();

    // Clone Ended (0->4), Truncated (1->5), Refused (2->6), Empty (3->7) in one batched call
    // BEFORE any sync/reset so host slots 0 and 1 are still stale (`Playing`, `winner == 0`).
    gpu.clone_pairs(&[0, 1, 2, 3], &[4, 5, 6, 7], None).unwrap();
    for (src, dst) in [(0, 4), (1, 5), (2, 6), (3, 7)] {
        assert_eq!(
            read_slot_exports(&x, dst),
            read_slot_exports(&x, src),
            "slot {dst} exports must equal slot {src}"
        );
    }
    // Empty slot's winner export must be initialized to 0 (no uninitialized VRAM read).
    assert_eq!(read_slot_exports(&x, 3).winner, 0);
    assert_eq!(read_slot_exports(&x, 7).winner, 0);

    // Attempting to step the cloned non-playing slots must reject cleanly without modifying them.
    actions.write(&[SKIP, SKIP, SKIP, SKIP, 0, 0, 0, 0]).unwrap();
    gpu.step_device(actions.ptr, actions.bytes).unwrap();

    gpu.sync().unwrap();
    for (src, dst, expected_status) in [
        (0, 4, Status::Ended),
        (1, 5, Status::Truncated),
        (2, 6, Status::Refused),
        (3, 7, Status::Empty),
    ] {
        assert_eq!(gpu.status(dst), expected_status, "src {src} -> dst {dst} status");
        assert_eq!(gpu.status(dst), gpu.status(src));
        assert_eq!(gpu.winner(dst), gpu.winner(src));
        assert_eq!(gpu.reason(dst), gpu.reason(src));
        assert_eq!(gpu.moves(dst), gpu.moves(src));
        let vd = gpu.view(dst).unwrap().cloned();
        let vs = gpu.view(src).unwrap().cloned();
        assert_eq!(vd, vs);
        let ovd = gpu.other_view(dst).unwrap().cloned();
        let ovs = gpu.other_view(src).unwrap().cloned();
        assert_eq!(ovd, ovs);
        if matches!(expected_status, Status::Refused | Status::Empty) {
            assert!(gpu.game(dst).unwrap().is_none());
        } else {
            assert!(gpu.game(dst).unwrap().is_some());
        }
    }
}

#[test]
fn clone_slots_invalidates_cached_host_views_and_handles_mixed_boards() {
    // 1. HostViews cache invalidation when `stale == false`.
    let mut gpu = GpuBatch::with_outputs(CATALOG, 2, 1, 11, Outputs::all()).unwrap();
    gpu.reset(&[(0, config(31, vec![7, 2], 200)), (1, config(32, vec![4, 7], 200))])
        .unwrap();
    let v0 = gpu.view(0).unwrap().cloned().unwrap();
    let v1_before = gpu.view(1).unwrap().cloned().unwrap();
    let ov0 = gpu.other_view(0).unwrap().cloned().unwrap();
    let ov1_before = gpu.other_view(1).unwrap().cloned().unwrap();
    assert_ne!(v0, v1_before);
    assert_ne!(ov0, ov1_before);
    // Both mover and other HostViews are now cached; clone_slots must invalidate them.
    gpu.clone_slots(0, &[1]).unwrap();
    assert_eq!(gpu.view(1).unwrap().cloned().unwrap(), v0);
    assert_eq!(gpu.other_view(1).unwrap().cloned().unwrap(), ov0);

    // 2. Mixed board sizes (11x11 cloned into a slot that held a 16x16 board).
    let mut mixed = GpuBatch::with_outputs(CATALOG, 2, 1, 16, Outputs::all()).unwrap();
    let mut c16 = config(44, vec![4, 2], 200);
    c16.size = 16;
    mixed
        .reset(&[(0, config(43, vec![7, 2], 200)), (1, c16)])
        .unwrap();
    mixed.clone_slots(0, &[1]).unwrap();
    let mv0 = mixed.view(0).unwrap().cloned().unwrap();
    let mv1 = mixed.view(1).unwrap().cloned().unwrap();
    assert_eq!(mv1, mv0);
    assert_eq!(mixed.plane(1, Plane::Defence).unwrap(), mixed.plane(0, Plane::Defence).unwrap());
    assert_eq!(mixed.city_score(1).unwrap(), mixed.city_score(0).unwrap());
    assert_eq!(
        device::canonical(&mixed.game(1).unwrap().unwrap()).unwrap(),
        device::canonical(&mixed.game(0).unwrap().unwrap()).unwrap()
    );
}

#[test]
fn clone_slots_edge_cases_and_validation() {
    let mut gpu = GpuBatch::with_outputs(CATALOG, 4, 1, 11, Outputs::all()).unwrap();
    gpu.reset(&[
        (0, config(1, vec![7, 2], 200)),
        (1, config(2, vec![4, 2], 200)),
        (2, config(3, vec![2, 7], 200)),
    ])
    .unwrap();
    let x = gpu.exports().unwrap();
    let orig0 = read_slot_exports(&x, 0);
    let orig1 = read_slot_exports(&x, 1);

    // Empty dsts: no-op, zero traffic.
    let t0 = gpu.traffic();
    gpu.clone_slots(0, &[]).unwrap();
    assert_eq!(gpu.traffic(), t0);
    assert_eq!(read_slot_exports(&x, 0), orig0);
    assert_eq!(read_slot_exports(&x, 1), orig1);

    // dst == src alone: no-op, zero traffic.
    gpu.clone_slots(0, &[0]).unwrap();
    assert_eq!(gpu.traffic(), t0);
    assert_eq!(read_slot_exports(&x, 0), orig0);

    // Out-of-bounds src (even with empty dsts): Err, batch remains usable.
    assert!(gpu.clone_slots(4, &[]).is_err());
    assert!(gpu.clone_slots(4, &[0]).is_err());

    // Out-of-bounds dst: Err and atomic (slot 1 must NOT be modified), batch remains usable.
    assert!(gpu.clone_slots(0, &[1, 4]).is_err());
    assert_eq!(read_slot_exports(&x, 1), orig1);

    // Mixed dst == src + duplicate dsts: deduplicated to unique targets != src.
    let (h2d_before, d2h_before) = gpu.traffic();
    gpu.clone_slots(0, &[0, 1, 1, 2, 0, 2]).unwrap();
    let (h2d_after, d2h_after) = gpu.traffic();
    assert_eq!(h2d_after - h2d_before, 16, "2 unique pairs * 8 bytes");
    assert_eq!(d2h_after - d2h_before, 0);
    assert_eq!(read_slot_exports(&x, 0), orig0);
    assert_eq!(read_slot_exports(&x, 1), orig0);
    assert_eq!(read_slot_exports(&x, 2), orig0);

    // While a step_launch is in flight, clone_slots must be refused without breaking the batch.
    let mut actions = Buffer::new(16).unwrap();
    actions.write(&[SKIP; 4]).unwrap();
    gpu.step_launch(actions.ptr, actions.bytes).unwrap();
    assert!(gpu.clone_slots(0, &[3]).is_err());
    gpu.step_wait().unwrap();
    gpu.clone_slots(0, &[3]).unwrap();
    assert_eq!(read_slot_exports(&x, 3), orig0);
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[test]
fn clone_pairs_batched_multi_source_and_rng_salts() {
    let mut gpu = GpuBatch::with_outputs(CATALOG, 8, 2, 11, Outputs::all()).unwrap();
    let starts: Vec<(usize, Config)> = (0..8)
        .map(|k| (k, config(400 + k as i32 * 17, vec![7, 2], 400)))
        .collect();
    gpu.reset(&starts).unwrap();

    let x = gpu.exports().unwrap();
    let mut actions = Buffer::new(32).unwrap();
    let mut rng = 0xfeed_face_cafe_babeu64;

    // Advance all 8 slots differently on the device so every slot has distinct active state.
    for _ in 0..8 {
        let moves: Vec<i32> = (0..8)
            .map(|k| pick_legal(&read_slot_exports(&x, k), &mut rng))
            .collect();
        actions.write(&moves).unwrap();
        gpu.step_device(actions.ptr, actions.bytes).unwrap();
    }

    let src0_before = read_slot_exports(&x, 0);
    let src1_before = read_slot_exports(&x, 1);
    assert_ne!(src0_before, src1_before);
    let g0_before = gpu.game(0).unwrap().unwrap();
    let g1_before = gpu.game(1).unwrap().unwrap();

    // 1. Batched multi-source clone with rng_salts = None in a single kernel launch.
    let (h2d0, d2h0) = gpu.traffic();
    gpu.clone_pairs(&[0, 0, 0, 1, 1, 1], &[2, 3, 4, 5, 6, 7], None)
        .unwrap();
    let (h2d1, d2h1) = gpu.traffic();
    assert_eq!(d2h1 - d2h0, 0, "clone_pairs must not copy D2H");
    assert_eq!(h2d1 - h2d0, 48, "6 pairs * 8 bytes (srcs + dsts) H2D");

    assert_eq!(read_slot_exports(&x, 0), src0_before);
    assert_eq!(read_slot_exports(&x, 1), src1_before);
    for dst in [2, 3, 4] {
        assert_eq!(read_slot_exports(&x, dst), src0_before);
        let gd = gpu.game(dst).unwrap().unwrap();
        assert_eq!(gd.seeds.gameplay_seed, g0_before.seeds.gameplay_seed);
        assert_eq!(gd.seeds.random_hash, g0_before.seeds.random_hash);
    }
    for dst in [5, 6, 7] {
        assert_eq!(read_slot_exports(&x, dst), src1_before);
        let gd = gpu.game(dst).unwrap().unwrap();
        assert_eq!(gd.seeds.gameplay_seed, g1_before.seeds.gameplay_seed);
        assert_eq!(gd.seeds.random_hash, g1_before.seeds.random_hash);
    }

    // Step (0, 2) identically and (1, 5) identically while other forks diverge.
    for _ in 0..12 {
        let e0 = read_slot_exports(&x, 0);
        let e1 = read_slot_exports(&x, 1);
        let a0 = pick_legal(&e0, &mut rng);
        let a1 = pick_legal(&e1, &mut rng);
        let a3 = pick_legal(&read_slot_exports(&x, 3), &mut rng);
        let a4 = pick_legal(&read_slot_exports(&x, 4), &mut rng);
        let a6 = pick_legal(&read_slot_exports(&x, 6), &mut rng);
        let a7 = pick_legal(&read_slot_exports(&x, 7), &mut rng);
        actions.write(&[a0, a1, a0, a3, a4, a1, a6, a7]).unwrap();
        gpu.step_device(actions.ptr, actions.bytes).unwrap();
        assert_eq!(read_slot_exports(&x, 0), read_slot_exports(&x, 2));
        assert_eq!(read_slot_exports(&x, 1), read_slot_exports(&x, 5));
    }

    // 2. Batched multi-source clone WITH mixed zero and non-zero rng_salts.
    let g0_pre = gpu.game(0).unwrap().unwrap();
    let g1_pre = gpu.game(1).unwrap().unwrap();
    let e0_pre = read_slot_exports(&x, 0);
    let e1_pre = read_slot_exports(&x, 1);

    let salts = [0u64, 101u64, 0xdead_beef_cafe_0202u64, 0u64, 777u64, 777u64];
    let (h2d2, d2h2) = gpu.traffic();
    gpu.clone_pairs(&[0, 0, 0, 1, 1, 1], &[2, 3, 4, 5, 6, 7], Some(&salts))
        .unwrap();
    let (h2d3, d2h3) = gpu.traffic();
    assert_eq!(d2h3 - d2h2, 0, "salted clone_pairs must not copy D2H");
    assert_eq!(h2d3 - h2d2, 96, "6 pairs * (8B salt + 8B indices) H2D");

    // Source slots must remain untouched (seeds and exports).
    let g0_post = gpu.game(0).unwrap().unwrap();
    let g1_post = gpu.game(1).unwrap().unwrap();
    assert_eq!(g0_post.seeds.gameplay_seed, g0_pre.seeds.gameplay_seed);
    assert_eq!(g0_post.seeds.random_hash, g0_pre.seeds.random_hash);
    assert_eq!(g1_post.seeds.gameplay_seed, g1_pre.seeds.gameplay_seed);
    assert_eq!(g1_post.seeds.random_hash, g1_pre.seeds.random_hash);

    // Exported device arrays right after cloning are still bit-for-bit identical to src.
    for dst in [2, 3, 4] {
        assert_eq!(read_slot_exports(&x, dst), e0_pre);
    }
    for dst in [5, 6, 7] {
        assert_eq!(read_slot_exports(&x, dst), e1_pre);
    }

    // salt == 0 preserves source seeds bit-for-bit.
    let g2 = gpu.game(2).unwrap().unwrap();
    let g5 = gpu.game(5).unwrap().unwrap();
    assert_eq!(g2.seeds.gameplay_seed, g0_pre.seeds.gameplay_seed);
    assert_eq!(g2.seeds.random_hash, g0_pre.seeds.random_hash);
    assert_eq!(g5.seeds.gameplay_seed, g1_pre.seeds.gameplay_seed);
    assert_eq!(g5.seeds.random_hash, g1_pre.seeds.random_hash);

    // Non-zero salts SplitMix64-mix gameplay_seed and random_hash (with has_random_hash = 1).
    let check_salted = |base: &engine_fast::state::Game, got: &engine_fast::state::Game, salt: u64| {
        let base_seed = base.seeds.gameplay_seed as u64;
        let base_hash = base
            .seeds
            .random_hash
            .map_or(base_seed, |h| h.seed as u64);
        let want_seed = splitmix64(base_seed ^ salt) as i64;
        let want_hash = splitmix64(base_hash ^ splitmix64(salt)) as i64;
        assert_eq!(got.seeds.gameplay_seed, want_seed);
        assert_eq!(got.seeds.random_hash.map(|h| h.seed), Some(want_hash));
        assert_ne!(got.seeds.gameplay_seed, base.seeds.gameplay_seed);
    };
    let g3 = gpu.game(3).unwrap().unwrap();
    let g4 = gpu.game(4).unwrap().unwrap();
    let g6 = gpu.game(6).unwrap().unwrap();
    let g7 = gpu.game(7).unwrap().unwrap();
    check_salted(&g0_pre, &g3, salts[1]);
    check_salted(&g0_pre, &g4, salts[2]);
    assert_ne!(g3.seeds.gameplay_seed, g4.seeds.gameplay_seed);
    assert_ne!(g3.seeds.random_hash, g4.seeds.random_hash);
    check_salted(&g1_pre, &g6, salts[4]);
    check_salted(&g1_pre, &g7, salts[5]);
    // Identical non-zero salts produce identical deterministic reseeded states.
    assert_eq!(g6.seeds.gameplay_seed, g7.seeds.gameplay_seed);
    assert_eq!(g6.seeds.random_hash, g7.seeds.random_hash);

    // Stepping salted clones forward succeeds cleanly; identical salts + moves stay lockstep.
    for _ in 0..8 {
        let a67 = pick_legal(&read_slot_exports(&x, 6), &mut rng);
        let a3 = pick_legal(&read_slot_exports(&x, 3), &mut rng);
        let a4 = pick_legal(&read_slot_exports(&x, 4), &mut rng);
        actions
            .write(&[SKIP, SKIP, SKIP, a3, a4, SKIP, a67, a67])
            .unwrap();
        gpu.step_device(actions.ptr, actions.bytes).unwrap();
        assert_eq!(read_slot_exports(&x, 6), read_slot_exports(&x, 7));
    }
    gpu.sync().unwrap();
    assert_ne!(gpu.status(3), Status::Failed);
    assert_ne!(gpu.status(4), Status::Failed);
    assert_eq!(gpu.status(6), gpu.status(7));
}

#[test]
fn clone_pairs_validation_and_disjointness_errors() {
    let mut gpu = GpuBatch::with_outputs(CATALOG, 4, 1, 11, Outputs::all()).unwrap();
    // Leave slot 3 Empty to also test salted clone from an Empty slot.
    gpu.reset(&[
        (0, config(1, vec![7, 2], 200)),
        (1, config(2, vec![4, 2], 200)),
        (2, config(3, vec![2, 7], 200)),
    ])
    .unwrap();
    let x = gpu.exports().unwrap();
    let orig = [
        read_slot_exports(&x, 0),
        read_slot_exports(&x, 1),
        read_slot_exports(&x, 2),
        read_slot_exports(&x, 3),
    ];

    // Empty pairs: Ok, zero traffic.
    let t0 = gpu.traffic();
    gpu.clone_pairs(&[], &[], None).unwrap();
    gpu.clone_pairs(&[], &[], Some(&[])).unwrap();
    assert_eq!(gpu.traffic(), t0);

    // Length mismatches.
    assert!(gpu.clone_pairs(&[0, 1], &[2], None).is_err());
    assert!(gpu.clone_pairs(&[0], &[2], Some(&[1, 2])).is_err());

    // Out-of-bounds src / dst.
    assert!(gpu.clone_pairs(&[4], &[0], None).is_err());
    assert!(gpu.clone_pairs(&[0, 1], &[2, 4], None).is_err());

    // Duplicate dst.
    assert!(gpu.clone_pairs(&[0, 1], &[2, 2], None).is_err());

    // Disjointness violations: self-pair, chain (0->1, 1->2), swap (0->1, 1->0).
    assert!(gpu.clone_pairs(&[0], &[0], None).is_err());
    assert!(gpu.clone_pairs(&[0, 1], &[1, 2], None).is_err());
    assert!(gpu.clone_pairs(&[0, 1], &[1, 0], None).is_err());

    // Every failed validation must be atomic (no slot modified, batch not broken).
    for (k, want) in orig.iter().enumerate() {
        assert_eq!(&read_slot_exports(&x, k), want, "slot {k} mutated on Err");
    }

    // In-flight guard refuses clone_pairs without breaking the batch.
    let mut actions = Buffer::new(16).unwrap();
    actions.write(&[SKIP; 4]).unwrap();
    gpu.step_launch(actions.ptr, actions.bytes).unwrap();
    assert!(gpu.clone_pairs(&[0], &[2], Some(&[42])).is_err());
    gpu.step_wait().unwrap();

    // Salted clone from Empty slot (3 -> 2) cleanly makes slot 2 Empty.
    gpu.clone_pairs(&[3], &[2], Some(&[999])).unwrap();
    gpu.sync().unwrap();
    assert_eq!(gpu.status(2), Status::Empty);
    assert!(gpu.game(2).unwrap().is_none());
}
