//! The search primitives of the GPU batch against the CPU batch's: `copy_slots` /
//! `clone_slot`, `snapshot` / `restore`, `load_state` / `export_state`, and a legal-list
//! capacity other than the default. The CPU batch does the same copies, restores and loads
//! and both then take the same moves: every slot's status, reason, winner, rows and view must
//! stay equal, its state too every few steps, and a copy's device arrays must equal its
//! source's byte for byte. Small batches only (64 slots at most): a test of exactness, not of
//! speed, which other GPU users share the device with.
#![cfg(feature = "cuda")]

use engine_fast::from_view::Fill;
use engine_fast::reset::Config;
use engine_fast_batch::outputs::Plane;
use engine_fast_batch::{Applied, Batch, Status, SKIP};
use engine_fast_gpu::batch::GpuBatch;
use engine_fast_gpu::device::{peek, Buffer, Exports, Outputs};
use engine_fast_gpu::state as device;

const CATALOG: &str = include_str!("../../rules/rules-124.json");

fn config(k: usize, size: i32) -> Config {
    let seats = 2 + k % 3;
    Config {
        rules: 124,
        seed: 3000 + k as i32,
        size,
        map: 1 + (k % 6) as i32,
        mode: 4,
        tribes: (0..seats)
            .map(|s| [2, 3, 5, 7, 9, 12][(k + s) % 6])
            .collect(),
        action_limit: 600,
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize
    }
}

/// A move per slot of the CPU batch, never Resign where another exists; SKIP for slots in
/// `skip`.
fn moves(cpu: &Batch, rng: &mut Rng, skip: &[usize]) -> Vec<i32> {
    (0..cpu.len())
        .map(|k| {
            let rows = cpu.moves(k);
            let keep: Vec<usize> = (0..rows.len()).filter(|&i| rows[i][0] != 35).collect();
            if skip.contains(&k) || rows.is_empty() {
                SKIP
            } else if keep.is_empty() {
                (rng.next() % rows.len()) as i32
            } else {
                keep[rng.next() % keep.len()] as i32
            }
        })
        .collect()
}

fn compare(cpu: &Batch, gpu: &mut GpuBatch, at: &str, states: bool) {
    gpu.sync().unwrap();
    for k in 0..cpu.len() {
        let s = cpu.status(k);
        assert_eq!(
            gpu.status(k),
            s,
            "{at}, slot {k}: status ({})",
            gpu.reason(k)
        );
        if s != Status::Failed {
            assert_eq!(gpu.reason(k), cpu.reason(k), "{at}, slot {k}: reason");
        }
        assert_eq!(gpu.winner(k), cpu.winner(k), "{at}, slot {k}: winner");
        assert_eq!(gpu.moves(k), cpu.moves(k), "{at}, slot {k}: rows");
        assert_eq!(gpu.view(k).unwrap(), cpu.view(k), "{at}, slot {k}: view");
        if states {
            let (Some(want), Some(got)) = (cpu.game(k), gpu.game(k).unwrap()) else {
                continue;
            };
            let (want, mut got) = (
                device::canonical(want).unwrap(),
                device::canonical(&got).unwrap(),
            );
            // the block holds neither the names nor the viewer memory
            got.side = want.side.clone();
            got.memory = want.memory.clone();
            assert!(got == want, "{at}, slot {k}: the states differ");
        }
    }
}

fn step(cpu: &mut Batch, gpu: &mut GpuBatch, m: &[i32], at: &str) {
    let n = cpu.len();
    let (mut a, mut b) = (vec![Applied::Skipped; n], vec![Applied::Skipped; n]);
    cpu.step(m, &mut a).unwrap();
    gpu.step(m, &mut b).unwrap();
    assert_eq!(a, b, "{at}: applied");
}

/// Every exported array of device slot `a` equals slot `b`'s, byte for byte.
fn same_exports(x: &Exports, a: usize, b: usize, at: &str) {
    let (a, b) = (a as u64, b as u64);
    let cmp = |what: &str, base: u64, bytes: u64| {
        if base == 0 {
            return;
        }
        let (mut p, mut q) = (vec![0u8; bytes as usize], vec![0u8; bytes as usize]);
        peek(base + a * bytes, &mut p).unwrap();
        peek(base + b * bytes, &mut q).unwrap();
        assert!(p == q, "{at}: exported {what} differ");
    };
    cmp("status", x.status, 4);
    cmp("winners", x.winners, 4);
    cmp("counts", x.counts, 4);
    cmp("applied", x.applied, 4);
    let (mut p, mut q) = (
        vec![0u8; x.max_rows as usize * 24],
        vec![0u8; x.max_rows as usize * 24],
    );
    peek(x.rows + a * x.menu_stride, &mut p).unwrap();
    peek(x.rows + b * x.menu_stride, &mut q).unwrap();
    assert!(p == q, "{at}: exported rows differ");
    let planes = (x.planes * x.cells) as usize * 2;
    let (mut p, mut q) = (vec![0u8; planes], vec![0u8; planes]);
    peek(x.tiles + a * x.view_stride, &mut p).unwrap();
    peek(x.tiles + b * x.view_stride, &mut q).unwrap();
    assert!(p == q, "{at}: exported planes differ");
    cmp("scalars", x.scalars, 12);
    cmp("players", x.players, 128);
    cmp("tech", x.tech, x.techs as u64 * 2);
    cmp("previews", x.previews, x.max_rows as u64 * 8);
    for (i, &p) in x.plane_outputs.iter().enumerate() {
        cmp(&format!("plane output {i}"), p, x.cells as u64 * 2);
    }
    cmp("income", x.income, 4);
    cmp("city score", x.city_score, x.cells as u64 * 4);
    cmp(
        "progression",
        x.progression,
        engine_fast_batch::outputs::PROGRESSION_LEN as u64 * 4,
    );
    cmp(
        "scoreboard",
        x.scoreboard,
        engine_fast_batch::outputs::SCOREBOARD_LEN as u64 * 8,
    );
    cmp("other scalars", x.other_scalars, 12);
    cmp("other players", x.other_players, 128);
    cmp("other tech", x.other_tech, x.techs as u64 * 2);
    if x.other_tiles != 0 {
        let (mut p, mut q) = (vec![0u8; planes], vec![0u8; planes]);
        peek(x.other_tiles + a * x.view_stride, &mut p).unwrap();
        peek(x.other_tiles + b * x.view_stride, &mut q).unwrap();
        assert!(p == q, "{at}: exported other planes differ");
    }
}

/// Two batches of `n` slots on side `size`, the first `games` slots started and played
/// `steps` decisions at random in step.
fn played(n: usize, size: i32, games: usize, steps: usize, outputs: Outputs) -> (Batch, GpuBatch) {
    let mut cpu = Batch::new(CATALOG, n, 4).unwrap();
    let mut gpu = GpuBatch::with_outputs(CATALOG, n, 4, size as usize, outputs).unwrap();
    let configs: Vec<(usize, Config)> = (0..games).map(|k| (k, config(k, size))).collect();
    cpu.reset(&configs).unwrap();
    gpu.reset(&configs).unwrap();
    let mut rng = Rng(size as u64);
    for s in 0..steps {
        let m = moves(&cpu, &mut rng, &[]);
        step(&mut cpu, &mut gpu, &m, &format!("warm-up {s}"));
    }
    (cpu, gpu)
}

#[test]
fn copies_on_the_device_play_as_the_cpu_batchs_copies() {
    let n = 64;
    let (mut cpu, mut gpu) = played(n, 16, 8, 30, Outputs::all());
    // one root fanned out to 32 slots, a swap and a rotation among the started games
    let fan: Vec<usize> = (8..40).collect();
    cpu.clone_slot(0, &fan).unwrap();
    gpu.clone_slot(0, &fan).unwrap();
    let pairs = [(1, 2), (2, 1), (3, 4), (4, 5), (5, 3), (40, 6), (41, 7)];
    cpu.copy_slots(&pairs).unwrap();
    gpu.copy_slots(&pairs).unwrap();
    compare(&cpu, &mut gpu, "after the copies", true);
    let x = gpu.exports().unwrap();
    for &k in &fan {
        same_exports(&x, 0, k, &format!("root 0, copy {k}"));
    }
    same_exports(&x, 6, 40, "slot 40 from 6");
    // the copies and the root take the same moves, the rest their own
    let mut rng = Rng(99);
    for s in 0..120 {
        let mut m = moves(&cpu, &mut rng, &[]);
        for &k in &fan {
            m[k] = m[0];
        }
        step(&mut cpu, &mut gpu, &m, &format!("step {s}"));
        compare(&cpu, &mut gpu, &format!("step {s}"), s % 20 == 0);
        if s % 30 == 0 {
            let x = gpu.exports().unwrap();
            for &k in &fan {
                same_exports(&x, 0, k, &format!("step {s}, copy {k}"));
            }
        }
    }
    // refused: a destination named twice, a slot out of range; nothing changes
    assert!(gpu.copy_slots(&[(0, 1), (0, 2)]).is_err());
    assert!(gpu.copy_slots(&[(n, 1)]).is_err());
    assert!(gpu.clone_slot(n, &[1]).is_err());
    compare(&cpu, &mut gpu, "after refused copies", true);
}

#[test]
fn copies_after_device_steps_wait_for_the_host_copies() {
    // copies made while the host's view of the slots is stale (after step_device) are read
    // back with the device's state on the next host call
    let n = 32;
    let (mut cpu, mut gpu) = played(n, 11, 16, 10, Outputs::default());
    let mut rng = Rng(5);
    let mut actions = Buffer::new(4 * n as u64).unwrap();
    for s in 0..40 {
        let m = moves(&cpu, &mut rng, &[]);
        actions.write(&m).unwrap();
        gpu.step_device(actions.ptr, actions.bytes).unwrap();
        let mut a = vec![Applied::Skipped; n];
        cpu.step(&m, &mut a).unwrap();
        if s % 8 == 3 {
            let pairs: Vec<(usize, usize)> = (16..n).map(|d| (d, (d + s) % 16)).collect();
            cpu.copy_slots(&pairs).unwrap();
            gpu.copy_slots(&pairs).unwrap();
            let snap = gpu.snapshot(&[1, 2]).unwrap();
            let cpu_snap = [cpu.snapshot(1).unwrap(), cpu.snapshot(2).unwrap()];
            // more device steps, then rewind slots 1 and 2 into 2 and 1
            for _ in 0..3 {
                let m = moves(&cpu, &mut rng, &[]);
                actions.write(&m).unwrap();
                gpu.step_device(actions.ptr, actions.bytes).unwrap();
                cpu.step(&m, &mut a).unwrap();
            }
            gpu.restore(&snap, &[2, 1], &[0, 1]).unwrap();
            cpu.restore(2, &cpu_snap[0]).unwrap();
            cpu.restore(1, &cpu_snap[1]).unwrap();
        }
        compare(&cpu, &mut gpu, &format!("device step {s}"), s % 10 == 0);
    }
}

#[test]
fn a_restored_snapshot_replays_bit_for_bit_on_the_device() {
    let n = 24;
    let (mut cpu, mut gpu) = played(n, 16, 24, 20, Outputs::all());
    let all: Vec<usize> = (0..n).collect();
    let snap = gpu.snapshot(&all).unwrap();
    assert_eq!(snap.len(), n);
    let cpu_snaps: Vec<_> = (0..n).map(|k| cpu.snapshot(k).unwrap()).collect();
    let before: Vec<Option<engine_fast::state::Game>> =
        (0..n).map(|k| gpu.game(k).unwrap()).collect();
    let mut rng = Rng(31);
    let mut taken = Vec::new();
    let mut seen = Vec::new();
    for s in 0..60 {
        let m = moves(&cpu, &mut rng, &[]);
        step(&mut cpu, &mut gpu, &m, &format!("branch {s}"));
        seen.push(
            (0..n)
                .map(|k| {
                    (
                        gpu.status(k),
                        gpu.moves(k).to_vec(),
                        gpu.view(k).unwrap().cloned(),
                    )
                })
                .collect::<Vec<_>>(),
        );
        taken.push(m);
    }
    for round in 0..2 {
        gpu.restore(&snap, &all, &all).unwrap();
        for (k, s) in cpu_snaps.iter().enumerate() {
            cpu.restore(k, s).unwrap();
        }
        compare(&cpu, &mut gpu, &format!("round {round}: restored"), true);
        for (k, want) in before.iter().enumerate() {
            assert_eq!(
                &gpu.game(k).unwrap(),
                want,
                "round {round}, slot {k}: state"
            );
        }
        for (s, m) in taken.iter().enumerate() {
            step(&mut cpu, &mut gpu, m, &format!("round {round}, replay {s}"));
            for (k, want) in seen[s].iter().enumerate() {
                let got = (
                    gpu.status(k),
                    gpu.moves(k).to_vec(),
                    gpu.view(k).unwrap().cloned(),
                );
                assert!(got == *want, "round {round}, replay {s}, slot {k}");
            }
        }
    }
    // one saved slot restored into many: a fan-out from a snapshot
    let one = gpu.snapshot(&[3]).unwrap();
    let to: Vec<usize> = (10..20).collect();
    gpu.restore(&one, &to, &vec![0; to.len()]).unwrap();
    let x = gpu.exports().unwrap();
    for &k in &to {
        same_exports(&x, 3, k, &format!("snapshot of 3 into {k}"));
    }
    // refused: a slot named twice, a saved slot out of range, another batch's snapshot
    assert!(gpu.restore(&one, &[1, 1], &[0, 0]).is_err());
    assert!(gpu.restore(&one, &[1], &[1]).is_err());
    let mut other = GpuBatch::new(CATALOG, 2, 1, 16).unwrap();
    assert!(other.restore(&one, &[0], &[0]).is_err());
}

#[test]
fn a_loaded_state_plays_on_the_device_as_on_the_cpu() {
    let n = 24;
    let (src, _) = played(n, 16, n, 40, Outputs::default());
    let mut cpu = Batch::new(CATALOG, n, 4).unwrap();
    let mut gpu = GpuBatch::with_outputs(CATALOG, n, 4, 16, Outputs::all()).unwrap();
    for k in 0..n {
        let Some(state) = src.export_state(k) else {
            continue;
        };
        let text = serde_json::to_string(&state).unwrap();
        let state: serde_json::Value = serde_json::from_str(&text).unwrap();
        cpu.load_state(k, &state).unwrap();
        gpu.load_state(k, &state).unwrap();
    }
    compare(&cpu, &mut gpu, "loaded", true);
    // the state the GPU exports loads back into the CPU batch as the same game
    for k in 0..n {
        if let (Some(a), Some(b)) = (gpu.export_state(k).unwrap(), cpu.export_state(k)) {
            let (a, b) = (
                device::canonical(&engine_fast::state::Game::import(&a).unwrap()).unwrap(),
                device::canonical(&engine_fast::state::Game::import(&b).unwrap()).unwrap(),
            );
            assert!(
                a.tiles == b.tiles && a.units == b.units && a.players == b.players,
                "slot {k}"
            );
        }
    }
    let mut rng = Rng(8);
    for s in 0..100 {
        let m = moves(&cpu, &mut rng, &[]);
        step(&mut cpu, &mut gpu, &m, &format!("step {s}"));
        compare(&cpu, &mut gpu, &format!("step {s}"), s % 25 == 0);
    }
    // a state on a board larger than the batch's blocks refuses the slot
    let big = {
        let mut b = Batch::new(CATALOG, 1, 1).unwrap();
        b.reset(&[(0, config(0, 20))]).unwrap();
        b.export_state(0).unwrap()
    };
    gpu.load_state(0, &big).unwrap();
    assert_eq!(gpu.status(0), Status::Refused);
    assert!(gpu.load_state(0, &serde_json::json!({})).is_err());
}

#[test]
fn a_raised_legal_list_capacity_plays_as_the_cpu_batch() {
    // capacities are powers of two from 64 to 16384
    for bad in [0, 32, 100, 255, 300, 3000, 32768] {
        assert!(
            GpuBatch::with_rows(CATALOG, 2, 1, 11, Outputs::default(), bad).is_err(),
            "{bad}"
        );
    }
    let n = 16;
    let mut cpu = Batch::new(CATALOG, n, 4).unwrap();
    let mut gpu = GpuBatch::with_rows(CATALOG, n, 4, 20, Outputs::all(), 4096).unwrap();
    assert_eq!(gpu.max_rows(), 4096);
    let x = gpu.exports().unwrap();
    assert_eq!(x.max_rows, 4096);
    let configs: Vec<(usize, Config)> = (0..n).map(|k| (k, config(k, 20))).collect();
    cpu.reset(&configs).unwrap();
    gpu.reset(&configs).unwrap();
    let mut rng = Rng(12);
    for s in 0..200 {
        let m = moves(&cpu, &mut rng, &[]);
        step(&mut cpu, &mut gpu, &m, &format!("step {s}"));
        compare(&cpu, &mut gpu, &format!("step {s}"), s % 50 == 0);
    }
}

/// Upstream's `clone_pairs` / `clone_slots` and `reset_device` beside this fork's additions: at
/// a legal-list capacity other than the default, on games put in with `load_state`, and with
/// snapshots taken and restored while the host's copies are stale. The scoreboard follows all.
#[test]
fn upstreams_clones_and_device_resets_keep_to_this_forks_slots() {
    let boards = |cpu: &Batch, gpu: &mut GpuBatch, at: &str| {
        for k in 0..cpu.len() {
            assert_eq!(
                gpu.scoreboard(k).unwrap(),
                cpu.scoreboard(k).unwrap(),
                "{at}, slot {k}: scoreboard"
            );
        }
    };
    for rows in [1024, 4096] {
        let n = 16;
        let (src, _) = played(4, 16, 4, 30, Outputs::default());
        let mut cpu = Batch::new(CATALOG, n, 4).unwrap();
        let mut gpu = GpuBatch::with_rows(CATALOG, n, 4, 16, Outputs::all(), rows).unwrap();
        // slots 0..4 loaded games, 4..8 started on the device alone
        for k in 0..4 {
            let state = src.export_state(k).unwrap();
            cpu.load_state(k, &state).unwrap();
            gpu.load_state(k, &state).unwrap();
        }
        let starts: Vec<(usize, Config)> = (4..8).map(|k| (k, config(k, 16))).collect();
        cpu.reset(&starts).unwrap();
        gpu.reset_device(&starts).unwrap();
        // stale here: the copies and the snapshot are read back on the next host call
        let snap = gpu.snapshot(&[0, 4]).unwrap();
        let cpu_snap = [cpu.snapshot(0).unwrap(), cpu.snapshot(4).unwrap()];
        gpu.clone_pairs(&[0, 1, 2, 5], &[8, 9, 10, 11], None)
            .unwrap();
        cpu.copy_slots(&[(8, 0), (9, 1), (10, 2), (11, 5)]).unwrap();
        let x = gpu.exports().unwrap();
        for (a, b) in [(0, 8), (1, 9), (2, 10), (5, 11)] {
            same_exports(&x, a, b, &format!("{rows} rows, {a} into {b}"));
        }
        compare(&cpu, &mut gpu, &format!("{rows} rows, cloned"), true);
        boards(&cpu, &mut gpu, &format!("{rows} rows, cloned"));
        gpu.clone_slots(3, &[12, 13, 12, 3]).unwrap();
        cpu.clone_slots(3, &[12, 13, 12, 3]).unwrap();
        let mut rng = Rng(77 + rows as u64);
        for s in 0..60 {
            let at = format!("{rows} rows, step {s}");
            let m = moves(&cpu, &mut rng, &[]);
            step(&mut cpu, &mut gpu, &m, &at);
            compare(&cpu, &mut gpu, &at, s % 20 == 0);
            boards(&cpu, &mut gpu, &at);
        }
        gpu.reset_device(&starts[1..]).unwrap();
        cpu.reset(&starts[1..]).unwrap();
        gpu.restore(&snap, &[14, 0], &[0, 1]).unwrap();
        cpu.restore(14, &cpu_snap[0]).unwrap();
        cpu.restore(0, &cpu_snap[1]).unwrap();
        compare(&cpu, &mut gpu, &format!("{rows} rows, restored"), true);
        boards(&cpu, &mut gpu, &format!("{rows} rows, restored"));
    }
}

#[test]
fn a_list_past_its_capacity_stops_its_game_alone() {
    // at a small capacity, 128 rows, some lists overflow: those games stop (failed, as every
    // device capacity stops a game) with the device's reason, while every other game plays as
    // on the CPU batch
    let n = 32;
    let mut cpu = Batch::new(CATALOG, n, 4).unwrap();
    let mut small = GpuBatch::with_rows(CATALOG, n, 4, 16, Outputs::default(), 128).unwrap();
    let configs: Vec<(usize, Config)> = (0..n).map(|k| (k, config(k, 16))).collect();
    cpu.reset(&configs).unwrap();
    small.reset(&configs).unwrap();
    let mut rng = Rng(4);
    let (mut longest, mut full) = (0, 0);
    for s in 0..590 {
        // a busy player: it ends its turn only now and then, so armies and lists grow
        let m: Vec<i32> = (0..n)
            .map(|k| {
                let rows = cpu.moves(k);
                let busy: Vec<usize> = (0..rows.len())
                    .filter(|&i| rows[i][0] != 35 && rows[i][0] != 15)
                    .collect();
                if small.status(k) != Status::Playing || rows.is_empty() {
                    SKIP
                } else if busy.is_empty() || rng.next().is_multiple_of(8) {
                    rows.iter().position(|r| r[0] == 15).unwrap_or(0) as i32
                } else {
                    busy[rng.next() % busy.len()] as i32
                }
            })
            .collect();
        let (mut a, mut b) = (vec![Applied::Skipped; n], vec![Applied::Skipped; n]);
        cpu.step(&m, &mut a).unwrap();
        small.step(&m, &mut b).unwrap();
        for k in 0..n {
            if small.status(k) == Status::Failed {
                assert!(
                    small.reason(k).contains("legal list is full"),
                    "{}",
                    small.reason(k)
                );
                assert!(
                    cpu.moves(k).len() > 128,
                    "step {s}, slot {k}: stopped early"
                );
                continue;
            }
            longest = longest.max(cpu.moves(k).len());
            assert_eq!(small.moves(k), cpu.moves(k), "step {s}, slot {k}");
        }
        full = (0..n)
            .filter(|&k| small.status(k) == Status::Failed)
            .count();
    }
    println!("{full} of {n} games outgrew 128 rows; the longest list kept: {longest}");
    assert!(full > 0, "no list outgrew 128 rows");
}

/// Random play makes no unit invisible, so `hidden_enemy_nearby` is never 1 in the tests above:
/// here every unit of another seat is made so. The device's plane equals the CPU batch's after
/// a load, a copy, a restore (also over a slot that showed no warning) and in a shadow, where it
/// is 0 on the mover's units (the view holds no hidden unit).
#[test]
fn the_hidden_enemy_warning_follows_loads_copies_and_restores_on_the_device() {
    let n = 12;
    let mut src = Batch::new(CATALOG, n, 4).unwrap();
    let configs: Vec<(usize, Config)> = (0..n).map(|k| (k, config(k, 11))).collect();
    src.reset(&configs).unwrap();
    let mut cpu = Batch::new(CATALOG, 4, 1).unwrap();
    let outputs = Outputs::named(&["hidden_enemy_nearby"]).unwrap();
    let mut gpu = GpuBatch::with_outputs(CATALOG, 4, 1, 11, outputs).unwrap();
    let plane = Plane::HiddenEnemyNearby;
    let mut rng = Rng(67);
    let mut warned = 0;
    for round in 0..12 {
        for k in 0..n {
            if src.status(k) != Status::Playing {
                continue;
            }
            let mut g = src.game(k).unwrap().clone();
            let viewer = g.players[g.current_player_index as usize].action.id;
            let mut invisible = engine_fast::inline::Inline::<i64, 9>::new();
            invisible.push(3);
            let list = g.push_effects(invisible);
            for u in 0..g.units.len() {
                if g.units[u].owner != viewer {
                    g.unit_mut(u).effects = list;
                }
            }
            let fill = Fill::default();
            cpu.load_game(0, g.clone()).unwrap();
            gpu.load_game(0, g).unwrap();
            let snap = gpu.snapshot(&[0]).unwrap();
            cpu.clone_slot(0, &[1, 3]).unwrap();
            gpu.clone_slot(0, &[1]).unwrap();
            cpu.load_view_of(2, 0, &fill).unwrap();
            gpu.load_view_of(2, 0, &fill).unwrap();
            gpu.load_view_of(3, 0, &fill).unwrap();
            gpu.restore(&snap, &[3], &[0]).unwrap();
            for slot in 0..4 {
                let want = cpu.plane(slot, plane).unwrap();
                let at = format!("round {round}, game {k}, slot {slot}");
                assert!(want.is_some(), "{at}");
                assert_eq!(gpu.plane(slot, plane).unwrap(), want, "{at}");
                let ones = want.unwrap().iter().filter(|&&v| v == 1).count();
                if slot == 2 {
                    assert_eq!(ones, 0, "{at}: a hidden unit reached the shadow");
                } else {
                    warned += ones;
                }
            }
        }
        let mut applied = vec![Applied::Skipped; n];
        for _ in 0..20 {
            let m = moves(&src, &mut rng, &[]);
            src.step(&m, &mut applied).unwrap();
        }
    }
    assert!(warned > 0, "no warning seen");
}

/// A shadow straight from `load_view_of`, with nothing patched, is stepped on the device as any
/// game: fifteen moves with a Research where one is offered, Moves, and an EndTurn every fourth
/// step. No rule refuses it, and the CPU batch's shadow stays equal all along.
#[test]
fn a_raw_shadow_is_stepped_on_the_device_without_a_refusal() {
    let n = 12;
    let mut src = Batch::new(CATALOG, n, 4).unwrap();
    let configs: Vec<(usize, Config)> = (0..n).map(|k| (k, config(k, 11))).collect();
    src.reset(&configs).unwrap();
    let mut cpu = Batch::new(CATALOG, n, 4).unwrap();
    let mut gpu = GpuBatch::with_outputs(CATALOG, n, 4, 11, Outputs::default()).unwrap();
    let mut rng = Rng(89);
    let mut taken = std::collections::BTreeMap::new();
    for round in 0..8 {
        let playing: Vec<usize> = (0..n)
            .filter(|&k| src.status(k) == Status::Playing)
            .collect();
        for &k in &playing {
            let g = src.game(k).unwrap().clone();
            cpu.load_game(k, g.clone()).unwrap();
            gpu.load_game(k, g).unwrap();
            cpu.load_view_of(k, k, &Fill::default()).unwrap();
            gpu.load_view_of(k, k, &Fill::default()).unwrap();
        }
        compare(&cpu, &mut gpu, &format!("round {round}: shadows"), true);
        let turns: Vec<i32> = (0..n).map(|k| cpu.view(k).map_or(0, |v| v.turn)).collect();
        for s in 0..15 {
            let at = format!("round {round}, step {s}");
            let m: Vec<i32> = (0..n)
                .map(|k| {
                    let rows = cpu.moves(k);
                    let of = |kind: i32| rows.iter().position(|r| r[0] == kind);
                    if !playing.contains(&k) {
                        return SKIP;
                    }
                    of(15)
                        .filter(|_| s % 4 == 3)
                        .or_else(|| of(8))
                        .or_else(|| of(6))
                        .or_else(|| of(15))
                        .or_else(|| rows.iter().position(|r| r[0] != 35))
                        .map_or(SKIP, |i| i as i32)
                })
                .collect();
            for (k, &i) in m.iter().enumerate().filter(|(_, &i)| i != SKIP) {
                *taken.entry(cpu.moves(k)[i as usize][0]).or_insert(0) += 1;
            }
            step(&mut cpu, &mut gpu, &m, &at);
            compare(&cpu, &mut gpu, &at, s == 14);
            for &k in &playing {
                assert!(
                    matches!(gpu.status(k), Status::Playing | Status::Ended),
                    "{at}, slot {k}: {:?}: {}",
                    gpu.status(k),
                    gpu.reason(k)
                );
            }
        }
        for &k in &playing {
            if gpu.status(k) == Status::Playing {
                let turn = gpu.view(k).unwrap().unwrap().turn;
                assert!(turn > turns[k], "round {round}, slot {k}: no turn passed");
            }
        }
        let mut applied = vec![Applied::Skipped; n];
        for _ in 0..15 {
            let m = moves(&src, &mut rng, &[]);
            src.step(&m, &mut applied).unwrap();
        }
    }
    for kind in [6, 8, 15] {
        assert!(taken.get(&kind).is_some_and(|&n| n > 20), "{taken:?}");
    }
}
