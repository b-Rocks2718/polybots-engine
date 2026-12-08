//! Large boards (18 x 18, 20 x 20, 30 x 30) on the device, replayed from Arena records
//! (`$POLYBOT_DATA/arena/records.jsonl`, default `/home/brooks/polyhedria-bot-data`; the test
//! is skipped where the file is missing). Each game's recorded moves are played on the CPU
//! batch and on two GPU batches: one with the default legal-list capacity (2048 rows) and
//! one with a raised capacity (8192). The raised batch must equal the CPU batch at every
//! decision of every game (status, reason, winner, rows; views every few decisions). The
//! default batch must equal it too until a list outgrows 2048 rows, and stop that game alone
//! (failed, "the device legal list is full") at exactly that decision.
//!
//! `#[ignore]` (a few minutes, and data outside the repository): run with
//! `cargo test --release --features cuda --test large_boards -- --ignored --nocapture`.
//! At most 160 slots per batch: other GPU users may share the device.
#![cfg(feature = "cuda")]

use engine_fast::reset::Config;
use engine_fast_batch::{Applied, Batch, Status, SKIP};
use engine_fast_gpu::batch::GpuBatch;
use engine_fast_gpu::device::Outputs;
use engine_fast_gpu::menu::DEFAULT_ROWS;

const CATALOG: &str = include_str!("../../rules/rules-124.json");
const RAISED: usize = 8192;

fn records(size: i64) -> Option<Vec<(Config, Vec<i32>)>> {
    let dir = std::env::var("POLYBOT_DATA").unwrap_or("/home/brooks/polyhedria-bot-data".into());
    let text = std::fs::read_to_string(format!("{dir}/arena/records.jsonl")).ok()?;
    let mut games: Vec<(String, Config, Vec<i32>)> = text
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|r| r["size"].as_i64() == Some(size))
        .map(|r| {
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
                    .map(|t| t.as_i64().unwrap() as i32)
                    .collect(),
                action_limit: int("action_limit") as u32,
            };
            let moves = r["moves"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| m.as_i64().unwrap() as i32)
                .collect();
            (r["game"].as_str().unwrap_or("").to_owned(), config, moves)
        })
        .collect();
    games.sort_by(|a, b| a.0.cmp(&b.0));
    Some(games.into_iter().take(160).map(|g| (g.1, g.2)).collect())
}

fn same(cpu: &Batch, gpu: &mut GpuBatch, k: usize, views: bool, at: &str) {
    assert_eq!(gpu.status(k), cpu.status(k), "{at}: status");
    assert_eq!(gpu.reason(k), cpu.reason(k), "{at}: reason");
    assert_eq!(gpu.winner(k), cpu.winner(k), "{at}: winner");
    assert_eq!(gpu.moves(k), cpu.moves(k), "{at}: rows");
    if views {
        assert_eq!(gpu.view(k).unwrap(), cpu.view(k), "{at}: view");
    }
}

#[test]
#[ignore]
fn arena_games_on_large_boards_play_as_on_the_cpu() {
    for size in [18, 20, 30] {
        let Some(games) = records(size) else {
            eprintln!("no Arena records: skipped");
            return;
        };
        let n = games.len();
        let side = size as usize;
        let mut cpu = Batch::new(CATALOG, n, 8).unwrap();
        let mut raised =
            GpuBatch::with_rows(CATALOG, n, 8, side, Outputs::default(), RAISED).unwrap();
        let mut default = GpuBatch::new(CATALOG, n, 8, side).unwrap();
        let configs: Vec<(usize, Config)> = games
            .iter()
            .enumerate()
            .map(|(k, g)| (k, g.0.clone()))
            .collect();
        cpu.reset(&configs).unwrap();
        raised.reset(&configs).unwrap();
        default.reset(&configs).unwrap();
        let longest = games.iter().map(|g| g.1.len()).max().unwrap();
        let mut applied = [
            vec![Applied::Skipped; n],
            vec![Applied::Skipped; n],
            vec![Applied::Skipped; n],
        ];
        // per slot: the decision at which its list first outgrew the default capacity
        let mut outgrew: Vec<Option<usize>> = vec![None; n];
        let (mut max_rows, mut decisions) = (0, 0);
        for s in 0..=longest {
            for (k, first) in outgrew.iter_mut().enumerate() {
                let at = format!("{size}x{size} game {k}, decision {s}");
                let rows = cpu.moves(k).len();
                max_rows = max_rows.max(rows);
                same(&cpu, &mut raised, k, s % 25 == 0, &format!("{at} (raised)"));
                if first.is_none() && rows > DEFAULT_ROWS {
                    *first = Some(s);
                }
                if first.is_some() {
                    assert_eq!(default.status(k), Status::Failed, "{at} (default)");
                    assert!(default.reason(k).contains("legal list is full"), "{at}");
                } else {
                    same(
                        &cpu,
                        &mut default,
                        k,
                        s % 25 == 0,
                        &format!("{at} (default)"),
                    );
                }
            }
            if s == longest {
                break;
            }
            let m: Vec<i32> = (0..n)
                .map(|k| match (cpu.status(k), games[k].1.get(s)) {
                    (Status::Playing, Some(&i)) => i,
                    _ => SKIP,
                })
                .collect();
            decisions += m.iter().filter(|&&i| i != SKIP).count();
            let [a, b, c] = &mut applied;
            cpu.step(&m, a).unwrap();
            raised.step(&m, b).unwrap();
            default.step(&m, c).unwrap();
            assert_eq!(a, b, "{size}x{size} decision {s}: applied (raised)");
            assert!(a
                .iter()
                .all(|x| *x == Applied::Stepped || *x == Applied::Skipped));
        }
        let failed = outgrew.iter().filter(|o| o.is_some()).count();
        eprintln!(
            "{size}x{size}: {n} games, {decisions} decisions, longest list {max_rows} rows; \
             {failed} games outgrew {DEFAULT_ROWS} rows (stopped on the default batch)"
        );
        assert!(max_rows <= RAISED);
    }
}
