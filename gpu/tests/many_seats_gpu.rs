//! Five and six seats, and team games, on the GPU batch against the CPU's: the views, the
//! lists, the player rows and who has won.
#![cfg(feature = "cuda")]

#[path = "../../tests/common/mod.rs"]
mod common;

use common::*;
use engine_fast::reset::{reset_match, Config, Match};
use engine_fast::state::Game;
use engine_fast::tables::Tables;
use engine_fast_batch::outputs::progression_len;
use engine_fast_batch::{Applied, Batch, Status, SKIP};
use engine_fast_gpu::batch::GpuBatch;
use engine_fast_gpu::device::Outputs;
use engine_fast_gpu::menu::DEFAULT_ROWS;

const CATALOG: &str = include_str!("../../rules/rules-124.json");
const RESIGN: i32 = 35;

fn game(seats: usize, size: i32, seed: i32, teams: Option<&[i32]>) -> Match {
    Match {
        config: Config {
            rules: 124,
            seed,
            size,
            map: 2,
            mode: 4,
            tribes: [2, 9, 6, 16, 7, 4][..seats].to_vec(),
            action_limit: 1_000,
        },
        teams: teams.map(<[i32]>::to_vec),
    }
}

fn batches(slots: usize, side: usize, max_seats: usize) -> (Batch, GpuBatch) {
    let cpu = Batch::with_seats(CATALOG, slots, 2, max_seats).unwrap();
    let outputs = Outputs::named(&["progression", "scoreboard", "other_view"]).unwrap();
    let gpu = GpuBatch::with_seats(CATALOG, slots, 2, side, outputs, DEFAULT_ROWS, max_seats);
    (cpu, gpu.unwrap())
}

fn compare(cpu: &Batch, gpu: &mut GpuBatch, at: &str) {
    gpu.sync().unwrap();
    for k in 0..cpu.len() {
        let at = format!("{at}, slot {k}");
        assert_eq!(gpu.status(k), cpu.status(k), "{at}: {}", gpu.reason(k));
        assert_eq!(gpu.reason(k), cpu.reason(k), "{at}: reason");
        assert_eq!(gpu.winner(k), cpu.winner(k), "{at}: winner");
        assert_eq!(gpu.moves(k), cpu.moves(k), "{at}: rows");
        assert_eq!(gpu.view(k).unwrap(), cpu.view(k), "{at}: view");
        let other = cpu.other_view(k).unwrap();
        assert_eq!(
            gpu.other_view(k).unwrap(),
            other.as_ref(),
            "{at}: other view"
        );
        assert_eq!(
            gpu.progression(k).unwrap(),
            cpu.progression(k).unwrap(),
            "{at}"
        );
        assert_eq!(
            gpu.scoreboard(k).unwrap(),
            cpu.scoreboard(k).unwrap(),
            "{at}"
        );
        assert_eq!(gpu.team_ids(k).unwrap(), cpu.team_ids(k), "{at}: teams");
        assert_eq!(gpu.winning_team(k).unwrap(), cpu.winning_team(k), "{at}");
        assert_eq!(gpu.winning_seats(k).unwrap(), cpu.winning_seats(k), "{at}");
    }
}

/// Two to six seats on teams and not, side by side in one batch, for 300 random decisions.
#[test]
fn every_seat_count_plays_as_on_the_cpu() {
    let games = [
        (0, game(2, 16, 1, None)),
        (1, game(4, 16, 2, Some(&[0, 0, 1, 1]))),
        (2, game(5, 16, 3, None)),
        (3, game(6, 16, 4, None)),
        (4, game(6, 16, 5, Some(&[0, 0, 1, 1, 2, 2]))),
        // refused alike
        (5, game(4, 16, 6, Some(&[1, 1, 1, 1]))),
    ];
    let (mut cpu, mut gpu) = batches(6, 16, 6);
    cpu.reset(&games).unwrap();
    gpu.reset(&games).unwrap();
    assert_eq!(cpu.status(5), Status::Refused);
    compare(&cpu, &mut gpu, "after the reset");
    let x = gpu.exports().unwrap();
    assert_eq!(x.seats, 6);
    // the exported player rows: six of (seat, tribe, relation, score) a slot
    let mut rows = vec![0i64; 6 * 6 * 4];
    engine_fast_gpu::device::peek(x.players, &mut rows).unwrap();
    for (k, slot) in rows.chunks(24).enumerate() {
        let mover = cpu.view(k).map_or(-1, |v| i64::from(v.viewer));
        assert_eq!(slot[0], mover, "slot {k}");
    }
    let mut random = 5u64;
    for decision in 0..300 {
        let moves: Vec<i32> = (0..6)
            .map(|k| {
                random = random
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                match cpu.moves(k).len() {
                    0 => SKIP,
                    n => {
                        let pick = (random >> 33) as usize % n;
                        let pick = if cpu.moves(k)[pick][0] == RESIGN {
                            0
                        } else {
                            pick
                        };
                        pick as i32
                    }
                }
            })
            .collect();
        cpu.step(&moves, &mut [Applied::Skipped; 6]).unwrap();
        gpu.step(&moves, &mut [Applied::Skipped; 6]).unwrap();
        compare(&cpu, &mut gpu, &format!("decision {decision}"));
    }
    assert_eq!(
        gpu.progression(3).unwrap().unwrap().len(),
        progression_len(6)
    );
}

/// The largest game: six seats on 30 x 30.
#[test]
fn six_seats_on_the_largest_board() {
    let (mut cpu, mut gpu) = batches(1, 30, 6);
    let games = [(0, game(6, 30, 8, Some(&[0, 1, 2, 0, 1, 2])))];
    cpu.reset(&games).unwrap();
    gpu.reset(&games).unwrap();
    for decision in 0..60 {
        compare(&cpu, &mut gpu, &format!("decision {decision}"));
        let pick = [(decision * 7) % cpu.moves(0).len() as i32];
        cpu.step(&pick, &mut [Applied::Skipped]).unwrap();
        gpu.step(&pick, &mut [Applied::Skipped]).unwrap();
    }
}

/// Load `g`, whose mover stands ready to capture, into both and play the capture and EndMatch.
fn finish(g: Game, at: &str) -> (Batch, GpuBatch) {
    let (mut cpu, mut gpu) = batches(1, 16, 6);
    cpu.load_game(0, g.clone()).unwrap();
    gpu.load_game(0, g).unwrap();
    for kind in [7, 22] {
        compare(&cpu, &mut gpu, at);
        let pick = cpu.moves(0).iter().position(|m| m[0] == kind).unwrap();
        cpu.step(&[pick as i32], &mut [Applied::Skipped]).unwrap();
        gpu.step(&[pick as i32], &mut [Applied::Skipped]).unwrap();
    }
    compare(&cpu, &mut gpu, at);
    assert_eq!(gpu.status(0), Status::Ended, "{at}");
    (cpu, gpu)
}

/// The last captures of three games end them on the GPU as on the CPU: one seat eliminating the
/// other five (the ranking of five eliminated seats), a team with two of its seats left, and a
/// team holding every capital between its seats.
#[test]
fn victories_are_told_as_on_the_cpu() {
    let t = Tables::compile(CATALOG).unwrap();
    let start = |m: Match| reset_match(&m, CATALOG, &t).unwrap();

    let mut g = start(game(6, 16, 4, None));
    for victim in 2..=5 {
        take_capital(&mut g, &t, 1, victim);
    }
    turn_of(&mut g, &t, 1);
    let at = capital(&g, 6);
    poise(&mut g, 1, at);
    let (_, mut gpu) = finish(g, "five eliminated");
    assert_eq!(gpu.winner(0), 1);
    assert_eq!(gpu.winning_seats(0).unwrap(), [1]);

    let mut g = start(game(6, 16, 4, Some(&[0, 0, 1, 1, 2, 2])));
    for (actor, victim) in [(1, 3), (2, 4), (1, 5)] {
        take_capital(&mut g, &t, actor, victim);
    }
    turn_of(&mut g, &t, 2);
    let at = capital(&g, 6);
    poise(&mut g, 2, at);
    let (_, mut gpu) = finish(g, "one team left");
    assert_eq!(gpu.winning_team(0).unwrap(), Some(0));
    assert_eq!(gpu.winning_seats(0).unwrap(), [1, 2]);

    let mut g = start(game(4, 16, 4, Some(&[0, 0, 1, 1])));
    for id in [3, 4] {
        second_city(&mut g, id);
    }
    take_capital(&mut g, &t, 1, 3);
    turn_of(&mut g, &t, 2);
    let at = capital(&g, 4);
    poise(&mut g, 2, at);
    let (cpu, mut gpu) = finish(g, "every capital");
    assert!(cpu.game(0).unwrap().player(3).unwrap().cities > 0);
    assert_eq!(gpu.winning_seats(0).unwrap(), [1, 2]);
}

/// The device loop's queue takes team games and refuses, in its slot, one with more seats
/// than the batch has room for.
#[test]
fn queued_games_keep_their_teams() {
    let (_, mut gpu) = batches(3, 16, 5);
    let teams = [0, 1, 0, 1, 0];
    gpu.queue(vec![
        game(5, 16, 1, Some(&teams)),
        game(6, 16, 2, None),
        game(3, 16, 3, None),
    ])
    .unwrap();
    assert_eq!(gpu.restart_finished(true).unwrap(), [0, 1, 2]);
    assert_eq!(gpu.team_ids(0).unwrap(), [0, 1, 0, 1, 0]);
    assert_eq!(gpu.team_ids(1).unwrap(), Vec::<u8>::new());
    assert_eq!(gpu.team_ids(2).unwrap(), [0, 1, 2]);
    gpu.sync().unwrap();
    assert_eq!(gpu.status(1), Status::Refused);
    let why = "a game of 6 seats in a batch with room for 5 (max_seats)";
    assert_eq!(gpu.reason(1), why);
}
