//! `wire::decode` on a stored state: a seeded two-seat game on an 11 by 11 board, written by
//! this project's tools, with placeholder account ids. That decoded states are right is
//! checked elsewhere; this pins what the decoder reads from one state and what it refuses.

use engine_fast::wire::{account, decode};

fn state() -> Vec<u8> {
    let hex: String = include_str!("data/state.hex").split_whitespace().collect();
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

#[test]
fn reads_the_stored_state() {
    let decoded = decode(&state()).unwrap();
    let game = &decoded.game;
    assert_eq!((game.width, game.tiles.len()), (11, 121));
    assert_eq!(game.current_turn, 24);
    // two seats and Nature, with the placeholder account ids
    assert_eq!(
        decoded.accounts,
        [(1, [1; 16]), (2, [2; 16]), (255, [0; 16])]
    );
    // the state holds its whole command log, the opening StartMatch first
    assert_eq!(decoded.commands.len(), 235);
    assert_eq!(game.current_command, 235);
    assert_eq!(decoded.commands[0], [20, 0, 1]);
    assert!(decoded.commands.iter().all(|c| c.len() >= 3));
}

#[test]
fn refuses_what_is_not_a_whole_state() {
    let state = state();
    for cut in [0, 3, 40, state.len() / 2, state.len() - 1] {
        assert!(decode(&state[..cut]).is_err(), "cut at {cut}");
    }
    let mut longer = state.clone();
    longer.push(0);
    assert!(decode(&longer).err().unwrap().contains("after the state"));
    let mut other = state.clone();
    other[0] = 99;
    assert!(decode(&other).err().unwrap().contains("rules version"));
    // the header's current player (byte 10) must be one of the three players
    let mut nobody = state;
    nobody[10] = 3;
    assert!(decode(&nobody).err().unwrap().contains("current player"));
}

#[test]
fn reads_an_account_id_in_the_games_byte_order() {
    let id = account(b"00112233-4455-6677-8899-aabbccddeeff").unwrap();
    assert_eq!(
        id,
        [
            0x33, 0x22, 0x11, 0x00, 0x55, 0x44, 0x77, 0x66, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff
        ]
    );
    assert_eq!(account(b"00112233445566778899aabbccddeeff").unwrap(), id);
    assert!(account(b"not an id").is_err());
    assert!(account(b"+0112233445566778899aabbccddeeff").is_err());
}

#[test]
fn reads_queued_scout_move_and_rejects_malformed_xy_list() {
    use engine_fast::action::{Action, Economy};
    use engine_fast::state::Xy;

    // The fixture ends with: u16 triggers (0), u16 commands (235), commands..., u16 actions (0),
    // u8 needs_routes, i32 village_name_seed. Locate the tail right before needs_routes + seed.
    let base = state();
    let decoded = decode(&base).unwrap();
    let cmds_bytes: usize = decoded.commands.iter().map(Vec::len).sum();
    // Tail layout: triggers_count (2) + cmds_count (2) + cmds_bytes + actions_count (2) + needs_routes (1) + seed (4)
    let tail_fixed = 1 + 4;
    let actions_pos = base.len() - tail_fixed - 2;
    let triggers_pos = actions_pos - cmds_bytes - 2 - 2;
    assert_eq!(&base[triggers_pos..triggers_pos + 2], &0u16.to_le_bytes());
    assert_eq!(&base[actions_pos..actions_pos + 2], &0u16.to_le_bytes());

    let splice = |scout_path_bytes: &[u8]| -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&base[..triggers_pos]);
        // 1 pending city level-up trigger (kind 1)
        out.extend_from_slice(&1u16.to_le_bytes());
        out.push(1); // player
        out.extend_from_slice(&1u16.to_le_bytes()); // city level-up trigger
        out.extend_from_slice(&2i32.to_le_bytes()); // x
        out.extend_from_slice(&3i32.to_le_bytes()); // y
        out.push(0); // opponent
        // existing command log unchanged
        out.extend_from_slice(&base[triggers_pos + 2..actions_pos]);
        // 1 queued scout action (kind 30)
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&30u16.to_le_bytes()); // scout walk action
        out.push(1); // player
        out.extend_from_slice(&7u32.to_le_bytes()); // unit
        out.extend_from_slice(&5u32.to_le_bytes()); // remaining
        out.extend_from_slice(&999u32.to_le_bytes()); // seed
        out.extend_from_slice(&2i32.to_le_bytes()); // from.x
        out.extend_from_slice(&3i32.to_le_bytes()); // from.y
        out.extend_from_slice(scout_path_bytes);
        // needs_routes + village_name_seed
        out.extend_from_slice(&base[base.len() - tail_fixed..]);
        out
    };

    let mut path_bytes = Vec::new();
    path_bytes.extend_from_slice(&2i32.to_le_bytes());
    for (x, y) in [(2i32, 3i32), (3, 4)] {
        path_bytes.extend_from_slice(&x.to_le_bytes());
        path_bytes.extend_from_slice(&y.to_le_bytes());
    }
    let loaded = decode(&splice(&path_bytes)).unwrap();
    assert_eq!(loaded.game.actions.len(), 1);
    match &loaded.game.actions[0] {
        Action::Economy(Economy::Scout {
            player,
            unit,
            remaining,
            seed,
            from,
            path,
            behaviour,
        }) => {
            assert_eq!((*player, *unit, *remaining, *seed, *behaviour), (1, 7, 5, 999, 0));
            assert_eq!(*from, Xy { x: 2, y: 3 });
            assert_eq!(&path[..], &[Xy { x: 2, y: 3 }, Xy { x: 3, y: 4 }]);
        }
        other => panic!("expected Economy::Scout, got {other:?}"),
    }

    // Negative and huge coordinate-list lengths must be refused without panicking.
    assert!(decode(&splice(&(-1i32).to_le_bytes())).is_err());
    assert!(decode(&splice(&100_000i32.to_le_bytes())).is_err());
}
