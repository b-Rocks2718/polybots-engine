"""Tests of the installed `engine_fast` package (run: python -m unittest discover -s tests).

They check the package's own surface: shapes and types, the rules for moves by index, a
slot stopping alone, and that results do not depend on the number of workers. The batch
crate's tests check the batch against the single-game path. They play on the rules the
package carries, and also on the game's asset where ENGINE_FAST_RULES names one.
"""

import hashlib
import os
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import engine_fast

RESIGN = 35
HERE = Path(__file__).resolve().parent
# the rules the package carries, as a file
BUNDLED = HERE.parent.parent / "rules" / "rules-124.json"
# the game's own rule asset, where a copy is at hand
ASSET = os.environ.get("ENGINE_FAST_RULES")


def choose(offsets, moves, status, rng):
    """One move per playing slot: a random legal move, never Resign."""
    choice = np.full(len(status), engine_fast.SKIP, dtype=np.int32)
    for slot in np.flatnonzero(status == 1):
        legal = moves[offsets[slot]:offsets[slot + 1]]
        kept = np.flatnonzero(legal[:, 0] != RESIGN)
        choice[slot] = kept[rng.integers(len(kept))]
    return choice


def play(workers, calls, tribes=(7, 7), size=11, games=6, rules=None):
    """Every array the batch hands out over `calls` steps of seeded random play."""
    batch = engine_fast.Batch(games=games, size=size, workers=workers, rules=rules)
    batch.reset(np.arange(games), np.arange(101, 101 + games), list(tribes), action_limit=calls + 1)
    rng = np.random.default_rng(7)
    seen = []
    for _ in range(calls):
        status = batch.status()
        offsets, moves = batch.moves()
        seen.append((status, offsets, moves, *batch.views(), batch.winner()))
        applied = batch.step(choose(offsets, moves, status, rng))
        seen.append((applied,))
    return seen


def assert_same(test, one, other):
    test.assertEqual(len(one), len(other))
    for a, b in zip(one, other):
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


class RulesTest(unittest.TestCase):
    """The rules the package carries, a rule file named by path or by ENGINE_FAST_RULES, and
    the game's own asset play the same games; other files are refused."""

    def setUp(self):
        self.saved = os.environ.pop("ENGINE_FAST_RULES", None)

    def tearDown(self):
        os.environ.pop("ENGINE_FAST_RULES", None)
        if self.saved is not None:
            os.environ["ENGINE_FAST_RULES"] = self.saved

    def test_named_rule_files_play_as_the_bundled_rules(self):
        bundled = play(1, 60, tribes=(7, 3, 12))
        self.assertEqual(engine_fast.Batch(games=1).rules_sha256, engine_fast.RULES_SHA256)
        named = [BUNDLED] + ([ASSET] if ASSET and Path(ASSET).is_file() else [])
        for path in named:
            sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            assert_same(self, bundled, play(1, 60, tribes=(7, 3, 12), rules=str(path)))
            self.assertEqual(engine_fast.Batch(games=1, rules=str(path)).rules_sha256, sha256)
            os.environ["ENGINE_FAST_RULES"] = str(path)
            assert_same(self, bundled, play(1, 60, tribes=(7, 3, 12)))
            self.assertEqual(engine_fast.Batch(games=1).rules_sha256, sha256)
            del os.environ["ENGINE_FAST_RULES"]

    def test_other_rule_files_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            asset_like = Path(folder) / "asset.json"
            asset_like.write_text('{"tribeData": {}}')
            own = Path(folder) / "own.json"
            own.write_text(BUNDLED.read_text(encoding="utf-8").replace('"cost"', '"price"', 1),
                           encoding="utf-8")
            for path, reason in ((asset_like, "neither"), (own, "price"),
                                 (Path(folder) / "missing.json", "missing")):
                with self.assertRaises(ValueError) as e:
                    engine_fast.Batch(games=1, rules=str(path))
                self.assertIn(reason, str(e.exception))
                os.environ["ENGINE_FAST_RULES"] = str(path)
                with self.assertRaises(ValueError):
                    engine_fast.Batch(games=1)
                del os.environ["ENGINE_FAST_RULES"]


class BatchTest(unittest.TestCase):
    def test_shapes_types_and_names(self):
        games, size = 5, 11
        batch = engine_fast.Batch(games=games, size=size, workers=2)
        self.assertEqual((len(batch), batch.size), (games, size))
        self.assertTrue((batch.status() == 0).all())
        batch.reset(np.arange(games), np.arange(1, games + 1), [7, 7])
        status = batch.status()
        self.assertEqual((status.dtype, status.shape), (np.uint8, (games,)))
        self.assertTrue((status == 1).all())
        offsets, moves = batch.moves()
        self.assertEqual((offsets.dtype, offsets.shape), (np.int64, (games + 1,)))
        self.assertEqual(moves.dtype, np.int32)
        self.assertEqual(moves.shape, (offsets[-1], len(engine_fast.MOVE_FIELDS)))
        self.assertTrue((np.diff(offsets) > 0).all())
        for slot in range(games):
            legal = moves[offsets[slot]:offsets[slot + 1], :5]
            # sorted, and the first five fields identify a move
            self.assertTrue((np.lexsort(legal.T[::-1]) == np.arange(len(legal))).all())
            self.assertEqual(len(np.unique(legal, axis=0)), len(legal))
        tiles, scalars, players, tech = batch.views()
        self.assertEqual((tiles.dtype, tiles.shape), (np.int16, (games, len(engine_fast.TILE_PLANES), size * size)))
        self.assertEqual((scalars.dtype, scalars.shape), (np.int32, (games, len(engine_fast.SCALAR_FIELDS))))
        self.assertEqual((players.dtype, players.shape), (np.int64, (games, 4, len(engine_fast.PLAYER_FIELDS))))
        self.assertEqual(tech.dtype, np.int16)
        explored = tiles[:, engine_fast.TILE_PLANES.index("explored")]
        self.assertTrue(((explored == 0) | (explored == 1)).all())
        self.assertTrue((explored.sum(axis=1) > 0).all())
        # the viewer is the first player row
        seat = engine_fast.PLAYER_FIELDS.index("seat")
        self.assertTrue((players[:, 0, seat] == scalars[:, engine_fast.SCALAR_FIELDS.index("viewer")]).all())
        self.assertEqual(engine_fast.STATUS[1], "playing")
        self.assertEqual(engine_fast.RULES, 124)
        self.assertEqual(engine_fast.RULES_SHA256, hashlib.sha256(BUNDLED.read_bytes()).hexdigest())

    def test_results_do_not_depend_on_the_number_of_workers(self):
        for tribes, size in (((7, 7), 11), ((7, 7, 7, 7), 14)):
            one = play(1, 120, tribes, size)
            many = play(4, 120, tribes, size)
            self.assertEqual(len(one), len(many))
            for a, b in zip(one, many):
                for x, y in zip(a, b):
                    np.testing.assert_array_equal(x, y)

    def test_moves_by_index_skip_and_rejection(self):
        batch = engine_fast.Batch(games=3)
        batch.reset(np.array([0, 2]), np.array([5, 5]), [7, 7])
        self.assertEqual(batch.status().tolist(), [1, 0, 1])
        offsets, moves = batch.moves()
        before = [x.copy() for x in batch.views()]
        past = offsets[1] - offsets[0]
        # slot 0: an index past its list; slot 1: empty; slot 2: skipped
        applied = batch.step(np.array([past, 0, engine_fast.SKIP], dtype=np.int32))
        self.assertEqual(applied.tolist(), [2, 2, 0])
        for x, y in zip(before, batch.views()):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(batch.moves()[1], moves)
        # the two slots hold the same game: the same move gives the same next view
        applied = batch.step(np.array([0, engine_fast.SKIP, 0], dtype=np.int32))
        self.assertEqual(applied.tolist(), [1, 0, 1])
        for array in batch.views():
            np.testing.assert_array_equal(array[0], array[2])
            self.assertTrue((array[1] == -1).all())
        with self.assertRaises(ValueError):
            batch.step(np.array([0], dtype=np.int32))
        with self.assertRaises(ValueError):
            batch.reset(np.array([3]), np.array([1]), [7, 7])
        with self.assertRaises(ValueError):
            batch.reason(3)

    def test_a_slot_stops_alone(self):
        batch = engine_fast.Batch(games=2)
        batch.reset(np.array([0]), np.array([1]), [7, 7], action_limit=3)
        # one seat is outside the engine's scope: refused, with the reason
        batch.reset(np.array([1]), np.array([1]), [7])
        self.assertEqual(batch.status().tolist(), [1, 4])
        self.assertIn("scope", batch.reason(1))
        self.assertEqual(batch.reason(0), "")
        rng = np.random.default_rng(1)
        for _ in range(3):
            self.assertEqual(batch.status()[0], 1)
            offsets, moves = batch.moves()
            self.assertEqual(offsets[2] - offsets[1], 0)
            batch.step(choose(offsets, moves, batch.status(), rng))
        # the decision limit
        self.assertEqual(batch.status().tolist(), [3, 4])
        self.assertEqual(batch.winner().tolist(), [0, 0])
        self.assertEqual(batch.moves()[1].shape[0], 0)
        # a stopped slot can be started again
        batch.reset(np.array([1]), np.array([2]), [7, 7, 7])
        self.assertEqual(batch.status().tolist(), [3, 1])

    def test_arguments_of_any_integer_type_and_the_board_side(self):
        batch = engine_fast.Batch(games=4)
        batch.reset([0, 1, 2, 3], np.arange(4, dtype=np.int32), [7, 7])
        # a list, an int64 array and a strided view all work
        self.assertEqual(batch.step([0, -1, -1, -1]).tolist(), [1, 0, 0, 0])
        self.assertEqual(batch.step(np.array([-1, 0, -1, -1])).tolist(), [0, 1, 0, 0])
        wide = np.zeros(8, dtype=np.int32)
        wide[::2] = [-1, -1, 0, 0]
        self.assertEqual(batch.step(wide[::2]).tolist(), [0, 0, 1, 1])
        for size in (5, 7, 9, 10, 31, 50000):
            with self.assertRaises(ValueError):
                engine_fast.Batch(games=1, size=size)
        with self.assertRaises(ValueError):
            batch.reset([0, 0], [1, 2], [7, 7])
        # an empty reset changes nothing
        before_status = batch.status().copy()
        before_moves = batch.moves()[1].copy()
        batch.reset([], [], [7, 7])
        np.testing.assert_array_equal(batch.status(), before_status)
        np.testing.assert_array_equal(batch.moves()[1], before_moves)
        self.assertEqual(engine_fast.KINDS["Resign"], RESIGN)
        self.assertEqual(engine_fast.APPLIED[2], "rejected")

    def test_nano_games_start_and_play(self):
        """Nano (side 8): two to four seats start, views have 64 tiles, play does not depend on workers."""
        for tribes in ((7, 7), (7, 7, 7), (7, 4, 8, 10)):
            batch = engine_fast.Batch(games=3, size=8, workers=2)
            self.assertEqual(batch.size, 8)
            batch.reset(np.arange(3), np.arange(1, 4), list(tribes))
            self.assertEqual(batch.status().tolist(), [1, 1, 1])
            tiles = batch.views()[0]
            self.assertEqual(tiles.shape[2], 64)
            self.assertTrue((tiles[:, engine_fast.TILE_PLANES.index("terrain")] != -1).any())
        one, many = play(1, 120, size=8), play(3, 120, size=8)
        for a, b in zip(one, many):
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)

    def test_an_ended_slot_refused_at_reset_names_no_winner(self):
        batch = engine_fast.Batch(games=1)
        batch.reset([0], [3], [7, 7])
        offsets, moves = batch.moves()
        batch.step([int(np.flatnonzero(moves[:, 0] == RESIGN)[0])])
        self.assertNotEqual(batch.winner()[0], 0)
        batch.reset([0], [3], [7])
        self.assertEqual((batch.status()[0], batch.winner()[0]), (4, 0))

    def test_a_resigned_game_ends_with_its_winner(self):
        batch = engine_fast.Batch(games=1)
        batch.reset(np.array([0]), np.array([3]), [7, 7])
        viewer = batch.views()[1][0, engine_fast.SCALAR_FIELDS.index("viewer")]
        offsets, moves = batch.moves()
        resign = np.flatnonzero(moves[:, 0] == RESIGN)
        self.assertEqual(len(resign), 1)
        batch.step(np.array([resign[0]], dtype=np.int32))
        self.assertEqual(batch.status().tolist(), [2])
        self.assertNotIn(batch.winner()[0], (0, viewer))




HOST_OUTPUTS = {
    "defence": (np.int16, "cells"),
    "max_health": (np.int16, "cells"),
    "movement": (np.int16, "cells"),
    "attack_modifier": (np.int16, "cells"),
    "city_work": (np.int16, "cells"),
    "city_units": (np.int16, "cells"),
    "city_siege": (np.int16, "cells"),
    "border_edges": (np.int16, "cells"),
    "hidden_enemy_nearby": (np.int16, "cells"),
    "city_score": (np.int32, "cells"),
    "income": (np.int32, None),
    "progression": (np.int32, engine_fast.PROGRESSION_LEN),
    "scoreboard": (np.int64, (4, 2)),
}


def host_outputs(batch):
    return {name: getattr(batch, name)() for name in HOST_OUTPUTS}


class OutputsTest(unittest.TestCase):
    """The optional outputs beside `previews` and `other_view`, on both backends. Their values
    are checked against the per-game queries in the batch crate's `tests/outputs.rs`, the GPU's
    against the CPU batch's in the gpu crate's `tests/device_loop.rs`, and for hidden state in
    the lockstep crate's non-interference test."""

    def test_shapes_types_and_their_relation_to_the_view(self):
        games, size = 4, 11
        batch = engine_fast.Batch(games=games + 1, size=size, outputs=tuple(HOST_OUTPUTS))
        batch.reset(np.arange(games), np.arange(1, games + 1), [7, 7, 7])
        rng = np.random.default_rng(3)
        shown = 0
        for _ in range(150):
            status = batch.status()
            out = host_outputs(batch)
            for name, (dtype, width) in HOST_OUTPUTS.items():
                if width is None:
                    shape = (games + 1,)
                elif width == "cells":
                    shape = (games + 1, size * size)
                elif isinstance(width, tuple):
                    shape = (games + 1, *width)
                else:
                    shape = (games + 1, width)
                self.assertEqual((out[name].dtype, out[name].shape), (dtype, shape), name)
                # slots not playing (the last one is never started) have none
                self.assertTrue((out[name][status != 1] == -1).all(), name)
            self.assertTrue((out["income"][status == 1] >= 0).all())
            tiles, scalars, _, _ = batch.views()
            owner = tiles[:, engine_fast.TILE_PLANES.index("unit_owner")]
            panel = out["max_health"] >= 0
            # a unit's panel shows only where the view shows the unit (a carrier's maximum
            # health is its passenger's, so it is not compared with the carrier's health)
            self.assertTrue((owner[panel] > 0).all())
            for name in ("defence", "movement", "attack_modifier"):
                self.assertTrue(((out[name] >= 0) == panel).all(), name)
            viewer = scalars[:, engine_fast.SCALAR_FIELDS.index("viewer")][:, None]
            self.assertTrue(((out["hidden_enemy_nearby"] >= 0) == (panel & (owner == viewer))).all())
            self.assertTrue(np.isin(out["hidden_enemy_nearby"], (-1, 0, 1)).all())
            explored = tiles[:, engine_fast.TILE_PLANES.index("explored")] == 1
            city = tiles[:, engine_fast.TILE_PLANES.index("improvement")] == 1
            self.assertTrue(((out["city_score"] >= 0) == (explored & city)).all())
            self.assertTrue(((out["border_edges"] >= 0) == explored).all())
            # scoreboard lists viewer first, then all other non-Nature seats in ascending order
            sb = out["scoreboard"]
            for g in range(games + 1):
                if status[g] != 1:
                    continue
                v_seat = int(scalars[g, engine_fast.SCALAR_FIELDS.index("viewer")])
                seats = sb[g, :, 0].tolist()
                self.assertEqual(seats[0], v_seat)
                expected_others = sorted(s for s in (1, 2, 3) if s != v_seat)
                self.assertEqual(seats[1:3], expected_others)
                self.assertEqual(seats[3], -1)
                self.assertEqual(int(sb[g, 3, 1]), -1)
                self.assertTrue((sb[g, :3, 1] >= 0).all())
            shown += int(panel.sum())
            offsets, moves = batch.moves()
            batch.step(choose(offsets, moves, status, rng))
        self.assertGreater(shown, 0)

    def test_the_progression_layout(self):
        self.assertEqual(sum(rows * len(fields) for _, rows, fields in engine_fast.PROGRESSION), engine_fast.PROGRESSION_LEN)
        self.assertEqual([b[0] for b in engine_fast.PROGRESSION],
                         ["units_lost", "start_tile", "revealed_resources", "monuments", "tasks", "lighthouses", "embassy"])
        batch = engine_fast.Batch(games=1, size=11, outputs=("progression",))
        batch.reset(np.arange(1), np.arange(1, 2), [7, 7])
        row = batch.progression()[0]
        _, scalars, players, _ = batch.views()
        self.assertEqual(row[0], 0)  # no unit lost yet
        # a task row is -1 throughout past the list's end, else a kind and a completed mark
        for kind, completed, _ in row[11:41].reshape(10, 3):
            self.assertTrue(kind == completed == -1 or (kind >= 0 and completed in (0, 1)))
        # the embassy rows follow the player rows
        embassy = row[-8:].reshape(4, 2)
        self.assertTrue(((embassy[:, 0] >= 0) == (players[0, :, 0] >= 0)).all())

    def test_scoreboard_unmet_turn0_and_zero_overhead_when_omitted(self):
        self.assertEqual(list(engine_fast.SCOREBOARD_FIELDS), ["seat", "score"])
        self.assertIn("scoreboard", engine_fast.OUTPUTS)
        # 2p, 3p, and 4p Turn 0: view.players keeps unmet players absent while scoreboard lists
        # every non-Nature seat viewer-first then ascending by seat, with -1 in unused rows.
        for tribes in ([7, 4], [7, 4, 16], [7, 4, 16, 17]):
            n_seats = len(tribes)
            with_sb = engine_fast.Batch(games=2, size=11, outputs=("scoreboard",))
            without_sb = engine_fast.Batch(games=2, size=11)
            for b in (with_sb, without_sb):
                b.reset(np.array([0]), np.array([42]), tribes)
            t1, sc1, pl1, te1 = with_sb.views()
            t0, sc0, pl0, te0 = without_sb.views()
            for a, b in ((t1, t0), (sc1, sc0), (pl1, pl0), (te1, te0)):
                self.assertTrue(np.array_equal(a, b))
            # Unmet opponents stay absent from view.players on Turn 0
            self.assertEqual(pl1[0, 0, 0], 1)
            self.assertTrue((pl1[0, 1:, :] == -1).all())
            sb = with_sb.scoreboard()
            self.assertEqual((sb.dtype, sb.shape), (np.int64, (2, 4, 2)))
            self.assertEqual(sb[0, :n_seats, 0].tolist(), list(range(1, n_seats + 1)))
            self.assertTrue((sb[0, :n_seats, 1] > 0).all())
            self.assertEqual(int(sb[0, 0, 1]), int(pl1[0, 0, engine_fast.PLAYER_FIELDS.index("score")]))
            if n_seats < 4:
                self.assertTrue((sb[0, n_seats:, :] == -1).all())
            # Empty slot 1 stays -1 throughout
            self.assertTrue((sb[1] == -1).all())
            with self.assertRaisesRegex(ValueError, "scoreboard"):
                without_sb.scoreboard()

    def test_an_output_not_asked_for_is_refused(self):
        batch = engine_fast.Batch(games=1, size=11, outputs=("income",))
        batch.reset(np.arange(1), np.arange(1, 2), [7, 7])
        self.assertEqual(batch.income().shape, (1,))
        for name in HOST_OUTPUTS:
            if name != "income":
                with self.assertRaisesRegex(ValueError, name):
                    getattr(batch, name)()
        with self.assertRaisesRegex(ValueError, "unknown output"):
            engine_fast.Batch(games=1, outputs=("health",))

    def test_the_gpu_backend_hands_out_the_cpu_batchs(self):
        games, size = 6, 11
        try:
            gpu = engine_fast.Batch(games=games, size=size, backend="gpu", outputs=engine_fast.OUTPUTS)
        except ValueError as e:
            self.skipTest(str(e))
        cpu = engine_fast.Batch(games=games, size=size, outputs=engine_fast.OUTPUTS)
        for b in (cpu, gpu):
            b.reset(np.arange(games), np.arange(11, 11 + games), [7, 2, 4])
        arrays = gpu.device_arrays()
        cells = size * size
        for name, (_, width) in HOST_OUTPUTS.items():
            if width is None:
                shape = (games,)
            elif width == "cells":
                shape = (games, cells)
            elif isinstance(width, tuple):
                shape = (games, *width)
            else:
                shape = (games, width)
            self.assertEqual(tuple(arrays[name].shape), shape, name)
        rng = np.random.default_rng(5)
        for call in range(80):
            want, got = host_outputs(cpu), host_outputs(gpu)
            for name in HOST_OUTPUTS:
                self.assertTrue(np.array_equal(want[name], got[name]), f"call {call}: {name}")
            status = cpu.status()
            offsets, moves = cpu.moves()
            m = choose(offsets, moves, status, rng)
            cpu.step(m)
            gpu.step(m)

    def test_gpu_reset_avoids_host_readback_and_syncs_on_demand(self):
        games, size = 4, 11
        try:
            gpu = engine_fast.Batch(games=games, size=size, backend="gpu", outputs=("scoreboard",))
        except ValueError as e:
            self.skipTest(str(e))
        cpu = engine_fast.Batch(games=games, size=size, outputs=("scoreboard",))
        t0 = gpu.traffic()
        gpu.reset([], [], [7, 7])
        self.assertEqual(gpu.traffic(), t0)
        # Resetting valid slots + a host-refused slot copies zero bytes back to the host.
        for b in (cpu, gpu):
            b.reset([0, 1, 2], [31, 32, 33], [7, 4])
            b.reset([3], [34], [7])  # 1-seat config refused on host
        _, d2h = gpu.traffic()
        self.assertEqual(d2h, 0)
        # First host read is `views()` (while stale): transparently syncs and matches CPU.
        for a, b in zip(gpu.views(), cpu.views()):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(gpu.status(), cpu.status())
        self.assertEqual(int(gpu.status()[3]), 4)
        self.assertEqual(gpu.reason(3), cpu.reason(3))
        self.assertIn("scope", gpu.reason(3))
        np.testing.assert_array_equal(gpu.scoreboard(), cpu.scoreboard())
        np.testing.assert_array_equal(gpu.moves()[1], cpu.moves()[1])
        # Mid-loop reset copies zero bytes to host, and `step()` as first host call syncs cleanly.
        _, d2h_before = gpu.traffic()
        for b in (cpu, gpu):
            b.reset([1, 3], [41, 42], [7, 4])
        _, d2h_after = gpu.traffic()
        self.assertEqual(d2h_after - d2h_before, 0)
        choice = np.array([0, 0, engine_fast.SKIP, 0], dtype=np.int32)
        np.testing.assert_array_equal(gpu.step(choice), cpu.step(choice))
        np.testing.assert_array_equal(gpu.status(), cpu.status())
        np.testing.assert_array_equal(gpu.scoreboard(), cpu.scoreboard())


class OtherView(unittest.TestCase):
    """The other seat's view (`outputs=("other_view",)`), a privileged critic's input: laid out
    as `views`, it is the view of the seat the turn passes to next (in a 2-seat game the other
    player), -1 in slots not playing, and every other array is the same with and without it.
    Its values are checked against the view function in the batch crate's
    `tests/other_view.rs`."""

    def test_layout_seat_and_every_other_array_unchanged(self):
        games, size = 5, 8
        made = [engine_fast.Batch(games=games + 1, size=size, workers=2, outputs=o) for o in (("other_view",), ())]
        for batch in made:
            batch.reset(np.arange(games), np.arange(21, 21 + games), [7, 7])
        with_it, without = made
        viewer = engine_fast.SCALAR_FIELDS.index("viewer")
        rng = np.random.default_rng(5)
        for _ in range(200):
            status = with_it.status()
            offsets, moves = with_it.moves()
            arrays = [status, offsets, moves, *with_it.views(), with_it.winner()]
            others = [without.status(), *without.moves(), *without.views(), without.winner()]
            for a, b in zip(arrays, others):
                np.testing.assert_array_equal(a, b)
            other = with_it.other_views()
            for a, b in zip(other, arrays[3:7]):
                self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
            playing = status == 1
            self.assertTrue(all((a[~playing] == -1).all() for a in other))
            # two seats, ids 1 and 2: the other seat is the player not to move
            mover = arrays[4][:, viewer]
            self.assertTrue((other[1][playing, viewer] == 3 - mover[playing]).all())
            choice = choose(offsets, moves, status, rng)
            np.testing.assert_array_equal(with_it.step(choice), without.step(choice))
        with self.assertRaisesRegex(ValueError, "other_view"):
            without.other_views()


class TableTest(unittest.TestCase):
    """The fixed action table from Python: the mask is the legal list's rows encoded, decode
    inverts encode, and stepping by slot plays as stepping by index. The table itself is
    checked in the batch crate (`src/table.rs`, `tests/table.rs`)."""

    def test_masks_rows_and_frames_agree_with_the_list(self):
        games, size = 3, 11
        batch = engine_fast.Batch(games=games + 1, size=size)
        batch.reset(np.arange(games), np.arange(1, games + 1), [7, 3, 16])
        words = -(-engine_fast.table_slots(size) // 32)
        self.assertEqual(engine_fast.table_blocks(size)[-1], engine_fast.table_slots(size))
        rng = np.random.default_rng(5)
        for _ in range(60):
            status = batch.status()
            offsets, moves = batch.moves()
            masks, rows, frames = batch.masks(), batch.table_rows(), batch.table_frames()
            self.assertEqual((masks.dtype, masks.shape), (np.uint32, (games + 1, words)))
            self.assertEqual(len(rows), len(moves))
            self.assertTrue((masks[games] == 0).all() and (frames[games] == -1).all())
            for g in np.flatnonzero(status == 1):
                side, mover, seats = frames[g]
                legal = moves[offsets[g]:offsets[g + 1]]
                slots = engine_fast.table_encode(legal, side, mover, seats)
                self.assertTrue((slots == rows[offsets[g]:offsets[g + 1]]).all())
                bits = np.unpackbits(masks[g].view(np.uint8), bitorder="little")
                self.assertEqual(set(np.flatnonzero(bits)), set(slots.tolist()))
                back = engine_fast.table_decode(slots, side, mover, seats)
                self.assertTrue((back == legal[:, :5]).all())
            batch.step(choose(offsets, moves, status, rng))
        self.assertTrue((engine_fast.table_decode([-1, 10**9], 11, 1, 2) == -1).all())
        with self.assertRaises(ValueError):
            engine_fast.table_encode(np.array([[6, 3, 3, -1, -1]], dtype=np.int32), 11, 1, 2)
        self.assertIn("action-table v1", engine_fast.TABLE_SCHEMA)

    def test_stepping_by_slot_equals_stepping_by_index(self):
        def batch():
            b = engine_fast.Batch(games=3, size=11)
            b.reset(np.arange(3), np.arange(11, 14), [7, 2])
            return b
        by_index, by_slot = batch(), batch()
        rng = np.random.default_rng(9)
        for _ in range(80):
            status = by_index.status()
            offsets, moves = by_index.moves()
            choice = choose(offsets, moves, status, rng)
            rows = by_index.table_rows()
            slots = np.full(3, engine_fast.SKIP, dtype=np.int64)
            for g in np.flatnonzero(choice != engine_fast.SKIP):
                slots[g] = rows[offsets[g] + choice[g]]
            self.assertTrue((by_index.step(choice) == by_slot.step_table(slots)).all())
            for a, b in zip(by_index.views(), by_slot.views()):
                self.assertTrue((a == b).all())
            self.assertTrue((by_slot.moves()[1] == by_index.moves()[1]).all())


class Load(unittest.TestCase):
    """A multiplayer state in a slot: the engine's stored state (a seeded two-seat game, 11 by
    11, placeholder account ids), with the rules version the backend puts in front."""

    VERSION = struct.pack("<i", 124)
    ACCOUNTS = {1: "01010101-0101-0101-0101-010101010101", 2: "02020202020202020202020202020202"}

    def setUp(self):
        stored = Path(__file__).resolve().parents[2] / "tests" / "data" / "state.hex"
        self.state = self.VERSION + bytes.fromhex(stored.read_text())

    def test_the_slot_plays_for_the_account_to_move_only(self):
        batch = engine_fast.Batch(games=1, size=11)
        statuses = []
        for seat, account in self.ACCOUNTS.items():
            self.assertEqual(batch.load(0, self.state, account), (seat, 235))
            statuses.append(int(batch.status()[0]))
            offsets, moves = batch.moves()
            if statuses[-1] == 1:
                self.assertGreater(len(moves), 1)
                for index in range(len(moves)):
                    command = batch.command(0, index)
                    self.assertEqual(command[:4], self.VERSION)
                    self.assertEqual((command[4], command[6]), (moves[index, 0], seat))
                with self.assertRaises(ValueError):
                    batch.command(0, len(moves))
            else:
                self.assertEqual(len(moves), 0)
                with self.assertRaises(ValueError):
                    batch.command(0, 0)
        self.assertEqual(sorted(statuses), [0, 1])

    def test_what_is_refused(self):
        batch = engine_fast.Batch(games=1, size=11)
        refused = [
            (struct.pack("<i", 123) + self.state[4:], self.ACCOUNTS[1]),  # another version in front
            (self.state[:200], self.ACCOUNTS[1]),  # not a whole state
            (self.state, "09090909-0909-0909-0909-090909090909"),  # an account with no seat
            (self.state, "not an account id"),
        ]
        for state, account in refused:
            with self.assertRaises(ValueError):
                batch.load(0, state, account)
        with self.assertRaises(ValueError):  # a batch of another board size
            engine_fast.Batch(games=1, size=14).load(0, self.state, self.ACCOUNTS[1])
        self.assertEqual(int(batch.status()[0]), 0)


if __name__ == "__main__":
    unittest.main()
