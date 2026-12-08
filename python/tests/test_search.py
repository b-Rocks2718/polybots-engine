"""The search calls of `engine_fast.Batch`: `copy_slots` / `clone_slot`, `snapshot` /
`restore`, `export_state` / `load_state`, `load_view` and `max_moves`, on the cpu backend and, in a package
built with the `cuda` feature and a GPU at hand, on the gpu backend against the cpu's.

A copied, restored or loaded slot must hand out exactly the arrays of the slot it came from,
and play on in step with it under the same moves; changing a copy never changes its source.
Small batches only: the GPU may be shared.
"""

import json
import unittest

import numpy as np

import engine_fast

RESIGN = 35


def gpu_available():
    try:
        engine_fast.Batch(games=1, size=11, backend="gpu")
        return True
    except ValueError:
        return False


GPU = gpu_available()
BACKENDS = ["cpu"] + (["gpu"] if GPU else [])


def choose(batch, rng, same=None):
    """A random legal move per playing slot, never Resign; slots in `same` copy slot same[0]'s
    choice (they hold the same game)."""
    status = batch.status()
    offsets, moves = batch.moves()
    choice = np.full(len(status), engine_fast.SKIP, dtype=np.int32)
    for slot in np.flatnonzero(status == 1):
        legal = moves[offsets[slot]:offsets[slot + 1]]
        kept = np.flatnonzero(legal[:, 0] != RESIGN)
        choice[slot] = kept[rng.integers(len(kept))]
    if same is not None:
        choice[same] = choice[same[0]]
    return choice


def arrays(batch):
    """Every array the batch hands out, per slot."""
    offsets, moves = batch.moves()
    tiles, scalars, players, tech = batch.views()
    return batch.status(), batch.winner(), offsets, moves, tiles, scalars, players, tech


def slot_arrays(batch, k):
    status, winner, offsets, moves, tiles, scalars, players, tech = arrays(batch)
    return (status[k], winner[k], moves[offsets[k]:offsets[k + 1]], tiles[k], scalars[k], players[k], tech[k])


def assert_slots_equal(test, a, i, b, j, at=""):
    for x, y in zip(slot_arrays(a, i), slot_arrays(b, j)):
        np.testing.assert_array_equal(x, y, err_msg=at)


def started(backend, games=8, size=11, steps=20, seed=3, max_moves=None):
    batch = engine_fast.Batch(games=games, size=size, workers=2, backend=backend, max_moves=max_moves)
    batch.reset(np.arange(games), 900 + np.arange(games), [7, 3], map=3, action_limit=500)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        batch.step(choose(batch, rng))
    return batch


class SearchTest(unittest.TestCase):
    def test_a_clone_plays_as_its_root_and_never_changes_it(self):
        for backend in BACKENDS:
            batch = started(backend)
            fan = np.arange(1, 8)
            batch.clone_slot(0, fan)
            for k in fan:
                assert_slots_equal(self, batch, 0, batch, k, f"{backend} copy {k}")
            rng = np.random.default_rng(1)
            same = np.arange(8)
            for step in range(60):
                batch.step(choose(batch, rng, same=same))
                for k in fan:
                    assert_slots_equal(self, batch, 0, batch, k, f"{backend} step {step} copy {k}")
            # a copy stepped alone leaves the root as it was
            root = batch.export_state(0)
            batch.clone_slot(0, [3])
            for _ in range(20):
                c = choose(batch, rng)
                c[np.arange(8) != 3] = engine_fast.SKIP
                batch.step(c)
            self.assertEqual(batch.export_state(0), root)
            with self.assertRaises(ValueError):
                batch.copy_slots([1, 1], [2, 3])
            with self.assertRaises(ValueError):
                batch.clone_slot(8, [1])

    def test_copies_read_sources_as_they_were(self):
        for backend in BACKENDS:
            ref = started(backend)
            batch = started(backend)
            batch.copy_slots([0, 1, 2, 3, 4], [1, 0, 3, 4, 2])
            for d, s in [(0, 1), (1, 0), (2, 3), (3, 4), (4, 2), (5, 5)]:
                assert_slots_equal(self, batch, d, ref, s, f"{backend} {d} from {s}")

    def test_a_restored_snapshot_replays_exactly(self):
        for backend in BACKENDS:
            batch = started(backend)
            snap = batch.snapshot(np.arange(8))
            self.assertEqual(len(snap), 8)
            before = arrays(batch)
            rng = np.random.default_rng(2)
            taken, seen = [], []
            for _ in range(40):
                c = choose(batch, rng)
                batch.step(c)
                taken.append(c)
                seen.append(arrays(batch))
            for _ in range(2):
                batch.restore(snap)
                for x, y in zip(arrays(batch), before):
                    np.testing.assert_array_equal(x, y)
                for c, want in zip(taken, seen):
                    batch.step(c)
                    for x, y in zip(arrays(batch), want):
                        np.testing.assert_array_equal(x, y)
            # one saved slot into several slots
            one = batch.snapshot([2])
            batch.restore(one, slots=[4, 5, 6], which=[0, 0, 0])
            for k in (4, 5, 6):
                assert_slots_equal(self, batch, 2, batch, k)
            with self.assertRaises(ValueError):  # another batch's snapshot
                started(backend).restore(snap)
            with self.assertRaises(ValueError):  # a slot named twice
                batch.restore(one, slots=[4, 4], which=[0, 0])

    def test_an_exported_state_loads_and_plays_in_step(self):
        for backend in BACKENDS:
            src = started("cpu", steps=30)
            batch = engine_fast.Batch(games=8, size=11, workers=2, backend=backend)
            for k in range(8):
                state = src.export_state(k)
                self.assertIsInstance(json.loads(state), dict)
                batch.load_state(k, state if k % 2 else state.encode())
            rng = np.random.default_rng(4)
            for step in range(60):
                for x, y in zip(arrays(batch), arrays(src)):
                    np.testing.assert_array_equal(x, y, err_msg=f"{backend} step {step}")
                c = choose(src, rng)
                np.testing.assert_array_equal(src.step(c), batch.step(c))
            with self.assertRaises(ValueError):  # another board size
                engine_fast.Batch(games=1, size=14, backend=backend).load_state(0, src.export_state(0))
            with self.assertRaises(ValueError):
                batch.load_state(0, "{}")
            self.assertIsNone(engine_fast.Batch(games=1).export_state(0))

    def test_a_shadow_of_a_seats_view_shows_that_view(self):
        for backend in BACKENDS:
            batch = started(backend, games=8, steps=40)
            playing = np.flatnonzero(batch.status() == 1)[:4]
            for k, src in enumerate(playing):
                batch.load_view(4 + k, int(src), fill={"seed": 5, "stars": {}, "dead": []})
            status, _, offsets, moves, tiles, scalars, players, tech = arrays(batch)
            exact = 0
            for k, src in enumerate(playing):
                self.assertEqual(status[4 + k], 1)
                for a in (tiles, players, tech):
                    np.testing.assert_array_equal(a[4 + k], a[src], err_msg=f"{backend} {src}")
                exact += np.array_equal(moves[offsets[4 + k]:offsets[5 + k]], moves[offsets[src]:offsets[src + 1]])
            self.assertGreaterEqual(exact, len(playing) - 1)
            n = 11 * 11
            for bad in ({"colour": 1}, {"tiles": np.zeros((n - 1, 9))}, {"units": [[n, 1, 1, 0, 0, 0]]},
                        {"units": [[0, 1, 1]]}):
                with self.assertRaises((ValueError, TypeError)):
                    batch.load_view(7, int(playing[0]), fill=bad)
            with self.assertRaises(ValueError):  # an empty source
                engine_fast.Batch(games=2, backend=backend).load_view(0, 1)

    def test_max_moves(self):
        self.assertIsNone(engine_fast.Batch(games=1).max_moves)
        for bad in (0, 32, 100, 3000, 32768):
            with self.assertRaises(ValueError):
                engine_fast.Batch(games=1, max_moves=bad)
        if GPU:
            self.assertEqual(engine_fast.Batch(games=1, backend="gpu").max_moves, 2048)
            big = engine_fast.Batch(games=4, size=20, backend="gpu", max_moves=4096)
            self.assertEqual(big.max_moves, 4096)
            self.assertEqual(big.device_arrays()["moves"].__cuda_array_interface__["shape"][1], 4096)


@unittest.skipUnless(GPU, "needs the gpu backend")
class GpuAgainstCpuTest(unittest.TestCase):
    def test_copies_restores_and_loads_on_the_gpu_equal_the_cpus(self):
        cpu, gpu = started("cpu", games=16, size=16), started("gpu", games=16, size=16)
        for b in (cpu, gpu):
            b.clone_slot(0, np.arange(8, 16))
            b.copy_slots([1, 2], [2, 1])
        snaps = [b.snapshot(np.arange(4)) for b in (cpu, gpu)]
        rng = np.random.default_rng(9)
        for step in range(80):
            for x, y in zip(arrays(cpu), arrays(gpu)):
                np.testing.assert_array_equal(x, y, err_msg=f"step {step}")
            c = choose(cpu, rng)
            np.testing.assert_array_equal(cpu.step(c), gpu.step(c))
            if step == 40:
                for b, s in zip((cpu, gpu), snaps):
                    b.restore(s, slots=[4, 5, 6, 7])
                state = cpu.export_state(3)
                src = int(np.flatnonzero(cpu.status() == 1)[0])
                for b in (cpu, gpu):
                    b.load_state(9, state)
                    b.load_view(10, src, fill={"seed": 2})


if __name__ == "__main__":
    unittest.main()
