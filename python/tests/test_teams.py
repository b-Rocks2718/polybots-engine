"""Games of five and six seats (`max_seats`) and team games (`team_ids`, `winning_team`,
`winning_seats`) through the package, on the cpu backend and, where there is one, on the gpu's.
"""

import json
import unittest

import numpy as np

import engine_fast

CAPTURE, END_TURN, END_MATCH, RESIGN = 7, 15, 22, 35
TRIBES = [2, 9, 6, 16, 7, 4]


def gpu_available():
    try:
        engine_fast.Batch(games=1, size=11, backend="gpu")
        return True
    except ValueError:
        return False


GPU = gpu_available()
BACKENDS = ["cpu"] + (["gpu"] if GPU else [])


def pick(batch, *kinds):
    """Play slot 0's first legal move of the first of `kinds` it has."""
    _, moves = batch.moves()
    for kind in kinds:
        found = np.flatnonzero(moves[:, 0] == kind)
        if len(found):
            batch.step([found[0]])
            return
    raise AssertionError(f"none of {kinds} is offered")


def take_capital(batch, actor, victim):
    """`actor` waits for its turn in slot 0, its unit is set down on `victim`'s capital, and it
    captures: by the engine's own move, as the last decision of the game would be."""
    for _ in range(50):
        mover = batch.views()[1][0, engine_fast.SCALAR_FIELDS.index("viewer")]
        if mover == actor:
            break
        pick(batch, END_TURN, 13, 14, 12)
    game = json.loads(batch.export_state(0))
    state = game["game"]["state"]
    tiles, units = state["board"]["tiles"], state["unit_graph"]["units"]
    city = next(t for t in tiles if t["capital_of"] == victim)
    node = next(t["unit"] for t in tiles if t["unit"] is not None and units[t["unit"]]["owner"] == actor)
    next(t for t in tiles if t["unit"] == node)["unit"] = None
    city["unit"] = node
    units[node].update(coordinates=city["coordinates"], moved=False, attacked=False)
    if actor not in city["explorers"]:
        city["explorers"].append(actor)
    batch.load_state(0, json.dumps(game))
    assert batch.status()[0] == 1, batch.reason(0)
    pick(batch, CAPTURE)


class SeatsTest(unittest.TestCase):
    def test_rows_for_every_seat(self):
        for backend in BACKENDS:
            for room in (4, 5, 6):
                outputs = ("scoreboard", "progression", "other_view")
                batch = engine_fast.Batch(3, size=14, backend=backend, outputs=outputs, max_seats=room)
                self.assertEqual(batch.max_seats, room)
                batch.reset([0], [1], TRIBES[:room], action_limit=300)
                batch.reset([1], [2], TRIBES[:2], action_limit=300)
                self.assertEqual(batch.status().tolist(), [1, 1, 0])
                rng = np.random.default_rng(room)
                for _ in range(80):
                    self.assertEqual(batch.views()[2].shape, (3, room, len(engine_fast.PLAYER_FIELDS)))
                    self.assertEqual(batch.other_views()[2].shape, (3, room, len(engine_fast.PLAYER_FIELDS)))
                    scores = batch.scoreboard()
                    self.assertEqual(scores.shape, (3, room, 2))
                    self.assertEqual(sorted(scores[0, :, 0]), list(range(1, room + 1)))
                    self.assertEqual(sorted(scores[1, :, 0]), [-1] * (room - 2) + [1, 2])
                    self.assertEqual(batch.progression().shape, (3, {4: engine_fast.PROGRESSION_LEN, 5: 79, 6: 85}[room]))
                    offsets, moves = batch.moves()
                    choice = [engine_fast.SKIP] * 3
                    for slot in (0, 1):
                        legal = moves[offsets[slot]:offsets[slot + 1], 0]
                        choice[slot] = rng.choice(np.flatnonzero(legal != RESIGN))
                    batch.step(choice)
                self.assertEqual(batch.team_ids()[0].tolist(), list(range(room)))
                self.assertEqual(batch.team_ids()[1].tolist(), [0, 1] + [-1] * (room - 2))
                self.assertEqual(batch.team_ids()[2].tolist(), [-1] * room)

    def test_the_default_is_four(self):
        for backend in BACKENDS:
            batch = engine_fast.Batch(1, size=14, backend=backend)
            self.assertEqual(batch.max_seats, 4)
            batch.reset([0], [1], TRIBES[:5])
            self.assertEqual(batch.status()[0], 4)
            self.assertIn("max_seats", batch.reason(0))
            for bad in (0, 3, 7):
                with self.assertRaises(ValueError):
                    engine_fast.Batch(1, max_seats=bad, backend=backend)

    def test_the_action_table_holds_six_seats(self):
        batch = engine_fast.Batch(1, size=11, max_seats=6)
        batch.reset([0], [3], TRIBES)
        _, moves = batch.moves()
        slots = batch.table_rows()
        side, mover, seats = batch.table_frames()[0]
        self.assertEqual(seats, 6)
        np.testing.assert_array_equal(engine_fast.table_encode(moves, side, mover, seats), slots)
        np.testing.assert_array_equal(engine_fast.table_decode(slots, side, mover, seats), moves[:, :5])


class TeamsTest(unittest.TestCase):
    def test_a_team_wins_with_its_survivors(self):
        # two against two: the last enemy gone; three teams of two: the third still plays on
        for backend in BACKENDS:
            for teams, captures, winners in (
                ([0, 0, 1, 1], [(1, 3), (2, 4)], [1, 2]),
                ([1, 0, 0, 1], [(4, 2), (1, 3)], [1, 4]),
                ([0, 0, 1, 1, 2, 2], [(1, 3), (2, 4), (1, 5), (2, 6)], [1, 2]),
                # a teammate that fell is no winning seat
                ([0, 0, 1, 1], [(3, 1), (2, 3), (2, 4)], [2]),
            ):
                batch = engine_fast.Batch(1, size=16, backend=backend, max_seats=6)
                batch.reset([0], [4], TRIBES[:len(teams)], team_ids=teams)
                self.assertEqual(batch.team_ids()[0].tolist(), teams + [-1] * (6 - len(teams)))
                for actor, victim in captures:
                    self.assertEqual(batch.winning_team().tolist(), [-1])
                    self.assertFalse(batch.winning_seats().any())
                    if (actor, victim) == (2, 3):
                        # seat 3 has seat 1's old capital as well
                        take_capital(batch, 2, 1)
                    take_capital(batch, actor, victim)
                pick(batch, END_MATCH)
                self.assertEqual(batch.status()[0], 2, backend)
                self.assertIn(batch.winner()[0], winners)
                self.assertEqual(batch.winning_team().tolist(), [teams[winners[0] - 1]])
                self.assertEqual((np.flatnonzero(batch.winning_seats()[0]) + 1).tolist(), winners)

    def test_without_teams_the_winner_stands_alone(self):
        for backend in BACKENDS:
            batch = engine_fast.Batch(2, size=11, backend=backend)
            batch.reset([0, 1], [1, 2], [7, 7], team_ids=None)
            offsets, moves = batch.moves()
            resign = [int(np.flatnonzero(moves[offsets[k]:offsets[k + 1], 0] == RESIGN)[0]) for k in (0, 1)]
            batch.step(resign)
            winner = batch.winner()
            self.assertTrue((winner > 0).all())
            np.testing.assert_array_equal(batch.winning_team(), winner - 1)
            np.testing.assert_array_equal(batch.winning_seats().argmax(axis=1), winner - 1)
            self.assertEqual(batch.winning_seats().sum(axis=1).tolist(), [1, 1])

    def test_teams_change_no_array_of_a_game_in_play(self):
        batch = engine_fast.Batch(2, size=14)
        batch.reset([0], [9], TRIBES[:4])
        batch.reset([1], [9], TRIBES[:4], team_ids=[0, 1, 1, 0])
        rng = np.random.default_rng(1)
        for _ in range(300):
            offsets, moves = batch.moves()
            mine, theirs = moves[:offsets[1]], moves[offsets[1]:]
            np.testing.assert_array_equal(mine, theirs)
            for a in batch.views():
                np.testing.assert_array_equal(a[0], a[1])
            batch.step([int(rng.integers(len(mine)))] * 2)

    def test_bad_teams_raise(self):
        batch = engine_fast.Batch(1, size=14)
        batch.reset([0], [1], TRIBES[:4])
        before = batch.export_state(0)
        for bad in ([0, 0, 1], [0, 0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 1, 4], [0, 0, 1, -1], []):
            with self.assertRaisesRegex(ValueError, "team"):
                batch.reset([0], [2], TRIBES[:4], team_ids=bad)
        self.assertEqual(batch.export_state(0), before)

    def test_shadows_and_states_keep_the_teams(self):
        batch = engine_fast.Batch(3, size=14)
        batch.reset([0], [1], TRIBES[:4], team_ids=[0, 1, 0, 1])
        batch.load_view(1, 0)
        batch.load_state(2, batch.export_state(0))
        self.assertEqual(batch.team_ids().tolist(), [[0, 1, 0, 1]] * 3)
        batch.load_view(1, 0, fill={"teams": [0, 0, 1, 1]})
        self.assertEqual(batch.team_ids()[1].tolist(), [0, 0, 1, 1])


if __name__ == "__main__":
    unittest.main()
