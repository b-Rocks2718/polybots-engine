# engine_fast (Python package)

**Many games of The Battle of Polytopia per call, as numpy arrays.** A `Batch` holds a fixed
number of game slots. Each call to `step` takes one move per game and advances them all. In
between you read each game's status, its legal moves and the view of the player to move.

- Moves are given as an index into the game's list of legal moves, so nothing illegal can be
  applied.
- The engine prepares no model input: scaling, memory of earlier views and the layout a network
  wants are up to you.
- Results never depend on the number of worker threads or on which other games share the batch.

## Contents

1. [Install](#install)
2. [Quick start](#quick-start)
3. [The batch, call by call](#the-batch-call-by-call)
4. [Reading the arrays](#reading-the-arrays)
5. [Optional outputs](#optional-outputs)
6. [The action table](#the-action-table)
7. [The GPU backend](#the-gpu-backend)
8. [Rules of use](#rules-of-use)

## Install

Python 3.11 or later; pip installs numpy 2.1 or later with the package. The repository's
release has built packages:

Windows x86_64:

    pip install https://github.com/polybots-dev/polybots-engine/releases/download/v0.2.0/engine_fast-0.2.0-cp311-abi3-win_amd64.whl

Linux x86_64:

    pip install https://github.com/polybots-dev/polybots-engine/releases/download/v0.2.0/engine_fast-0.2.0-cp311-abi3-manylinux_2_28_x86_64.whl

Linux arm64:

    pip install https://github.com/polybots-dev/polybots-engine/releases/download/v0.2.0/engine_fast-0.2.0-cp311-abi3-manylinux_2_28_aarch64.whl

macOS, Intel:

    pip install https://github.com/polybots-dev/polybots-engine/releases/download/v0.2.0/engine_fast-0.2.0-cp311-abi3-macosx_11_0_x86_64.whl

Those packages are upstream's builds: they have none of this fork's search calls (`copy_slots`,
`snapshot`, `load_view`, `max_moves`, ...). This fork is version `0.5.0+m3` and keeps no built
wheel in the repository: build it from source, as below.

The release's Linux wheels need glibc 2.28 or later (Ubuntu 22.04: use its `python3.11`
package, since its own Python is 3.10). The main README has the details.

To build from source, with a Rust toolchain on the path, from the repository's top folder:

    pip install ./python

pip builds the extension with maturin.

The package carries the rules (version 124, in the engine's own format), so it runs with
nothing else installed: no copy of the game is needed, also for players who have the game
only on a phone or tablet.

To build the GPU backend from source, run `maturin build --release --features cuda` in
`python/` on a machine with CUDA 12 and its `nvcc`. `EF_CUDA_ARCH` picks the GPU architecture
(default `sm_86`, which runs on compute capability 8.6 to 8.9 only). The wheel it writes is
named `engine_fast-0.5.0+m3-cp311-abi3-*.whl`. The device code takes several minutes to compile.

## Quick start

```python
import numpy as np
import engine_fast

batch = engine_fast.Batch(games=256, size=11, workers=8)
batch.reset(np.arange(256), seeds=np.arange(1, 257), tribes=[7, 7])
while True:
    status = batch.status()                  # uint8 per slot, see engine_fast.STATUS
    if not (status == 1).any():              # 1: playing
        break
    offsets, moves = batch.moves()           # slot i: moves[offsets[i]:offsets[i + 1]]
    tiles, scalars, players, tech = batch.views()
    choice = np.full(len(batch), engine_fast.SKIP, dtype=np.int32)
    choice[status == 1] = 0                  # your policy: an index into the slot's moves
    batch.step(choice)
```

## The batch, call by call

**`Batch(games, size=11, workers=1, backend="cpu", outputs=(), rules=None, max_moves=None,
max_seats=4)`**
- `games` slots that share one board side: 11 to 30, or 8 for nano.
- `workers` threads play the games; with one worker they are played on the calling thread.
- `backend` is `"cpu"` or `"gpu"` (see [The GPU backend](#the-gpu-backend)).
- `outputs` names the [optional outputs](#optional-outputs) to compute.
- `max_moves` (gpu backend) is the room for legal moves per slot: a power of two from 64 to
  16 384, default 2048. A game whose list outgrows it stops (status 5). Raise it for 20 x 20 and
  30 x 30 boards, whose lists can reach several thousand moves; each slot takes 28 bytes of
  device memory per move of room (36 with the attack previews). `batch.max_moves` reads it
  (None on the cpu backend).
- `max_seats` (4, 5 or 6) is the most seats a game of the batch may have; a larger game is refused
  in its slot. The rows of `views()`, `scoreboard()` and `progression()` have room for that many,
  so at 4, the default, every array has its usual shape. `batch.max_seats` reads it.
- `rules` is the path of a rule file; the default is the file the `ENGINE_FAST_RULES` variable
  names (an empty variable counts as unset), else the rules the package carries. The file must
  be in the engine's own format (a `format` key), or the call raises.
- `batch.rules_sha256` is the SHA-256 of the rule text the batch plays on;
  `engine_fast.RULES_SHA256` is that of the carried file. `engine_fast.RULES` is the rules
  version, 124.
- Raises for a board side outside the range, an unknown output, a CPU-only output with
  `backend="gpu"`, or `"gpu"` in a build without CUDA.

**`reset(slots, seeds, tribes, map=2, mode=4, action_limit=1000, team_ids=None)`**
- Starts a new game in each of `slots`, with the matching entry of `seeds`. A slot can be reset
  at any time.
- `tribes` has one tribe id (2 to 17) per seat, two to `max_seats` seats. `map` is the map preset
  (1 to 6) and `mode` the game mode: 1 Perfection, 2 Domination, 3 Glory, 4 Might.
- A game stops as truncated after `action_limit` decisions (1 to 10 000).
- `team_ids` puts the seats on teams: one id per seat, from 0 to the number of seats less one, on
  at least two teams (`[0, 0, 1, 1]`, or `[0, 1, 2, 0, 1, 2]` with `max_seats=6`); anything else
  raises. With None every seat plays for itself.
  - A team game ends once its living seats are all of one team or, in Might, once one team's seats
    hold every capital between them. A turn or score limit goes to the first seat of the ranking,
    and its team.
  - Teams change nothing else, and no array of a game in play shows them but `team_ids()`: seats of
    a team can attack each other, share no vision, and make peace only by a treaty.
- The whole call uses one configuration. A configuration the engine does not take refuses those
  slots (status 4) rather than raising. It raises if a slot is out of range or named twice,
  `slots` and `seeds` differ in length, or a seed is outside int32.

**`step(moves)`**
- Per slot, an index into its legal moves, or `SKIP` (-1) to leave the slot as it is; one entry
  per slot, or it raises.
- Returns uint8 per slot: 0 (no move given), 1 (taken) or 2 (rejected: the slot is not
  playing or the index is out of range; nothing changed). `APPLIED` names them.
- After 1, read the slot's status: it is refused or failed if the engine could not carry the
  move out.

**`status()`**: per slot 0 empty, 1 playing, 2 ended, 3 truncated (reached `action_limit`),
4 refused, 5 failed. `STATUS` names them.

**Search: copies, snapshots, states and views.** Both backends; on the gpu backend copies and
snapshots stay in device memory.
- `copy_slots(dst, src)`: slot `dst[i]` becomes a copy of slot `src[i]` (game, status, legal
  moves, view). Every source is read as it was before the call, so swaps and rotations work;
  a destination named twice raises. `clone_slot(src, dst)` copies one slot into each of `dst`.
  A copy plays exactly as its source under the same moves, and stepping it never changes the
  source.
- `snapshot(slots)` saves those slots (a `Snapshot`, `len()` slots); `restore(snapshot,
  slots=None, which=None)` writes them back, by default into the slots they came from, or
  saved slot `which[i]` into `slots[i]`. Only into the batch that made it.
- `export_state(slot)` is the slot's game as JSON text (None for an empty slot);
  `load_state(slot, state)` puts such a state (text or bytes) into a slot, where it plays on as
  the game it came from. The board must be the batch's size.
- `load_view(slot, src, fill=None)` puts into `slot` a shadow game built from what the player to
  move in `src` sees (its view, legal moves and embassies), with `fill` a belief for what the
  view hides: a dict, every key optional: `seed`, `stars` {seat: n}, `techs` {seat: [ids]},
  `tiles` (size*size rows of terrain, climate, resource, improvement, level, owner,
  capital_of, road, effects), `units` (rows of tile, kind, owner, health in tenths or 0 for
  full, veteran, effects), `health` {tile: tenths}, `peace_offered`, `dead`, `decisions`,
  `teams` (default: those of `src`).
  Unexplored tiles default to ocean and other players to 0 stars and their starting techs. The
  shadow's legal moves equal `src`'s wherever they read only what the view shows and the fill
  states: always for a fully explored board, and about 96 % of Arena decisions under fog
  with the default fill (a bridge's far bank and hidden units next to explored tiles are the
  misses). `hidden_enemy_nearby` is 0 on the player's units in a shadow, whatever `src` shows,
  unless `units` names the hidden unit (effects bit 3, so 8): read the warning from `src`.
- `clone_slots(src, dsts)` is upstream's `clone_slot` (a repeated destination or the source
  itself is accepted). `clone_pairs(srcs, dsts, rng_salts=None)` is upstream's `copy_slots`, with
  the arguments the other way round (sources first) and no destination that is also a source; on
  the gpu backend a non-zero `rng_salts[i]` gives copy `i` a random stream of its own. Non-zero
  salts raise on the cpu backend.
- `clear(slot)` empties a slot (a slot out of range is a `ValueError`). `determinize_slot(src,
  dst, seat, ...)` is upstream's belief determinizer, for games of two seats only, and
  `build_world_from_view(dst, seat, tiles, scalars, players, tech, ...)` upstream's builder of a
  game of two to six seats from view arrays and a belief (`ARCHITECTURE.md` compares them with
  `load_view`). These three are on the cpu backend only.

```python
batch.clone_slot(0, np.arange(1, 64))       # 63 copies of a search root
snap = batch.snapshot([0])
...                                         # play the copies out
batch.restore(snap, slots=[1], which=[0])   # slot 1 back to the root
batch.load_view(2, 0, fill={"stars": {2: 5}})   # a shadow of slot 0's player's view
```

**`winner()`**: int32 per slot, the winner's player id of an ended game, 0 otherwise. In a team
game it is one of the winning team's living seats.

**`winning_team()`**, **`winning_seats()`**, **`team_ids()`**, on both backends:
- `winning_team()` is int32 per slot: the team of an ended game's winner, -1 otherwise.
- `winning_seats()` is bool `[games, max_seats]`, seat `s` in column `s - 1`: the seats of the
  winning team still alive at the end. All False until the game has ended.
- `team_ids()` is int32 `[games, max_seats]`: each seat's team, -1 past the seats and in slots
  without a game.
- Without teams, seat `s` is team `s - 1`, and the winner is the only winning seat.
- On the gpu backend these copy 32 bytes per slot to the host, so a device loop can ask for them.

```python
batch = engine_fast.Batch(games=64, size=16, max_seats=6)
batch.reset(np.arange(64), np.arange(64), tribes=[2, 3, 4, 5, 6, 7], team_ids=[0, 0, 1, 1, 2, 2])
...                                         # play to the end
won = batch.winning_seats()                 # bool [64, 6]
```

**`reason(slot)`**: why a slot was refused or failed, for example the name of a rule the engine
does not implement.

**`moves()`** and **`views()`**: see [Reading the arrays](#reading-the-arrays).

**`len(batch)`** is the number of slots; **`batch.size`** the board side.

## Reading the arrays

**Legal moves: `offsets, moves = batch.moves()`**
- `offsets` is int64 `[games + 1]` and `moves` int32 `[rows, 6]`. Slot `i`'s moves are
  `moves[offsets[i]:offsets[i + 1]]`; a slot not playing has none.
- Columns are `MOVE_FIELDS`: kind, source tile, target tile, option, opponent, price. A field
  that does not apply is -1. `KINDS` maps each kind's name to its id.
- A tile is `y * size + x`.
- A slot's moves are sorted by their first five columns, which identify the move.

**The view: `tiles, scalars, players, tech = batch.views()`**, for the player to move in each
slot:
- `tiles`, int16 `[games, planes, size * size]`: `tiles[slot, plane, y * size + x]`, with the
  planes named in `TILE_PLANES` (terrain, owner, units and so on).
- `scalars`, int32 `[games, 3]`, columns named in `SCALAR_FIELDS` (the viewer, the turn, stars).
- `players`, int64 `[games, max_seats, 4]`: the viewer first, then the players it has met; columns
  `PLAYER_FIELDS`. `seat` is the player's id, the same numbers as `winner()` and a move's
  `opponent`.
- `tech`, int16 `[games, technologies]`: the ids of the viewer's technologies, in ascending
  order.
- -1 marks a row of a slot that is not playing, an unused entry, or, inside a playing slot's
  planes, "not known to this player".

The view holds only what that player may know: unexplored tiles and units it cannot see are
unknown.

## Optional outputs

Asked for when the batch is made, for example `outputs=("previews", "defence")`. A batch made
without one computes nothing for it and refuses its call. `OUTPUTS` lists them. These show what
the game's own screen shows, which can be more than the view: for example a seen enemy's
defence bonus, which depends on that player's technologies.

Each output is for the player to move: one row per slot, -1 in slots not playing. The tile
planes have one entry per tile (`y * size + x`, like the view's), -1 where the output has no
answer. On the GPU backend `device_arrays()` has each output under its own name, in the same
layout. Several show what the screen shows but the view does not, such as a seen enemy unit's
boosts or a foreign city's population progress, so none is computed unless asked for.

| Output | Call | Shape | What |
| --- | --- | --- | --- |
| `previews` | `previews()` | int16 `[rows, 4]`, one row per row of `moves()` | an attack's forecast: present, damage shown on the target, damage shown on the attacker (-1: the lethal icon, or no retaliation), flags (1 kills the target, 2 the attacker dies, 4 retaliation shows); `PREVIEW_FIELDS` names them |
| `defence` | `defence()` | int16 `[games, size * size]` | the defence bonus in tenths (10: none; 15 a terrain bonus; 40 a wall) of each unit with an info panel |
| `max_health` | `max_health()` | int16 `[games, size * size]` | the maximum health a unit's info panel shows (a carrier shows its passenger's) |
| `movement` | `movement()` | int16 `[games, size * size]` | the movement a unit's panel shows: its kind's, +1 boosted, +1 with Swift or Bubble, -1 poisoned (at least 1) |
| `attack_modifier` | `attack_modifier()` | int16 `[games, size * size]` | added to a unit's attack, in tenths: 50 when boosted, else 0 |
| `income` | `income()` | int32 `[games]` | the stars per turn the player to move is shown |
| `city_work` | `city_work()` | int16 `[games, size * size]` | per city the player has explored, the stars per turn it gives them as the city shows it; 0 when another player's unit stands in it |
| `city_units` | `city_units()` | int16 `[games, size * size]` | per own city, how many of its population slots (level + 1) its units take, whoever owns them now |
| `city_siege` | `city_siege()` | int16 `[games, size * size]` | 1 on an explored city another player's seen unit stands in, 0 on other explored tiles |
| `city_score` | `city_score()` | int32 `[games, size * size]` | per explored city, its score: base, (level + 1) x 50, progress x 5, and its monuments' growth |
| `border_edges` | `border_edges()` | int16 `[games, size * size]` | per explored tile, the sides where its owner's territory ends, as bits: 1 north (y + 1), 2 south, 4 east, 8 west; 0 on an unowned tile |
| `hidden_enemy_nearby` | `hidden_enemy_nearby()` | int16 `[games, size * size]` | 1 on each of the player to move's own panel units adjacent to an invisible foreign unit not at peace (the game's eye/detect indicator for Cloaks and Dinghies), 0 on its other own panel units, -1 elsewhere |
| `scoreboard` | `scoreboard()` | int64 `[games, max_seats, 2]` | per non-Nature player in the match, `(seat, score)` from Turn 0 (`SCOREBOARD_FIELDS = ["seat", "score"]`), viewer first then remaining players in ascending seat order, -1 in unused rows and slots not playing; never includes tribe, relation, stars, or cities |
| `progression` | `progression()` | int32 `[games, PROGRESSION_LEN]` (73) | the player's lists in fixed rows: units lost, start tile, revealed resources, monuments, tasks, lighthouses and embassies (below) |
| `other_view` | `other_views()` | as `views()` | the view of the next seat in turn order after the player to move, dead players skipped (when every other player is dead, the next of them); -1 in slots not playing. For a critic that may see more than the player, never as a policy's input. Raises while a slot holds a loaded live game |

`progression` is the blocks of `PROGRESSION` in order, each `(name, rows, fields)`; a row past
its list's end is -1 throughout:

| Block | Columns | Rows x fields | Content |
| --- | --- | --- | --- |
| `units_lost` | 0 | 1 x 1 | the player's units lost |
| `start_tile` | 1 | 1 x 1 | the player's start tile (-1 off the board) |
| `revealed_resources` | 2 | 1 x 1 | the resource kinds the player's technologies show, as bits by kind |
| `monuments` | 3 to 10 | 8 x `kind` | the monuments built, in order |
| `tasks` | 11 to 40 | 10 x `kind`, `completed`, `counter` | each task: its kind, 1 if completed, the counter it keeps (peaceful turns, kills, conversions; -1 for tasks that keep none) |
| `lighthouses` | 41 to 64 | 4 x `tile`, `explorer_1` to `explorer_5` | each lighthouse corner the player has explored: its tile and the seats that explored it, in order (0 past the end) |
| `embassy` | 65 to 72 | 4 x `theirs`, `ours` | per row of `players()`: the level of that player's embassy in the player's capital, and of the player's in theirs (0: none) |

With `max_seats` above 4, `progression` is longer: a lighthouse's explorer fields go up to
`explorer_6` or `explorer_7` and there is an embassy row per seat, so it has 79 columns for 5 seats
and 85 for 6. `PROGRESSION` and `PROGRESSION_LEN` describe the row of 4.

Asking for every output slows a step by about a quarter to a third on the GPU; asking for none
costs nothing.

## The action table

A fixed numbering of every move a board side can hold, for a policy with one output per move
(`TABLE_SCHEMA` describes the layout; record it with a model). A move's table slot depends on
the board side, the player to move and the number of seats, not on the other moves. The batch
calls are CPU backend only.
- **`masks()`**: uint32 `[games, words]`; table slot `i` is legal when bit `i % 32` of word
  `i // 32` is set. A slot not playing is all zeros.
- **`table_rows()`**: int64, the table slot of every row of `moves()`, in the same order.
- **`table_frames()`**: int32 `[games, 3]`: board side, player to move, number of seats; -1
  for slots not playing.
- **`step_table(slots)`**: like `step`, with one table slot per game (or `SKIP`); a table slot
  no legal move holds is rejected (2) and changes nothing.
- **`table_slots(size)`** and **`table_blocks(size)`**: the number of table slots for a board
  side (39 784 at 11 x 11), and where each block starts (global, unit, attack, tile, move,
  end).
- **`table_encode(rows, size, mover, seats)`**: rows of 5 or 6 columns to int64 table slots.
  `rows` must be an int32 numpy array, as `moves()` gives; a list or another dtype raises
  `TypeError`. **`table_decode(slots, size, mover, seats)`**: back to
  int32 `[n, 5]` rows; a slot no move uses gives a row of -1. Both raise for a side, mover or
  seat count out of range, and `table_encode` for a row it cannot place.

## The GPU backend

`Batch(..., backend="gpu")` gives the same results as the CPU backend through the same calls,
except `load`, `command` and the action table's batch calls, which are CPU only. It also has a
loop that stays on the GPU. `device_arrays`, `step_device`, `queue`, `queue_depth` and
`restart_finished` raise on the CPU backend.
- **`device_arrays()`** hands out the batch's arrays (statuses, legal moves, views, outputs) as
  CUDA arrays read in place, for example `torch.as_tensor(a, device="cuda")`. `DEVICE_ARRAYS`
  names the arrays every batch has; each optional output adds its own name (`previews`,
  `defence`, `max_health`, `movement` and so on), and `other_view` adds `other_tiles`,
  `other_scalars`, `other_players`, `other_tech`. Their layouts are the device's:
  `moves` is `[games, rows, 6]` and `previews` `[games, rows, 4]`, padded past `counts`, and
  the per-slot arrays are int32. They change with every step; read them, never write them.
- **`step_device(actions)`** takes a contiguous int32 CUDA array of one move index per slot (a
  policy's output). It returns `(slots not playing, slots that stopped in this call)`, the only
  data it copies to the host. `device_arrays()["applied"]` says what was done per slot.
- **`traffic()`** counts the bytes the batch copied (to the device, to the host); `(0, 0)` on
  the CPU backend.
- The host calls (`status`, `moves`, `views` and so on) still work, after copying the state back.

Restarting finished games without stalling the loop:
- **`queue(seeds, tribes, map=2, mode=4, action_limit=1000)`** starts games on background CPU
  threads, after any queued before.
- **`restart_finished(wait=True)`** gives every slot that is not playing the next queued game,
  in slot order and queue order, and returns the slots restarted. A refused game's slot is among
  them, already refused. With `wait=False` only games already built are used. A slot restarted
  this way equals `reset` of it with the same configuration. Read the finished games' outcomes
  first.
- **`queue_depth()`** gives `(queued, ready)`: games queued and not used yet, and of those the
  ones already built. Each queued game holds about 68 KB of host memory at 11 x 11 until it is
  used, so keep the queue bounded.

A game that outgrows the GPU's fixed per-game storage (units, queued actions, legal moves)
stops with a reason saying so, where the CPU backend would play on.

## Rules of use

- `slots`, `seeds` and `moves` may be any integer arrays or lists; `tribes` is a list.
- A batch is used from one thread at a time. `reset`, `step`, `step_table` and
  `restart_finished` release the interpreter lock while they run.
- Every array is a copy owned by the caller (except `device_arrays()`, which are views of device
  memory).
- Names of planes and fields are data: look them up (`TILE_PLANES.index("owner")`) rather than
  hard-coding positions.
