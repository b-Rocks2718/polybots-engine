# engine-fast

**A fast, exact simulator of The Battle of Polytopia's rules, for training game-playing bots.**

- **What it does.** It runs thousands of games side by side. For each game it hands you what
  the player to move may know (the *view*) and that player's *legal moves*. It then takes one
  move per game and advances every game in one call.
- **What it is for.** Self-play, reinforcement learning, and evaluating bots and search:
  anywhere you need many games quickly, with the rules exactly right. It is not a way to play
  the game.
- **Exact or nothing.** The engine does not approximate. If a game reaches a rule the engine
  does not implement, that game stops and names the rule; the other games play on.
- **Two backends, one interface.** CPU threads, or an NVIDIA GPU that keeps every game, view and
  legal list in device memory.
- **Python or Rust.** A Python package (`engine_fast`, numpy arrays) on top of Rust crates.
- **The rules come with it.** The rules are in the engine's own format
  (`rules/rules-124.json`), and the Python package carries them, so no copy of the game is
  needed: it runs as it is, also for players who have the game only on a phone or tablet.

## Contents

1. [Fork changes (vs. upstream)](#fork-changes-vs-upstream)
2. [Quick start](#quick-start)
3. [Performance](#performance)
4. [Rule data](#rule-data)
5. [Where things are](#where-things-are)
6. [Build and test](#build-and-test)
7. [Scope](#scope)
8. [What is checked](#what-is-checked)
9. [Changes](#changes)
10. [Disclaimer](#disclaimer) and [Licence](#licence)

Further reading:
- [`python/README.md`](python/README.md): the Python interface, call by call.
- [`ARCHITECTURE.md`](ARCHITECTURE.md): how the engine is built, how it is checked, and how to
  extend it. Start there if you are changing the code, or if you are an AI assistant handed
  this repository.

## Fork changes (vs. upstream)

This fork (`0.5.0+m3`, branch `m3-0.5.0-6p-teams`, based on upstream `polybots-dev/polybots-engine`
`0.5.0`) adds **warp-parallel CUDA throughput optimizations**, in-memory search primitives,
fog-of-war shadow-game construction, and configurable GPU legal-move capacity so fast RL
rollouts, tree search, and multi-world lookahead run directly inside `Batch` on CPU and CUDA:

- **Warp-parallel GPU trade-route rebuild, connected cities & unit collection (`gpu/kernel/advance_warp.h`, `routes.h`, `step.h`, `device.cu`):**
  - Replaces pairwise A\* searches between every pair of routers (cities/ports) with **one
    single-source distance map per router**, reused across all its destination pairs, and
    parallelizes route rebuilds, connected-city checks, and unit collection across all 32 lanes
    of a warp.
  - Cuts 1,024-game mature GPU step time on an RTX 4070 from **146 ms to 6.5 ms** on `16 x 16`
    (**~22x faster**), **27.7 ms to 3.7 ms** on `11 x 11`, and **347 ms to 19 ms** on `20 x 20`.
  - Bit-exact rules parity verified against CPU across 24,000 route boards, all 82 CUDA lockstep
    tests, and 354 recorded games (370,000+ decisions).
- **Warp-parallel GPU outputs, fog views & legal-move menus (`gpu/kernel/outputs.h`, `view.h`, `menu.h`, `movement.h`, `combat.h`, `device.cu`):**
  - Parallelizes observation encoding, fog-of-war views, optional outputs (including upstream
    `0.4.0`'s `scoreboard`), and legal-move menu generation across the 32 lanes of a warp instead
    of serializing one thread per game.
- **512-row GPU menus & bounded route replay (`gpu/kernel/state.h`, `routes.h`, `gpu/src/state.rs`):**
  - Raises per-game GPU legal-move menu headroom and bounds route-replay work on dense late-game
    boards.
- **CPU & GPU search primitives (`copy_slots`, `clone_slot`, `snapshot`, `restore`, `load_state`):**
  - Branch and roll back game slots directly in memory (keeping copies and snapshots entirely in
    device memory on the CUDA backend without host round-trips).
  - `load_state` loads serialized `Game` states into batch slots; `GpuBatch::slot_bytes` reports
    exact per-slot VRAM usage (also printed by `loop_bench`).
- **Fog-of-war shadow games from a single seat's public view (`Game::from_view`, `load_view`, `load_view_of`):**
  - Adds `src/from_view.rs` to construct a valid, strictly fog-safe shadow `Game` using only what
    one player is allowed to see (with optional `fill` assumptions for hidden opponent resources
    and fog), exposed across Rust (`Batch` / `GpuBatch`) and Python (`Batch.load_view`).
  - Integrated and tested alongside upstream `0.3.0`'s `hidden_enemy_nearby` optional output and
    `determinize`.
- **Runtime legal-move list capacity (`max_moves`):**
  - Replaces the fixed GPU legal-move capacity with a per-batch `max_moves` setting (power of
    two from 64 to 16,384, default 2,048, readable via `batch.max_moves`, plus
    `LOOP_BENCH_MAX_ROWS` for `loop_bench`), avoiding legal-list overflows on large boards
    (`18 x 18` to `30 x 30`) while keeping memory tight for smaller boards.
- **Removed live-game wire loader & prebuilt wheels:**
  - Drops `src/wire.rs` (`Batch.load`), `src/game_rules.rs`, `tools/extract_rules.py`, and
    `tests/data/state.hex`, keeping this fork focused purely on self-contained simulator rollouts
    and search from `rules/rules-124.json` and public views.
  - Removes upstream's bundled prebuilt CUDA wheel (which does not include the search calls);
    build this fork from source below.
- **Five and six seats, and team victory (`max_seats`, `team_ids`):**
  - Free-for-alls of up to six seats and optional teams (2v2, 2v2v2, any split) on both backends.
    Teams change the winner check alone (`src/turns.rs`, `gpu/kernel/turns.h`).
- **Expanded tests & docs:**
  - Adds CPU, GPU, and Python test suites for all fork additions (`tests/from_view.rs`,
    `batch/tests/search.rs`, `batch/tests/determinize.rs`, `gpu/tests/search_gpu.rs`,
    `gpu/tests/large_boards.rs`, `python/tests/test_search.py`), with updated call-by-call docs
    in [`python/README.md`](python/README.md) and [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Quick start

This fork (version `0.5.0+m3`) adds search calls (`copy_slots`, `snapshot`, `load_view`,
`max_moves`, ...) that upstream's packages do not have: build it from source. From a clone of
the repository, in its top folder (needs a Rust toolchain):

    pip install ./python                                  # CPU
    cd python && maturin build --release --features cuda  # CPU and GPU; needs CUDA 12's nvcc

The second command writes `engine_fast-0.5.0+m3-cp311-abi3-*.whl` under `python/target/wheels/`.
No built wheel is kept in this repository.

Upstream's release has built packages of 0.2.0, without those calls (Python 3.11 or later):

Windows x86_64:

    pip install https://github.com/polybots-dev/polybots-engine/releases/download/v0.2.0/engine_fast-0.2.0-cp311-abi3-win_amd64.whl

Linux x86_64:

    pip install https://github.com/polybots-dev/polybots-engine/releases/download/v0.2.0/engine_fast-0.2.0-cp311-abi3-manylinux_2_28_x86_64.whl

Linux arm64:

    pip install https://github.com/polybots-dev/polybots-engine/releases/download/v0.2.0/engine_fast-0.2.0-cp311-abi3-manylinux_2_28_aarch64.whl

macOS, Intel:

    pip install https://github.com/polybots-dev/polybots-engine/releases/download/v0.2.0/engine_fast-0.2.0-cp311-abi3-macosx_11_0_x86_64.whl

- The release's wheels (with their SHA-256 in its `SHA256SUMS`) are built and tested by
  `.github/workflows/wheels.yml` on GitHub's machines. Each was installed on a clean machine and
  ran the package tests and this README's example with no game data: Windows Server 2025 with
  Python 3.11 and 3.13, Ubuntu 22.04 and AlmaLinux 8 (Linux x86_64), Ubuntu 22.04 (Linux arm64)
  and macOS 15 (Intel).
- The Linux wheels of the release need glibc 2.28 or later (Ubuntu 20.04, Debian 10, RHEL 8
  and later; tested on Ubuntu 22.04 and AlmaLinux 8, the others by their glibc). Ubuntu
  22.04's own Python is 3.10: install `python3.11` and `python3.11-venv` with apt (its
  `python3.11` is 3.11.0rc1, on which the tests pass), make a venv with
  `python3.11 -m venv venv`, and use the venv's `pip`.
- A CUDA wheel you build needs an NVIDIA driver for CUDA 12 and a glibc at least as new as the
  build machine's. By default it is built for GPU architecture `sm_86` and carries no PTX, so by
  CUDA's rules it runs only on compute capability 8.6 to 8.9 (the RTX 30 and 40 series, A10,
  A40). For another GPU, an A100 (8.0) for example, set `EF_CUDA_ARCH` (see
  [Build and test](#build-and-test)).

Play 64 two-player games on an 11 x 11 board with random moves:

```python
import numpy as np
import engine_fast

batch = engine_fast.Batch(games=64, size=11, workers=4)
batch.reset(np.arange(64), seeds=np.arange(1, 65), tribes=[7, 7])
rng = np.random.default_rng(0)
while (batch.status() == 1).any():                    # 1: playing
    offsets, moves = batch.moves()                    # game i: moves[offsets[i]:offsets[i + 1]]
    tiles, scalars, players, tech = batch.views()     # what each player to move may know
    count = np.maximum(np.diff(offsets), 1)
    pick = np.where(batch.status() == 1, rng.integers(0, count), engine_fast.SKIP)
    batch.step(pick.astype(np.int32))                 # one index into each game's moves
print(batch.status(), batch.winner())                 # 2: ended, 3: reached the move limit
```

Random moves include resigning, so these games end quickly. A real policy replaces the random
pick: it reads the views and chooses an index into each game's list of legal moves. A move is always an index into that list, so an illegal move
cannot be applied.

## Performance

Decisions per second; a decision is one move by one player. Random moves, two-player games,
each game capped at 1 000 decisions. Measured on one 18-core server with an NVIDIA RTX
3090. Your figures will differ with the hardware, board size, game length and the policy's
own cost.

| Backend | 11 x 11 | 16 x 16 |
| --- | ---: | ---: |
| CPU, 1 core | 55 000 | 45 000 |
| CPU, 18 cores (36 threads) | 517 000 | 303 000 |
| GPU, 16 384 games, end to end with finished games restarted | 353 000 | 271 000 |
| GPU, 65 536 games, the same | 664 000 | 487 000 |

On the 8 x 8 board, with short games of training length, the GPU reaches about 1 million
decisions per second at 65 536 games. On the GPU a step copies 8 bytes to the host: views,
legal moves and the policy's choices stay in device memory. Finished games restart from a
queue that CPU threads fill ahead of time.

## Rule data

Nothing to set up: the rules of version 124 (game build 2.18.0.16751) are in
`rules/rules-124.json`, in the engine's own format: each unit, tech, improvement, tribe,
terrain, resource and task by name, with only the values the engine reads. They were written
from the game's own rule data and give the engine the same tables. The Python package carries
this file, and the Rust tests and benchmarks read it at build time. `Tables::compile` in
`src/tables.rs` reads it, and its types document every field.

Another rule file in the same format can be named instead: the Python package reads the file
`ENGINE_FAST_RULES` names, or `Batch(..., rules=path)`, in place of the file it carries. A new
game's state names the rule file it was made with and its SHA-256 (`game.rules`).

## Where things are

| Path | What |
| --- | --- |
| `src/` | the engine (crate `engine-fast`): new games, legal moves, the step, the view, the rule queries |
| `src/mapgen/` | the game's map generator |
| `tests/` | the engine's tests |
| `frame/` | small value types shared by the crates (crate `engine-fast-frame`) |
| `batch/` | many games per call on CPU threads (crate `engine-fast-batch`) |
| `gpu/` | the same batch on an NVIDIA GPU (crate `engine-fast-gpu`, feature `cuda`) |
| `gpu/kernel/` | the rules in C, built for the host and for CUDA |
| `python/` | the Python package `engine_fast` (built with maturin) |
| `rules/` | the rule data, in the engine's own format |
| `.github/workflows/wheels.yml` | builds the Windows, Linux (manylinux) and Intel macOS wheels and tests each on a clean machine; run it from the Actions tab |

`ARCHITECTURE.md` has a file-by-file map.

## Build and test

Rust 1.92 or later; Python 3.11 or later with numpy 2.1 or later. The tests use
`rules/rules-124.json`.

    cargo test --release                                   # the engine
    cargo test --release --manifest-path batch/Cargo.toml  # the batch against single games
    cargo test --release --manifest-path gpu/Cargo.toml    # the GPU rules, host build
    cargo test --release --manifest-path gpu/Cargo.toml --features cuda   # needs CUDA 12 and a GPU
    pip install ./python && python -m unittest discover -s python/tests

For the Python package with the GPU backend, run `maturin build --release --features cuda` in
`python/` on a machine with CUDA 12 and its `nvcc`. `EF_CUDA_ARCH` picks the GPU architecture
(default `sm_86`). The device code takes several minutes to compile.

## Scope

- Rules version 124, the version the Python package plays. The Rust crates also take 123, the
  version before, which uses the same rule data. Two to six players, each for
  itself or on teams (two to four on 8 x 8). Not the Tutorial.
- Board sides 11 to 30, and 8 x 8 ("nano"): a board below the game's smallest, for quick
  experiments. The game's own map generator runs unchanged at that size.
- Every tribe, the four special tribes (Aquarion, Elyrion, Polaris, Cymanti) included.
- New games use the default skins; a loaded live game keeps the skins its players chose.
- No rewards: the view gives scores, and the status and winner give the outcome.

## What is checked

The engine was built against a model of the game's rules and checked on recorded online games:
1 097 recorded games (rules version 123, the same rule data; boards up to 18 x 18) replay
exactly on the game's own rule data, which gives the same tables as `rules/rules-124.json`,
decision by decision, special tribes included. On those games the GPU backend gives
the same results, equal to the CPU engine bit for bit. Those checks need the recorded games and the model,
which are not distributed, so they cannot be rerun from this repository.

Not verified against recorded games:
- **rules version 124,** the version this package plays: no recorded games exist for it. It is
  checked in random play only, and random play reaches rare mechanics slowly or not at all;
- **board sides 19 to 30** and **8 x 8**: random-play checks only;
- **Continents and Pangea maps** beyond the recorded games' few;
- **five and six seats**, their maps among them, and **team victory**, which the game itself does
  not have: the engine's own tests only;
- the **rule queries and optional outputs** (attack previews, defence bonuses, income, maximum
  health, the other seat's view) and the **action table**: compared on generated games, not
  on recorded ones.

The tests in this repository are the engine's own: digests of new games, move admission,
allocation counts, loading stored states, the batch against single games, the optional
outputs and the action table, the GPU rules against the Rust engine, and the Python
package. `ARCHITECTURE.md` lists what each one shows.

## Changes

- **0.5.0+m3:** upstream 0.5.0 merged into this fork, and three things more.
  - *Five and six seats.* Free-for-alls of two to six seats on both backends, on every board from
    11 x 11 to 30 x 30. `Batch(..., max_seats=6)` makes the player, scoreboard and progression rows
    longer; without it (4) every array has the shape it had.
  - *Team victory.* `reset(..., team_ids=[0, 0, 1, 1])` puts the seats on teams. A game then ends
    once its living seats are all of one team or, in Might, once one team's seats hold every
    capital between them. Nothing else knows of teams: teammates fight, trade and see as any two
    players do, and make peace only by treaty. `winning_team()`, `winning_seats()` and
    `team_ids()` tell who won.
  - *Two fixes to `load_view`.* Fungi that had grown, and temples past their first level, paid
    population and score a second time in a shadow.
  - A state exported by an earlier version loads as before. The GPU block grew by 3.5 % (112 352
    bytes before tiles and units, from 108 536).
- **0.5.0** (upstream): games step faster, most of all late in a game, with identical results. Long Cymanti
  turns no longer stop a game. `Batch.build_world_from_view` has several fixes and a new optional
  argument, `peace_offers`. Batches use more memory than in 0.4.0, and copying games is slower.
  Several of these changes come from
  [b-Rocks2718's fork](https://github.com/b-Rocks2718/polybots-engine); see `NOTICE`.
- **0.4.0+m3:** upstream 0.4.0 merged into this fork. `scoreboard` is an optional output on both
  backends, and every slot copy and snapshot on the GPU carries it. The GPU's `clone_pairs` copies
  the same list of per-slot arrays as `copy_slots`, so it follows `max_moves`. `clone_slots`,
  `clone_pairs` and `reset_device` keep where a slot's game came from, a `load_state` game included.
  The worlds of `determinize_slot` and `build_world_from_view` state their own board and tribes,
  so `load_view` and `load_state(export_state(...))` take them, and they name no continent of the
  real board. `determinize_slot` keeps this fork's stricter hidden-unit and resource rules.
- **0.4.0** (upstream): new opt-in optional output `scoreboard` (`int64 [games, 4, 2]`, `SCOREBOARD_FIELDS = ["seat", "score"]`) on both CPU and GPU backends ([python/README.md](python/README.md#optional-outputs)), listing `(seat, score)` for every non-Nature player from Turn 0 (viewer first, then remaining seats ascending; `-1` in unused rows and non-playing slots; never exposes tribe, relation, stars, or cities); added zero-D2H `GpuBatch::reset_device` and routed Python GPU `Batch.reset` through it (host reads still sync on demand); added GPU `Batch.clone_pairs` and CPU `Batch.build_world_from_view`.
- **0.3.1+m3:** the same engine as 0.3.0+m3, with upstream 0.3.1 merged. Upstream's only code
  change there is in `wire::decode`, the live-game loader behind `Batch.load`, which this fork
  does not carry; no rule, output or device code differs from 0.3.0+m3.
- **0.3.1** (upstream): `Batch.load` (`wire::decode`) decodes all 80 queued action kinds the engine
  executes, fixing a live-game refusal (`queued action of kind 30` / Explorer scout walk).
- **0.3.0+m3:** this fork's build of 0.3.0, with the search calls (`clone_slot`, `copy_slots`,
  `snapshot`, `restore`, `load_state`, `load_view`) and `max_moves`. Upstream's bundled 0.3.0
  CUDA wheel, which lacks them, is not kept here.
- **0.3.0:** new optional output `hidden_enemy_nearby`, on both CPU and GPU backends
  ([python/README.md](python/README.md#optional-outputs)): `1` on each of the player to move's own
  units adjacent to an invisible hostile unit (the game's eye/detect indicator for Cloaks and
  Dinghies), `0` on other own units, `-1` elsewhere.
- **0.2.0:** new optional outputs, on the CPU and GPU backends alike: `movement`,
  `attack_modifier`, `city_work`, `city_units`, `city_siege`, `city_score`, `border_edges` and
  `progression` (units lost, start tile, revealed resources, monuments, tasks, lighthouses,
  embassies); `income` and `max_health` now on the GPU backend too
  ([python/README.md](python/README.md#optional-outputs)). The view's `city_wall` plane now
  shows walls on every city the player has explored, rivals' included, as the game draws them
  (0.1.0 showed only the player's own), so a model trained on 0.1.0 sees new values there.
- **0.1.0:** the first release.

## Disclaimer

This is an unofficial community project. It is not affiliated with, endorsed by or
supported by Midjiwan AB. *The Battle of Polytopia* and related names are trademarks of
Midjiwan AB, used here only to describe what the project simulates. We respect Midjiwan's
wishes. If Midjiwan asks us to change, restrict or remove any part of this project, we will
do so promptly. Contact the maintainers by opening an issue.

## Licence

Apache-2.0 (`LICENSE`). See `NOTICE` for third-party material.
