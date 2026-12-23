//! The batch interface on the GPU: the same
//! slots, statuses, legal rows and views as `engine_fast_batch::Batch`, with the games kept
//! in GPU memory and every step, status, view and legal list run there (`kernel/status.h`).
//! Games start on the CPU (`reset` on `workers` threads, or ahead of time on the background
//! bank: `queue` and `restart_finished`) and are uploaded.
//!
//! Where it cannot match the CPU batch: a slot the engine fails on during a step (a broken
//! invariant) is failed here too, but its reason is the kernel's text, not the Rust panic
//! message (a reset runs the engine itself and keeps it); a game
//! larger than the device block (units, actions, legal rows) stops with a device reason where
//! the CPU batch plays on. `game` rebuilds the state from the block with the city names and
//! viewer memory of the game's start (the block holds neither), which it starts again from
//! the slot's configuration: a slot keeps its configuration, not its starting game (or, for a
//! game put in with `load_game`, that game).
//!
//! Search: `copy_slots` and `clone_slot` copy whole slots on the device (block, list, views,
//! status and every exported output) in two launches whatever their number; `snapshot` packs
//! slots into device memory and `restore` writes them back, so a search branches and rewinds
//! with no game data crossing to the host. Upstream's `clone_slots` and `clone_pairs` copy the
//! same per-slot arrays in one launch, for destinations that are no sources; `clone_pairs` can
//! give each copy its own random stream.

use crate::device::{DeviceBatch, Outputs};
use crate::menu::Row;
use crate::outputs::TeamRow;
use crate::restarts::{
    apply_place_outcome, sync_index, validate_reset_slots, Bank, Origin, Page, Rules, Slot,
};
use crate::state::{self as device};
use crate::step;
use crate::tables::DeviceTables;
use engine_fast::from_view::{self, Extras, Fill, ViewConfig};
use engine_fast::reset::{self, Match};
use engine_fast::state::Game;
use engine_fast::tables::Tables;
use engine_fast::view::View;
use engine_fast_batch::outputs::{progression_len, Plane, VIEW_SEATS};
use engine_fast_batch::{seats_fit, seats_of, Applied, Status, SKIP};
use std::sync::Arc;

const THREADS: usize = 32;
/// Games a `reset` starts before it uploads them, so its host memory does not grow with the
/// batch.
const RESET_ROUND: usize = 4096;

/// Slots saved by `GpuBatch::snapshot`, in device memory: written back by `restore`, into the
/// same batch only.
pub struct GpuSnapshot {
    batch: u64,
    /// the host's copies of the slots were stale (taken after device steps, before `sync`)
    stale: bool,
    slots: Vec<Slot>,
    buffer: crate::device::Buffer,
}

impl GpuSnapshot {
    /// The number of slots saved.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// The status of saved slot `k`.
    pub fn status(&self, k: usize) -> Status {
        self.slots[k].status
    }
}

/// Every batch's own number, which its snapshots carry.
static BATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub struct GpuBatch {
    /// this batch's number (`BATCHES`)
    id: u64,
    rules: Arc<Rules>,
    /// games queued ahead (`queue`), made on first use
    bank: Option<Bank>,
    flat: DeviceTables,
    device: DeviceBatch,
    slots: Vec<Slot>,
    workers: usize,
    /// the views of the last run, read from the device when first asked for
    views: HostViews,
    /// device calls (`step_device`, `reset_device`, `restart_finished`) ran since the slots above
    /// were last read from the device (`sync`)
    stale: bool,
    /// a `step_launch` has not been waited for (`step_wait`): every other device call waits
    in_flight: bool,
    /// a game on a board smaller than the batch's largest was started: the exported planes
    /// (laid out per board) no longer have one layout, so the device arrays are refused
    mixed_boards: bool,
    /// a restart or reset failed part way (a device error, or a bank worker's panic): the
    /// slots may be part placed, so every later call that changes them fails with this
    broken: Option<String>,
}

/// Per slot, the views of the last run copied to the host: the mover's, the other seat's
/// (`Outputs::other_view`), and the teams; each read when first asked for.
#[derive(Default)]
struct HostViews {
    mover: Option<Vec<Option<View>>>,
    other: Option<Vec<Option<View>>>,
    teams: Option<Vec<TeamRow>>,
}

fn status_of(code: i32) -> Status {
    match code {
        1 => Status::Playing,
        2 => Status::Ended,
        3 => Status::Truncated,
        _ => Status::Failed,
    }
}

impl GpuBatch {
    /// `games` empty slots on GPU 0 with room for boards up to `max_side` x `max_side`, games
    /// started on `workers` CPU threads.
    pub fn new(
        catalog_json: &str,
        games: usize,
        workers: usize,
        max_side: usize,
    ) -> Result<GpuBatch, String> {
        GpuBatch::with_outputs(catalog_json, games, workers, max_side, Outputs::default())
    }

    /// As `new`, computing the optional `outputs` too (`exports().previews`, `.plane_outputs`,
    /// `.income`, `.city_score`, `.progression`, `.scoreboard`, `.other_tiles` and the rest of
    /// the other seat's view).
    pub fn with_outputs(
        catalog_json: &str,
        games: usize,
        workers: usize,
        max_side: usize,
        outputs: Outputs,
    ) -> Result<GpuBatch, String> {
        GpuBatch::with_rows(
            catalog_json,
            games,
            workers,
            max_side,
            outputs,
            crate::menu::DEFAULT_ROWS,
        )
    }

    /// As `with_outputs`, with room for `max_rows` legal rows per slot (a power of two from
    /// `menu::MIN_ROWS` to `menu::MAX_ROWS_LIMIT`; `menu::DEFAULT_ROWS` otherwise): a game
    /// whose list outgrows it stops (failed, "the device legal list is full"). A slot's list takes `menu::menu_size(max_rows)`
    /// bytes of device memory, and its previews 8 bytes a row; at the default the layout is
    /// the one every batch had before the capacity could be set.
    pub fn with_rows(
        catalog_json: &str,
        games: usize,
        workers: usize,
        max_side: usize,
        outputs: Outputs,
        max_rows: usize,
    ) -> Result<GpuBatch, String> {
        GpuBatch::with_seats(
            catalog_json,
            games,
            workers,
            max_side,
            outputs,
            max_rows,
            VIEW_SEATS,
        )
    }

    /// As `with_rows`, for games of up to `max_seats` seats (4 to 6; `VIEW_SEATS`, 4,
    /// otherwise): the exported player, progression and scoreboard rows have room for that
    /// many, as `Batch::with_seats`.
    pub fn with_seats(
        catalog_json: &str,
        games: usize,
        workers: usize,
        max_side: usize,
        outputs: Outputs,
        max_rows: usize,
        max_seats: usize,
    ) -> Result<GpuBatch, String> {
        if !(VIEW_SEATS..device::MAX_PLAYERS).contains(&max_seats) {
            return Err(format!(
                "max_seats must be {VIEW_SEATS} to {}, not {max_seats}",
                device::MAX_PLAYERS - 1
            ));
        }
        if !(1..=device::MAX_SIDE).contains(&max_side) {
            return Err(format!(
                "the gpu backend holds boards up to {0} x {0}",
                device::MAX_SIDE
            ));
        }
        let tables = Tables::compile(catalog_json)?;
        let flat = DeviceTables::new(&tables)?;
        let device = DeviceBatch::with_seats(
            games,
            device::default_caps(max_side * max_side),
            tables.techs.len(),
            outputs,
            max_rows,
            max_seats,
            &flat,
        )?;
        let caps = device.caps();
        Ok(GpuBatch {
            id: BATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            rules: Arc::new(Rules {
                catalog: catalog_json.to_owned(),
                tables,
                caps,
                max_seats,
            }),
            bank: None,
            flat,
            device,
            slots: (0..games).map(|_| Slot::default()).collect(),
            workers: workers.max(1),
            views: HostViews::default(),
            stale: false,
            in_flight: false,
            mixed_boards: false,
            broken: None,
        })
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// One past the largest technology id of the rules.
    pub fn tech_ids(&self) -> usize {
        self.rules.tables.techs.len()
    }

    /// Run the slots by `index` on the device and take in the outcome of those run.
    fn run(&mut self, index: &[i32]) -> Result<(), String> {
        self.sync()?;
        self.views = HostViews::default();
        self.device.run_slots(index)?;
        self.take_in(index)
    }

    /// Read every slot's outcome from the device into the slots above after device calls
    /// (`step_device`, `reset_device`, `restart_finished`): the host calls (status, moves, views,
    /// reset) see the device's state. This copies every slot's status and rows to the host; the
    /// device loop does not need it.
    pub fn sync(&mut self) -> Result<(), String> {
        self.usable()?;
        if !self.stale {
            return Ok(());
        }
        self.stale = false;
        self.views = HostViews::default();
        let all = sync_index(&self.slots);
        self.take_in(&all)
    }

    /// The device's outcome for the slots whose `index` is not SKIP.
    fn take_in(&mut self, index: &[i32]) -> Result<(), String> {
        let out = self.device.read_slots()?;
        let rows = self.device.read_rows(&out.counts, THREADS)?;
        let mut at = 0;
        for (k, slot) in self.slots.iter_mut().enumerate() {
            let n = out.counts[k] as usize;
            // -3 and -4 stop a slot whose reset failed: its status and reason are the host's
            if index[k] != SKIP && index[k] > -3 {
                let r = out.results[k];
                slot.moves.clear();
                slot.winner = 0;
                slot.reason.clear();
                if r.code != 0 {
                    slot.status = if step::is_failure(r.code) {
                        Status::Failed
                    } else {
                        Status::Refused
                    };
                    slot.reason = self.flat.error_text(r.code, r.arg);
                    slot.config = None;
                    slot.start = None;
                } else {
                    slot.status = status_of(out.status[k]);
                    slot.winner = if slot.status == Status::Ended {
                        out.winners[k]
                    } else {
                        0
                    };
                    slot.moves.extend_from_slice(&rows[at..at + n]);
                }
            }
            at += n;
        }
        Ok(())
    }

    /// The most seats a game of this batch may have.
    pub fn max_seats(&self) -> usize {
        self.rules.max_seats
    }

    /// Start a new game in each named slot (each named once), as `Batch::reset`.
    /// Synchronizes host state (`status`, `moves`, `winner`, `reason`) for all slots; for
    /// device-mode loops that read `exports()` instead of host arrays, use `reset_device`.
    pub fn reset<M: Clone + Into<Match>>(&mut self, games: &[(usize, M)]) -> Result<(), String> {
        self.usable()?;
        validate_reset_slots(self.slots.len(), games)?;
        self.sync()?;
        if games.is_empty() {
            return Ok(());
        }
        let placed = self.reset_checked(games, true);
        self.broke_on(placed)
    }

    /// Start a new game in each named slot (each named once) on the device alone, without copying
    /// any slot's status or legal moves back to the host. The device arrays (`exports`) hold the
    /// new games' statuses, legal lists and views immediately; other slots are untouched; the host
    /// calls (`status`, `moves`, `views`, ...) see them after `sync`.
    pub fn reset_device<M: Clone + Into<Match>>(
        &mut self,
        games: &[(usize, M)],
    ) -> Result<(), String> {
        self.usable()?;
        validate_reset_slots(self.slots.len(), games)?;
        if games.is_empty() {
            return Ok(());
        }
        let placed = self.reset_checked(games, false);
        self.broke_on(placed)
    }

    /// Copy `srcs[k]` into `dsts[k]` for every `k` directly in GPU memory in one kernel launch
    /// (pairwise distinct `dsts`, disjoint from `srcs`, no host round-trip for game state). When
    /// `rng_salts` is `Some`, each non-zero `rng_salts[k]` is SplitMix64-mixed into destination
    /// `k`'s `gameplay_seed` and `random_hash` (`has_random_hash = 1`).
    pub fn clone_pairs(
        &mut self,
        srcs: &[usize],
        dsts: &[usize],
        rng_salts: Option<&[u64]>,
    ) -> Result<(), String> {
        self.usable()?;
        let (s_i32, d_i32) =
            crate::device::validate_clone_pairs(self.slots.len(), srcs, dsts, rng_salts)?;
        if s_i32.is_empty() {
            return Ok(());
        }
        let cloned = self.device.clone_pairs_checked(&s_i32, &d_i32, rng_salts);
        self.broke_on(cloned)?;
        // Pairwise-distinct `dsts` are disjoint from `srcs`, so reading `self.slots[src]` while
        // updating `self.slots[dst]` has no aliasing across pairs.
        self.mirror_cloned_pairs(srcs, dsts);
        Ok(())
    }

    /// Copy slot `src` into each slot in `dsts` directly in GPU memory (no host round-trip for
    /// game state), matching `engine_fast_batch::Batch::clone_slots`.
    pub fn clone_slots(&mut self, src: usize, dsts: &[usize]) -> Result<(), String> {
        self.usable()?;
        let targets = crate::device::dedup_clone_dsts(self.slots.len(), src, dsts)?;
        if targets.is_empty() {
            return Ok(());
        }
        let s_i32 = vec![src as i32; targets.len()];
        let d_i32: Vec<i32> = targets.iter().map(|&d| d as i32).collect();
        let cloned = self.device.clone_pairs_checked(&s_i32, &d_i32, None);
        self.broke_on(cloned)?;
        let srcs = vec![src; targets.len()];
        self.mirror_cloned_pairs(&srcs, &targets);
        Ok(())
    }

    fn mirror_cloned_pairs(&mut self, srcs: &[usize], dsts: &[usize]) {
        for (&src, &dst) in srcs.iter().zip(dsts.iter()) {
            let status = self.slots[src].status;
            let winner = self.slots[src].winner;
            let config = self.slots[src].config.clone();
            let tiles = self.slots[src].tiles;
            // When `stale` and `config.is_some()`, `sync()` will re-read status/reason/winner/moves
            // from the device before any host call can observe them; avoid cloning stale host
            // vectors in hot device-loop cloning.
            let copy_host_state = !self.stale || config.is_none();
            let reason = if copy_host_state {
                self.slots[src].reason.clone()
            } else {
                String::new()
            };
            let moves = if copy_host_state {
                self.slots[src].moves.clone()
            } else {
                Vec::new()
            };
            let d = &mut self.slots[dst];
            d.status = status;
            d.winner = winner;
            d.config = config;
            d.tiles = tiles;
            d.start = None;
            if copy_host_state {
                d.reason = reason;
                d.moves = moves;
            } else {
                d.reason.clear();
                d.moves.clear();
            }
        }
        self.views = HostViews::default();
    }

    /// A failed call's error, kept so that every later call fails too.
    fn broke_on<T>(&mut self, r: Result<T, String>) -> Result<T, String> {
        if let Err(e) = &r {
            self.broken.get_or_insert_with(|| e.clone());
        }
        r
    }

    fn usable(&self) -> Result<(), String> {
        if self.in_flight {
            return Err("a device step is in flight: step_wait first".into());
        }
        match &self.broken {
            Some(e) => Err(format!("the batch stopped on an earlier error: {e}")),
            None => Ok(()),
        }
    }

    /// `reset` of distinct slots in range. When `read_host` is false, marks the host mirror stale
    /// and skips the full-batch D2H `take_in` (`read_slots` + `read_rows`).
    fn reset_checked<M: Clone + Into<Match>>(
        &mut self,
        games: &[(usize, M)],
        read_host: bool,
    ) -> Result<(), String> {
        if !read_host {
            // from here the host's copy of the slots is not the device's
            self.views = HostViews::default();
            self.stale = true;
        }
        let mut games: Vec<&(usize, M)> = games.iter().collect();
        games.sort_by_key(|(slot, _)| *slot);
        let mut index = vec![SKIP; self.slots.len()];
        for round in games.chunks(RESET_ROUND) {
            let configs: Vec<Match> = round.iter().map(|(_, c)| c.clone().into()).collect();
            let per_page = round.len().div_ceil(self.workers);
            let slots: Vec<usize> = round.iter().map(|(k, _)| *k).collect();
            let mut at = 0;
            for page in self.rules.pages(&configs, self.workers, per_page) {
                let n = page.left();
                self.place(&page, &slots[at..at + n], &mut index)?;
                at += n;
            }
        }
        if read_host {
            self.run(&index)
        } else {
            self.device.run_slots(&index)
        }
    }

    /// Start games in the background, after any queued before, for `restart_finished`. Every
    /// queued game's block is held on the host until it is used (68 KB at 11 x 11), so the
    /// caller bounds the queue. Games must be on the batch's largest board, which the device
    /// arrays need.
    pub fn queue<M: Into<Match>>(&mut self, games: Vec<M>) -> Result<(), String> {
        let games: Vec<Match> = games.into_iter().map(Into::into).collect();
        let tiles = self.rules.caps.0;
        if let Some(m) = games.iter().find(|m| m.config.size * m.config.size != tiles) {
            return Err(format!(
                "a queued game of side {} on a batch of {tiles} tiles",
                m.config.size
            ));
        }
        let (rules, workers) = (&self.rules, self.workers);
        self.bank
            .get_or_insert_with(|| Bank::new(rules.clone(), workers))
            .queue(games);
        Ok(())
    }

    /// Games queued and not yet started in a slot.
    pub fn queued(&self) -> usize {
        self.bank.as_ref().map_or(0, Bank::len)
    }

    /// Of the games `queued`, those already built (the next in queue order, none missing).
    pub fn ready(&self) -> Result<usize, String> {
        self.bank.as_ref().map_or(Ok(0), Bank::ready)
    }

    /// Give every slot not playing on the device (in slot order) the next queued game (in
    /// queue order), as `reset` with those slots and configurations would; slots past the
    /// queue's end are left as they are. With `wait`, a game still being started is waited
    /// for; without, only the `ready` games are used (which then depends on the threads'
    /// timing; each slot's game does not). A slot whose game was refused or failed is restarted
    /// too, and stopped. The device then holds the new games' statuses, lists and views; the
    /// other slots are untouched; the host calls see them after `sync`. Returns the slots
    /// restarted, in the order their games were queued.
    pub fn restart_finished(&mut self, wait: bool) -> Result<Vec<usize>, String> {
        self.usable()?;
        let r = self.restart_unchecked(wait);
        self.broke_on(r)
    }

    fn restart_unchecked(&mut self, wait: bool) -> Result<Vec<usize>, String> {
        let mut status = vec![0i32; self.slots.len()];
        let x = self.device.exports();
        self.device.read(x.status, &mut status)?;
        let finished: Vec<usize> = (0..self.slots.len())
            .filter(|&k| status_of(status[k]) != Status::Playing || self.slots[k].config.is_none())
            .collect();
        let Some(mut bank) = self.bank.take() else {
            return Ok(Vec::new());
        };
        let n = match if wait { Ok(bank.len()) } else { bank.ready() } {
            Ok(queued) => finished.len().min(queued),
            Err(e) => {
                self.bank = Some(bank);
                return Err(e);
            }
        };
        if n == 0 {
            self.bank = Some(bank);
            return Ok(Vec::new());
        }
        // from here the host's copy of the slots is not the device's
        self.views = HostViews::default();
        self.stale = true;
        let mut index = vec![SKIP; self.slots.len()];
        let mut at = 0;
        let mut placed = Ok(());
        while at < n && placed.is_ok() {
            placed = match bank.front() {
                Ok(Some(page)) => {
                    let take = page.left().min(n - at);
                    let r = self.place(page, &finished[at..at + take], &mut index);
                    bank.took(take);
                    at += take;
                    r
                }
                Ok(None) => unreachable!("n games are queued"),
                Err(e) => Err(e),
            };
        }
        self.bank = Some(bank);
        // an error here is the device's (a failed copy) or a bank worker's panic: the slots
        // may be part placed, so the batch stops (`broken`)
        placed?;
        self.device.run_slots(&index)?;
        Ok(finished[..n].to_vec())
    }

    /// Put the next `slots.len()` games of `page` (from its `taken`) into `slots`: upload the
    /// blocks of those that started, run by run of consecutive games, and mark them in `index`
    /// for the device to take in (-2), or stop the slot with the host's status (-3 refused, -4
    /// failed). The caller marks them taken.
    fn place(&mut self, page: &Page, slots: &[usize], index: &mut [i32]) -> Result<(), String> {
        let first = page.taken;
        let mut run = first;
        let caps_tiles = self.rules.caps.0 as usize;
        for (i, &k) in slots.iter().enumerate() {
            let game = first + i;
            let s = &page.started[game];
            let code = apply_place_outcome(
                &mut self.slots[k],
                &s.config,
                &s.outcome,
                caps_tiles,
                &mut self.mixed_boards,
            );
            index[k] = code;
            if code <= -3 {
                self.upload_run(page, slots, first, run, game)?;
                run = game + 1;
            }
        }
        self.upload_run(page, slots, first, run, first + slots.len())
    }

    /// Upload games `from..to` of `page`, which go to `slots[from - first..to - first]`.
    fn upload_run(
        &mut self,
        page: &Page,
        slots: &[usize],
        first: usize,
        from: usize,
        to: usize,
    ) -> Result<(), String> {
        if from == to {
            return Ok(());
        }
        self.device
            .upload_words(&slots[from - first..to - first], page.blocks(from, to))
    }

    /// Apply one move per slot, as `Batch::step`.
    pub fn step(&mut self, moves: &[i32], applied: &mut [Applied]) -> Result<(), String> {
        if moves.len() != self.slots.len() || applied.len() != self.slots.len() {
            return Err("one move and one result per slot".into());
        }
        self.sync()?;
        let mut index = vec![SKIP; self.slots.len()];
        for (k, slot) in self.slots.iter().enumerate() {
            applied[k] = if moves[k] == SKIP {
                Applied::Skipped
            } else if slot.status == Status::Playing
                && (0..slot.moves.len() as i32).contains(&moves[k])
            {
                index[k] = moves[k];
                Applied::Stepped
            } else {
                Applied::Rejected
            };
        }
        self.run(&index)
    }

    /// One decision per slot from `actions`, one i32 per slot in GPU 0 memory (a policy's
    /// output; -1 skips), on the device alone: the views, lists and statuses stay there
    /// (`exports`) and only the status word comes back: slots not playing afterwards, slots
    /// that stopped in this call. Per slot: applied 0 skipped, 1 stepped, 2 rejected (not
    /// playing, or no such row), in `exports().applied`. The host calls see the result after
    /// `sync`.
    pub fn step_device(&mut self, actions: u64, bytes: u64) -> Result<[u32; 2], String> {
        self.begin_step()?;
        self.device.step_device(actions, bytes)
    }

    /// `step_device` without waiting, so the host and other streams (a policy acting on
    /// another batch) run while it does: the step and its status word's copy are queued on the
    /// batch's stream, and `step_wait` returns the word. The results are the same. `actions`
    /// must be complete when the step runs (written by `random_actions`, on the default stream,
    /// or waited for). Until `step_wait`, the batch's other device calls are refused. The
    /// step overlaps only work on non-blocking streams: anything on the default stream (a
    /// policy left on PyTorch's default stream, a synchronous copy) waits for it, and it for them.
    pub fn step_launch(&mut self, actions: u64, bytes: u64) -> Result<(), String> {
        self.begin_step()?;
        self.device.step_launch(actions, bytes)?;
        self.in_flight = true;
        Ok(())
    }

    /// Wait for the last `step_launch` and return its status word (as `step_device`'s).
    pub fn step_wait(&mut self) -> Result<[u32; 2], String> {
        if !self.in_flight {
            return Err("step_wait: no step launched".into());
        }
        self.in_flight = false;
        self.device.step_wait()
    }

    fn begin_step(&mut self) -> Result<(), String> {
        self.usable()?;
        self.exports()?;
        self.stale = true;
        self.views = HostViews::default();
        Ok(())
    }

    /// The device arrays (`DeviceBatch::exports`), whose planes have one layout only while every
    /// game is on the batch's largest board (`cells` tiles; refused otherwise).
    pub fn exports(&mut self) -> Result<crate::device::Exports, String> {
        if self.mixed_boards {
            return Err("the device arrays need every game on the batch's largest board".into());
        }
        Ok(self.device.exports())
    }

    /// The bytes copied to and from the host by this batch's calls so far.
    pub fn traffic(&self) -> (u64, u64) {
        self.device.traffic()
    }

    /// The attack preview of each legal row of `slot` (copied from the device; made with
    /// `Outputs::previews`), as the CPU batch's `previews`.
    pub fn previews(&mut self, slot: usize) -> Result<Vec<[i16; 4]>, String> {
        self.sync()?;
        let x = self.device.exports();
        if x.previews == 0 {
            return Err("the batch was made without previews".into());
        }
        let mut out = vec![[0i16; 4]; self.slots[slot].moves.len()];
        self.device
            .read(x.previews + slot as u64 * x.max_rows as u64 * 8, &mut out)?;
        Ok(out)
    }

    /// `len` entries of `slot` from the exported array at `base` (`per_slot` entries a slot),
    /// copied from the device; None when the slot is not playing. Refused when the batch was
    /// made without `what`.
    fn read_slot<T: Copy + Default>(
        &mut self,
        base: u64,
        per_slot: usize,
        len: usize,
        slot: usize,
        what: &str,
    ) -> Result<Option<Vec<T>>, String> {
        self.sync()?;
        if base == 0 {
            return Err(format!("the batch was made without {what}"));
        }
        let s = &self.slots[slot];
        if s.config.is_none() || s.status != Status::Playing {
            return Ok(None);
        }
        let mut out = vec![T::default(); len];
        let at = (slot * per_slot * std::mem::size_of::<T>()) as u64;
        self.device.read(base + at, &mut out)?;
        Ok(Some(out))
    }

    /// Plane `p` of `slot` (made with it in `Outputs::planes`), as the CPU batch's `plane`.
    pub fn plane(&mut self, slot: usize, p: Plane) -> Result<Option<Vec<i16>>, String> {
        let x = self.device.exports();
        // a slot's plane starts at its `cells` and has one entry per tile of its own board
        let tiles = self.slots[slot].tiles;
        self.read_slot(x.plane_outputs[p as usize], x.cells as usize, tiles, slot, p.name())
    }

    /// The income of `slot` (made with `Outputs::income`), as the CPU batch's `income`.
    pub fn income(&mut self, slot: usize) -> Result<Option<i32>, String> {
        let x = self.device.exports();
        Ok(self
            .read_slot::<i32>(x.income, 1, 1, slot, "income")?
            .map(|v| v[0]))
    }

    /// The city scores of `slot` (made with `Outputs::city_score`), as the CPU batch's.
    pub fn city_score(&mut self, slot: usize) -> Result<Option<Vec<i32>>, String> {
        let x = self.device.exports();
        let tiles = self.slots[slot].tiles;
        self.read_slot(x.city_score, x.cells as usize, tiles, slot, "city_score")
    }

    /// The progression row of `slot` (made with `Outputs::progression`), as the CPU batch's.
    pub fn progression(&mut self, slot: usize) -> Result<Option<Vec<i32>>, String> {
        let x = self.device.exports();
        let len = progression_len(self.max_seats());
        self.read_slot(x.progression, len, len, slot, "progression")
    }

    /// The scoreboard row of `slot` (made with `Outputs::scoreboard`), as the CPU batch's.
    pub fn scoreboard(&mut self, slot: usize) -> Result<Option<Vec<i64>>, String> {
        let x = self.device.exports();
        let len = 2 * self.max_seats();
        self.read_slot(x.scoreboard, len, len, slot, "scoreboard")
    }

    /// The benchmark's on-device random policy into `actions`.
    pub fn random_actions(
        &mut self,
        seed: u64,
        actions: &crate::device::Buffer,
    ) -> Result<(), String> {
        self.device.random_actions(seed, actions, THREADS)
    }

    pub fn status(&self, slot: usize) -> Status {
        assert!(!self.stale, "after device calls, sync before the host calls");
        self.slots[slot].status
    }

    pub fn reason(&self, slot: usize) -> &str {
        assert!(!self.stale, "after device calls, sync before the host calls");
        &self.slots[slot].reason
    }

    pub fn winner(&self, slot: usize) -> i32 {
        assert!(!self.stale, "after device calls, sync before the host calls");
        self.slots[slot].winner
    }

    /// The slot's teams and winning team (`TeamRow::EMPTY` for a slot without a game), read
    /// from the device on the first call after a reset or step: 32 bytes a slot and nothing
    /// else, so a device loop can ask without a `sync`.
    fn team_row(&mut self, slot: usize) -> Result<TeamRow, String> {
        self.usable()?;
        if self.views.teams.is_none() {
            self.views.teams = Some(self.device.read_teams()?);
        }
        Ok(self.views.teams.as_ref().unwrap()[slot])
    }

    /// The team that has won, once the slot has ended, as `Batch::winning_team`.
    pub fn winning_team(&mut self, slot: usize) -> Result<Option<u8>, String> {
        let team = self.team_row(slot)?.winning_team;
        Ok(u8::try_from(team).ok())
    }

    /// The winning team's living seats, as `Batch::winning_seats`.
    pub fn winning_seats(&mut self, slot: usize) -> Result<Vec<i32>, String> {
        Ok(self.team_row(slot)?.seats())
    }

    /// Each seat's team, as `Batch::team_ids`.
    pub fn team_ids(&mut self, slot: usize) -> Result<Vec<u8>, String> {
        Ok(self.team_row(slot)?.teams())
    }

    pub fn moves(&self, slot: usize) -> &[Row] {
        assert!(!self.stale, "after device calls, sync before the host calls");
        &self.slots[slot].moves
    }

    /// The view of the player to move in a playing slot; every slot's view is read from the
    /// device on the first call after a reset or step.
    pub fn view(&mut self, slot: usize) -> Result<Option<&View>, String> {
        self.sync()?;
        if self.views.mover.is_none() {
            let (views, _) = self.device.read_views()?;
            let mut out = Vec::with_capacity(views.len());
            for k in 0..views.len() {
                out.push(match self.slots[k].status {
                    Status::Playing => Some(views.to_view(k)?),
                    _ => None,
                });
            }
            self.views.mover = Some(out);
        }
        Ok(self.views.mover.as_ref().unwrap()[slot].as_ref())
    }

    /// The view of the next seat after the player to move in a playing slot, as the CPU
    /// batch's `other_view` (the privileged critic's input). Needs `Outputs::other_view`.
    pub fn other_view(&mut self, slot: usize) -> Result<Option<&View>, String> {
        self.sync()?;
        if self.views.other.is_none() {
            let views = self.device.read_other_views()?;
            let mut out = Vec::with_capacity(views.len());
            for k in 0..views.len() {
                let shown = self.slots[k].status == Status::Playing && views.viewer(k) >= 0;
                out.push(shown.then(|| views.to_view(k)).transpose()?);
            }
            self.views.other = Some(out);
        }
        Ok(self.views.other.as_ref().unwrap()[slot].as_ref())
    }

    /// The game in a slot, rebuilt from its block (for tests that compare states, and
    /// `export_state`). City names and viewer memory are those of the game's start.
    pub fn game(&mut self, slot: usize) -> Result<Option<Game>, String> {
        self.sync()?;
        let s = self.slots.get_mut(slot).ok_or("slot out of range")?;
        let Some(origin) = s.config.as_ref() else {
            return Ok(None);
        };
        if s.start.is_none() {
            s.start = Some(match origin {
                Origin::Config(config) => Arc::new(reset::reset_match(
                    config,
                    &self.rules.catalog,
                    &self.rules.tables,
                )?),
                Origin::Game(g) => g.clone(),
            });
        }
        let block = self.device.download(slot)?;
        device::from_device(&block, s.start.as_ref().unwrap()).map(Some)
    }

    /// `load_game` of the shadow game `Game::from_view` builds from `view`, `extras` and the
    /// belief `fill`, as `Batch::load_view`.
    pub fn load_view(
        &mut self,
        slot: usize,
        view: &View,
        config: &ViewConfig,
        extras: &Extras,
        fill: &Fill,
    ) -> Result<(), String> {
        if slot >= self.slots.len() {
            return Err("slot out of range".into());
        }
        let game = Game::from_view(
            view,
            config,
            extras,
            fill,
            &self.rules.catalog,
            &self.rules.tables,
        )?;
        self.load_game(slot, game)
    }

    /// `load_view` into `dst` of what the player to move in `src` sees, as
    /// `Batch::load_view_of`: `src`'s view, legal rows and embassy rows, its game's conditions,
    /// and `fill` for the rest.
    pub fn load_view_of(&mut self, dst: usize, src: usize, fill: &Fill) -> Result<(), String> {
        if dst >= self.slots.len() || src >= self.slots.len() {
            return Err("slot out of range".into());
        }
        self.sync()?;
        if self.slots[src].status != Status::Playing {
            return Err("the source slot holds no game in play".into());
        }
        let game = self.game(src)?.ok_or("the source slot holds no game")?;
        let view = self
            .view(src)?
            .ok_or("the source slot has no view")?
            .clone();
        let moves = self.moves(src).to_vec();
        let config = ViewConfig::of(&game).ok_or("the source game records no conditions")?;
        let embassies = from_view::embassies(&game, &view);
        let told;
        let fill = match from_view::teams(&game) {
            teams @ Some(_) if fill.teams.is_none() => {
                told = Fill {
                    teams,
                    ..fill.clone()
                };
                &told
            }
            _ => fill,
        };
        let extras = Extras {
            moves: Some(&moves),
            embassies: &embassies,
        };
        self.load_view(dst, &view, &config, &extras, fill)
    }

    /// The state of the game in `slot` as JSON (`Game::export` of `game`), which `load_state`
    /// takes back; None when the slot holds no game.
    pub fn export_state(&mut self, slot: usize) -> Result<Option<serde_json::Value>, String> {
        Ok(self.game(slot)?.map(|g| g.export()))
    }

    /// Put `game` into `slot`, replacing what was there, as `Batch::load_game`: uploaded as a
    /// block and run once on the device, so the slot's status, list and view are ready (and
    /// equal to the CPU batch's for the same game). A game that does not fit the batch's blocks
    /// refuses the slot; a game made for other rules is refused with an error.
    pub fn load_game(&mut self, slot: usize, game: Game) -> Result<(), String> {
        self.sync()?;
        if slot >= self.slots.len() {
            return Err("slot out of range".into());
        }
        if let Some(sha) = game.rules_sha256() {
            let engine_fast::tables::Source::Own { sha256, .. } = self.rules.tables.source();
            if sha != sha256 {
                return Err("the state names other rules than the batch's".into());
            }
        }
        let mut index = vec![SKIP; self.slots.len()];
        let block = seats_fit(seats_of(&game), self.rules.max_seats)
            .and_then(|()| device::to_device_with(&game, self.rules.caps.0, self.rules.caps.1));
        let s = &mut self.slots[slot];
        s.moves.clear();
        s.winner = 0;
        s.reason.clear();
        s.start = None;
        match block {
            Ok(block) => {
                let tiles = game.tiles.len();
                self.mixed_boards |= tiles != self.rules.caps.0 as usize;
                s.config = Some(Origin::Game(Arc::new(game)));
                s.tiles = tiles;
                index[slot] = -2;
                let r = self.device.upload_words(&[slot], block.words());
                self.broke_on(r)?;
            }
            Err(reason) => {
                // the device stops the slot too: it exports nothing of the game it held
                index[slot] = -3;
                s.status = Status::Refused;
                s.reason = reason;
                s.config = None;
            }
        }
        let r = self.run(&index);
        self.broke_on(r)
    }

    /// `load_game` of a state exported as JSON (`export_state`, `Game::export`).
    pub fn load_state(&mut self, slot: usize, state: &serde_json::Value) -> Result<(), String> {
        if slot >= self.slots.len() {
            return Err("slot out of range".into());
        }
        let game = Game::import(state)?;
        self.load_game(slot, game)
    }

    /// Copy slots on the device, as `Batch::copy_slots`: for each `(dst, src)`, slot `dst`
    /// becomes slot `src` as it stood before the call (block, legal list, views, status and
    /// every exported output), so both play on identically. Destinations distinct; a source may
    /// be copied to many slots and a destination may also be a source. Only the slot lists
    /// cross to the device: two launches whatever the number of copies.
    pub fn copy_slots(&mut self, pairs: &[(usize, usize)]) -> Result<(), String> {
        self.usable()?;
        let n = self.slots.len();
        let mut sources: Vec<usize> = Vec::new();
        let mut at = vec![usize::MAX; n];
        let (mut dst, mut which) = (Vec::with_capacity(pairs.len()), Vec::new());
        for &(d, src) in pairs {
            if d >= n || src >= n {
                return Err("slot out of range".into());
            }
            if at[src] == usize::MAX {
                at[src] = sources.len();
                sources.push(src);
            }
            dst.push(d);
            which.push(at[src]);
        }
        self.device.copy_slots(&sources, &dst, &which)?;
        // the host's copies of the slots follow: current, or stale with the device's
        let copies: Vec<Slot> = pairs
            .iter()
            .map(|&(_, src)| self.slots[src].clone())
            .collect();
        for (&(d, _), copy) in pairs.iter().zip(copies) {
            self.slots[d] = copy;
        }
        self.views = HostViews::default();
        Ok(())
    }

    /// Copy slot `src` into every slot of `dst` (`copy_slots` with one source): one root
    /// fanned out to a search's slots in one call.
    pub fn clone_slot(&mut self, src: usize, dst: &[usize]) -> Result<(), String> {
        let pairs: Vec<(usize, usize)> = dst.iter().map(|&d| (d, src)).collect();
        self.copy_slots(&pairs)
    }

    /// Save `slots` (repeats allowed) in device memory, for `restore`: one launch, and only
    /// the slot list crosses to the device.
    pub fn snapshot(&mut self, slots: &[usize]) -> Result<GpuSnapshot, String> {
        self.usable()?;
        let n = self.slots.len();
        if slots.iter().any(|&k| k >= n) {
            return Err("slot out of range".into());
        }
        let count = u64::try_from(slots.len().max(1)).map_err(|_| "snapshot size overflow")?;
        let bytes = self
            .device
            .slot_bytes()
            .checked_mul(count)
            .ok_or("snapshot size overflow")?;
        let buffer = crate::device::Buffer::new(bytes)?;
        self.device.save_slots(slots, &buffer)?;
        Ok(GpuSnapshot {
            batch: self.id,
            stale: self.stale,
            slots: slots.iter().map(|&k| self.slots[k].clone()).collect(),
            buffer,
        })
    }

    /// Write saved slot `which[k]` of `snap` into slot `slots[k]`, for each k (the slots
    /// distinct): each is then exactly as it was saved. The snapshot is kept, so it can be
    /// restored again; it must come from this batch.
    pub fn restore(
        &mut self,
        snap: &GpuSnapshot,
        slots: &[usize],
        which: &[usize],
    ) -> Result<(), String> {
        self.usable()?;
        if snap.batch != self.id {
            return Err("a snapshot of another batch".into());
        }
        self.device
            .restore_slots(slots, which, snap.slots.len(), &snap.buffer)?;
        for (&k, &w) in slots.iter().zip(which) {
            self.slots[k] = snap.slots[w].clone();
        }
        // host copies saved stale are read again from the device on the next host call
        self.stale |= snap.stale;
        self.views = HostViews::default();
        Ok(())
    }

    /// Every slot's legal-list capacity.
    pub fn max_rows(&self) -> usize {
        self.device.max_rows()
    }

    /// The device memory one saved slot takes in a `snapshot` (its game block, legal list,
    /// view and outputs; not the scratch the next step rewrites).
    pub fn slot_bytes(&self) -> u64 {
        self.device.slot_bytes()
    }
}
