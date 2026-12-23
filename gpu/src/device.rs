//! A batch of game blocks that stays in GPU memory (`kernel/device.cu`). Blocks are uploaded
//! into slots, kernels run over all slots, and outputs are read back when asked for.

use crate::outputs::TeamRow;
use crate::state::{self, Block, EfGame};
use crate::step::EfMove;
use crate::tables::{DeviceTables, EfTables, KernelResult};
use crate::view::{EfView, Views};
use engine_fast_batch::outputs::{Plane, OUTPUTS, VIEW_SEATS};
use std::os::raw::c_void;

extern "C" {
    fn ef_cuda_create(
        games: i32,
        tile_cap: i32,
        unit_cap: i32,
        max_rows: i32,
        techs: i32,
        outputs: i32,
        seats: i32,
        error: *mut i32,
    ) -> *mut c_void;
    fn ef_cuda_exports(device: *mut c_void, x: *mut Exports) -> i32;
    fn ef_cuda_slot_bytes(device: *mut c_void) -> u64;
    fn ef_cuda_save_slots(device: *mut c_void, count: i32, slots: *const i32, to: u64) -> i32;
    fn ef_cuda_restore_slots(
        device: *mut c_void,
        count: i32,
        slots: *const i32,
        which: *const i32,
        saved: i32,
        from: u64,
    ) -> i32;
    fn ef_cuda_copy_slots(
        device: *mut c_void,
        nsources: i32,
        sources: *const i32,
        count: i32,
        dst: *const i32,
        which: *const i32,
    ) -> i32;
    fn ef_cuda_on_device(ptr: u64) -> i32;
    fn ef_cuda_step_device(device: *mut c_void, actions: u64, word: *mut u32) -> i32;
    fn ef_cuda_step_launch(device: *mut c_void, actions: u64) -> i32;
    fn ef_cuda_step_wait(device: *mut c_void, word: *mut u32) -> i32;
    fn ef_cuda_random_actions(device: *mut c_void, seed: u64, actions: u64, threads: i32) -> i32;
    fn ef_cuda_load(rows: i32, repeats: i32) -> i32;
    fn ef_cuda_load_wait() -> i32;
    fn ef_cuda_traffic(device: *mut c_void, to_device: *mut u64, to_host: *mut u64);
    fn ef_cuda_read(device: *mut c_void, from: u64, bytes: u64, to: *mut c_void) -> i32;
    fn ef_cuda_alloc(bytes: u64, ptr: *mut u64) -> i32;
    fn ef_cuda_free(ptr: u64);
    fn ef_cuda_peek(from: u64, bytes: u64, to: *mut c_void) -> i32;
    fn ef_cuda_poke(to: u64, bytes: u64, from: *const c_void) -> i32;
    fn ef_cuda_destroy(device: *mut c_void);
    fn ef_cuda_set_tables(device: *mut c_void, tables: *const EfTables) -> i32;
    fn ef_cuda_upload(
        device: *mut c_void,
        count: i32,
        slots: *const i32,
        games: *const EfGame,
    ) -> i32;
    fn ef_cuda_clone_pairs(
        device: *mut c_void,
        srcs: *const i32,
        dsts: *const i32,
        rng_salts: *const u64,
        count: i32,
    ) -> i32;
    fn ef_cuda_run_views(device: *mut c_void, viewers: *const i32, threads: i32) -> i32;
    fn ef_cuda_read_views(
        device: *mut c_void,
        views: *mut EfView,
        results: *mut KernelResult,
    ) -> i32;
    fn ef_cuda_read_other_views(device: *mut c_void, views: *mut EfView) -> i32;
    fn ef_cuda_memory(free: *mut u64, total: *mut u64) -> i32;
    fn ef_cuda_set_moves(device: *mut c_void, moves: *const EfMove) -> i32;
    fn ef_cuda_run_advance(device: *mut c_void) -> i32;
    fn ef_cuda_read_results(device: *mut c_void, results: *mut KernelResult) -> i32;
    fn ef_cuda_download(device: *mut c_void, slot: i32, game: *mut EfGame) -> i32;
    fn ef_cuda_run_slots(device: *mut c_void, index: *const i32) -> i32;
    fn ef_cuda_read_slots(
        device: *mut c_void,
        status: *mut i32,
        winners: *mut i32,
        results: *mut KernelResult,
        counts: *mut i32,
    ) -> i32;
    fn ef_cuda_read_teams(device: *mut c_void, teams: *mut TeamRow) -> i32;
    fn ef_cuda_read_rows(
        device: *mut c_void,
        offsets: *const i64,
        total: i64,
        rows: *mut crate::menu::Row,
        threads: i32,
    ) -> i32;
}

/// The device addresses and layouts of a batch's exported arrays (`kernel/device.cu`
/// EfExports): slot g's legal rows from `rows + g * menu_stride` (`counts[g]` rows of six i32),
/// its view planes from `tiles + g * view_stride` (`planes` planes of `cells` i16).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Exports {
    pub status: u64,
    pub winners: u64,
    pub counts: u64,
    pub applied: u64,
    pub rows: u64,
    pub tiles: u64,
    pub scalars: u64,
    pub players: u64,
    pub tech: u64,
    /// int16 x 4 per legal row (`max_rows` per slot), or 0 when the batch was made without
    pub previews: u64,
    /// per `Plane` (in `Plane::ALL` order), int16 per tile (`cells` per slot); 0 without
    pub plane_outputs: [u64; Plane::ALL.len()],
    /// int32 per slot; 0 without
    pub income: u64,
    /// int32 per tile (`cells` per slot); 0 without
    pub city_score: u64,
    /// int32 x `progression_len(seats)` per slot; 0 without
    pub progression: u64,
    /// int64 x 2 x `seats` per slot; 0 without
    pub scoreboard: u64,
    /// the other seat's view (`Outputs::other_view`), laid out as `tiles`, `scalars`,
    /// `players` and `tech` (its planes at `other_tiles + g * view_stride`); 0 without
    pub other_tiles: u64,
    pub other_scalars: u64,
    pub other_players: u64,
    pub other_tech: u64,
    pub menu_stride: u64,
    pub view_stride: u64,
    pub max_rows: i32,
    pub planes: i32,
    pub cells: i32,
    pub techs: i32,
    /// the player rows per slot (`DeviceBatch::with_seats`)
    pub seats: i32,
    pub pad: i32,
}

/// The optional outputs a batch computes: each is allocated and computed only when asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outputs {
    /// the attack preview of each legal row
    pub previews: bool,
    /// the view of the next seat after the mover (the privileged critic's input)
    pub other_view: bool,
    /// the income the mover is shown
    pub income: bool,
    /// the score of each city the mover sees
    pub city_score: bool,
    /// the mover's view's progression row
    pub progression: bool,
    /// the scoreboard: `(seat, score)` for every non-Nature player from Turn 0
    pub scoreboard: bool,
    /// per `Plane`, in `Plane::ALL` order
    pub planes: [bool; Plane::ALL.len()],
}

impl Outputs {
    /// The outputs of these names (`OUTPUTS`); refuses an unknown one.
    pub fn named<S: AsRef<str>>(names: &[S]) -> Result<Outputs, String> {
        let mut o = Outputs::default();
        for name in names {
            match name.as_ref() {
                "previews" => o.previews = true,
                "other_view" => o.other_view = true,
                "income" => o.income = true,
                "city_score" => o.city_score = true,
                "progression" => o.progression = true,
                "scoreboard" => o.scoreboard = true,
                n => match Plane::named(n) {
                    Some(p) => o.planes[p as usize] = true,
                    None => return Err(format!("unknown output {n:?}")),
                },
            }
        }
        Ok(o)
    }

    /// Every optional output.
    pub fn all() -> Outputs {
        Outputs::named(&OUTPUTS).expect("every output is known")
    }

    pub fn plane(self, p: Plane) -> bool {
        self.planes[p as usize]
    }

    /// `kernel/device.cu` EF_WANT_*
    fn flags(self) -> i32 {
        let planes = self
            .planes
            .iter()
            .enumerate()
            .map(|(k, &on)| i32::from(on) << (8 + k))
            .fold(0, |a, b| a | b);
        i32::from(self.previews)
            | (i32::from(self.other_view) << 1)
            | (i32::from(self.income) << 2)
            | (i32::from(self.city_score) << 3)
            | (i32::from(self.progression) << 4)
            | (i32::from(self.scoreboard) << 5)
            | planes
    }
}

/// Whether `ptr` is memory on GPU 0 (a policy's output, before a device step reads it).
pub fn on_device(ptr: u64) -> bool {
    // SAFETY: the C side only asks the runtime about the address.
    unsafe { ef_cuda_on_device(ptr) != 0 }
}

/// Device memory outside any batch, for tests and benchmarks; freed on drop.
pub struct Buffer {
    pub ptr: u64,
    pub bytes: u64,
}

impl Buffer {
    pub fn new(bytes: u64) -> Result<Buffer, String> {
        let mut ptr = 0;
        // SAFETY: writes the new address.
        check(unsafe { ef_cuda_alloc(bytes.max(1), &mut ptr) })?;
        Ok(Buffer { ptr, bytes })
    }
    pub fn write<T: Copy>(&mut self, from: &[T]) -> Result<(), String> {
        assert!(std::mem::size_of_val(from) as u64 <= self.bytes);
        // SAFETY: the source slice and a buffer at least as large.
        check(unsafe {
            ef_cuda_poke(
                self.ptr,
                std::mem::size_of_val(from) as u64,
                from.as_ptr().cast(),
            )
        })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: allocated by ef_cuda_alloc and freed once.
        unsafe { ef_cuda_free(self.ptr) }
    }
}

/// Copy `out.len()` values from device address `from` (tests and benchmarks; not counted in any
/// batch's traffic).
pub fn peek<T: Copy + Default>(from: u64, out: &mut [T]) -> Result<(), String> {
    // SAFETY: the C side writes exactly the slice's bytes from device memory the caller names.
    check(unsafe {
        ef_cuda_peek(
            from,
            std::mem::size_of_val(out) as u64,
            out.as_mut_ptr().cast(),
        )
    })
}

/// Per slot after `run_slots`: status, winner, the kernel's result and the number of rows.
pub struct SlotResults {
    pub status: Vec<i32>,
    pub winners: Vec<i32>,
    pub results: Vec<KernelResult>,
    pub counts: Vec<i32>,
}

fn check(code: i32) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("CUDA error {code}"))
    }
}

/// Validate `clone_pairs` arguments: matching lengths, all indices in `0..games`, pairwise
/// distinct `dsts`, and `dsts` disjoint from `srcs` (so every pair executes race-free in parallel).
/// Returns `(srcs_i32, dsts_i32)` ready for `DeviceBatch::clone_pairs_checked`.
pub(crate) fn validate_clone_pairs(
    games: usize,
    srcs: &[usize],
    dsts: &[usize],
    rng_salts: Option<&[u64]>,
) -> Result<(Vec<i32>, Vec<i32>), String> {
    if srcs.len() != dsts.len() {
        return Err("srcs and dsts must have the same length".into());
    }
    if let Some(salts) = rng_salts {
        if salts.len() != srcs.len() {
            return Err("rng_salts must have the same length as srcs and dsts".into());
        }
    }
    let mut is_src = vec![false; games];
    let mut s_i32 = Vec::with_capacity(srcs.len().min(games));
    for &src in srcs {
        *is_src.get_mut(src).ok_or("src slot out of range")? = true;
        s_i32.push(src as i32);
    }
    let mut is_dst = vec![false; games];
    let mut d_i32 = Vec::with_capacity(dsts.len().min(games));
    for &dst in dsts {
        if dst >= games {
            return Err("dst slot out of range".into());
        }
        if is_src[dst] {
            return Err(format!("dst slot {dst} also appears in srcs"));
        }
        if std::mem::replace(&mut is_dst[dst], true) {
            return Err(format!("dst slot {dst} named twice"));
        }
        d_i32.push(dst as i32);
    }
    Ok((s_i32, d_i32))
}

/// Validate `src` and `dsts` for `clone_slots`, returning deduplicated targets with `dst != src`.
pub(crate) fn dedup_clone_dsts(
    games: usize,
    src: usize,
    dsts: &[usize],
) -> Result<Vec<usize>, String> {
    if src >= games {
        return Err("src slot out of range".into());
    }
    let mut seen = vec![false; games];
    seen[src] = true;
    let mut targets = Vec::with_capacity(dsts.len().min(games));
    for &dst in dsts {
        let slot = seen.get_mut(dst).ok_or("dst slot out of range")?;
        if !std::mem::replace(slot, true) {
            targets.push(dst);
        }
    }
    Ok(targets)
}

/// Free and total memory of GPU 0, in bytes.
pub fn memory() -> Result<(u64, u64), String> {
    let (mut free, mut total) = (0, 0);
    // SAFETY: the C side writes the two values.
    check(unsafe { ef_cuda_memory(&mut free, &mut total) })?;
    Ok((free, total))
}

pub struct DeviceBatch {
    handle: *mut c_void,
    games: usize,
    /// every slot's capacities: tiles, units
    caps: (i32, i32),
    /// every slot's legal-list capacity (`menu::DEFAULT_ROWS` unless asked otherwise)
    max_rows: usize,
    /// the seats every slot has room for in the exported arrays
    max_seats: usize,
}

// SAFETY: the handle is owned by this value alone and every call through it takes `&mut
// self` (the `&self` methods read only `games`), so it may move to and be shared with other
// threads. kernel/device.cu uses the CUDA runtime API only, whose primary context is shared by
// every thread of the process; a context made current per thread would end this.
unsafe impl Send for DeviceBatch {}
unsafe impl Sync for DeviceBatch {}

impl DeviceBatch {
    /// Device memory for `games` slots of blocks with room for `caps` (tiles, units), all
    /// zero, with the rule tables uploaded.
    pub fn new(
        games: usize,
        caps: (i32, i32),
        tables: &DeviceTables,
    ) -> Result<DeviceBatch, String> {
        DeviceBatch::with_outputs(games, caps, 0, Outputs::default(), tables)
    }

    /// As `new`, with room for `techs` technology ids per slot in the exported arrays and the
    /// optional `outputs`.
    pub fn with_outputs(
        games: usize,
        caps: (i32, i32),
        techs: usize,
        outputs: Outputs,
        tables: &DeviceTables,
    ) -> Result<DeviceBatch, String> {
        DeviceBatch::with_rows(
            games,
            caps,
            techs,
            outputs,
            crate::menu::DEFAULT_ROWS,
            tables,
        )
    }

    /// As `with_outputs`, with legal lists of `max_rows` rows (a power of two from
    /// `menu::MIN_ROWS` to `menu::MAX_ROWS_LIMIT`): a game whose list outgrows it stops. Each
    /// slot holds `menu::menu_size(max_rows)` bytes of list, and with previews 8 bytes a row.
    pub fn with_rows(
        games: usize,
        caps: (i32, i32),
        techs: usize,
        outputs: Outputs,
        max_rows: usize,
        tables: &DeviceTables,
    ) -> Result<DeviceBatch, String> {
        DeviceBatch::with_seats(games, caps, techs, outputs, max_rows, VIEW_SEATS, tables)
    }

    /// As `with_rows`, with `max_seats` player rows per slot in the exported arrays (4 to 6;
    /// `VIEW_SEATS`, 4, otherwise). The blocks hold six seats whatever it is.
    #[allow(clippy::too_many_arguments)]
    pub fn with_seats(
        games: usize,
        caps: (i32, i32),
        techs: usize,
        outputs: Outputs,
        max_rows: usize,
        max_seats: usize,
        tables: &DeviceTables,
    ) -> Result<DeviceBatch, String> {
        crate::menu::menu_size(max_rows)?;
        let mut error = 0;
        let games_i = i32::try_from(games).map_err(|_| "too many games")?;
        let techs = i32::try_from(techs).map_err(|_| "too many technologies")?;
        // SAFETY: the C side returns a handle it owns, or null with the error code set.
        let handle = unsafe {
            ef_cuda_create(
                games_i,
                caps.0,
                caps.1,
                max_rows as i32,
                techs,
                outputs.flags(),
                max_seats as i32,
                &mut error,
            )
        };
        if handle.is_null() {
            return Err(format!("CUDA error {error}"));
        }
        let batch = DeviceBatch {
            handle,
            games,
            caps,
            max_rows,
            max_seats,
        };
        // SAFETY: a live handle and a valid tables block.
        check(unsafe { ef_cuda_set_tables(handle, &*tables.block) })?;
        Ok(batch)
    }

    pub fn len(&self) -> usize {
        self.games
    }

    /// Every slot's capacities: tiles, units.
    pub fn caps(&self) -> (i32, i32) {
        self.caps
    }

    /// Every slot's legal-list capacity.
    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// The seats every slot has room for in the exported arrays.
    pub fn max_seats(&self) -> usize {
        self.max_seats
    }

    /// Every slot's teams and winning team, from its block, status and winner on the device.
    pub fn read_teams(&mut self) -> Result<Vec<TeamRow>, String> {
        let mut teams = vec![TeamRow::EMPTY; self.games];
        // SAFETY: a live handle; one row per slot.
        check(unsafe { ef_cuda_read_teams(self.handle, teams.as_mut_ptr()) })?;
        Ok(teams)
    }

    pub fn is_empty(&self) -> bool {
        self.games == 0
    }

    /// Put a block of the batch's capacities into a slot.
    pub fn upload(&mut self, slot: usize, game: &Block) -> Result<(), String> {
        assert_eq!(
            (game.tile_cap, game.unit_cap),
            self.caps,
            "a block of the batch's capacities"
        );
        self.upload_words(&[slot], game.words())
    }

    /// Put blocks of the batch's capacities, laid end to end in `words`, into the distinct
    /// `slots`, in one copy and one check.
    pub fn upload_words(&mut self, slots: &[usize], words: &[u64]) -> Result<(), String> {
        let stride = state::block_size(self.caps.0, self.caps.1) / 8;
        assert_eq!(words.len(), slots.len() * stride, "one block per slot");
        let mut seen = vec![false; self.games];
        let mut index = Vec::with_capacity(slots.len());
        for &slot in slots {
            if *seen.get(slot).ok_or("slot out of range")? {
                return Err("a slot uploaded twice in one call".into());
            }
            seen[slot] = true;
            index.push(slot as i32);
        }
        let count = i32::try_from(index.len()).map_err(|_| "too many blocks")?;
        // SAFETY: a live handle, `count` slots and `count` contiguous blocks of the batch's
        // capacities (8-aligned words); the C side checks each block in its slot.
        check(unsafe {
            ef_cuda_upload(
                self.handle,
                count,
                index.as_ptr(),
                words.as_ptr().cast::<EfGame>(),
            )
        })
    }

    /// Copy `srcs[k]` into `dsts[k]` for every `k` directly in GPU memory in one kernel launch
    /// (pairwise distinct `dsts`, disjoint from `srcs`). Non-zero `rng_salts[k]` are
    /// SplitMix64-mixed into destination `k`'s `gameplay_seed` and `random_hash`.
    pub fn clone_pairs(
        &mut self,
        srcs: &[usize],
        dsts: &[usize],
        rng_salts: Option<&[u64]>,
    ) -> Result<(), String> {
        let (s_i32, d_i32) = validate_clone_pairs(self.games, srcs, dsts, rng_salts)?;
        self.clone_pairs_checked(&s_i32, &d_i32, rng_salts)
    }

    /// `clone_pairs` on indices already validated by `validate_clone_pairs`.
    pub(crate) fn clone_pairs_checked(
        &mut self,
        srcs: &[i32],
        dsts: &[i32],
        rng_salts: Option<&[u64]>,
    ) -> Result<(), String> {
        if srcs.is_empty() {
            return Ok(());
        }
        let count = i32::try_from(srcs.len()).map_err(|_| "too many pairs")?;
        let salts_ptr = rng_salts.map_or(std::ptr::null(), <[u64]>::as_ptr);
        // SAFETY: live handle; caller validated in-range srcs/dsts (pairwise distinct dsts
        // disjoint from srcs) and optional rng_salts all of length `count`.
        check(unsafe {
            ef_cuda_clone_pairs(
                self.handle,
                srcs.as_ptr(),
                dsts.as_ptr(),
                salts_ptr,
                count,
            )
        })
    }

    /// Copy slot `src` into every distinct slot in `dsts` directly in GPU memory (skipping `src`).
    pub fn clone_slots(&mut self, src: usize, dsts: &[usize]) -> Result<(), String> {
        let targets = dedup_clone_dsts(self.games, src, dsts)?;
        if targets.is_empty() {
            return Ok(());
        }
        let s_i32 = vec![src as i32; targets.len()];
        let d_i32: Vec<i32> = targets.into_iter().map(|d| d as i32).collect();
        self.clone_pairs_checked(&s_i32, &d_i32, None)
    }

    /// Write every slot's view for its viewer on the device and wait for the kernel.
    pub fn run_views(&mut self, viewers: &[i32], threads_per_block: usize) -> Result<(), String> {
        assert_eq!(viewers.len(), self.games);
        // SAFETY: a live handle and one viewer per slot.
        check(unsafe { ef_cuda_run_views(self.handle, viewers.as_ptr(), threads_per_block as i32) })
    }

    /// The views of the last run and, per slot, the kernel's result code and argument.
    pub fn read_views(&mut self) -> Result<(Views, Vec<KernelResult>), String> {
        let mut views = Views::new(self.games, self.caps.0);
        let mut results = vec![KernelResult::default(); self.games];
        // SAFETY: `views` has room for one view of the batch's tile capacity per slot, which
        // the C side writes; `results` has one result per slot.
        check(unsafe {
            ef_cuda_read_views(self.handle, views.as_mut_ptr(), results.as_mut_ptr())
        })?;
        Ok((views, results))
    }

    /// Every slot's other-seat view, as its last run left it (`Outputs::other_view`; an error
    /// for a batch made without). Only a slot playing after that run has one, and only where
    /// `Views::viewer` is not below zero.
    pub fn read_other_views(&mut self) -> Result<Views, String> {
        let mut views = Views::new(self.games, self.caps.0);
        // SAFETY: `views` has room for one view of the batch's tile capacity per slot, which
        // the C side writes.
        check(unsafe { ef_cuda_read_other_views(self.handle, views.as_mut_ptr()) })?;
        Ok(views)
    }
}

impl DeviceBatch {
    /// The move each slot takes on the next `run_advance`.
    pub fn set_moves(&mut self, moves: &[EfMove]) -> Result<(), String> {
        assert_eq!(moves.len(), self.games);
        // SAFETY: a live handle and one move per slot.
        check(unsafe { ef_cuda_set_moves(self.handle, moves.as_ptr()) })
    }

    /// One decision in every slot whose last check passed, waiting for the kernel; the blocks
    /// stay on the device.
    pub fn run_advance(&mut self) -> Result<(), String> {
        // SAFETY: a live handle.
        check(unsafe { ef_cuda_run_advance(self.handle) })
    }

    /// The kernel's result per slot from the last `run_advance`.
    pub fn read_results(&mut self) -> Result<Vec<KernelResult>, String> {
        let mut out = vec![KernelResult::default(); self.games];
        // SAFETY: a live handle and one result per slot.
        check(unsafe { ef_cuda_read_results(self.handle, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// One slot's block.
    pub fn download(&mut self, slot: usize) -> Result<Block, String> {
        let mut g = Block::new(self.caps.0, self.caps.1);
        let slot = i32::try_from(slot).map_err(|_| "slot out of range")?;
        // SAFETY: a live handle and one block of the batch's capacities to write.
        check(unsafe { ef_cuda_download(self.handle, slot, g.as_mut_ptr()) })?;
        Ok(g)
    }
}

impl DeviceBatch {
    /// Run every slot by its entry of `index` (`kernel/device.cu` k_slots_advance: -2 refresh after an
    /// upload, -1 leave, k take row k) and wait.
    pub fn run_slots(&mut self, index: &[i32]) -> Result<(), String> {
        assert_eq!(index.len(), self.games);
        // SAFETY: a live handle and one entry per slot.
        check(unsafe { ef_cuda_run_slots(self.handle, index.as_ptr()) })
    }

    pub fn read_slots(&mut self) -> Result<SlotResults, String> {
        let n = self.games;
        let mut out = SlotResults {
            status: vec![0; n],
            winners: vec![0; n],
            results: vec![KernelResult::default(); n],
            counts: vec![0; n],
        };
        // SAFETY: a live handle and one entry per slot in each array.
        check(unsafe {
            ef_cuda_read_slots(
                self.handle,
                out.status.as_mut_ptr(),
                out.winners.as_mut_ptr(),
                out.results.as_mut_ptr(),
                out.counts.as_mut_ptr(),
            )
        })?;
        Ok(out)
    }

    /// Every slot's rows from the last run, packed in slot order (`counts` from `read_slots`).
    pub fn read_rows(
        &mut self,
        counts: &[i32],
        threads_per_block: usize,
    ) -> Result<Vec<crate::menu::Row>, String> {
        assert_eq!(counts.len(), self.games);
        let mut offsets = Vec::with_capacity(self.games);
        let mut total = 0i64;
        for &c in counts {
            offsets.push(total);
            total += i64::from(c);
        }
        let mut rows = vec![[0i32; 6]; total as usize];
        // SAFETY: a live handle, one offset per slot, room for `total` rows.
        check(unsafe {
            ef_cuda_read_rows(
                self.handle,
                offsets.as_ptr(),
                total,
                rows.as_mut_ptr(),
                threads_per_block as i32,
            )
        })?;
        Ok(rows)
    }
}

impl DeviceBatch {
    /// The exported arrays' device addresses and layouts (fixed while the batch lives).
    pub fn exports(&mut self) -> Exports {
        let mut x = Exports::default();
        // SAFETY: a live handle; the C side fills the struct.
        unsafe { ef_cuda_exports(self.handle, &mut x) };
        x
    }

    /// One decision per slot from `actions`, one i32 per slot in GPU memory (-1 skips), and
    /// the status word: slots not playing afterwards, slots that stopped in this call. Refused
    /// unless `actions` is device memory of at least `bytes` bytes holding one i32 per slot.
    pub fn step_device(&mut self, actions: u64, bytes: u64) -> Result<[u32; 2], String> {
        self.check_actions(actions, bytes)?;
        let mut word = [0u32; 2];
        // SAFETY: a live handle, actions checked above, two words written.
        check(unsafe { ef_cuda_step_device(self.handle, actions, word.as_mut_ptr()) })?;
        Ok(word)
    }

    /// `step_device` without its waits: the step goes on the batch's stream after the batch's
    /// earlier work, and `step_wait` returns the word. `actions` must be complete when the step
    /// runs: written by `random_actions`, on the default stream, or waited for. One at a time.
    pub fn step_launch(&mut self, actions: u64, bytes: u64) -> Result<(), String> {
        self.check_actions(actions, bytes)?;
        // SAFETY: a live handle and actions checked above.
        check(unsafe { ef_cuda_step_launch(self.handle, actions) })
    }

    /// Wait for the last `step_launch` and return its status word.
    pub fn step_wait(&mut self) -> Result<[u32; 2], String> {
        let mut word = [0u32; 2];
        // SAFETY: a live handle; two words written.
        check(unsafe { ef_cuda_step_wait(self.handle, word.as_mut_ptr()) })?;
        Ok(word)
    }

    fn check_actions(&self, actions: u64, bytes: u64) -> Result<(), String> {
        if bytes < 4 * self.games as u64 || !on_device(actions) || !actions.is_multiple_of(4) {
            return Err("actions: one aligned i32 per slot in GPU 0 memory".into());
        }
        Ok(())
    }

    /// The benchmark's policy (a random legal row per playing slot, never Resign) into
    /// `actions`, device memory of one i32 per slot.
    pub fn random_actions(
        &mut self,
        seed: u64,
        actions: &Buffer,
        threads_per_block: usize,
    ) -> Result<(), String> {
        assert!(actions.bytes >= 4 * self.games as u64);
        // SAFETY: a live handle and a device buffer of one i32 per slot.
        check(unsafe {
            ef_cuda_random_actions(self.handle, seed, actions.ptr, threads_per_block as i32)
        })
    }

    /// Copy `out.len()` values from `from`, an address inside one of the batch's exported
    /// arrays, to the host (counted in `traffic`).
    pub fn read<T: Copy>(&mut self, from: u64, out: &mut [T]) -> Result<(), String> {
        // SAFETY: a live handle; the C side writes exactly the slice's bytes.
        check(unsafe {
            ef_cuda_read(
                self.handle,
                from,
                std::mem::size_of_val(out) as u64,
                out.as_mut_ptr().cast(),
            )
        })
    }

    /// The bytes this batch's calls have copied to and from the host so far.
    pub fn traffic(&self) -> (u64, u64) {
        let (mut to_device, mut to_host) = (0, 0);
        // SAFETY: a live handle; two values written.
        unsafe { ef_cuda_traffic(self.handle, &mut to_device, &mut to_host) };
        (to_device, to_host)
    }
}

/// Slot lists as the C side takes them, each slot checked against the batch.
fn slot_list(slots: &[usize], games: usize) -> Result<Vec<i32>, String> {
    slots
        .iter()
        .map(|&k| {
            (k < games)
                .then_some(k as i32)
                .ok_or_else(|| "slot out of range".to_owned())
        })
        .collect()
}

impl DeviceBatch {
    /// The bytes one slot takes packed (`save_slots`): its block, list, views, status and every
    /// exported output.
    pub fn slot_bytes(&self) -> u64 {
        // SAFETY: a live handle; no side effects.
        unsafe { ef_cuda_slot_bytes(self.handle) }
    }

    /// Pack `slots` (repeats allowed) into `to`, device memory of `slots.len() * slot_bytes()`
    /// bytes or more: a snapshot that stays on the device.
    pub fn save_slots(&mut self, slots: &[usize], to: &Buffer) -> Result<(), String> {
        let list = slot_list(slots, self.games)?;
        if (to.bytes as u128) < list.len() as u128 * u128::from(self.slot_bytes()) {
            return Err("a snapshot buffer too small for its slots".into());
        }
        let count = i32::try_from(list.len()).map_err(|_| "too many slots")?;
        // SAFETY: a live handle, `count` slots in range, a device buffer large enough.
        check(unsafe { ef_cuda_save_slots(self.handle, count, list.as_ptr(), to.ptr) })
    }

    /// Write packed slot `which[k]` of `from` (`saved` packed slots, from `save_slots`) into
    /// slot `slots[k]`, for each k; the slots distinct.
    pub fn restore_slots(
        &mut self,
        slots: &[usize],
        which: &[usize],
        saved: usize,
        from: &Buffer,
    ) -> Result<(), String> {
        let list = slot_list(slots, self.games)?;
        if which.len() != list.len() {
            return Err("one packed slot per slot".into());
        }
        distinct(slots, self.games)?;
        if (from.bytes as u128) < saved as u128 * u128::from(self.slot_bytes()) {
            return Err("a snapshot buffer smaller than its slots".into());
        }
        let which = slot_list(which, saved)?;
        let count = i32::try_from(list.len()).map_err(|_| "too many slots")?;
        let saved = i32::try_from(saved).map_err(|_| "too many slots")?;
        // SAFETY: a live handle, slots in range and distinct, packed slots in range of a
        // buffer large enough.
        check(unsafe {
            ef_cuda_restore_slots(
                self.handle,
                count,
                list.as_ptr(),
                which.as_ptr(),
                saved,
                from.ptr,
            )
        })
    }

    /// Slot `dst[k]` becomes slot `sources[which[k]]` as it stood before the call, for each k;
    /// the destinations distinct. Two launches, whatever the number of copies.
    pub fn copy_slots(
        &mut self,
        sources: &[usize],
        dst: &[usize],
        which: &[usize],
    ) -> Result<(), String> {
        let s = slot_list(sources, self.games)?;
        let d = slot_list(dst, self.games)?;
        if which.len() != d.len() {
            return Err("one source per destination".into());
        }
        distinct(dst, self.games)?;
        let w = slot_list(which, sources.len())?;
        let n = |v: &[i32]| i32::try_from(v.len()).map_err(|_| "too many slots".to_owned());
        // SAFETY: a live handle; every slot in range, destinations distinct, every `which` in
        // range of the sources.
        check(unsafe {
            ef_cuda_copy_slots(
                self.handle,
                n(&s)?,
                s.as_ptr(),
                n(&d)?,
                d.as_ptr(),
                w.as_ptr(),
            )
        })
    }
}

/// Refuses a slot named twice.
fn distinct(slots: &[usize], games: usize) -> Result<(), String> {
    let mut seen = vec![false; games];
    for &k in slots {
        if std::mem::replace(&mut seen[k], true) {
            return Err(format!("slot {k} named twice"));
        }
    }
    Ok(())
}

impl Drop for DeviceBatch {
    fn drop(&mut self) {
        // SAFETY: the handle came from ef_cuda_create and is destroyed once.
        unsafe { ef_cuda_destroy(self.handle) }
    }
}

/// Benchmark only: queue `repeats` products of `rows` x 256 by 256 x 256 floats on a stream of
/// their own beside the batches' (a stand-in for a policy's forward pass).
pub fn load(rows: usize, repeats: usize) -> Result<(), String> {
    // SAFETY: plain values; the C side owns its buffers.
    check(unsafe { ef_cuda_load(rows as i32, repeats as i32) })
}

/// Wait for the products `load` queued.
pub fn load_wait() -> Result<(), String> {
    // SAFETY: no arguments.
    check(unsafe { ef_cuda_load_wait() })
}
