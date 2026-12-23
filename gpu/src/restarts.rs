//! Games started on the CPU for the GPU batch. A game is started and turned into its device block on a worker thread, and
//! only the block is kept: it goes into a page of blocks laid end to end, which is uploaded
//! as it is (no staging copy). `GpuBatch::reset` builds its pages on scoped threads;
//! `Bank` builds them in the background from games queued ahead, so a training loop's
//! restarts of finished slots wait for the device's upload alone.
//!
//! Order is the caller's, never the threads': a page holds its games in the order they were
//! given, and the bank hands pages out in the order they were queued.

use crate::menu::Row;
use crate::state as device;
use engine_fast::reset::{self, Match};
use engine_fast::state::Game;
use engine_fast::tables::Tables;
use engine_fast_batch::{seats_fit, Status, SKIP};
use std::collections::{BTreeMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Games per page of the bank: small enough that the first page of a new queue is ready soon,
/// large enough that an upload covers a few pages.
pub const PAGE: usize = 64;

/// What starting one game gave.
pub struct Started {
    pub config: Match,
    /// the board's tile count, or why the slot is stopped: refused (an error) or failed (a
    /// panic, with its message, as `engine_fast_batch`'s guarded keeps it)
    pub outcome: Result<usize, (Status, String)>,
}

/// Games' device blocks end to end (`words`, one block of `stride` words per game, all zero
/// for a game that did not start) and what each start gave, in the order given. `taken`
/// games from the front are already used.
pub struct Page {
    pub words: Vec<u64>,
    pub stride: usize,
    pub started: Vec<Started>,
    pub taken: usize,
}

impl Page {
    pub fn left(&self) -> usize {
        self.started.len() - self.taken
    }

    /// The blocks of games `from..to`.
    pub fn blocks(&self, from: usize, to: usize) -> &[u64] {
        &self.words[from * self.stride..to * self.stride]
    }
}

/// What every start needs: the rules and the batch's block capacities.
pub struct Rules {
    pub catalog: String,
    pub tables: Tables,
    /// tiles, units
    pub caps: (i32, i32),
    /// the most seats a game may have (the exported arrays' player rows)
    pub max_seats: usize,
}

impl Rules {
    /// Start `configs` in order into one page.
    pub fn page(&self, configs: Vec<Match>) -> Page {
        let stride = device::block_size(self.caps.0, self.caps.1) / 8;
        let mut words = vec![0u64; configs.len() * stride];
        let started = configs
            .into_iter()
            .zip(words.chunks_exact_mut(stride))
            .map(|(config, to)| {
                let outcome = self.start(&config).map(|block| {
                    to.copy_from_slice(block.words());
                    block.tile_count as usize
                });
                Started { config, outcome }
            })
            .collect();
        Page {
            words,
            stride,
            started,
            taken: 0,
        }
    }

    /// One game's block; an error refuses the slot, a panic fails it.
    fn start(&self, config: &Match) -> Result<device::Block, (Status, String)> {
        seats_fit(config.config.tribes.len(), self.max_seats).map_err(|e| (Status::Refused, e))?;
        let r = catch_unwind(AssertUnwindSafe(|| {
            reset::reset_match(config, &self.catalog, &self.tables)
        }));
        let game = match r {
            Ok(Ok(g)) => g,
            Ok(Err(reason)) => return Err((Status::Refused, reason)),
            Err(panic) => return Err((Status::Failed, panic_text(panic.as_ref()))),
        };
        device::to_device_with(&game, self.caps.0, self.caps.1).map_err(|e| (Status::Refused, e))
    }

    /// `configs` started on `workers` scoped threads, in pages of at most `per_page` games, in
    /// order.
    pub fn pages(&self, configs: &[Match], workers: usize, per_page: usize) -> Vec<Page> {
        let chunks: Vec<&[Match]> = configs.chunks(per_page.max(1)).collect();
        let next = Mutex::new(0usize);
        let mut done: Vec<(usize, Page)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers.clamp(1, chunks.len().max(1)))
                .map(|_| {
                    s.spawn(|| {
                        let mut mine = Vec::new();
                        loop {
                            let k = {
                                let mut n = next.lock().unwrap();
                                *n += 1;
                                *n - 1
                            };
                            let Some(part) = chunks.get(k) else {
                                return mine;
                            };
                            mine.push((k, self.page(part.to_vec())));
                        }
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("a start worker"))
                .collect()
        });
        done.sort_by_key(|(k, _)| *k);
        done.into_iter().map(|(_, p)| p).collect()
    }
}

/// A panic's message, as `engine_fast_batch`'s guarded keeps it.
fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_else(|| "panic".to_owned())
}

#[derive(Default)]
struct Queue {
    /// pages to build: their number and games
    jobs: VecDeque<(u64, Vec<Match>)>,
    /// pages built, by number, or the panic that stopped one (outside the guarded start)
    built: BTreeMap<u64, Result<Page, String>>,
    stop: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    /// a job was queued, or the bank is stopping
    work: Condvar,
    /// a page was built
    built: Condvar,
}

/// Games queued ahead, started on background threads.
pub struct Bank {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// pages queued so far, and the first page not yet handed out
    queued_pages: u64,
    next_page: u64,
    /// the page being handed out
    front: Option<Page>,
    /// games queued and not yet handed out
    left: usize,
    /// why a page could not be built: every later call fails with it, so no game is skipped
    failed: Option<String>,
}

impl Bank {
    pub fn new(rules: Arc<Rules>, workers: usize) -> Bank {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue::default()),
            work: Condvar::new(),
            built: Condvar::new(),
        });
        let workers = (0..workers.max(1))
            .map(|_| {
                let (shared, rules) = (shared.clone(), rules.clone());
                std::thread::spawn(move || loop {
                    let (number, configs) = {
                        let mut q = shared.queue.lock().unwrap();
                        loop {
                            if q.stop {
                                return;
                            }
                            if let Some(job) = q.jobs.pop_front() {
                                break job;
                            }
                            q = shared.work.wait(q).unwrap();
                        }
                    };
                    let page = catch_unwind(AssertUnwindSafe(|| rules.page(configs)))
                        .map_err(|p| panic_text(p.as_ref()));
                    shared.queue.lock().unwrap().built.insert(number, page);
                    shared.built.notify_all();
                })
            })
            .collect();
        Bank {
            shared,
            workers,
            queued_pages: 0,
            next_page: 0,
            front: None,
            left: 0,
            failed: None,
        }
    }

    /// Start `configs` in the background, after every game queued before them. Every queued
    /// game's block is held until it is handed out, so the caller bounds the queue.
    pub fn queue(&mut self, configs: Vec<Match>) {
        if configs.is_empty() {
            return;
        }
        self.left += configs.len();
        let mut q = self.shared.queue.lock().unwrap();
        for part in configs.chunks(PAGE) {
            q.jobs.push_back((self.queued_pages, part.to_vec()));
            self.queued_pages += 1;
        }
        drop(q);
        self.shared.work.notify_all();
    }

    /// Games queued and not yet handed out.
    pub fn len(&self) -> usize {
        self.left
    }

    pub fn is_empty(&self) -> bool {
        self.left == 0
    }

    /// Games that can be handed out without waiting: the front page's and those of the pages
    /// built after it with none missing between; an error when the next of those failed.
    pub fn ready(&self) -> Result<usize, String> {
        if let Some(e) = &self.failed {
            return Err(e.clone());
        }
        let mut n = self.front.as_ref().map_or(0, Page::left);
        let q = self.shared.queue.lock().unwrap();
        for k in self.next_page..self.queued_pages {
            match q.built.get(&k) {
                Some(Ok(p)) => n += p.left(),
                Some(Err(e)) if n == 0 => return Err(format!("starting queued games: {e}")),
                _ => break,
            }
        }
        Ok(n)
    }

    /// The page the next game comes from, waiting for it to be built; None when nothing is
    /// queued, an error when building it panicked.
    pub fn front(&mut self) -> Result<Option<&mut Page>, String> {
        if let Some(e) = &self.failed {
            return Err(e.clone());
        }
        if self.front.as_ref().is_some_and(|p| p.left() == 0) {
            self.front = None;
        }
        if self.front.is_none() {
            if self.next_page == self.queued_pages {
                return Ok(None);
            }
            let mut q = self.shared.queue.lock().unwrap();
            let page = loop {
                if let Some(p) = q.built.remove(&self.next_page) {
                    break p;
                }
                q = self.shared.built.wait(q).unwrap();
            };
            self.next_page += 1;
            match page {
                Ok(p) => self.front = Some(p),
                Err(e) => {
                    let e = format!("starting queued games: {e}");
                    self.failed = Some(e.clone());
                    return Err(e);
                }
            }
        }
        Ok(self.front.as_mut())
    }

    /// Mark `n` games of the front page as handed out.
    pub fn took(&mut self, n: usize) {
        let page = self.front.as_mut().expect("a front page");
        assert!(n <= page.left());
        page.taken += n;
        self.left -= n;
    }
}

impl Drop for Bank {
    fn drop(&mut self) {
        self.shared.queue.lock().unwrap().stop = true;
        self.shared.work.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Where a slot's game came from, while the device holds it.
#[derive(Clone)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))] // used by batch (feature cuda) and host tests
pub(crate) enum Origin {
    /// started from this configuration
    Config(Match),
    /// put in as it is (`GpuBatch::load_game`)
    Game(Arc<Game>),
}

/// Host-side mirror of one GPU batch slot (compiled on host builds too so reset/sync invariants
/// are unit-tested without CUDA).
#[derive(Clone, Default)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))] // used by batch (feature cuda) and host tests
pub(crate) struct Slot {
    pub(crate) status: Status,
    pub(crate) reason: String,
    pub(crate) winner: i32,
    pub(crate) moves: Vec<Row>,
    /// where the slot's game came from, while the device holds the game
    pub(crate) config: Option<Origin>,
    /// the board's tile count
    pub(crate) tiles: usize,
    /// the game as it started, for `game`'s parts the block does not hold; started again from
    /// the configuration on the first `game` call
    pub(crate) start: Option<Arc<Game>>,
}

/// Validate that every reset slot is in `0..len` and appears at most once.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))] // used by batch (feature cuda) and host tests
pub(crate) fn validate_reset_slots<M>(len: usize, games: &[(usize, M)]) -> Result<(), String> {
    if games.is_empty() {
        return Ok(());
    }
    let mut named = vec![false; len];
    for (slot, _) in games {
        let seen = named.get_mut(*slot).ok_or("slot out of range")?;
        if std::mem::replace(seen, true) {
            return Err(format!("slot {slot} named twice"));
        }
    }
    Ok(())
}

/// Build the `take_in` mask for `sync()`: slots backed by an active device game
/// (`config.is_some()`) are refreshed from the device (`0`), while empty or host-refused/failed
/// slots are skipped (`SKIP`) so their host status and reason stay intact.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))] // used by batch (feature cuda) and host tests
pub(crate) fn sync_index(slots: &[Slot]) -> Vec<i32> {
    slots
        .iter()
        .map(|s| if s.config.is_some() { 0 } else { SKIP })
        .collect()
}

/// Update one host `Slot` mirror for a newly built reset game and return the `k_slots_advance` command
/// code (`-2` refresh uploaded block, `-3` refused on host, `-4` failed on host).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))] // used by batch (feature cuda) and host tests
pub(crate) fn apply_place_outcome(
    slot: &mut Slot,
    config: &Match,
    outcome: &Result<usize, (Status, String)>,
    caps_tiles: usize,
    mixed_boards: &mut bool,
) -> i32 {
    slot.moves.clear();
    slot.winner = 0;
    slot.reason.clear();
    slot.start = None;
    match outcome {
        Ok(tiles) => {
            *mixed_boards |= *tiles != caps_tiles;
            slot.config = Some(Origin::Config(config.clone()));
            slot.tiles = *tiles;
            -2
        }
        Err((status, reason)) => {
            // the device stops the slot too: it exports nothing of the game it held
            slot.status = *status;
            slot.reason = reason.clone();
            slot.config = None;
            if *status == Status::Failed {
                -4
            } else {
                -3
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_fast::reset::Config;

    const CATALOG: &str = include_str!("../../rules/rules-124.json");

    fn rules() -> Arc<Rules> {
        let tables = Tables::compile(CATALOG).unwrap();
        Arc::new(Rules {
            catalog: CATALOG.to_owned(),
            tables,
            caps: device::default_caps(11 * 11),
            max_seats: 4,
        })
    }

    fn configs(n: i32) -> Vec<Match> {
        (0..n)
            .map(|k| Config {
                rules: 124,
                seed: 50 + k,
                size: 11,
                map: 2,
                mode: 4,
                // every seventh game names no such tribe and is refused
                tribes: if k % 7 == 3 {
                    vec![999, 999]
                } else {
                    vec![7, 2]
                },
                action_limit: 100,
            })
            .map(Match::from)
            .collect()
    }

    /// Each game's block and outcome, in order, from pages.
    fn flat(pages: impl IntoIterator<Item = Page>) -> Vec<(Vec<u64>, Result<usize, String>)> {
        let mut out = Vec::new();
        for p in pages {
            for (k, s) in p.started.iter().enumerate().skip(p.taken) {
                let outcome = s.outcome.clone().map_err(|(_, why)| why);
                out.push((p.blocks(k, k + 1).to_vec(), outcome));
            }
        }
        out
    }

    #[test]
    fn pages_keep_the_given_order_on_any_number_of_threads() {
        let (r, c) = (rules(), configs(20));
        let one = flat([r.page(c.clone())]);
        assert_eq!(one.len(), 20);
        assert!(one.iter().filter(|(_, o)| o.is_err()).count() == 3);
        let (tiles, units) = r.caps;
        let block = device::to_device_with(
            &reset::reset_match(&c[0], CATALOG, &r.tables).unwrap(),
            tiles,
            units,
        )
        .unwrap();
        assert_eq!(one[0].0, block.words(), "a page holds the game's block");
        for (workers, per_page) in [(1, 20), (4, 3), (8, 1)] {
            assert!(
                flat(r.pages(&c, workers, per_page)) == one,
                "{workers} x {per_page}"
            );
        }
    }

    #[test]
    fn the_bank_hands_out_games_in_queue_order() {
        let (r, c) = (rules(), configs(150));
        let mut bank = Bank::new(r.clone(), 4);
        assert!(bank.front().unwrap().is_none());
        bank.queue(c[..70].to_vec());
        bank.queue(c[70..].to_vec());
        assert_eq!(bank.len(), 150);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while bank.ready().unwrap() < 150 {
            assert!(
                std::time::Instant::now() < deadline,
                "the bank never filled"
            );
            std::thread::yield_now();
        }
        let mut got = Vec::new();
        // taken in uneven parts, as restarts take them
        for want in [5, 64, 1, 30, 100] {
            let mut left = want;
            while left > 0 {
                let Some(page) = bank.front().unwrap() else {
                    break;
                };
                let take = page.left().min(left);
                let first = page.taken;
                for k in first..first + take {
                    let outcome = page.started[k].outcome.clone().map_err(|(_, why)| why);
                    got.push((page.blocks(k, k + 1).to_vec(), outcome));
                }
                bank.took(take);
                left -= take;
            }
        }
        assert!(bank.is_empty() && bank.front().unwrap().is_none());
        assert!(got == flat([r.page(c)]));
    }

    fn simple_config(seed: i32, size: i32) -> Match {
        Match::from(Config {
            rules: 124,
            seed,
            size,
            map: 2,
            mode: 4,
            tribes: vec![7, 7],
            action_limit: 100,
        })
    }

    #[test]
    fn validate_reset_slots_rejects_oob_and_duplicates() {
        assert!(validate_reset_slots::<Match>(0, &[]).is_ok());
        assert_eq!(
            validate_reset_slots(0, &[(0, simple_config(1, 11))]).unwrap_err(),
            "slot out of range"
        );
        assert!(validate_reset_slots::<Match>(4, &[]).is_ok());
        let valid = [
            (3, simple_config(1, 11)),
            (0, simple_config(2, 11)),
            (2, simple_config(3, 11)),
        ];
        assert!(validate_reset_slots(4, &valid).is_ok());
        let oob = [(0, simple_config(1, 11)), (4, simple_config(2, 11))];
        assert_eq!(
            validate_reset_slots(4, &oob).unwrap_err(),
            "slot out of range"
        );
        let dup = [
            (2, simple_config(1, 11)),
            (1, simple_config(2, 11)),
            (2, simple_config(3, 11)),
        ];
        assert_eq!(
            validate_reset_slots(4, &dup).unwrap_err(),
            "slot 2 named twice"
        );
    }

    #[test]
    fn place_outcome_and_sync_index_preserve_host_refusals_across_lazy_sync() {
        let mut slots: Vec<Slot> = (0..4).map(|_| Slot::default()).collect();
        let mut mixed = false;

        // Fresh empty slots are skipped on sync.
        assert_eq!(sync_index(&slots), vec![SKIP, SKIP, SKIP, SKIP]);

        // Slot 0: valid reset on batch board size -> uploaded (-2), synced lazily on host read.
        let c0 = simple_config(10, 11);
        assert_eq!(
            apply_place_outcome(&mut slots[0], &c0, &Ok(121), 121, &mut mixed),
            -2
        );
        assert!(!mixed);
        assert_eq!(slots[0].tiles, 121);
        assert!(slots[0].config.is_some());

        // Slot 1: host-refused reset -> device stops with -3, lazy sync skips slot 1 so host
        // status and reason survive untouched.
        let c1 = simple_config(11, 11);
        slots[1].winner = 2;
        slots[1].moves.push([1, 2, 3, 4, 5, 6]);
        let refused = Err((Status::Refused, "unknown tribe".to_owned()));
        assert_eq!(
            apply_place_outcome(&mut slots[1], &c1, &refused, 121, &mut mixed),
            -3
        );
        assert_eq!(slots[1].status, Status::Refused);
        assert_eq!(slots[1].reason, "unknown tribe");
        assert_eq!(slots[1].winner, 0);
        assert!(slots[1].moves.is_empty());
        assert!(slots[1].config.is_none());

        // Slot 2: host-failed reset -> device stops with -4, lazy sync skips slot 2.
        let c2 = simple_config(12, 11);
        let failed = Err((Status::Failed, "panic in reset".to_owned()));
        assert_eq!(
            apply_place_outcome(&mut slots[2], &c2, &failed, 121, &mut mixed),
            -4
        );
        assert_eq!(slots[2].status, Status::Failed);
        assert_eq!(slots[2].reason, "panic in reset");
        assert!(slots[2].config.is_none());

        // Slot 3 stays empty.
        assert_eq!(sync_index(&slots), vec![0, SKIP, SKIP, SKIP]);

        // Re-resetting previously refused slot 1 with a valid smaller board clears reason, sets
        // mixed_boards, and re-enables lazy sync for slot 1.
        let c1_ok = simple_config(13, 8);
        assert_eq!(
            apply_place_outcome(&mut slots[1], &c1_ok, &Ok(64), 121, &mut mixed),
            -2
        );
        assert!(mixed);
        assert!(slots[1].reason.is_empty());
        assert_eq!(slots[1].tiles, 64);
        assert_eq!(sync_index(&slots), vec![0, 0, SKIP, SKIP]);

        // Re-resetting previously active slot 0 with a refused config clears config/winner/moves
        // and prevents sync from overwriting the refusal with stale device state.
        slots[0].winner = 1;
        slots[0].moves.push([0; 6]);
        assert_eq!(
            apply_place_outcome(&mut slots[0], &c0, &refused, 121, &mut mixed),
            -3
        );
        assert_eq!(slots[0].status, Status::Refused);
        assert_eq!(slots[0].winner, 0);
        assert!(slots[0].moves.is_empty());
        assert_eq!(sync_index(&slots), vec![SKIP, 0, SKIP, SKIP]);
    }
}
