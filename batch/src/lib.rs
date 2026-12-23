//! Many games per call.
//!
//! A `Batch` holds a fixed number of game slots. `reset` starts games, `step` applies one
//! legal move per game, and after either call every playing game has its view (what the
//! player to move may know) and its legal moves ready to read. The engine hands out no model
//! input: scaling, memory of earlier views and the layout a network wants are the caller's.
//!
//! Each game is advanced on its own, so a result never depends on the number of workers or
//! on which other games share the batch, and a game that the engine cannot continue stops
//! alone, with its reason, while the rest play on.

pub mod determinize;
pub mod outputs;
pub mod table;

use engine_fast::from_view::{self, Extras, Fill, ViewConfig};
use engine_fast::menu::{self, Cand};
use engine_fast::reset::{self, Match};
use engine_fast::state::Game;
use engine_fast::tables::Tables;
use engine_fast::view::{self, View};
use engine_fast::{queries, step};
use rayon::prelude::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// The fields of a legal move, in order.
pub const MOVE_FIELDS: [&str; 6] = ["kind", "source", "target", "option", "opponent", "price"];

/// A legal move as integers; `-1` where a field does not apply. `source` and `target` are
/// tile indices (`y * width + x`). `option` is the unit, improvement, technology or reward
/// chosen, or for the reply to a peace request 1 to accept and 0 to decline. `price` is in
/// stars. The first five identify the move; a game's list is sorted by them.
pub type Move = [i32; 6];

/// The command kinds a move's first field can hold, by name.
pub const KINDS: [(&str, i32); 29] = [
    ("Build", 1),
    ("Attack", 2),
    ("Recover", 3),
    ("HealOthers", 4),
    ("Train", 5),
    ("Move", 6),
    ("Capture", 7),
    ("Research", 8),
    ("Destroy", 9),
    ("Disband", 10),
    ("CityReward", 11),
    ("Promote", 13),
    ("ExamineRuins", 14),
    ("EndTurn", 15),
    ("Upgrade", 16),
    ("EndMatch", 22),
    ("Decompose", 26),
    ("PeaceTreaty", 27),
    ("PeaceRequestResponse", 28),
    ("BreakPeace", 29),
    ("EstablishEmbassy", 30),
    ("Resign", 35),
    ("Disembark", 36),
    ("FreezeArea", 17),
    ("BreakIce", 18),
    ("Explode", 24),
    ("Boost", 25),
    ("Swarm", 38),
    ("ClearTileEffect", 39),
];

/// Where a slot stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Status {
    /// no game has been started in the slot
    #[default]
    Empty = 0,
    /// a player is to move: the view and legal moves are current
    Playing = 1,
    /// the game is over; `Batch::winner` names the winner
    Ended = 2,
    /// the game reached its decision limit without ending
    Truncated = 3,
    /// the engine met a rule or a configuration outside its scope; `Batch::reason` says which
    Refused = 4,
    /// the engine failed on this game (a broken invariant); `Batch::reason` has the message
    Failed = 5,
}

/// What `step` did with a slot's move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Applied {
    /// no move was given (`SKIP`)
    Skipped = 0,
    /// the move was taken: the slot's status, view and legal moves are those after it. If
    /// the engine could not carry it out, that status is refused or failed
    Stepped = 1,
    /// the slot is not playing, or the index is not in its legal list; nothing changed
    Rejected = 2,
}

/// The move index that leaves a slot as it is.
pub const SKIP: i32 = -1;

#[derive(Clone, Default)]
struct Slot {
    game: Option<Game>,
    status: Status,
    reason: String,
    winner: i32,
    /// the menu's candidates in the order handed out, and the same as integers
    offered: Vec<Cand>,
    moves: Vec<Move>,
    view: View,
    /// what `view` was last written from, so the next write redoes only changed tiles
    view_kept: view::Kept,
}

/// A slot saved by `Batch::snapshot`: its game, status, legal list and view.
#[derive(Clone)]
pub struct Snapshot {
    /// the SHA-256 of the rules of the batch it was taken from
    rules: String,
    slot: Slot,
}

impl Snapshot {
    /// The saved game (None for a slot that held none).
    pub fn game(&self) -> Option<&Game> {
        self.slot.game.as_ref()
    }
    /// The saved status.
    pub fn status(&self) -> Status {
        self.slot.status
    }
}

pub struct Batch {
    catalog: String,
    tables: Tables,
    slots: Vec<Slot>,
    /// the most seats a game here may have, for which the per-seat outputs have rows
    max_seats: usize,
    /// None for one worker: the games are then played on the caller's thread
    pool: Option<rayon::ThreadPool>,
}

/// The seats of a game (its players without Nature).
pub fn seats_of(g: &Game) -> usize {
    g.players.iter().filter(|p| p.action.id != 255).count()
}

/// Refuses a game of more seats than the batch has room for.
pub fn seats_fit(seats: usize, room: usize) -> Result<(), String> {
    if seats > room {
        return Err(format!(
            "a game of {seats} seats in a batch with room for {room} (max_seats)"
        ));
    }
    Ok(())
}

fn tile(width: i32, at: Option<engine_fast_frame::Xy>) -> i32 {
    at.map_or(-1, |c| c.y * width + c.x)
}

/// The key a game's legal moves are sorted by: the five fields that identify a move.
pub fn sort_key(m: &Move) -> [i32; 5] {
    [m[0], m[1], m[2], m[3], m[4]]
}

/// A menu candidate as the batch hands it out.
pub fn as_move(width: i32, c: &Cand) -> Move {
    let a = &c.action;
    [
        a.kind,
        tile(width, a.source),
        tile(width, a.target),
        a.option.or(a.accept.map(i32::from)).unwrap_or(-1),
        a.opponent.unwrap_or(-1),
        c.details.price.unwrap_or(-1),
    ]
}

impl Slot {
    fn stop(&mut self, status: Status, reason: String) {
        self.game = None;
        self.status = status;
        self.reason = reason;
        self.winner = 0;
        self.offered.clear();
        self.moves.clear();
    }

    /// Work out the status and, for a playing game, the view and legal moves.
    fn refresh(&mut self, t: &Tables) -> Result<(), String> {
        let g = self.game.as_ref().ok_or("no game")?;
        self.moves.clear();
        self.winner = 0;
        if let Some(winner) = queries::winner(g)? {
            self.offered.clear();
            self.winner = winner;
            self.status = Status::Ended;
            return Ok(());
        }
        if g.decisions == g.fixed.action_limit {
            self.offered.clear();
            self.status = Status::Truncated;
            return Ok(());
        }
        let mover = (g.players.get(g.current_player_index as usize))
            .ok_or("the current player is not in the game")?
            .action
            .id;
        view::write_kept(g, t, mover, &mut self.view, &mut self.view_kept)?;
        self.offered = menu::menu(g, t)?;
        // a player to move always has a move; a game without one could never go on
        if self.offered.is_empty() {
            return Err("no legal move".into());
        }
        // (before the sort: the preparation takes the game's order)
        let width = g.width;
        self.offered
            .sort_by_cached_key(|c| sort_key(&as_move(width, c)));
        self.moves
            .extend(self.offered.iter().map(|c| as_move(width, c)));
        self.status = Status::Playing;
        Ok(())
    }

    /// Run `work` on the slot; an error refuses the game and a panic fails it.
    fn guarded(&mut self, work: impl FnOnce(&mut Slot) -> Result<(), String>) {
        match catch_unwind(AssertUnwindSafe(|| work(self))) {
            Ok(Ok(())) => {}
            Ok(Err(reason)) => self.stop(Status::Refused, reason),
            Err(panic) => {
                let message = panic
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| panic.downcast_ref::<&str>().copied())
                    .unwrap_or("panic");
                self.stop(Status::Failed, message.to_owned());
            }
        }
    }
}

impl Batch {
    /// `games` empty slots played on `workers` threads (the caller's own for one or none), for
    /// the rules in `catalog_json`.
    ///
    /// Its games have two to four seats; `with_seats` makes room for more.
    pub fn new(catalog_json: &str, games: usize, workers: usize) -> Result<Batch, String> {
        Batch::with_seats(catalog_json, games, workers, outputs::VIEW_SEATS)
    }

    /// `new`, for games of up to `max_seats` seats (4, 5 or 6): the outputs with a row per seat
    /// have that many (`outputs::view_rows`, `outputs::scoreboard_row`,
    /// `outputs::progression_len`). A game with more seats is refused.
    pub fn with_seats(
        catalog_json: &str,
        games: usize,
        workers: usize,
        max_seats: usize,
    ) -> Result<Batch, String> {
        if !outputs::ROOM.contains(&max_seats) {
            return Err(format!("max_seats is {max_seats}, not 4, 5 or 6"));
        }
        let pool = if workers > 1 {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(workers);
            Some(pool.build().map_err(|e| e.to_string())?)
        } else {
            None
        };
        Ok(Batch {
            catalog: catalog_json.to_owned(),
            tables: Tables::compile(catalog_json)?,
            slots: (0..games).map(|_| Slot::default()).collect(),
            max_seats,
            pool,
        })
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// The most seats a game of this batch may have.
    pub fn max_seats(&self) -> usize {
        self.max_seats
    }

    /// One past the largest technology id of the rules, which bounds a view's tech list.
    pub fn tech_ids(&self) -> usize {
        self.tables.techs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Start a new game in each named slot, replacing what was there. A slot may be named
    /// once. A game is a `Config`, or a `Match` to give its seats teams.
    pub fn reset<M: Clone + Into<Match>>(&mut self, games: &[(usize, M)]) -> Result<(), String> {
        let games: Vec<(usize, Match)> = (games.iter().cloned())
            .map(|(slot, m)| (slot, m.into()))
            .collect();
        let mut starts: Vec<Option<&Match>> = vec![None; self.slots.len()];
        for (slot, config) in &games {
            let start = starts.get_mut(*slot).ok_or("slot out of range")?;
            if start.replace(config).is_some() {
                return Err(format!("slot {slot} named twice"));
            }
        }
        let (t, catalog, room) = (&self.tables, self.catalog.as_str(), self.max_seats);
        let start = |(slot, config): (&mut Slot, Option<&Match>)| {
            let Some(config) = config else { return };
            slot.guarded(|slot| {
                // (before the reset: a refused reset leaves nothing of the previous game)
                slot.game = None;
                seats_fit(config.config.tribes.len(), room)?;
                slot.game = Some(reset::reset_match(config, catalog, t)?);
                slot.reason.clear();
                slot.refresh(t)
            });
        };
        match &self.pool {
            Some(pool) => pool.install(|| self.slots.par_iter_mut().zip(starts).for_each(start)),
            None => self.slots.iter_mut().zip(starts).for_each(start),
        }
        Ok(())
    }

    /// Empty a slot.
    pub fn clear(&mut self, slot: usize) {
        if let Some(slot) = self.slots.get_mut(slot) {
            slot.stop(Status::Empty, String::new());
        }
    }

    /// Copy slots within the batch: for each `(dst, src)`, slot `dst` becomes an exact copy of
    /// slot `src` as it stood before the call (its game, status, reason, winner, legal list and
    /// view), so both then play on identically and independently. Each `dst` may be named once;
    /// a slot may be the source of several copies (one root fanned out to many search slots),
    /// and a destination may also be a source (every copy reads the slots as they were before
    /// the call). Nothing changes when an argument is refused.
    pub fn copy_slots(&mut self, pairs: &[(usize, usize)]) -> Result<(), String> {
        let n = self.slots.len();
        let mut named = vec![false; n];
        for &(dst, src) in pairs {
            if dst >= n || src >= n {
                return Err("slot out of range".into());
            }
            if std::mem::replace(&mut named[dst], true) {
                return Err(format!("slot {dst} named twice as a destination"));
            }
        }
        // read every source before any destination is written
        let sources: Vec<usize> = pairs.iter().map(|&(_, src)| src).collect();
        let slots = &self.slots;
        let copies: Vec<Slot> = match &self.pool {
            Some(pool) if pairs.len() > 1 => {
                pool.install(|| sources.par_iter().map(|&k| slots[k].clone()).collect())
            }
            _ => sources.iter().map(|&k| slots[k].clone()).collect(),
        };
        for (&(dst, _), copy) in pairs.iter().zip(copies) {
            self.slots[dst] = copy;
        }
        Ok(())
    }

    /// Copy slot `src` into every slot of `dst` (`copy_slots` with one source).
    pub fn clone_slot(&mut self, src: usize, dst: &[usize]) -> Result<(), String> {
        let pairs: Vec<(usize, usize)> = dst.iter().map(|&d| (d, src)).collect();
        self.copy_slots(&pairs)
    }

    /// Upstream 0.3.0's `clone_slots`: as `clone_slot`, but a destination named twice or equal
    /// to `src` is accepted (the copy is the same either way). Nothing changes when a slot is
    /// out of range.
    pub fn clone_slots(&mut self, src: usize, dsts: &[usize]) -> Result<(), String> {
        if src >= self.slots.len() {
            return Err("src slot out of range".into());
        }
        let mut dst: Vec<usize> = dsts.iter().copied().filter(|&d| d != src).collect();
        dst.sort_unstable();
        dst.dedup();
        self.clone_slot(src, &dst)
    }

    /// The whole of a slot as it stands (its game, status, legal list and view), to put back
    /// later with `restore`, into it or into any other slot of a batch made with the same
    /// rules. A search branches from a root slot, steps, and restores to rewind.
    pub fn snapshot(&self, slot: usize) -> Result<Snapshot, String> {
        let s = self.slots.get(slot).ok_or("slot out of range")?;
        Ok(Snapshot {
            rules: self.tables_digest().to_owned(),
            slot: s.clone(),
        })
    }

    /// Put a `snapshot` back into `slot`: the slot is then exactly as the snapshot's slot was
    /// (the snapshot itself is kept, so it can be restored again).
    pub fn restore(&mut self, slot: usize, snap: &Snapshot) -> Result<(), String> {
        if snap.rules != self.tables_digest() {
            return Err("a snapshot of a batch with other rules".into());
        }
        if let Some(g) = snap.game() {
            seats_fit(seats_of(g), self.max_seats)?;
        }
        let s = self.slots.get_mut(slot).ok_or("slot out of range")?;
        *s = snap.slot.clone();
        Ok(())
    }

    /// The SHA-256 of the batch's rule text, which every snapshot carries.
    pub fn tables_digest(&self) -> &str {
        let engine_fast::tables::Source::Own { sha256, .. } = self.tables.source();
        sha256
    }

    /// Put a game into `slot`, replacing what was there: it plays from that state on as a game
    /// started there would (its status, view and legal moves are ready to read). A game the
    /// engine cannot continue refuses the slot (status and reason), as in `reset`; a game made
    /// for other rules is refused with an error and leaves the slot as it was.
    pub fn load_game(&mut self, slot: usize, game: Game) -> Result<(), String> {
        let t = &self.tables;
        if let Some(sha) = game.rules_sha256() {
            let engine_fast::tables::Source::Own { sha256, .. } = t.source();
            if sha != sha256 {
                return Err("the state names other rules than the batch's".into());
            }
        }
        let room = self.max_seats;
        let s = self.slots.get_mut(slot).ok_or("slot out of range")?;
        s.guarded(|s| {
            seats_fit(seats_of(&game), room)?;
            s.game = Some(game);
            s.reason.clear();
            s.refresh(t)
        });
        Ok(())
    }

    /// `load_game` of a state exported as JSON (`export_state`, `Game::export`): a search root,
    /// a fixed or custom map, or a position to study.
    pub fn load_state(&mut self, slot: usize, state: &serde_json::Value) -> Result<(), String> {
        if slot >= self.slots.len() {
            return Err("slot out of range".into());
        }
        let game = Game::import(state)?;
        self.load_game(slot, game)
    }

    /// `load_game` of the shadow game `Game::from_view` builds from `view` (one seat's view,
    /// `extras` and the belief `fill` for what the view hides): a search root for a player that
    /// sees only its own view.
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
        let game = Game::from_view(view, config, extras, fill, &self.catalog, &self.tables)?;
        self.load_game(slot, game)
    }

    /// `load_view` into `dst` of what the player to move in `src` sees: `src`'s view, legal
    /// rows and embassy rows, its game's conditions (its teams too, unless `fill` names some),
    /// and `fill` for the rest. `src` is not changed; `dst` may be `src`.
    pub fn load_view_of(&mut self, dst: usize, src: usize, fill: &Fill) -> Result<(), String> {
        let s = self.slots.get(src).ok_or("slot out of range")?;
        let (Some(game), Status::Playing) = (s.game.as_ref(), s.status) else {
            return Err("the source slot holds no game in play".into());
        };
        let view = &s.view;
        let config = ViewConfig::of(game).ok_or("the source game records no conditions")?;
        let embassies = from_view::embassies(game, view);
        let extras = Extras {
            moves: Some(&s.moves),
            embassies: &embassies,
        };
        let told;
        let fill = match from_view::teams(game) {
            teams @ Some(_) if fill.teams.is_none() => {
                told = Fill {
                    teams,
                    ..fill.clone()
                };
                &told
            }
            _ => fill,
        };
        let shadow = Game::from_view(view, &config, &extras, fill, &self.catalog, &self.tables)?;
        self.load_game(dst, shadow)
    }

    /// Build a sanitized belief-determinized copy of `src` into `dst` for viewer `seat`.
    /// Overwrites every hidden tile, hidden unit, hidden resource, opponent tech/stars/score,
    /// and RNG seed strictly from `spec`, leaving `src` untouched.
    ///
    /// Where `load_view_of` builds its shadow from the mover's view alone, this edits a copy of
    /// the real game (`determinize::determinize_game`), so it keeps what the view leaves out
    /// of the seat's own state, works for a `seat` that is not to move, and knows one opponent:
    /// a game of more than two seats is refused (use `load_view_of`).
    pub fn determinize_slot(
        &mut self,
        src: usize,
        dst: usize,
        seat: i32,
        spec: &determinize::DeterminizeSpec<'_>,
    ) -> Result<(), String> {
        if dst >= self.slots.len() {
            return Err("dst slot out of range".into());
        }
        let src_game = self
            .slots
            .get(src)
            .ok_or("src slot out of range")?
            .game
            .as_ref()
            .ok_or("src slot has no game")?;
        if dst >= self.slots.len() {
            return Err("dst slot out of range".into());
        }
        let det = determinize::determinize_game(src_game, &self.tables, seat, spec)?;
        self.load_game(dst, det)
    }

    /// Build a fresh, engine-valid game in `dst` **purely from public view arrays + belief**
    /// (never reading any source `Game`). Refuses the slot cleanly if engine invariants fail.
    pub fn build_world_from_view(
        &mut self,
        dst: usize,
        pub_view: &determinize::PublicViewSpec<'_>,
        belief: &determinize::WorldBeliefSpec<'_>,
        action_limit: i32,
    ) -> Result<(), String> {
        self.build_world_with_teams(dst, pub_view, belief, action_limit, None)
    }

    /// `build_world_from_view` of a team game: one team id per seat of the world, in ascending
    /// seat order (`reset::Match::teams`), which its players are told.
    pub fn build_world_with_teams(
        &mut self,
        dst: usize,
        pub_view: &determinize::PublicViewSpec<'_>,
        belief: &determinize::WorldBeliefSpec<'_>,
        action_limit: i32,
        teams: Option<&[i32]>,
    ) -> Result<(), String> {
        if dst >= self.slots.len() {
            return Err("dst slot out of range".into());
        }
        let mut built = determinize::build_game_from_view_with_limit(
            &self.tables,
            pub_view,
            belief,
            action_limit,
        )?;
        built.set_teams(teams)?;
        self.load_game(dst, built)
    }

    /// The state of the game in `slot` as JSON (`Game::export`), which `load_state` takes back;
    /// None when the slot holds no game.
    pub fn export_state(&self, slot: usize) -> Option<serde_json::Value> {
        self.slots.get(slot)?.game.as_ref().map(Game::export)
    }

    /// Apply one move per slot: an index into the slot's legal moves, or `SKIP`.
    /// `moves` and `applied` have one entry per slot.
    pub fn step(&mut self, moves: &[i32], applied: &mut [Applied]) -> Result<(), String> {
        if moves.len() != self.slots.len() || applied.len() != self.slots.len() {
            return Err("one move and one result per slot".into());
        }
        let t = &self.tables;
        let play = |((slot, &index), applied): ((&mut Slot, &i32), &mut Applied)| {
            if index == SKIP {
                *applied = Applied::Skipped;
                return;
            }
            let offered = usize::try_from(index)
                .ok()
                .filter(|&i| slot.status == Status::Playing && i < slot.offered.len());
            let Some(i) = offered else {
                *applied = Applied::Rejected;
                return;
            };
            *applied = Applied::Stepped;
            slot.guarded(|slot| {
                let action = slot.offered[i].action.clone();
                let g = slot.game.as_mut().ok_or("no game")?;
                step::advance(g, t, &action)?;
                slot.refresh(t)
            });
        };
        match &self.pool {
            Some(pool) => {
                pool.install(|| (self.slots.par_iter_mut().zip(moves).zip(applied)).for_each(play))
            }
            None => (self.slots.iter_mut().zip(moves).zip(applied)).for_each(play),
        }
        Ok(())
    }

    pub fn status(&self, slot: usize) -> Status {
        self.slots[slot].status
    }

    /// Why a slot was refused or failed (empty otherwise).
    pub fn reason(&self, slot: usize) -> &str {
        &self.slots[slot].reason
    }

    /// The winner's player id once the slot has ended, else 0.
    pub fn winner(&self, slot: usize) -> i32 {
        self.slots[slot].winner
    }

    /// The team that has won, once the slot has ended: `winner`'s (without teams each seat is
    /// its own, the seat's id less one). None otherwise.
    pub fn winning_team(&self, slot: usize) -> Option<u8> {
        let s = &self.slots[slot];
        let g = s.game.as_ref().filter(|_| s.status == Status::Ended)?;
        g.team_of(s.winner)
    }

    /// The winning team's seats still alive at the end, in seat order: `winner` alone in a game
    /// without teams. Empty unless the slot has ended.
    pub fn winning_seats(&self, slot: usize) -> Vec<i32> {
        let s = &self.slots[slot];
        let (Some(team), Some(g)) = (self.winning_team(slot), s.game.as_ref()) else {
            return Vec::new();
        };
        let mut seats = g.living_of(team).map_or(Vec::new(), |l| l.to_vec());
        // (the winner of a game ended with nobody of its team alive is its winner still)
        if !seats.contains(&s.winner) {
            seats.push(s.winner);
            seats.sort_unstable();
        }
        seats
    }

    /// Each seat's team in the game the slot holds, in seat order: the ids it was started with,
    /// or seat `k + 1` on team `k`. Empty without a game.
    pub fn team_ids(&self, slot: usize) -> Vec<u8> {
        let Some(g) = &self.slots[slot].game else {
            return Vec::new();
        };
        let teams = g.players.iter().zip(&g.fixed.teams);
        (teams.filter(|(p, _)| p.action.id != 255))
            .map(|(_, &team)| team)
            .collect()
    }

    /// The legal moves of a playing slot, sorted (empty otherwise).
    pub fn moves(&self, slot: usize) -> &[Move] {
        &self.slots[slot].moves
    }

    /// The view of the player to move in a playing slot.
    pub fn view(&self, slot: usize) -> Option<&View> {
        let s = &self.slots[slot];
        (s.status == Status::Playing).then_some(&s.view)
    }

    /// The game in a slot, for tests that compare states; not part of the interface (None
    /// once it has been refused or has failed).
    pub fn game(&self, slot: usize) -> Option<&Game> {
        self.slots[slot].game.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_error_refuses_the_slot_and_a_panic_fails_it() {
        let mut slot = Slot {
            winner: 2,
            moves: vec![[0; 6]],
            ..Slot::default()
        };
        slot.guarded(|_| Err("outside scope".into()));
        assert_eq!(
            (slot.status, slot.reason.as_str()),
            (Status::Refused, "outside scope")
        );
        assert!(slot.moves.is_empty() && slot.winner == 0);
        slot.guarded(|_| panic!("broken {}", 1));
        assert_eq!(
            (slot.status, slot.reason.as_str()),
            (Status::Failed, "broken 1")
        );
        slot.guarded(|slot| {
            slot.status = Status::Playing;
            Ok(())
        });
        assert_eq!(slot.status, Status::Playing);
    }

    #[test]
    fn kinds_are_listed_once_each() {
        for (i, (name, id)) in KINDS.iter().enumerate() {
            assert!(KINDS[..i].iter().all(|(n, k)| n != name && k != id));
        }
    }
}
