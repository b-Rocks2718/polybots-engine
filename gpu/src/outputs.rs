//! The batch's optional outputs on the host build (`kernel/outputs.h`), for the tests against
//! the CPU batch (`engine_fast_batch::outputs`).

use crate::state::{Block, EfGame, MAX_PLAYERS};
use crate::tables::{DeviceTables, EfTables};
use crate::view::{EfView, Views};
use engine_fast::view::View;
use engine_fast_batch::outputs::{progression_len, Plane, VIEW_SEATS};

extern "C" {
    fn ef_twin_queries(
        g: *const EfGame,
        t: *const EfTables,
        viewer: i32,
        planes: *mut i16,
        income: *mut i32,
        city_score: *mut i32,
        arg: *mut i64,
    ) -> i32;
    fn ef_twin_progression(
        g: *const EfGame,
        t: *const EfTables,
        viewer: i32,
        seats: i32,
        view: *mut EfView,
        out: *mut i32,
        arg: *mut i64,
    ) -> i32;
    fn ef_twin_progression_len(seats: i32) -> i32;
    fn ef_twin_planes() -> i32;
    fn ef_twin_scoreboard(
        g: *const EfGame,
        viewer: i32,
        seats: i32,
        out: *mut i64,
        arg: *mut i64,
    ) -> i32;
    fn ef_twin_scoreboard_len(seats: i32) -> i32;
    fn ef_twin_winner(
        g: *const EfGame,
        selected: *mut i32,
        completed: *mut i32,
        arg: *mut i64,
    ) -> i32;
    fn ef_twin_teams(g: *const EfGame, status: i32, winner: i32, out: *mut TeamRow);
    fn ef_twin_other_view(
        g: *const EfGame,
        t: *const EfTables,
        out: *mut EfView,
        arg: *mut i64,
    ) -> i32;
}

/// What `kernel/outputs.h` computes from the game for one viewer: every `Plane` (in
/// `Plane::ALL` order), the income and the city score.
#[derive(Clone, Debug, PartialEq)]
pub struct Queries {
    pub planes: Vec<Vec<i16>>,
    pub income: i32,
    pub city_score: Vec<i32>,
}

impl Queries {
    pub fn plane(&self, p: Plane) -> &[i16] {
        &self.planes[p as usize]
    }
}

/// Every output from the game for `viewer`, by the host build. `Err` carries the engine's
/// reason.
pub fn twin_queries(g: &Block, t: &DeviceTables, viewer: i32) -> Result<Queries, String> {
    // SAFETY: a constant; the C side writes this many planes
    assert_eq!(unsafe { ef_twin_planes() } as usize, Plane::ALL.len());
    let n = g.tile_count.max(1) as usize;
    let mut planes = vec![0i16; Plane::ALL.len() * n];
    let (mut income, mut city_score) = (0, vec![0i32; n]);
    let mut arg = 0;
    // SAFETY: a whole block (as_ptr checks its capacities), one i16 per tile and plane, one
    // i32 and one i32 per tile.
    let code = unsafe {
        ef_twin_queries(
            g.as_ptr(),
            &*t.block,
            viewer,
            planes.as_mut_ptr(),
            &mut income,
            city_score.as_mut_ptr(),
            &mut arg,
        )
    };
    if code != 0 {
        return Err(t.error_text(code, arg));
    }
    Ok(Queries {
        planes: planes.chunks(n).map(|p| p.to_vec()).collect(),
        income,
        city_score,
    })
}

/// Who has won and each seat's team, as the device reports them (`kernel/status.h` EfTeamRow).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TeamRow {
    /// -1 until the game has ended
    pub winning_team: i32,
    /// the winning team's living seats, seat `s` as bit `s - 1`; 0 until the game has ended
    pub winning_seats: i32,
    /// in seat order, -1 past the last seat
    pub team_ids: [i32; MAX_PLAYERS - 1],
}

impl TeamRow {
    /// A slot without a game.
    pub const EMPTY: TeamRow = TeamRow {
        winning_team: -1,
        winning_seats: 0,
        team_ids: [-1; MAX_PLAYERS - 1],
    };

    /// The seats in `winning_seats`, ascending.
    pub fn seats(&self) -> Vec<i32> {
        (1..MAX_PLAYERS as i32)
            .filter(|s| self.winning_seats >> (s - 1) & 1 != 0)
            .collect()
    }

    /// `team_ids` of the seats there are.
    pub fn teams(&self) -> Vec<u8> {
        (self.team_ids.iter().take_while(|&&t| t >= 0))
            .map(|&t| t as u8)
            .collect()
    }
}

/// `turns::winner` by the host build: the selected seat and whether the game is complete.
pub fn twin_winner(g: &Block, t: &DeviceTables) -> Result<(i32, bool), String> {
    let (mut selected, mut completed, mut arg) = (0, 0, 0);
    // SAFETY: a whole block and three values to write.
    let code = unsafe { ef_twin_winner(g.as_ptr(), &mut selected, &mut completed, &mut arg) };
    if code != 0 {
        return Err(t.error_text(code, arg));
    }
    Ok((selected, completed != 0))
}

/// The team row of a game of batch status `status` (2 ended) won by seat `winner`.
pub fn twin_teams(g: &Block, status: i32, winner: i32) -> TeamRow {
    let mut out = TeamRow::EMPTY;
    // SAFETY: a whole block and one row to write.
    unsafe { ef_twin_teams(g.as_ptr(), status, winner, &mut out) };
    out
}

/// `viewer`'s progression row by the host build.
pub fn twin_progression(g: &Block, t: &DeviceTables, viewer: i32) -> Result<Vec<i32>, String> {
    twin_progression_of(g, t, viewer, VIEW_SEATS)
}

/// `twin_progression` of a batch with room for `seats` seats.
pub fn twin_progression_of(
    g: &Block,
    t: &DeviceTables,
    viewer: i32,
    seats: usize,
) -> Result<Vec<i32>, String> {
    let len = progression_len(seats);
    // SAFETY: arithmetic only
    assert_eq!(
        unsafe { ef_twin_progression_len(seats as i32) } as usize,
        len
    );
    let mut view = Views::new(1, g.tile_cap);
    let mut out = vec![0i32; len];
    let mut arg = 0;
    // SAFETY: a whole block, one view of its tile capacity and one row.
    let code = unsafe {
        ef_twin_progression(
            g.as_ptr(),
            &*t.block,
            viewer,
            seats as i32,
            view.as_mut_ptr(),
            out.as_mut_ptr(),
            &mut arg,
        )
    };
    if code != 0 {
        return Err(t.error_text(code, arg));
    }
    Ok(out)
}

/// `viewer`'s scoreboard row by the host build (`SCOREBOARD_LEN` i64s: `(seat, score)` pairs,
/// viewer first then ascending by seat, -1 past the end).
pub fn twin_scoreboard(g: &Block, t: &DeviceTables, viewer: i32) -> Result<Vec<i64>, String> {
    twin_scoreboard_of(g, t, viewer, VIEW_SEATS)
}

/// `twin_scoreboard` of a batch with room for `seats` seats.
pub fn twin_scoreboard_of(
    g: &Block,
    t: &DeviceTables,
    viewer: i32,
    seats: usize,
) -> Result<Vec<i64>, String> {
    let len = 2 * seats;
    // SAFETY: arithmetic only
    assert_eq!(
        unsafe { ef_twin_scoreboard_len(seats as i32) } as usize,
        len
    );
    let mut out = vec![0i64; len];
    let mut arg = 0;
    // SAFETY: a whole block and one row of `len` i64s.
    let code =
        unsafe { ef_twin_scoreboard(g.as_ptr(), viewer, seats as i32, out.as_mut_ptr(), &mut arg) };
    if code != 0 {
        return Err(t.error_text(code, arg));
    }
    Ok(out)
}

/// The view of the next seat after the player to move (`engine_fast::turns::other_seat`), by
/// the host build; None when there is no other seat. `Err` carries the engine's reason.
pub fn twin_other_view(g: &Block, t: &DeviceTables) -> Result<Option<View>, String> {
    let mut out = Views::new(1, g.tile_cap);
    let mut arg = 0;
    // SAFETY: a whole block; the C side writes one view of the block's tile capacity and one
    // argument.
    let code = unsafe { ef_twin_other_view(g.as_ptr(), &*t.block, out.as_mut_ptr(), &mut arg) };
    if code != 0 {
        return Err(t.error_text(code, arg));
    }
    (out.viewer(0) >= 0).then(|| out.to_view(0)).transpose()
}
