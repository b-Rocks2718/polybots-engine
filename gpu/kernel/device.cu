/* device.cu - the kernel sources as CUDA device code, behind a small C interface. */
#include <cuda_runtime.h>
#include <stdlib.h>
#include "floats.h"
#include "state.h"
#include "view.h"
#include "step.h"
#include "status.h"
#include "outputs.h"
#include "advance_warp.h"

/* The batches' blocking streams order against the legacy default stream (ef_cuda_step_launch);
 * a per-thread default stream would drop that ordering. */
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
#error "the device batch needs the legacy default stream"
#endif

/* A launch's capacities: every block in it has room for `tiles` tiles and `units` units, every
 * view room for `tiles` tiles, and every legal list room for `rows` rows (menu.h; laid end to end
 * at ef_menu_size(rows) bytes each). */
typedef struct {
    int32_t tiles, units, rows;
} EfCaps;
static int ef_caps_ok(EfCaps c) { return c.tiles >= 1 && c.tiles <= EF_MAX_TILES && c.units >= 1 && c.units <= EF_MAX_UNITS; }
/* game i, and view i, of a buffer of them laid end to end */
#define EF_AT(b, c, i) ((EfGame *)((char *)(b) + (size_t)ef_block_size((c).tiles, (c).units) * (size_t)(i)))
#define EF_CAT(b, c, i) ((const EfGame *)((const char *)(b) + (size_t)ef_block_size((c).tiles, (c).units) * (size_t)(i)))
#define EF_VIEW_AT(v, c, i) ((EfView *)((char *)(v) + (size_t)ef_view_size((c).tiles) * (size_t)(i)))
#define EF_MENU_AT(m, c, i) ((EfMenu *)((char *)(m) + ef_menu_size((c).rows) * (size_t)(i)))
#define EF_CMENU_AT(m, c, i) ((const EfMenu *)((const char *)(m) + ef_menu_size((c).rows) * (size_t)(i)))

/* the legal list, compiled once and called by the kernels that want one */
__device__ __noinline__ EfResult ef_device_menu(const EfGame *g, EfCaps caps, const EfTables *t, EfMenuWork *w, EfMenu *m) {
    EfResult r = ef_game_check(g, caps.tiles, caps.units);
    m->len = 0;
    if (r.code == EF_OK) r = ef_menu(g, t, w, m);
    return r;
}

__device__ __noinline__ EfResult ef_device_menu_core(const EfGame *g, const EfTables *t, EfMenuWork *w, EfMenu *m) {
    return ef_menu_core(g, t, w, m);
}

__global__ void k_menus(const EfGame *games, EfCaps caps, int count, const EfTables *tables, EfMenuWork *work, EfMenu *menus, EfResult *results) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= count) return;
    EfMenu *m = EF_MENU_AT(menus, caps, g);
    ef_menu_init(m, caps.rows);
    results[g] = ef_device_menu(EF_CAT(games, caps, g), caps, tables, &work[g], m);
}

/* every list of a batch empty, with the batch's capacity */
__global__ void k_menu_init(EfMenu *menus, EfCaps caps, int count) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= count) return;
    ef_menu_init(EF_MENU_AT(menus, caps, g), caps.rows);
}

/* The arrays a batch exports in device memory besides its views' planes and its lists' rows
 *: per slot the viewer, turn and stars; a player row per
 * seat the batch has room for (EfOut seats: ef_cuda_create) of seat, tribe, relation and score;
 * the viewer's technologies. -1 where unused, and in every
 * row of a slot that is not playing, as the Python package's views. */
#define EF_OUT_SCALARS 3
#define EF_OUT_PLAYER_FIELDS 4
/* the optional outputs a batch is made with: each is
 * computed and allocated only when asked for */
#define EF_WANT_PREVIEWS 1
#define EF_WANT_OTHER_VIEW 2
#define EF_WANT_INCOME 4
#define EF_WANT_CITY_SCORE 8
#define EF_WANT_PROGRESSION 16
#define EF_WANT_SCOREBOARD 32
#define EF_WANT_PLANE(k) (256 << (k))   /* outputs.h EF_PLANE_* */
#define EF_WANT_ALL (EF_WANT_PREVIEWS | EF_WANT_OTHER_VIEW | EF_WANT_INCOME | EF_WANT_CITY_SCORE | EF_WANT_PROGRESSION | EF_WANT_SCOREBOARD \
                     | (EF_WANT_PLANE(EF_PLANES) - EF_WANT_PLANE(0)))
/* where the outputs from the game go (kernel/outputs.h), NULL for one not asked for: per plane
 * `cells` int16 per slot, the income one int32 per slot, the city score `cells` int32 per slot,
 * the progression EF_PROGRESSION_LEN(seats) int32 per slot, the scoreboard EF_SCOREBOARD_LEN(seats)
 * int64 per slot. Kept in device memory behind one pointer: EfOut, passed by value to every slot kernel,
 * stays the size it had before these outputs (a larger EfOut made the slot kernel fault on the 3090,
 * CUDA error 700, with nothing asked for). */
typedef struct EfOptional {
    int16_t *planes[EF_PLANES];
    int32_t *income, *city_score, *progression;
    int64_t *scoreboard;
} EfOptional;

typedef struct {
    int32_t *scalars;
    int64_t *players;
    int16_t *tech;
    int16_t (*previews)[4];   /* the list's capacity (EfMenu cap) per slot, or NULL */
    /* the outputs from the game (EfOptional), in device memory; NULL when none was asked for */
    const struct EfOptional *optional;
    /* the other seat's view (outputs.h ef_other_view) and its exported arrays, laid out as the
     * mover's; all NULL unless asked for */
    EfView *other_views;
    int32_t *other_scalars;
    int64_t *other_players;
    int16_t *other_tech;
    size_t view_size;
    int16_t techs, seats;   /* the technologies and the player rows exported per slot */
    int32_t cells;
} EfOut;
static_assert(sizeof(EfOut) == 88, "EfOut must stay 88 bytes (keep optional pointers in EfOptional)");

/* The head of a slot run: advance (when index != -2), check winner/truncation; sets
 * *need_refresh = 1 when the slot stays active and needs view + menu. Every lane gets the result; status, winner and
 * need_refresh are lane 0's to write. */
__device__ __noinline__ EfResult ef_device_step_head(EfGame *g, const EfTables *t, EfMenu *m, int32_t index, int32_t *status,
                                                     int32_t *winner, int *need_refresh, int lane) {
    *need_refresh = 0;
    EfResult r = ef_ok();
    if (index != -2) {
        EfMove move;
        int32_t elapsed;
        if (lane == 0) {
            if (index < 0 || index >= m->len) r = ef_err(EF_ERR_INVARIANT, __LINE__);
            else ef_move_of_row(g, &EF_ROWS(m)[index], &move);
        }
        __syncwarp();
        r = ef_bcast_res(r);
        if (r.code == EF_OK) r = ef_advance_warp(g, t, &move, &elapsed, lane);
        if (r.code != EF_OK) return r;
    }
    if (lane == 0) {
        int has;
        m->len = 0;
        r = ef_frame_winner(g, &has, winner);
        if (r.code == EF_OK) {
            if (has) {
                *status = EF_ENDED_STATUS;
            } else {
                *winner = 0;
                if (g->decisions == (uint64_t)g->action_limit) *status = EF_TRUNCATED;
                else *need_refresh = 1;
            }
        }
    }
    __syncwarp();
    return ef_bcast_res(r);
}

/* Warp-cooperative view writer (32 lanes cooperate over tiles[0..n); exact sequential fallback on error). */
__device__ __noinline__ EfResult ef_view_write_warp(const EfGame *g, const EfTables *t, int32_t viewer, EfView *out, int lane) {
    int mi = 0, rainbow = 0;
    uint32_t revealed = 0u;
    EfResult r = ef_ok();
    if (lane == 0) r = ef_view_write_head(g, t, viewer, out, &mi, &revealed, &rainbow);
    __syncwarp();
    r = ef_bcast_res(r);
    if (r.code != EF_OK) return r;
    revealed = __shfl_sync(0xffffffffu, revealed, 0);
    rainbow = __shfl_sync(0xffffffffu, rainbow, 0);
    int16_t *tiles = ef_view_tiles(out);
    const int n = g->tile_count;
    EfResult tr = ef_ok();
    for (int base = 0; base < n; base += 32) {
        int i = base + lane;
        if (i < n && tr.code == EF_OK)
            tr = ef_view_write_tile(g, t, viewer, revealed, rainbow, tiles, n, i);
    }
    if (__any_sync(0xffffffffu, tr.code != EF_OK)) {
        __syncwarp();
        if (lane == 0) r = ef_view_write(g, t, viewer, out);
        __syncwarp();
        return ef_bcast_res(r);
    }
    if (lane == 0) r = ef_view_write_tail(g, t, viewer, mi, revealed, out);
    __syncwarp();
    return ef_bcast_res(r);
}

__device__ __noinline__ EfResult ef_other_view_warp(const EfGame *g, const EfTables *t, EfView *out, int lane) {
    int32_t seat = EF_NONE;
    if (lane == 0) {
        seat = ef_other_seat(g);
        if (seat == EF_NONE) out->viewer = EF_NONE;
    }
    __syncwarp();
    seat = __shfl_sync(0xffffffffu, seat, 0);
    if (seat == EF_NONE) return ef_ok();
    return ef_view_write_warp(g, t, seat, out, lane);
}

__device__ __noinline__ EfResult ef_menu_previews_warp(const EfGame *g, const EfTables *t, const EfMenu *m,
                                                       int16_t (*out)[4], int lane) {
    int32_t mover = g->players[g->current_player_index].id;
    int32_t len = m->len;
    EfResult tr = ef_ok();
    for (int32_t base = 0; base < len; base += 32) {
        int32_t k = base + lane;
        if (k < len && tr.code == EF_OK)
            tr = ef_menu_preview_row(g, t, mover, m, k, out[k]);
    }
    if (__any_sync(0xffffffffu, tr.code != EF_OK)) {
        __syncwarp();
        EfResult r = ef_ok();
        if (lane == 0) r = ef_menu_previews(g, t, m, out);
        __syncwarp();
        return ef_bcast_res(r);
    }
    __syncwarp();
    return ef_ok();
}

__device__ __noinline__ EfResult ef_slot_outputs_warp(int g, const EfGame *game, const EfTables *tables, const EfView *v,
                                                      const EfOptional *x, int32_t cells, int32_t seats, int lane) {
    size_t at = (size_t)g * (size_t)cells;
    EfQueryOut q;
    for (int p = 0; p < EF_PLANES; p++) q.planes[p] = x->planes[p] ? x->planes[p] + at : 0;
    q.income = x->income ? x->income + g : 0;
    q.city_score = x->city_score ? x->city_score + at : 0;
    EfResult r = ef_ok();
    if (ef_query_asked(&q)) {
        int32_t viewer = game->players[game->current_player_index].id;
        int n = game->tile_count;
        int32_t width = game->width, height = n / width;
        int np = game->player_count;
        uint32_t def15_mask[EF_MAX_PLAYERS];
        int32_t p_ids[EF_MAX_PLAYERS];
        if (q.planes[EF_PLANE_DEFENCE]) ef_query_outputs_prep_def(game, tables, def15_mask, p_ids);
        int16_t *city_units = q.planes[EF_PLANE_CITY_UNITS];
        if (city_units) {
            for (int i = lane; i < n; i += 32) city_units[i] = 0;
            __syncwarp();
        }
        int32_t my_inc = 0;
        EfResult err = ef_ok();
        for (int base = 0; base < n; base += 32) {
            int i = base + lane;
            int32_t cu_home = EF_NONE;
            if (i < n && err.code == EF_OK)
                err = ef_query_outputs_tile(game, tables, viewer, &q, width, height, np, def15_mask, p_ids, i, &my_inc, &cu_home);
            if (city_units) {
                unsigned mask = __ballot_sync(0xffffffffu, cu_home != EF_NONE);
                while (mask) {
                    int src = __ffs((int)mask) - 1;
                    int32_t hs = __shfl_sync(0xffffffffu, cu_home, src);
                    if (lane == 0) city_units[hs]++;
                    mask &= mask - 1u;
                }
            }
        }
        if (__any_sync(0xffffffffu, err.code != EF_OK)) {
            __syncwarp();
            if (lane == 0) r = ef_query_outputs_fallback(game, tables, viewer, &q);
            __syncwarp();
            r = ef_bcast_res(r);
            if (r.code != EF_OK) return r;
        } else {
            if (q.income) {
                uint32_t acc = (uint32_t)my_inc;
                for (int off = 16; off > 0; off >>= 1)
                    acc += __shfl_down_sync(0xffffffffu, acc, off);
                if (lane == 0) *q.income = (int32_t)acc;
            }
            if (city_units) {
                __syncwarp();
                for (int i = lane; i < n; i += 32) ef_query_outputs_finish_cu_tile(game, viewer, city_units, i);
            }
            __syncwarp();
        }
    }
    if (x->progression) {
        if (lane == 0) ef_progression_row(game, v, seats, x->progression + (size_t)g * EF_PROGRESSION_LEN(seats));
        __syncwarp();
    }
    if (x->scoreboard) {
        if (lane == 0)
            r = ef_scoreboard_row(game, game->players[game->current_player_index].id, seats,
                                  x->scoreboard + (size_t)g * EF_SCOREBOARD_LEN(seats));
        __syncwarp();
        r = ef_bcast_res(r);
    }
    return r;
}

__device__ __forceinline__ void ef_export_view_warp(int g, EfView *v, int shown, int32_t *scalars, int64_t *players,
                                                    int16_t *tech, EfOut o, int lane) {
    int32_t *sc = scalars + (size_t)g * EF_OUT_SCALARS;
    int64_t *pl = players + (size_t)g * (size_t)o.seats * EF_OUT_PLAYER_FIELDS;
    int16_t *te = tech + (size_t)g * (size_t)o.techs;
    for (int k = lane; k < o.seats * EF_OUT_PLAYER_FIELDS; k += 32) pl[k] = -1;
    for (int k = lane; k < o.techs; k += 32) te[k] = -1;
    __syncwarp();
    if (!shown) {
        int16_t *tiles = ef_view_tiles(v);
        int total = EF_VIEW_PLANES * o.cells;
        for (int k = lane; k < total; k += 32) tiles[k] = -1;
        if (lane < EF_OUT_SCALARS) sc[lane] = -1;
        __syncwarp();
        return;
    }
    if (lane == 0) {
        sc[0] = v->viewer;
        sc[1] = v->turn;
        sc[2] = v->stars;
    }
    int np = v->players_len < o.seats ? v->players_len : o.seats;
    if (lane < np) {
        pl[lane * EF_OUT_PLAYER_FIELDS + 0] = v->players[lane].seat;
        pl[lane * EF_OUT_PLAYER_FIELDS + 1] = v->players[lane].tribe;
        pl[lane * EF_OUT_PLAYER_FIELDS + 2] = v->players[lane].relation;
        pl[lane * EF_OUT_PLAYER_FIELDS + 3] = v->players[lane].score;
    }
    int nt = v->tech_len < o.techs ? v->tech_len : o.techs;
    for (int k = lane; k < nt; k += 32) te[k] = v->tech[k];
    __syncwarp();
}

__device__ __noinline__ void ef_slot_epilogue_warp(int g, EfMenu *m, int32_t before, EfView *v, int32_t status, EfOut o, int lane) {
    int playing = status == EF_PLAYING;
    int32_t cur_len = m->len;
    int32_t len = playing ? cur_len : 0;
    int32_t top = before > cur_len ? before : cur_len;
    if (top > m->cap) top = m->cap;
    EfRow *rows = EF_ROWS(m);
    for (int32_t k = len + lane; k < top; k += 32)
        for (int f = 0; f < 6; f++) rows[k].f[f] = 0;
    __syncwarp();
    if (lane == 0) m->len = len;
    if (o.previews) {
        int16_t (*pv)[4] = o.previews + (size_t)g * (size_t)m->cap;
        for (int32_t k = len + lane; k < top; k += 32)
            for (int f = 0; f < 4; f++) pv[k][f] = 0;
    }
    const EfOptional *x = o.optional;
    if (x && !playing) {
        size_t at = (size_t)g * (size_t)o.cells;
        for (int p = 0; p < EF_PLANES; p++)
            if (x->planes[p])
                for (int k = lane; k < o.cells; k += 32) x->planes[p][at + (size_t)k] = -1;
        if (x->city_score)
            for (int k = lane; k < o.cells; k += 32) x->city_score[at + (size_t)k] = -1;
        if (x->income && lane == 0) x->income[g] = -1;
        if (x->progression)
            for (int k = lane; k < EF_PROGRESSION_LEN(o.seats); k += 32)
                x->progression[(size_t)g * (size_t)EF_PROGRESSION_LEN(o.seats) + (size_t)k] = -1;
        if (x->scoreboard)
            for (int k = lane; k < EF_SCOREBOARD_LEN(o.seats); k += 32)
                x->scoreboard[(size_t)g * (size_t)EF_SCOREBOARD_LEN(o.seats) + (size_t)k] = -1;
    }
    ef_export_view_warp(g, v, playing, o.scalars, o.players, o.tech, o, lane);
    if (o.other_views) {
        EfView *ov = (EfView *)((char *)o.other_views + o.view_size * (size_t)g);
        int shown = playing && ov->viewer >= 0;
        __syncwarp();
        if (!shown && lane == 0) ov->viewer = EF_NONE;   /* the header says so too, not only the exports */
        __syncwarp();
        ef_export_view_warp(g, ov, shown, o.other_scalars, o.other_players, o.other_tech, o, lane);
    }
}

/* Warp-cooperative build rows (32 lanes compute 64-bit option masks in parallel; lane 0 commits in tile order). */
__device__ __noinline__ EfResult ef_menu_build_warp(const EfGame *g, const EfTables *t, int32_t mover,
                                                    const EfMenuWork *w, EfMask abilities, EfMenu *m, int lane) {
    const int n = g->tile_count;
    for (int base = 0; base < n; base += 32) {
        int i = base + lane;
        uint64_t ok_mask = 0ull;
        EfResult tr = ef_ok();
        if (i < n) tr = ef_build_tile_mask(g, t, mover, i, w, abilities, &ok_mask);
        if (__any_sync(0xffffffffu, tr.code != EF_OK)) return ef_err(EF_ERR_INVARIANT, __LINE__);
        unsigned active = __ballot_sync(0xffffffffu, ok_mask != 0ull);
        EfResult cr = ef_ok();
        while (active) {
            int src = __ffs((int)active) - 1;
            uint64_t mask = ef_bcast_u64(ok_mask, src);
            if (lane == 0 && cr.code == EF_OK) {
                EfXy coord = ef_ctiles(g)[base + src].coordinates;
                while (mask) {
                    int k = __ffsll((long long)mask) - 1;
                    cr = ef_row(g, m, EF_K_BUILD, EF_NO, coord, w->option_kind[k], -1, w->option_cost[k]);
                    if (cr.code != EF_OK) break;
                    mask &= mask - 1ull;
                }
            }
            active &= active - 1u;
        }
        cr = ef_bcast_res(cr);
        if (cr.code != EF_OK) return cr;
    }
    return ef_ok();
}

/* Warp-cooperative attack rows (32 units in parallel; lane 0 commits in unit order). */
__device__ __noinline__ EfResult ef_menu_attack_warp(const EfGame *g, const EfTables *t, int32_t mover,
                                                     const uint32_t *atk_tiles, int n_atk, EfMenu *m, int lane) {
    for (int base = 0; base < n_atk; base += 32) {
        int pos = base + lane;
        int tile_i = 0;
        EfTargets targets;
        targets.len = 0;
        EfResult tr = ef_ok();
        if (pos < n_atk) {
            tile_i = (int)atk_tiles[pos];
            tr = ef_attack_unit_targets(g, t, mover, tile_i, &targets);
        }
        if (__any_sync(0xffffffffu, tr.code != EF_OK)) return ef_err(EF_ERR_INVARIANT, __LINE__);
        unsigned active = __ballot_sync(0xffffffffu, targets.len > 0);
        EfResult cr = ef_ok();
        while (active) {
            int src = __ffs((int)active) - 1;
            int st = __shfl_sync(0xffffffffu, tile_i, src);
            int tlen = __shfl_sync(0xffffffffu, targets.len, src);
            EfXy sc = ef_ctiles(g)[st].coordinates;
            for (int k = 0; k < tlen; k++) {
                int32_t tx = __shfl_sync(0xffffffffu, k < targets.len ? targets.at[k].x : 0, src);
                int32_t ty = __shfl_sync(0xffffffffu, k < targets.len ? targets.at[k].y : 0, src);
                if (lane == 0 && cr.code == EF_OK)
                    cr = ef_row(g, m, EF_K_ATTACK, sc, ef_xy(tx, ty), -1, -1, -1);
            }
            active &= active - 1u;
        }
        cr = ef_bcast_res(cr);
        if (cr.code != EF_OK) return cr;
    }
    return ef_ok();
}

/* Warp-cooperative move rows on <= 256 tile boards (32 units in parallel; lane 0 commits reach bitsets). */
__device__ __noinline__ EfResult ef_menu_move_warp(const EfGame *g, const EfTables *t, int32_t mover,
                                                   EfMenuWork *w, int n_move, EfMenu *m, int lane, int *need_fallback) {
    *need_fallback = 0;
    const int n = g->tile_count;
    const int nwords = (n + 63) >> 6;
    for (int base = 0; base < n_move; base += 32) {
        int pos = base + lane;
        int tile_i = 0;
        uint64_t reach[4] = { 0ull, 0ull, 0ull, 0ull };
        int fb = 0;
        EfResult tr = ef_ok();
        if (pos < n_move) {
            tile_i = w->costs[EF_MAX_TILES - 1 - pos];
            tr = ef_move_unit_256(g, t, mover, &w->mover, tile_i, reach, &fb);
        }
        if (__any_sync(0xffffffffu, tr.code != EF_OK || fb != 0)) {
            *need_fallback = 1;
            return ef_ok();
        }
        unsigned active = __ballot_sync(0xffffffffu, (reach[0] | reach[1] | reach[2] | reach[3]) != 0ull);
        EfResult cr = ef_ok();
        while (active) {
            int src = __ffs((int)active) - 1;
            int st = __shfl_sync(0xffffffffu, tile_i, src);
            EfXy sc = ef_ctiles(g)[st].coordinates;
            for (int wi = 0; wi < nwords; wi++) {
                uint64_t word = ef_bcast_u64(reach[wi], src);
                if (lane == 0 && cr.code == EF_OK) {
                    while (word) {
                        int bit = __ffsll((long long)word) - 1;
                        int tgt = (wi << 6) + bit;
                        cr = ef_row(g, m, EF_K_MOVE, sc, ef_ctiles(g)[tgt].coordinates, -1, -1, -1);
                        if (cr.code != EF_OK) break;
                        word &= word - 1ull;
                    }
                }
            }
            active &= active - 1u;
        }
        cr = ef_bcast_res(cr);
        if (cr.code != EF_OK) return cr;
    }
    return ef_ok();
}

/* Warp-cooperative legal menu generation (caller must have cleared EF_SEEN(m) and set m->len = 0).
 * Falls back to exact sequential ef_menu on lane 0 on any error, capacity overflow, or rare flood overflow. */
__device__ __noinline__ EfResult ef_menu_warp(const EfGame *g, const EfTables *t, EfMenuWork *w, EfMenu *m, int lane) {
    int32_t mover = g->players[g->current_player_index].id;
    int fast_path = 0;
    EfMask abilities = { 0ull, 0ull };
    int can_imp_act = 0;
    uint32_t peace_mask = 0u;
    int bad_mover = 0;
    if (lane == 0) {
        m->len = 0;
        for (int k = g->triggers_len - 1; k >= 0; k--) {
            if (g->triggers[k].player == mover) { fast_path = 1; break; }
        }
        if (!fast_path && (g->current_state != EF_STARTED || g->actions_len != 0 || g->current_command != g->commands))
            fast_path = 1;
        if (!fast_path) {
            const EfPlayer *mp = 0;
            if (ef_mover_player(g, mover, &mp).code != EF_OK) {
                bad_mover = 1;
            } else {
                abilities = ef_player_abilities(g, t, mover);
                can_imp_act = ef_has(abilities, EF_AB_DESTROY) || ef_has(abilities, EF_AB_DECOMPOSE);
                for (int k = 0; k < mp->relations_len; k++) {
                    int32_t id = mp->relation_ids[k];
                    if (id > 0 && id < 32 && mp->relations[k].state == EF_PEACE) peace_mask |= 1u << (uint32_t)id;
                }
            }
        }
    }
    __syncwarp();
    fast_path = __shfl_sync(0xffffffffu, fast_path, 0);
    if (fast_path) {
        EfResult r = ef_ok();
        if (lane == 0) r = ef_device_menu_core(g, t, w, m);
        __syncwarp();
        return ef_bcast_res(r);
    }
    bad_mover = __shfl_sync(0xffffffffu, bad_mover, 0);
    if (bad_mover) goto fallback;
    abilities.lo = ef_bcast_u64(abilities.lo, 0);
    abilities.hi = ef_bcast_u64(abilities.hi, 0);
    can_imp_act = __shfl_sync(0xffffffffu, can_imp_act, 0);
    peace_mask = __shfl_sync(0xffffffffu, peace_mask, 0);

    {
        const int n = g->tile_count;
        for (int i = lane; i < n; i += 32) {
            w->limited[i] = 0ull;
            w->home_count[i] = 0;
        }
        __syncwarp();

        int any_ice = 0, any_explored = 0;
        int n_train = 0, n_imp = 0, n_units = 0, n_move = 0, n_atk = 0;
        for (int base = 0; base < n; base += 32) {
            int i = base + lane;
            int32_t lim_c = EF_NONE, home_c = EF_NONE;
            uint64_t lim_bit = 0ull;
            int is_train = 0, is_imp = 0, is_unit = 0, is_move = 0, is_atk = 0;
            if (i < n) {
                const EfTile *tile = &ef_ctiles(g)[i];
                if (tile->terrain_n == EF_ICE) any_ice = 1;
                if (tile->has_improvement_n && tile->improvement.kind_n >= 0 && tile->improvement.kind_n < 64) {
                    EfXy city = tile->ruling_city;
                    int32_t c = ef_tile_index(g, city);
                    if (c != EF_NONE && !ef_xy_eq(tile->coordinates, city)) {
                        int32_t dx = tile->coordinates.x - city.x, dy = tile->coordinates.y - city.y;
                        if (dx >= -2 && dx <= 2 && dy >= -2 && dy <= 2) {
                            lim_c = c;
                            lim_bit = 1ull << (uint32_t)tile->improvement.kind_n;
                        }
                    }
                }
                if (tile->unit_n != EF_NONE)
                    home_c = ef_tile_index(g, ef_cunits(g)[tile->unit_n].home);
                if (ef_tile_explored(tile, mover)) {
                    any_explored = 1;
                    is_train = tile->owner_n == mover && tile->unit_n == EF_NONE
                               && tile->has_improvement_n && tile->improvement.kind_n == EF_CITY;
                    is_imp = can_imp_act && tile->has_improvement_n && tile->owner_n == mover;
                    if (tile->unit_n != EF_NONE) {
                        const EfUnit *u = &ef_cunits(g)[tile->unit_n];
                        if (u->owner_n == mover) {
                            is_unit = 1;
                            int frozen = ef_unit_effect(g, u, EF_FROZEN);
                            is_move = !u->moved_n && !frozen;
                            is_atk = !u->attacked_n && !frozen;
                        }
                    }
                }
            }
            unsigned lm = __ballot_sync(0xffffffffu, lim_c != EF_NONE);
            while (lm) {
                int src = __ffs((int)lm) - 1;
                int32_t c = __shfl_sync(0xffffffffu, lim_c, src);
                uint64_t b = ef_bcast_u64(lim_bit, src);
                if (lane == 0) w->limited[c] |= b;
                lm &= lm - 1u;
            }
            unsigned hm = __ballot_sync(0xffffffffu, home_c != EF_NONE);
            while (hm) {
                int src = __ffs((int)hm) - 1;
                int32_t hc = __shfl_sync(0xffffffffu, home_c, src);
                if (lane == 0) w->home_count[hc]++;
                hm &= hm - 1u;
            }
            unsigned tm = __ballot_sync(0xffffffffu, is_train);
            unsigned im = __ballot_sync(0xffffffffu, is_imp);
            unsigned um = __ballot_sync(0xffffffffu, is_unit);
            unsigned mm = __ballot_sync(0xffffffffu, is_move);
            unsigned am = __ballot_sync(0xffffffffu, is_atk);
            if (lane == 0) {
                while (tm) {
                    int s = __ffs((int)tm) - 1;
                    w->costs[n_train++] = base + s;
                    tm &= tm - 1u;
                }
                while (im) {
                    int s = __ffs((int)im) - 1;
                    w->cost_stamp[n_imp++] = (uint32_t)(base + s);
                    im &= im - 1u;
                }
                while (um) {
                    int s = __ffs((int)um) - 1;
                    int32_t flags = ((am >> s) & 1u) ? 0x20000 : 0;
                    w->queue[n_units++] = (base + s) | flags;
                    um &= um - 1u;
                }
                while (mm) {
                    int s = __ffs((int)mm) - 1;
                    w->costs[EF_MAX_TILES - 1 - n_move++] = base + s;
                    mm &= mm - 1u;
                }
                n_atk += __popc(am);
            }
        }
        any_ice = __any_sync(0xffffffffu, any_ice != 0);
        any_explored = __any_sync(0xffffffffu, any_explored != 0);
        n_train = __shfl_sync(0xffffffffu, n_train, 0);
        n_imp = __shfl_sync(0xffffffffu, n_imp, 0);
        n_units = __shfl_sync(0xffffffffu, n_units, 0);
        n_move = __shfl_sync(0xffffffffu, n_move, 0);
        n_atk = __shfl_sync(0xffffffffu, n_atk, 0);
        if (lane == 0) {
            w->has_ice = any_ice;
            w->have_limited = 1;
            w->have_home_count = 1;
            w->have_unlocked = 0;
            w->have_mover = 0;
        }
        __syncwarp();

        if (any_explored) {
            EfResult r = ef_ok();
            int options_len = 0;
            if (lane == 0) {
                r = ef_unlocked_improvements(g, t, mover, w);
                if (r.code == EF_OK) r = ef_build_options(g, t, mover, abilities, w);
                if (r.code == EF_OK) {
                    w->have_unlocked = 1;
                    options_len = w->options_len;
                    if (n_move > 0) r = ef_mover_context_head(g, t, mover, &w->mover);
                }
            }
            __syncwarp();
            r = ef_bcast_res(r);
            if (r.code != EF_OK) goto fallback;
            options_len = __shfl_sync(0xffffffffu, options_len, 0);

            if (n_move > 0) {
                for (int i = lane; i < n; i += 32) w->mover.guarded[i] = 1u;
                __syncwarp();
                int32_t width = g->width, height = n / width;
                for (int base = 0; base < n; base += 32) {
                    int i = base + lane;
                    int is_guard = 0;
                    if (i < n) {
                        const EfUnit *e = ef_occupant(g, &ef_ctiles(g)[i]);
                        if (e && e->owner_n != mover && e->leader == 0) {
                            int peace = (e->owner_n == 0) ? 0
                                        : ((e->owner_n > 0 && e->owner_n < 32)
                                           ? (int)((peace_mask >> (uint32_t)e->owner_n) & 1u)
                                           : (ef_relation(g, mover, e->owner_n) == EF_PEACE));
                            is_guard = !peace && !ef_unit_effect(g, e, EF_INVISIBLE_EFFECT);
                        }
                    }
                    unsigned gm = __ballot_sync(0xffffffffu, is_guard);
                    if (lane == 0) {
                        while (gm) {
                            int src = __ffs((int)gm) - 1;
                            EfXy c = ef_ctiles(g)[base + src].coordinates;
                            for (int32_t dx = -1; dx <= 1; dx++) {
                                int32_t nx = c.x + dx;
                                if (nx < 0 || nx >= width) continue;
                                for (int32_t dy = -1; dy <= 1; dy++) {
                                    if (dx == 0 && dy == 0) continue;
                                    int32_t ny = c.y + dy;
                                    if (ny < 0 || ny >= height) continue;
                                    w->mover.guarded[ny * width + nx] = 2u;
                                }
                            }
                            gm &= gm - 1u;
                        }
                    }
                }
                __syncwarp();
            }

            if (options_len > 0) {
                r = ef_menu_build_warp(g, t, mover, w, abilities, m, lane);
                if (r.code != EF_OK) goto fallback;
            }

            if (lane == 0) {
                for (int k = 0; k < n_train && r.code == EF_OK; k++)
                    r = ef_train_rows(g, t, mover, w->costs[k], w, m);
                for (int k = 0; k < n_imp && r.code == EF_OK; k++)
                    r = ef_improvement_rows(g, t, mover, (int)w->cost_stamp[k], abilities, m);
                int ak = 0;
                for (int k = 0; k < n_units && r.code == EF_OK; k++) {
                    int32_t entry = w->queue[k];
                    int ti = entry & 0xffff;
                    if (entry & 0x20000) w->cost_stamp[ak++] = (uint32_t)ti;
                    r = ef_unit_rows(g, t, mover, ti, w, abilities, m);
                }
            }
            __syncwarp();
            r = ef_bcast_res(r);
            if (r.code != EF_OK) goto fallback;

            if (n_atk > 0) {
                r = ef_menu_attack_warp(g, t, mover, w->cost_stamp, n_atk, m, lane);
                if (r.code != EF_OK) goto fallback;
            }

            if (n_move > 0) {
                if (n <= 256) {
                    int fb = 0;
                    r = ef_menu_move_warp(g, t, mover, w, n_move, m, lane, &fb);
                    if (r.code != EF_OK || fb) goto fallback;
                } else {
                    for (int i = lane; i < n; i += 32) w->cost_stamp[i] = 0u;
                    __syncwarp();
                    if (lane == 0) {
                        w->cost_gen = 0u;
                        w->have_mover = 1;
                        for (int i = 0; i < n && r.code == EF_OK; i++) {
                            const EfTile *tile = &ef_ctiles(g)[i];
                            if (ef_tile_explored(tile, mover) && tile->unit_n != EF_NONE
                                && ef_cunits(g)[tile->unit_n].owner_n == mover && !ef_cunits(g)[tile->unit_n].moved_n)
                                r = ef_move_rows(g, t, mover, i, w, m);
                        }
                    }
                    __syncwarp();
                    r = ef_bcast_res(r);
                    if (r.code != EF_OK) goto fallback;
                }
            }
        }

        {
            EfResult r = ef_ok();
            if (lane == 0) {
                r = ef_research_rows(g, t, mover, m);
                if (r.code == EF_OK) r = ef_diplomacy_rows(g, t, mover, m);
                if (r.code == EF_OK) r = ef_row(g, m, EF_K_END_TURN, EF_NO, EF_NO, -1, -1, -1);
                if (r.code == EF_OK) r = ef_resign_row(g, m);
                if (r.code == EF_OK) ef_sort_rows(m);
            }
            __syncwarp();
            r = ef_bcast_res(r);
            if (r.code != EF_OK) goto fallback;
            return ef_ok();
        }
    }

fallback:
    __syncwarp();
    {
        EfResult r = ef_ok();
        if (lane == 0) {
            const int32_t tried = m->len;
            r = ef_menu(g, t, w, m);
            /* a shorter list than the attempt's: the epilogue clears only up to the list's end */
            for (int32_t k = m->len; k < tried; k++) memset(&EF_ROWS(m)[k], 0, sizeof(EfRow));
        }
        __syncwarp();
        return ef_bcast_res(r);
    }
}

/* Phase 1 of split step (1 warp per game, blockDim = (1, 32)): the rules, on lane 0 but for the parts the warp shares
 * (advance_warp.h). Their 255-reg / 7.7 KB stack footprint stays out of k_step_refresh_warp. */
__global__ void k_step_advance(EfGame *games, EfCaps caps, int count, const EfTables *tables, EfResult *checks,
                               EfMenu *menus, const int32_t *actions, int32_t *applied, int32_t *status,
                               int32_t *winners, EfResult *results, const int32_t *counts, uint32_t *word,
                               int32_t *step_state) {
    const int g = blockIdx.x, lane = threadIdx.y;
    if (g >= count) return;
    const int32_t a = actions[g];
    const int playing = status[g] == EF_PLAYING, runs = playing && a >= 0 && a < counts[g];
    if (!runs) {
        if (lane == 0) {
            applied[g] = a == -1 ? 0 : 2;
            if (!playing) atomicAdd(&word[0], 1u);
            step_state[2 * g + 1] = 0;
        }
        return;
    }
    EfMenu *m = EF_MENU_AT(menus, caps, g);
    EfResult r = checks[g];
    if (lane == 0) {
        applied[g] = 1;
        step_state[2 * g] = m->len;
    }
    __syncwarp();
    int need_refresh = 0;
    if (r.code == EF_OK)
        r = ef_device_step_head(EF_AT(games, caps, g), tables, m, a, &status[g], &winners[g], &need_refresh, lane);
    if (lane == 0) {
        results[g] = r;
        step_state[2 * g + 1] = (r.code == EF_OK && need_refresh) ? 1 : 2;
    }
}

__global__ void k_slots_advance(EfGame *games, EfCaps caps, int count, const EfTables *tables, EfResult *checks,
                                EfMenu *menus, const int32_t *index, int32_t *status, int32_t *winners,
                                EfResult *results, int32_t *step_state) {
    const int g = blockIdx.x, lane = threadIdx.y;
    if (g >= count) return;
    const int32_t idx = index[g];
    EfMenu *m = EF_MENU_AT(menus, caps, g);
    if (idx == -1 || idx <= -3) {
        if (lane == 0) {
            step_state[2 * g + 1] = 0;
            if (idx <= -3) {
                step_state[2 * g] = m->len;
                status[g] = idx == -4 ? EF_FAILED : EF_REFUSED;
                winners[g] = 0;
                checks[g] = ef_err(EF_ERR_INVARIANT, __LINE__);
                results[g] = checks[g];
                step_state[2 * g + 1] = 3;
            }
        }
        return;
    }
    EfResult r = checks[g];
    if (lane == 0) step_state[2 * g] = m->len;
    __syncwarp();
    int need_refresh = 0;
    if (r.code == EF_OK)
        r = ef_device_step_head(EF_AT(games, caps, g), tables, m, idx, &status[g], &winners[g], &need_refresh, lane);
    if (lane == 0) {
        results[g] = r;
        step_state[2 * g + 1] = (r.code == EF_OK && need_refresh) ? 1 : 2;
    }
}

/* Phase 2 of split step (1 warp per game, blockDim = (1, 32)): view, warp-parallel menu, previews,
 * optional outputs, other_view, epilogue. Isolated from the rules (k_step_advance) for 2x SM occupancy & tiny stack. */
__global__ void __launch_bounds__(32, 16)
k_step_refresh_warp(const EfGame *games, EfCaps caps, int count, const EfTables *tables, EfResult *checks,
                    EfMenuWork *work, EfMenu *menus, EfView *views, int32_t *status, int32_t *winners,
                    EfResult *results, int32_t *counts, EfOut o, uint32_t *word, const int32_t *step_state) {
    int g = blockIdx.x;
    int lane = threadIdx.y;
    if (g >= count) return;
    int32_t mode = step_state[2 * g + 1];
    if (mode == 0) return;
    int32_t before = step_state[2 * g];
    EfMenu *m = EF_MENU_AT(menus, caps, g);
    EfView *view = EF_VIEW_AT(views, caps, g);
    if (mode == 3) {
        ef_slot_epilogue_warp(g, m, before, view, status[g], o, lane);
        if (lane == 0) counts[g] = 0;
        return;
    }
    const EfGame *game = EF_CAT(games, caps, g);
    EfResult r = results[g];
    if (mode == 1) {
        int32_t mover = game->players[game->current_player_index].id;
        r = ef_view_write_warp(game, tables, mover, view, lane);
        if (r.code == EF_OK) {
            ef_alias_u64 *seen64 = (ef_alias_u64 *)(void *)EF_SEEN(m);
            int32_t words = m->cap >> 1;
            for (int32_t k = lane; k < words; k += 32) seen64[k] = ~0ull;
            __syncwarp();
            r = ef_menu_warp(game, tables, &work[g], m, lane);
            if (r.code == EF_OK && m->len == 0) r = ef_err(EF_ERR_NO_LEGAL_MOVE, 0);
            if (r.code == EF_OK && lane == 0) status[g] = EF_PLAYING;
            __syncwarp();
        }
    }
    int32_t st = status[g];
    if (r.code == EF_OK && st == EF_PLAYING && o.previews)
        r = ef_menu_previews_warp(game, tables, m, o.previews + (size_t)g * (size_t)m->cap, lane);
    if (r.code == EF_OK && st == EF_PLAYING && o.optional)
        r = ef_slot_outputs_warp(g, game, tables, view, o.optional, o.cells, o.seats, lane);
    if (r.code == EF_OK && st == EF_PLAYING && o.other_views)
        r = ef_other_view_warp(game, tables, (EfView *)((char *)o.other_views + o.view_size * (size_t)g), lane);
    if (r.code != EF_OK) {
        if (lane == 0) {
            checks[g] = r;
            status[g] = ef_error_is_failure(r.code) ? EF_FAILED : EF_REFUSED;
            winners[g] = 0;
        }
        __syncwarp();
        st = status[g];
    }
    ef_slot_epilogue_warp(g, m, before, view, st, o, lane);
    if (lane == 0) {
        counts[g] = m->len;
        results[g] = r;
        if (word) {
            if (r.code != EF_OK) atomicAdd(&word[1], 1u);
            if (st != EF_PLAYING) atomicAdd(&word[0], 1u);
        }
    }
}

/* A uniform random legal row per playing slot, never Resign (kind 35), -1 elsewhere: the
 * benchmark's policy, on the device (batch_bench's on the host) */
__global__ void k_random_actions(const EfMenu *menus, EfCaps caps, const int32_t *status, const int32_t *counts, int count,
                                 uint64_t seed, int32_t *actions) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= count) return;
    if (status[g] != EF_PLAYING) { actions[g] = -1; return; }
    const EfRow *rows = EF_CROWS(EF_CMENU_AT(menus, caps, g));
    int32_t n = counts[g], kept = 0;
    for (int32_t k = 0; k < n; k++) kept += rows[k].f[0] != 35;
    if (kept == 0) { actions[g] = 0; return; }
    uint64_t x = seed ^ (0x9E3779B97F4A7C15ull * (uint64_t)(g + 1));
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
    int32_t pick = (int32_t)(x % (uint64_t)kept);
    for (int32_t k = 0; k < n; k++) {
        if (rows[k].f[0] == 35) continue;
        if (pick-- == 0) { actions[g] = k; return; }
    }
}

/* the rows of every slot, packed: slot g's rows from offsets[g] on */
__global__ void k_gather_rows(const EfMenu *menus, EfCaps caps, int count, const int64_t *offsets, const int32_t *counts,
                              int64_t total, EfRow *rows) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= count) return;
    /* the caller sized `rows` from its own counts: a slot that would not fit is left out */
    if (offsets[g] < 0 || offsets[g] > total - counts[g]) return;
    const EfRow *from = EF_CROWS(EF_CMENU_AT(menus, caps, g));
    for (int k = 0; k < counts[g]; k++) rows[offsets[g] + k] = from[k];
}

__global__ void k_float_cases(int32_t op, int64_t count, const uint32_t *args, uint64_t *out) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = ef_float_case(op, args[4 * i], args[4 * i + 1], args[4 * i + 2], args[4 * i + 3]);
}

__global__ void k_game_digests(const EfGame *games, EfCaps caps, int count, uint64_t *digests, int64_t *probes) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= count) return;
    const EfGame *b = EF_CAT(games, caps, g);
    digests[g] = ef_game_digest(b, ef_block_size(caps.tiles, caps.units));
    /* the probe follows the header's capacities, so only where they are the launch's */
    if (ef_game_check(b, caps.tiles, caps.units).code == EF_OK) ef_game_probe(b, probes + 4 * (size_t)g);
}

__global__ void k_views(const EfGame *games, EfCaps caps, int count, const EfTables *tables, const int32_t *viewers, EfView *views,
                        EfResult *results) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= count) return;
    EfResult r = ef_game_check(EF_CAT(games, caps, g), caps.tiles, caps.units);
    results[g] = r.code == EF_OK ? ef_view_write(EF_CAT(games, caps, g), tables, viewers[g], EF_VIEW_AT(views, caps, g)) : r;
}

/* the persistent batch: one decision in each slot whose block passed its check on upload and
 * has not stopped since; a slot that stops keeps its reason and is not run again */
__global__ void k_checked_advance(EfGame *games, EfCaps caps, int count, const EfTables *tables, const EfMove *moves,
                                  EfResult *checks, EfResult *results, int32_t *elapsed) {
    const int g = blockIdx.x, lane = threadIdx.y;
    if (g >= count) return;
    EfResult r = checks[g];
    const int runs = r.code == EF_OK;
    __syncwarp();
    if (runs) r = ef_advance_warp(EF_AT(games, caps, g), tables, &moves[g], &elapsed[g], lane);
    if (lane == 0) {
        if (r.code != EF_OK) checks[g] = r;
        results[g] = r;
    }
}

/* the persistent batch: views of the slots whose last check passed */
__global__ void k_checked_views(const EfGame *games, EfCaps caps, int count, const EfTables *tables, const int32_t *viewers,
                                const EfResult *checks, EfView *views, EfResult *results) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= count) return;
    results[g] = checks[g].code == EF_OK ? ef_view_write(EF_CAT(games, caps, g), tables, viewers[g], EF_VIEW_AT(views, caps, g)) : checks[g];
}

/* the uploaded blocks into their slots: CUDA block b copies staged block b to slot slots[b],
 * eight bytes per thread step (a block's size is a multiple of 8, ef_block_size) */
__global__ void k_place(EfGame *games, size_t stride, const uint64_t *staged, const int32_t *slots, int count) {
    int b = blockIdx.x;
    if (b >= count) return;
    uint64_t *to = (uint64_t *)((char *)games + (size_t)slots[b] * stride);
    const uint64_t *from = staged + (size_t)b * (stride / 8);
    for (size_t k = threadIdx.x; k < stride / 8; k += blockDim.x) to[k] = from[k];
}

static __device__ uint64_t ef_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

/* ef_game_check of the blocks just placed in `slots` */
__global__ void k_check_slots(const EfGame *games, EfCaps caps, const int32_t *slots, int count, EfResult *checks) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    int g = slots[k];
    checks[g] = ef_game_check(EF_CAT(games, caps, g), caps.tiles, caps.units);
}

__global__ void k_check(const EfGame *games, EfCaps caps, int first, int count, EfResult *checks) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= count) return;
    checks[first + g] = ef_game_check(EF_CAT(games, caps, first + g), caps.tiles, caps.units);
}

/* status.h ef_team_row of every slot (a block that failed its check has a status that says so) */
__global__ void k_teams(const EfGame *games, EfCaps caps, int count, const int32_t *status, const int32_t *winners,
                        EfTeamRow *teams) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < count) ef_team_row(EF_CAT(games, caps, g), status[g], winners[g], &teams[g]);
}

__global__ void k_advance(EfGame *games, EfCaps caps, int count, const EfTables *tables, const EfMove *moves, EfResult *results,
                          int32_t *elapsed) {
    const int g = blockIdx.x, lane = threadIdx.y;
    if (g >= count) return;
    EfResult r = ef_ok();
    if (lane == 0) r = ef_game_check(EF_AT(games, caps, g), caps.tiles, caps.units);
    __syncwarp();
    r = ef_bcast_res(r);
    if (r.code == EF_OK) r = ef_advance_warp(EF_AT(games, caps, g), tables, &moves[g], &elapsed[g], lane);
    if (lane == 0) results[g] = r;
}

/* Copy `tables` to `d_tables`, giving it scratch for the searches of `count` threads; the
 * scratch goes to *scratch, for the caller to free */
static cudaError_t ef_put_tables(EfTables *d_tables, const EfTables *tables, int32_t count, void **scratch) {
    *scratch = NULL;
    EfTables *copy = (EfTables *)malloc(sizeof(EfTables));
    if (!copy) return cudaErrorMemoryAllocation;
    memcpy(copy, tables, sizeof(EfTables));
    size_t n = count > 0 ? (size_t)count : 0;
    /* one region per game or thread of a launch, as large as the largest kind (movement.h EF_SCRATCH_TAKE) */
    size_t size = sizeof(EfSearch);
    if (sizeof(EfRouteWork) > size) size = sizeof(EfRouteWork);
    if (sizeof(EfConnectWork) > size) size = sizeof(EfConnectWork);
    size = (size + 15u) & ~(size_t)15u;
    cudaError_t e = cudaSuccess;
    if (n > 0) e = cudaMalloc(scratch, n * size);
    if (e == cudaSuccess && n > 0) {
        copy->scratch = (uint64_t)(uintptr_t)*scratch;
        copy->scratch_size = (uint64_t)size;
    }
    if (e == cudaSuccess) e = cudaMemcpy(d_tables, copy, sizeof(EfTables), cudaMemcpyHostToDevice);
    free(copy);
    return e;
}

extern "C" {

/* 0, or the CUDA error code of the first call that failed */
int ef_cuda_float_cases(int32_t op, int64_t count, const uint32_t *args, uint64_t *out) {
    if (count <= 0) return 0;
    uint32_t *d_args = NULL;
    uint64_t *d_out = NULL;
    size_t in_bytes = (size_t)count * 4 * sizeof(uint32_t), out_bytes = (size_t)count * sizeof(uint64_t);
    cudaError_t e = cudaMalloc(&d_args, in_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&d_out, out_bytes);
    if (e == cudaSuccess) e = cudaMemcpy(d_args, args, in_bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) {
        k_float_cases<<<(unsigned)((count + 255) / 256), 256>>>(op, count, d_args, d_out);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_args);
    cudaFree(d_out);
    return (int)e;
}

/* Upload `count` blocks, compute each one's digest and probe on the device, and download the
 * blocks into `back`; 0, or the CUDA error code. */
int ef_cuda_games_roundtrip(const EfGame *games, int32_t count, int32_t tile_cap, int32_t unit_cap, EfGame *back, uint64_t *digests, int64_t *probes) {
    if (count <= 0) return 0;
    EfCaps caps = {tile_cap, unit_cap, EF_MAX_ROWS};
    if (!ef_caps_ok(caps)) return (int)cudaErrorInvalidValue;
    size_t stride = (size_t)ef_block_size(tile_cap, unit_cap);
    EfGame *d_games = NULL;
    uint64_t *d_digests = NULL;
    int64_t *d_probes = NULL;
    size_t bytes = (size_t)count * stride;
    cudaError_t e = cudaMalloc(&d_games, bytes);
    if (e == cudaSuccess) e = cudaMalloc(&d_digests, (size_t)count * sizeof(uint64_t));
    if (e == cudaSuccess) e = cudaMalloc(&d_probes, (size_t)count * 4 * sizeof(int64_t));
    if (e == cudaSuccess) e = cudaMemcpy(d_games, games, bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) {
        k_game_digests<<<(unsigned)((count + 31) / 32), 32>>>(d_games, caps, count, d_digests, d_probes);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaMemcpy(digests, d_digests, (size_t)count * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(probes, d_probes, (size_t)count * 4 * sizeof(int64_t), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(back, d_games, bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_games);
    cudaFree(d_digests);
    cudaFree(d_probes);
    return (int)e;
}

/* Upload `count` blocks and the tables, write each game's view for its viewer on the device,
 * and download the views and results (code and argument per game); 0, or the CUDA error code. */
int ef_cuda_views(const EfGame *games, int32_t count, int32_t tile_cap, int32_t unit_cap, const EfTables *tables, const int32_t *viewers, EfView *views,
                  EfResult *results) {
    if (count <= 0) return 0;
    EfCaps caps = {tile_cap, unit_cap, EF_MAX_ROWS};
    if (!ef_caps_ok(caps)) return (int)cudaErrorInvalidValue;
    size_t stride = (size_t)ef_block_size(tile_cap, unit_cap), view_size = (size_t)ef_view_size(tile_cap);
    EfGame *d_games = NULL;
    EfTables *d_tables = NULL;
    int32_t *d_viewers = NULL;
    EfView *d_views = NULL;
    EfResult *d_results = NULL;
    size_t n = (size_t)count;
    cudaError_t e = cudaMalloc(&d_games, n * stride);
    if (e == cudaSuccess) e = cudaMalloc(&d_tables, sizeof(EfTables));
    if (e == cudaSuccess) e = cudaMalloc(&d_viewers, n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&d_views, n * view_size);
    if (e == cudaSuccess) e = cudaMalloc(&d_results, n * sizeof(EfResult));
    if (e == cudaSuccess) e = cudaMemcpy(d_games, games, n * stride, cudaMemcpyHostToDevice);
    void *d_scratch = NULL;
    if (e == cudaSuccess) e = ef_put_tables(d_tables, tables, count, &d_scratch);
    if (e == cudaSuccess) e = cudaMemcpy(d_viewers, viewers, n * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemset(d_views, 0, n * view_size);
    if (e == cudaSuccess) {
        k_views<<<(unsigned)((count + 31) / 32), 32>>>(d_games, caps, count, d_tables, d_viewers, d_views, d_results);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaMemcpy(views, d_views, n * view_size, cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(results, d_results, n * sizeof(EfResult), cudaMemcpyDeviceToHost);
    cudaFree(d_games);
    cudaFree(d_tables);
    cudaFree(d_scratch);
    cudaFree(d_viewers);
    cudaFree(d_views);
    cudaFree(d_results);
    return (int)e;
}

/* ---- copies of whole slots on the device (copy, snapshot, restore) ---- */

/* One per-slot array of a batch: slot g's entry is `bytes` bytes at base + g * bytes. A packed
 * slot (a snapshot) holds every region's entry at its `offset`. */
#define EF_MAX_REGIONS 32
typedef struct {
    uint64_t base, bytes, offset;
} EfRegion;
typedef struct {
    int32_t count, pad;
    uint64_t total;   /* the bytes of one packed slot, a multiple of 8 */
    EfRegion r[EF_MAX_REGIONS];
} EfRegions;

/* the widest word that divides `bytes` (every base is cudaMalloc's, aligned to 256) */
__device__ static uint64_t ef_region_word(uint64_t bytes) {
    return bytes % 8 == 0 ? 8 : bytes % 4 == 0 ? 4 : bytes % 2 == 0 ? 2 : 1;
}

/* copy `bytes` bytes from `from` to `to`, both aligned to `w`, with this CUDA block's threads */
__device__ static void ef_block_copy(char *to, const char *from, uint64_t bytes, uint64_t w) {
    uint64_t n = bytes / w;
    if (w == 8)
        for (uint64_t k = threadIdx.x; k < n; k += blockDim.x) ((uint64_t *)to)[k] = ((const uint64_t *)from)[k];
    else if (w == 4)
        for (uint64_t k = threadIdx.x; k < n; k += blockDim.x) ((uint32_t *)to)[k] = ((const uint32_t *)from)[k];
    else if (w == 2)
        for (uint64_t k = threadIdx.x; k < n; k += blockDim.x) ((uint16_t *)to)[k] = ((const uint16_t *)from)[k];
    else
        for (uint64_t k = threadIdx.x; k < n; k += blockDim.x) to[k] = from[k];
}

/* CUDA block b packs slot slots[b] into packed slot b of `buf` */
__global__ void k_pack_slots(const EfRegions *rg, const int32_t *slots, int count, char *buf) {
    int b = blockIdx.x;
    if (b >= count) return;
    for (int32_t i = 0; i < rg->count; i++) {
        const EfRegion *r = &rg->r[i];
        const char *from = (const char *)(uintptr_t)r->base + (size_t)slots[b] * r->bytes;
        ef_block_copy(buf + (size_t)b * rg->total + r->offset, from, r->bytes, ef_region_word(r->bytes));
    }
}

/* CUDA block b writes packed slot which[b] of `buf` into slot slots[b] (the slots distinct) */
__global__ void k_unpack_slots(const EfRegions *rg, const int32_t *slots, const int32_t *which, int count, const char *buf) {
    int b = blockIdx.x;
    if (b >= count) return;
    for (int32_t i = 0; i < rg->count; i++) {
        const EfRegion *r = &rg->r[i];
        char *to = (char *)(uintptr_t)r->base + (size_t)slots[b] * r->bytes;
        ef_block_copy(to, buf + (size_t)which[b] * rg->total + r->offset, r->bytes, ef_region_word(r->bytes));
    }
}

/* Copy slot `srcs[b]` into `dsts[b]` for b in 0..count directly in device memory (pairwise
 * distinct `dsts` disjoint from `srcs`): one CUDA block per pair copies every per-slot array of
 * the batch (ef_regions). When `rng_salts` is non-NULL and `rng_salts[b] != 0`, SplitMix64-mix
 * the salt into destination `b`'s `gameplay_seed` and `random_hash` (with `has_random_hash = 1`)
 * so counterfactual forks draw independent ruin/scout/rebellion RNG. */
__global__ void k_clone_pairs(const EfRegions *rg, EfGame *games, size_t stride, const EfResult *checks, const int32_t *srcs,
                              const int32_t *dsts, const uint64_t *rng_salts, int32_t count) {
    int b = (int)blockIdx.x;
    if (b >= count) return;
    size_t s = (size_t)srcs[b], d = (size_t)dsts[b];
    if (d == s) return;
    for (int32_t i = 0; i < rg->count; i++) {
        const EfRegion *r = &rg->r[i];
        char *base = (char *)(uintptr_t)r->base;
        ef_block_copy(base + d * r->bytes, base + s * r->bytes, r->bytes, ef_region_word(r->bytes));
    }
    __syncthreads();
    if (threadIdx.x == 0 && rng_salts && rng_salts[b] != 0 && checks[s].code == EF_OK) {
        EfGame *dst_game = (EfGame *)((char *)games + d * stride);
        uint64_t salt = rng_salts[b];
        uint64_t base_seed = (uint64_t)dst_game->gameplay_seed;
        uint64_t base_hash = dst_game->has_random_hash ? (uint64_t)dst_game->random_hash : base_seed;
        dst_game->gameplay_seed = (int64_t)ef_splitmix64(base_seed ^ salt);
        dst_game->random_hash = (int64_t)ef_splitmix64(base_hash ^ ef_splitmix64(salt));
        dst_game->has_random_hash = 1;
    }
}

/* ---- a batch that stays on the device ---- */
struct EfDevice {
    int32_t games;
    EfCaps caps;                  /* every slot's capacities */
    size_t stride, view_size;     /* the bytes of each slot's block and view */
    size_t menu_size;             /* the bytes of each slot's legal list (ef_menu_size(caps.rows)) */
    EfGame *d_games;
    EfTables *d_tables;
    int32_t *d_viewers;
    EfView *d_views;
    EfResult *d_results;
    EfResult *d_checks;   /* per slot: ef_game_check of the block last uploaded */
    EfMove *d_moves;
    int32_t *d_elapsed;
    /* the batch's slots (status.h) */
    EfMenuWork *d_work;
    EfMenu *d_menus;
    int32_t *d_index, *d_status, *d_winners, *d_counts;
    int64_t *d_offsets;
    EfRow *d_rows;
    void *d_scratch;              /* the searches' scratch, one entry per slot */
    int64_t rows_capacity;
    /* the device loop: exported arrays (never reallocated while the batch lives), the applied
     * codes of the last device step, its status word, and the bytes copied to and from the host
     * by every call on this batch (ef_copy) */
    EfOut out;
    EfOptional optional;   /* the host's copy of out.optional (all NULL when none was asked for) */
    EfTeamRow *d_teams;      /* ef_cuda_read_teams' rows, made on its first call */
    int32_t *d_applied;
    int32_t *d_step_state;   /* 2 int32 per slot: [2*g] = before m->len, [2*g+1] = refresh mode */
    uint32_t *d_word;
    uint64_t to_device, to_host;
    /* the device step's stream (blocking, so the default stream's work on this batch orders
     * before and after it), the event of its last launch, the pinned host copy of its status
     * word, and whether a launch is waiting for ef_cuda_step_wait */
    cudaStream_t stream;
    cudaEvent_t stepped;
    uint32_t *h_word;
    int32_t in_flight;
    /* the staging area of an upload (blocks, then their slots), grown as needed */
    void *d_staging;
    size_t staging_size;
    /* every per-slot array a slot copy moves (ef_regions), in device memory and the host's
     * copy; the staging area of a copy (packed slots, then the slot lists), grown as needed */
    EfRegions *d_regions;
    EfRegions regions;
    void *d_copy;
    size_t copy_size;
};

/* Every host copy a batch makes goes through here and is counted: the device loop's copy guard
 * (tests/device_loop.rs; tests/copies.rs fails on any other cudaMemcpy below this point). */
static cudaError_t ef_copy(EfDevice *d, void *dst, const void *src, size_t bytes, cudaMemcpyKind kind) {
    if (kind == cudaMemcpyHostToDevice) d->to_device += bytes;
    if (kind == cudaMemcpyDeviceToHost) d->to_host += bytes;
    return cudaMemcpy(dst, src, bytes, kind);
}

/* ef_copy queued on `stream` */
static cudaError_t ef_copy_async(EfDevice *d, void *dst, const void *src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    if (kind == cudaMemcpyHostToDevice) d->to_device += bytes;
    if (kind == cudaMemcpyDeviceToHost) d->to_host += bytes;
    return cudaMemcpyAsync(dst, src, bytes, kind, stream);
}

/* The per-slot arrays a slot copy moves: everything a slot's next step reads or the device
 * arrays export (its block and check, its list, its views, its status and every exported
 * output), and nothing that is only a step's scratch (the menu work, the searches' scratch).
 * Uploaded once, at create. */
static cudaError_t ef_regions(EfDevice *d) {
    EfRegions *g = &d->regions;
    memset(g, 0, sizeof *g);
    size_t t = (size_t)(d->out.techs > 0 ? d->out.techs : 1);
    size_t cells = (size_t)d->out.cells, seats = (size_t)d->out.seats;
#define EF_REGION(ptr, n)                                                         \
    do {                                                                          \
        if ((ptr) != NULL) {                                                      \
            if (g->count >= EF_MAX_REGIONS) return cudaErrorInvalidValue;        \
            g->r[g->count].base = (uint64_t)(uintptr_t)(ptr);                     \
            g->r[g->count].bytes = (uint64_t)(n);                                 \
            g->r[g->count].offset = g->total;                                     \
            g->total += ((uint64_t)(n) + 7) / 8 * 8;                              \
            g->count++;                                                           \
        }                                                                         \
    } while (0)
    EF_REGION(d->d_games, d->stride);
    EF_REGION(d->d_checks, sizeof(EfResult));
    EF_REGION(d->d_results, sizeof(EfResult));
    EF_REGION(d->d_menus, d->menu_size);
    EF_REGION(d->d_views, d->view_size);
    EF_REGION(d->d_status, sizeof(int32_t));
    EF_REGION(d->d_winners, sizeof(int32_t));
    EF_REGION(d->d_counts, sizeof(int32_t));
    EF_REGION(d->d_applied, sizeof(int32_t));
    EF_REGION(d->out.scalars, EF_OUT_SCALARS * sizeof(int32_t));
    EF_REGION(d->out.players, seats * EF_OUT_PLAYER_FIELDS * sizeof(int64_t));
    EF_REGION(d->out.tech, t * sizeof(int16_t));
    EF_REGION(d->out.previews, (size_t)d->caps.rows * sizeof(int16_t[4]));
    for (int p = 0; p < EF_PLANES; p++) EF_REGION(d->optional.planes[p], cells * sizeof(int16_t));
    EF_REGION(d->optional.income, sizeof(int32_t));
    EF_REGION(d->optional.city_score, cells * sizeof(int32_t));
    EF_REGION(d->optional.progression, EF_PROGRESSION_LEN(seats) * sizeof(int32_t));
    EF_REGION(d->optional.scoreboard, EF_SCOREBOARD_LEN(seats) * sizeof(int64_t));
    EF_REGION(d->out.other_views, d->view_size);
    EF_REGION(d->out.other_scalars, EF_OUT_SCALARS * sizeof(int32_t));
    EF_REGION(d->out.other_players, seats * EF_OUT_PLAYER_FIELDS * sizeof(int64_t));
    EF_REGION(d->out.other_tech, t * sizeof(int16_t));
#undef EF_REGION
    cudaError_t e = cudaMalloc(&d->d_regions, sizeof(EfRegions));
    if (e == cudaSuccess) e = ef_copy(d, d->d_regions, g, sizeof(EfRegions), cudaMemcpyHostToDevice);
    return e;
}

void ef_cuda_destroy(EfDevice *d) {
    if (!d) return;
    if (d->in_flight) cudaEventSynchronize(d->stepped);   /* a launched step still uses the arrays */
    cudaFree(d->d_games);
    cudaFree(d->d_tables);
    cudaFree(d->d_scratch);
    cudaFree(d->d_staging);
    cudaFree(d->d_viewers);
    cudaFree(d->d_views);
    cudaFree(d->d_results);
    cudaFree(d->d_checks);
    cudaFree(d->d_moves);
    cudaFree(d->d_elapsed);
    cudaFree(d->d_work);
    cudaFree(d->d_menus);
    cudaFree(d->d_index);
    cudaFree(d->d_status);
    cudaFree(d->d_winners);
    cudaFree(d->d_counts);
    cudaFree(d->d_offsets);
    cudaFree(d->d_rows);
    cudaFree(d->out.scalars);
    cudaFree(d->out.players);
    cudaFree(d->out.tech);
    cudaFree(d->out.previews);
    for (int p = 0; p < EF_PLANES; p++) cudaFree(d->optional.planes[p]);
    cudaFree(d->optional.income);
    cudaFree(d->optional.city_score);
    cudaFree(d->optional.progression);
    cudaFree(d->optional.scoreboard);
    cudaFree((void *)d->out.optional);
    cudaFree(d->out.other_views);
    cudaFree(d->out.other_scalars);
    cudaFree(d->out.other_players);
    cudaFree(d->out.other_tech);
    cudaFree(d->d_teams);
    cudaFree(d->d_applied);
    cudaFree(d->d_step_state);
    cudaFree(d->d_word);
    if (d->stepped) cudaEventDestroy(d->stepped);
    if (d->stream) cudaStreamDestroy(d->stream);
    cudaFreeHost(d->h_word);
    cudaFree(d->d_regions);
    cudaFree(d->d_copy);
    free(d);
}

/* Device memory for `games` slots whose blocks hold `tile_cap` tiles and `unit_cap` units, with
 * room for `techs` technology ids and `seats` players (4 to EF_MAX_PLAYERS - 1) in the exported
 * arrays; NULL with the CUDA error code in *error when it fails. */
EfDevice *ef_cuda_create(int32_t games, int32_t tile_cap, int32_t unit_cap, int32_t max_rows, int32_t techs, int32_t outputs, int32_t seats, int32_t *error) {
    EfCaps caps = {tile_cap, unit_cap, max_rows};
    if (games <= 0 || !ef_caps_ok(caps) || !ef_menu_cap_ok(max_rows) || techs < 0 || techs > 4096 || (outputs & ~EF_WANT_ALL)
        || seats < EF_VIEW_SEATS || seats >= EF_MAX_PLAYERS) {
        *error = (int)cudaErrorInvalidValue;
        return NULL;
    }
    size_t stride = (size_t)ef_block_size(tile_cap, unit_cap);
    EfDevice *d = (EfDevice *)calloc(1, sizeof(EfDevice));
    if (!d) { *error = (int)cudaErrorMemoryAllocation; return NULL; }
    size_t n = (size_t)games, rows = (size_t)seats;
    d->games = games;
    d->caps = caps;
    d->stride = stride;
    d->view_size = (size_t)ef_view_size(tile_cap);
    d->menu_size = ef_menu_size(max_rows);
    d->out.techs = (int16_t)techs;
    d->out.seats = (int16_t)seats;
    d->out.cells = tile_cap;
    d->out.view_size = d->view_size;
    cudaError_t e = cudaMalloc(&d->d_games, n * stride);
    if (e == cudaSuccess) e = cudaMalloc(&d->out.scalars, n * EF_OUT_SCALARS * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&d->out.players, n * rows * EF_OUT_PLAYER_FIELDS * sizeof(int64_t));
    if (e == cudaSuccess) e = cudaMalloc(&d->out.tech, n * (size_t)(techs > 0 ? techs : 1) * sizeof(int16_t));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_applied, n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_step_state, 2 * n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_word, 2 * sizeof(uint32_t));
    if (e == cudaSuccess) e = cudaMallocHost((void **)&d->h_word, 2 * sizeof(uint32_t));
    if (e == cudaSuccess) e = cudaStreamCreate(&d->stream);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&d->stepped, cudaEventDisableTiming);
    /* all bits set: -1 in every exported integer of a slot not yet run */
    if (e == cudaSuccess) e = cudaMemset(d->out.scalars, 0xFF, n * EF_OUT_SCALARS * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMemset(d->out.players, 0xFF, n * rows * EF_OUT_PLAYER_FIELDS * sizeof(int64_t));
    if (e == cudaSuccess) e = cudaMemset(d->out.tech, 0xFF, n * (size_t)(techs > 0 ? techs : 1) * sizeof(int16_t));
    if (e == cudaSuccess) e = cudaMemset(d->d_applied, 0, n * sizeof(int32_t));
    if (e == cudaSuccess && (outputs & EF_WANT_PREVIEWS)) {
        e = cudaMalloc((void **)&d->out.previews, n * (size_t)max_rows * sizeof(int16_t[4]));
        if (e == cudaSuccess) e = cudaMemset(d->out.previews, 0, n * (size_t)max_rows * sizeof(int16_t[4]));
    }
    /* all bits set: -1 in every entry until the slot runs */
    for (int p = 0; p < EF_PLANES; p++)
        if (e == cudaSuccess && (outputs & EF_WANT_PLANE(p))) {
            e = cudaMalloc((void **)&d->optional.planes[p], n * (size_t)tile_cap * sizeof(int16_t));
            if (e == cudaSuccess) e = cudaMemset(d->optional.planes[p], 0xFF, n * (size_t)tile_cap * sizeof(int16_t));
        }
    if (e == cudaSuccess && (outputs & EF_WANT_INCOME)) {
        e = cudaMalloc((void **)&d->optional.income, n * sizeof(int32_t));
        if (e == cudaSuccess) e = cudaMemset(d->optional.income, 0xFF, n * sizeof(int32_t));
    }
    if (e == cudaSuccess && (outputs & EF_WANT_CITY_SCORE)) {
        e = cudaMalloc((void **)&d->optional.city_score, n * (size_t)tile_cap * sizeof(int32_t));
        if (e == cudaSuccess) e = cudaMemset(d->optional.city_score, 0xFF, n * (size_t)tile_cap * sizeof(int32_t));
    }
    if (e == cudaSuccess && (outputs & EF_WANT_PROGRESSION)) {
        e = cudaMalloc((void **)&d->optional.progression, n * EF_PROGRESSION_LEN(rows) * sizeof(int32_t));
        if (e == cudaSuccess) e = cudaMemset(d->optional.progression, 0xFF, n * EF_PROGRESSION_LEN(rows) * sizeof(int32_t));
    }
    if (e == cudaSuccess && (outputs & EF_WANT_SCOREBOARD)) {
        e = cudaMalloc((void **)&d->optional.scoreboard, n * EF_SCOREBOARD_LEN(rows) * sizeof(int64_t));
        if (e == cudaSuccess) e = cudaMemset(d->optional.scoreboard, 0xFF, n * EF_SCOREBOARD_LEN(rows) * sizeof(int64_t));
    }
    if (e == cudaSuccess && (outputs & (EF_WANT_ALL & ~(EF_WANT_PREVIEWS | EF_WANT_OTHER_VIEW)))) {
        EfOptional *x = NULL;
        e = cudaMalloc((void **)&x, sizeof(EfOptional));
        if (e == cudaSuccess) e = cudaMemcpy(x, &d->optional, sizeof(EfOptional), cudaMemcpyHostToDevice);
        d->out.optional = x;
    }
    if (e == cudaSuccess && (outputs & EF_WANT_OTHER_VIEW)) {
        size_t t = (size_t)(techs > 0 ? techs : 1);
        e = cudaMalloc((void **)&d->out.other_views, n * d->view_size);
        if (e == cudaSuccess) e = cudaMalloc(&d->out.other_scalars, n * EF_OUT_SCALARS * sizeof(int32_t));
        if (e == cudaSuccess) e = cudaMalloc(&d->out.other_players, n * rows * EF_OUT_PLAYER_FIELDS * sizeof(int64_t));
        if (e == cudaSuccess) e = cudaMalloc(&d->out.other_tech, n * t * sizeof(int16_t));
        /* all bits set: no view written (viewer -1) and -1 in every exported integer */
        if (e == cudaSuccess) e = cudaMemset(d->out.other_views, 0xFF, n * d->view_size);
        if (e == cudaSuccess) e = cudaMemset(d->out.other_scalars, 0xFF, n * EF_OUT_SCALARS * sizeof(int32_t));
        if (e == cudaSuccess) e = cudaMemset(d->out.other_players, 0xFF, n * rows * EF_OUT_PLAYER_FIELDS * sizeof(int64_t));
        if (e == cudaSuccess) e = cudaMemset(d->out.other_tech, 0xFF, n * t * sizeof(int16_t));
    }
    if (e == cudaSuccess) e = cudaMalloc(&d->d_tables, sizeof(EfTables));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_viewers, n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_views, n * d->view_size);
    if (e == cudaSuccess) e = cudaMalloc(&d->d_results, n * sizeof(EfResult));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_checks, n * sizeof(EfResult));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_moves, n * sizeof(EfMove));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_elapsed, n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_work, n * sizeof(EfMenuWork));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_menus, n * d->menu_size);
    if (e == cudaSuccess) e = cudaMalloc(&d->d_index, n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_status, n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_winners, n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_counts, n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc(&d->d_offsets, n * sizeof(int64_t));
    if (e == cudaSuccess) e = cudaMemset(d->d_status, 0, n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMemset(d->d_winners, 0, n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMemset(d->d_results, 0, n * sizeof(EfResult));
    if (e == cudaSuccess) e = cudaMemset(d->d_counts, 0, n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMemset(d->d_moves, 0, n * sizeof(EfMove));
    if (e == cudaSuccess) e = cudaMemset(d->d_games, 0, n * stride);
    if (e == cudaSuccess) e = cudaMemset(d->d_views, 0xFF, n * d->view_size);
    if (e == cudaSuccess) e = cudaMemset(d->d_menus, 0, n * d->menu_size);
    if (e == cudaSuccess) {
        k_menu_init<<<(unsigned)((games + 31) / 32), 32>>>(d->d_menus, d->caps, games);
        e = cudaGetLastError();
    }
    /* an empty slot holds a zero block, which fails the check, so it has a result too */
    if (e == cudaSuccess) {
        k_check<<<(unsigned)((games + 31) / 32), 32>>>(d->d_games, d->caps, 0, games, d->d_checks);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = ef_regions(d);
    *error = (int)e;
    if (e != cudaSuccess) { ef_cuda_destroy(d); return NULL; }
    return d;
}

int ef_cuda_set_tables(EfDevice *d, const EfTables *tables) {
    d->to_device += sizeof(EfTables);   /* ef_put_tables' copy, counted here */
    /* the old scratch stays until the tables point at the new one */
    void *scratch = NULL;
    cudaError_t e = ef_put_tables(d->d_tables, tables, d->games, &scratch);
    if (e != cudaSuccess) { cudaFree(scratch); return (int)e; }
    cudaFree(d->d_scratch);
    d->d_scratch = scratch;
    return 0;
}

/* Copy `count` blocks (contiguous in `games`) into slots `slots` (distinct, host memory), and
 * check them there: one copy of the blocks and one of the slot list, whatever the count, and
 * one launch each to place and to check them. */
int ef_cuda_upload(EfDevice *d, int32_t count, const int32_t *slots, const EfGame *games) {
    if (count < 0 || count > d->games) return (int)cudaErrorInvalidValue;
    for (int32_t k = 0; k < count; k++)
        if (slots[k] < 0 || slots[k] >= d->games) return (int)cudaErrorInvalidValue;
    if (count == 0) return 0;
    /* the exported arrays change below: other users of the device (a policy on another stream) finish first */
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return (int)e;
    size_t blocks = (size_t)count * d->stride, need = blocks + (size_t)count * sizeof(int32_t);
    if (need > d->staging_size) {
        cudaFree(d->d_staging);
        d->d_staging = NULL;
        d->staging_size = 0;
        e = cudaMalloc(&d->d_staging, need);
        if (e != cudaSuccess) return (int)e;
        d->staging_size = need;
    }
    int32_t *d_slots = (int32_t *)((char *)d->d_staging + blocks);
    e = ef_copy(d, d->d_staging, games, blocks, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = ef_copy(d, d_slots, slots, (size_t)count * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (int)e;
    k_place<<<(unsigned)count, 256>>>(d->d_games, d->stride, (const uint64_t *)d->d_staging, d_slots, count);
    k_check_slots<<<(unsigned)((count + 31) / 32), 32>>>(d->d_games, d->caps, d_slots, count, d->d_checks);
    return (int)cudaGetLastError();
}

/* Copy slot `srcs[b]` into `dsts[b]` for b in 0..count (in range, pairwise distinct `dsts`
 * disjoint from `srcs`, host memory) directly in device memory in one kernel launch + sync.
 * When `rng_salts` is non-NULL, non-zero `rng_salts[b]` is SplitMix64-mixed into destination
 * `b`'s `gameplay_seed` and `random_hash`. */
int ef_cuda_clone_pairs(EfDevice *d, const int32_t *srcs, const int32_t *dsts, const uint64_t *rng_salts, int32_t count) {
    if (!d || d->in_flight || count < 0 || count > d->games || (count > 0 && (!srcs || !dsts)))
        return (int)cudaErrorInvalidValue;
    for (int32_t k = 0; k < count; k++) {
        if (srcs[k] < 0 || srcs[k] >= d->games || dsts[k] < 0 || dsts[k] >= d->games)
            return (int)cudaErrorInvalidValue;
    }
    if (count == 0) return 0;
    /* the exported arrays change below: other users of the device (a policy on another stream) finish first */
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return (int)e;
    size_t salts_bytes = rng_salts ? (size_t)count * sizeof(uint64_t) : 0;
    size_t idx_bytes = (size_t)count * sizeof(int32_t);
    size_t need = salts_bytes + 2 * idx_bytes;
    if (need > d->staging_size) {
        cudaFree(d->d_staging);
        d->d_staging = NULL;
        d->staging_size = 0;
        e = cudaMalloc(&d->d_staging, need);
        if (e != cudaSuccess) return (int)e;
        d->staging_size = need;
    }
    uint64_t *d_salts = rng_salts ? (uint64_t *)d->d_staging : NULL;
    int32_t *d_srcs = (int32_t *)((char *)d->d_staging + salts_bytes);
    int32_t *d_dsts = (int32_t *)((char *)d->d_staging + salts_bytes + idx_bytes);
    if (rng_salts) e = ef_copy(d, d_salts, rng_salts, salts_bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = ef_copy(d, d_srcs, srcs, idx_bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = ef_copy(d, d_dsts, dsts, idx_bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (int)e;
    k_clone_pairs<<<(unsigned)count, 256>>>(d->d_regions, d->d_games, d->stride, d->d_checks, d_srcs, d_dsts, d_salts, count);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return (int)e;
}

/* Write every slot's view for its viewer, with `threads` threads per block, and wait for it;
 * the views and results stay on the device. */
int ef_cuda_run_views(EfDevice *d, const int32_t *viewers, int32_t threads) {
    if (threads <= 0 || threads > 1024) return (int)cudaErrorInvalidValue;
    if (d->games == 0) return 0;
    cudaError_t e = ef_copy(d, d->d_viewers, viewers, (size_t)d->games * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (int)e;
    k_checked_views<<<(unsigned)((d->games + threads - 1) / threads), (unsigned)threads>>>(
        d->d_games, d->caps, d->games, d->d_tables, d->d_viewers, d->d_checks, d->d_views, d->d_results);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return (int)e;
}

/* Copy the views and the results (code and argument per slot) of the last run to the host. */
int ef_cuda_read_views(EfDevice *d, EfView *views, EfResult *results) {
    cudaError_t e = ef_copy(d, views, d->d_views, (size_t)d->games * d->view_size, cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = ef_copy(d, results, d->d_results, (size_t)d->games * sizeof(EfResult), cudaMemcpyDeviceToHost);
    return (int)e;
}

/* every slot's other-seat view (EF_WANT_OTHER_VIEW): written for each slot left playing by its
 * last run; viewer -1 in a slot not playing or with no other seat */
int ef_cuda_read_other_views(EfDevice *d, EfView *views) {
    if (!d->out.other_views) return (int)cudaErrorInvalidValue;
    return (int)ef_copy(d, views, d->out.other_views, (size_t)d->games * d->view_size, cudaMemcpyDeviceToHost);
}

/* free and total device memory in bytes */
int ef_cuda_memory(uint64_t *free_bytes, uint64_t *total_bytes) {
    size_t f = 0, t = 0;
    cudaError_t e = cudaMemGetInfo(&f, &t);
    *free_bytes = f;
    *total_bytes = t;
    return (int)e;
}

/* Run one decision in each of `count` blocks on the device: upload the blocks, the tables and
 * one move per block, run, and download the blocks, results and elapsed flags. */
int ef_cuda_advance(EfGame *games, int32_t count, int32_t tile_cap, int32_t unit_cap, const EfTables *tables, const EfMove *moves, EfResult *results,
                    int32_t *elapsed) {
    if (count <= 0) return 0;
    EfCaps caps = {tile_cap, unit_cap, EF_MAX_ROWS};
    if (!ef_caps_ok(caps)) return (int)cudaErrorInvalidValue;
    size_t stride = (size_t)ef_block_size(tile_cap, unit_cap);
    EfGame *d_games = NULL;
    EfTables *d_tables = NULL;
    EfMove *d_moves = NULL;
    EfResult *d_results = NULL;
    int32_t *d_elapsed = NULL;
    size_t n = (size_t)count;
    cudaError_t e = cudaMalloc(&d_games, n * stride);
    if (e == cudaSuccess) e = cudaMalloc(&d_tables, sizeof(EfTables));
    if (e == cudaSuccess) e = cudaMalloc(&d_moves, n * sizeof(EfMove));
    if (e == cudaSuccess) e = cudaMalloc(&d_results, n * sizeof(EfResult));
    if (e == cudaSuccess) e = cudaMalloc(&d_elapsed, n * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMemcpy(d_games, games, n * stride, cudaMemcpyHostToDevice);
    void *d_scratch = NULL;
    if (e == cudaSuccess) e = ef_put_tables(d_tables, tables, count, &d_scratch);
    if (e == cudaSuccess) e = cudaMemcpy(d_moves, moves, n * sizeof(EfMove), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemset(d_elapsed, 0, n * sizeof(int32_t));
    if (e == cudaSuccess) {
        k_advance<<<(unsigned)count, EF_ADVANCE_BLOCK>>>(d_games, caps, count, d_tables, d_moves, d_results, d_elapsed);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaMemcpy(games, d_games, n * stride, cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(results, d_results, n * sizeof(EfResult), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(elapsed, d_elapsed, n * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_games);
    cudaFree(d_tables);
    cudaFree(d_scratch);
    cudaFree(d_moves);
    cudaFree(d_results);
    cudaFree(d_elapsed);
    return (int)e;
}

/* the legal list of each of `count` blocks: menus[k] and results[k] per block */
int ef_cuda_menus(const EfGame *games, int32_t count, int32_t tile_cap, int32_t unit_cap, const EfTables *tables, EfMenu *menus, EfResult *results) {
    if (count <= 0) return 0;
    EfCaps caps = {tile_cap, unit_cap, EF_MAX_ROWS};
    if (!ef_caps_ok(caps)) return (int)cudaErrorInvalidValue;
    size_t stride = (size_t)ef_block_size(tile_cap, unit_cap);
    EfGame *d_games = NULL;
    EfTables *d_tables = NULL;
    EfMenuWork *d_work = NULL;
    EfMenu *d_menus = NULL;
    EfResult *d_results = NULL;
    size_t n = (size_t)count;
    cudaError_t e = cudaMalloc(&d_games, n * stride);
    if (e == cudaSuccess) e = cudaMalloc(&d_tables, sizeof(EfTables));
    if (e == cudaSuccess) e = cudaMalloc(&d_work, n * sizeof(EfMenuWork));
    if (e == cudaSuccess) e = cudaMalloc(&d_menus, n * ef_menu_size(EF_MAX_ROWS));
    if (e == cudaSuccess) e = cudaMalloc(&d_results, n * sizeof(EfResult));
    if (e == cudaSuccess) e = cudaMemcpy(d_games, games, n * stride, cudaMemcpyHostToDevice);
    void *d_scratch = NULL;
    if (e == cudaSuccess) e = ef_put_tables(d_tables, tables, count, &d_scratch);
    if (e == cudaSuccess) {
        k_menus<<<(unsigned)((count + 31) / 32), 32>>>(d_games, caps, count, d_tables, d_work, d_menus, d_results);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaMemcpy(menus, d_menus, n * ef_menu_size(EF_MAX_ROWS), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(results, d_results, n * sizeof(EfResult), cudaMemcpyDeviceToHost);
    cudaFree(d_games);
    cudaFree(d_tables);
    cudaFree(d_scratch);
    cudaFree(d_work);
    cudaFree(d_menus);
    cudaFree(d_results);
    return (int)e;
}

/* the persistent batch: one decision in every slot still playing, the moves set by
 * ef_cuda_set_moves; the blocks stay on the device */
int ef_cuda_run_advance(EfDevice *d) {
    if (d->games == 0) return 0;
    k_checked_advance<<<(unsigned)d->games, EF_ADVANCE_BLOCK>>>(
        d->d_games, d->caps, d->games, d->d_tables, d->d_moves, d->d_checks, d->d_results, d->d_elapsed);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return (int)e;
}

int ef_cuda_set_moves(EfDevice *d, const EfMove *moves) {
    return (int)ef_copy(d, d->d_moves, moves, (size_t)d->games * sizeof(EfMove), cudaMemcpyHostToDevice);
}

/* the results of the last run, one per slot */
int ef_cuda_read_results(EfDevice *d, EfResult *results) {
    return (int)ef_copy(d, results, d->d_results, (size_t)d->games * sizeof(EfResult), cudaMemcpyDeviceToHost);
}

/* one slot's block back to the host */
int ef_cuda_download(EfDevice *d, int32_t slot, EfGame *game) {
    if (slot < 0 || slot >= d->games) return (int)cudaErrorInvalidValue;
    return (int)ef_copy(d, game, (char *)d->d_games + (size_t)slot * d->stride, d->stride, cudaMemcpyDeviceToHost);
}

/* Run every slot by `index` (see k_slots_advance) and wait. */
int ef_cuda_run_slots(EfDevice *d, const int32_t *index) {
    cudaError_t w = cudaDeviceSynchronize();   /* as ef_cuda_upload */
    if (w != cudaSuccess) return (int)w;
    cudaError_t e = ef_copy(d, d->d_index, index, (size_t)d->games * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (int)e;
    if (d->games > 0) {
        k_slots_advance<<<(unsigned)d->games, EF_ADVANCE_BLOCK>>>(
            d->d_games, d->caps, d->games, d->d_tables, d->d_checks, d->d_menus, d->d_index, d->d_status,
            d->d_winners, d->d_results, d->d_step_state);
        k_step_refresh_warp<<<dim3((unsigned)d->games, 1u, 1u), dim3(1u, 32u, 1u)>>>(
            d->d_games, d->caps, d->games, d->d_tables, d->d_checks, d->d_work, d->d_menus, d->d_views, d->d_status,
            d->d_winners, d->d_results, d->d_counts, d->out, NULL, d->d_step_state);
    }
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return (int)e;
}

/* per slot: status, winner, result of the last run, row count */
int ef_cuda_read_slots(EfDevice *d, int32_t *status, int32_t *winners, EfResult *results, int32_t *counts) {
    size_t n = (size_t)d->games;
    cudaError_t e = ef_copy(d, status, d->d_status, n * sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = ef_copy(d, winners, d->d_winners, n * sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = ef_copy(d, results, d->d_results, n * sizeof(EfResult), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = ef_copy(d, counts, d->d_counts, n * sizeof(int32_t), cudaMemcpyDeviceToHost);
    return (int)e;
}

/* per slot: who won and each player's team (status.h EfTeamRow), read from the blocks as they
 * stand */
int ef_cuda_read_teams(EfDevice *d, EfTeamRow *teams) {
    size_t bytes = (size_t)d->games * sizeof(EfTeamRow);
    cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess && d->d_teams == NULL) e = cudaMalloc(&d->d_teams, bytes);
    if (e != cudaSuccess) return (int)e;
    k_teams<<<(unsigned)((d->games + 31) / 32), 32>>>(d->d_games, d->caps, d->games, d->d_status, d->d_winners, d->d_teams);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = ef_copy(d, teams, d->d_teams, bytes, cudaMemcpyDeviceToHost);
    return (int)e;
}

/* every playing slot's rows, packed by `offsets` (one per slot, from the counts), `total` rows */
int ef_cuda_read_rows(EfDevice *d, const int64_t *offsets, int64_t total, EfRow *rows, int32_t threads) {
    if (threads <= 0 || threads > 1024 || total < 0) return (int)cudaErrorInvalidValue;
    cudaError_t e = cudaSuccess;
    if (total > d->rows_capacity) {
        cudaFree(d->d_rows);
        d->d_rows = NULL;
        d->rows_capacity = 0;
        e = cudaMalloc(&d->d_rows, (size_t)(total > 0 ? total : 1) * sizeof(EfRow));
        if (e != cudaSuccess) return (int)e;
        d->rows_capacity = total;
    }
    e = ef_copy(d, d->d_offsets, offsets, (size_t)d->games * sizeof(int64_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (int)e;
    k_gather_rows<<<(unsigned)((d->games + threads - 1) / threads), (unsigned)threads>>>(d->d_menus, d->caps, d->games,
                                                                                       d->d_offsets, d->d_counts, total, d->d_rows);
    e = cudaGetLastError();
    if (e == cudaSuccess && total > 0) e = ef_copy(d, rows, d->d_rows, (size_t)total * sizeof(EfRow), cudaMemcpyDeviceToHost);
    return (int)e;
}

/* the name of device 0 into `name`; 0, or the CUDA error code */
int ef_cuda_device_name(char *name, int32_t capacity) {
    cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, 0);
    if (e == cudaSuccess && capacity > 0) {
        strncpy(name, p.name, (size_t)capacity - 1);
        name[capacity - 1] = 0;
    }
    return (int)e;
}

/* ---- the device loop: outputs and actions stay in device memory ---- */

/* The device addresses and layouts of a batch's exported arrays. Rows and tile planes are read
 * in place: slot g's rows from rows + g * menu_stride (len counts[g], six int32 each), its planes
 * from tiles + g * view_stride (EF_VIEW_PLANES planes of `cells` int16 each). */
typedef struct {
    uint64_t status, winners, counts, applied, rows, tiles, scalars, players, tech;
    uint64_t previews;   /* 0 unless the batch was made with them */
    uint64_t plane_outputs[EF_PLANES], income, city_score, progression, scoreboard;   /* the same */
    uint64_t other_tiles, other_scalars, other_players, other_tech;   /* the same */
    uint64_t menu_stride, view_stride;
    int32_t max_rows, planes, cells, techs;
    int32_t seats, pad;   /* the player rows per slot, which `progression` and `scoreboard` follow */
} EfExports;

int ef_cuda_exports(EfDevice *d, EfExports *x) {
    x->status = (uint64_t)(uintptr_t)d->d_status;
    x->winners = (uint64_t)(uintptr_t)d->d_winners;
    x->counts = (uint64_t)(uintptr_t)d->d_counts;
    x->applied = (uint64_t)(uintptr_t)d->d_applied;
    x->rows = (uint64_t)(uintptr_t)((char *)d->d_menus + sizeof(EfMenu));
    x->tiles = (uint64_t)(uintptr_t)((char *)d->d_views + sizeof(EfView));
    x->scalars = (uint64_t)(uintptr_t)d->out.scalars;
    x->players = (uint64_t)(uintptr_t)d->out.players;
    x->tech = (uint64_t)(uintptr_t)d->out.tech;
    x->previews = (uint64_t)(uintptr_t)d->out.previews;
    for (int p = 0; p < EF_PLANES; p++) x->plane_outputs[p] = (uint64_t)(uintptr_t)d->optional.planes[p];
    x->income = (uint64_t)(uintptr_t)d->optional.income;
    x->city_score = (uint64_t)(uintptr_t)d->optional.city_score;
    x->progression = (uint64_t)(uintptr_t)d->optional.progression;
    x->scoreboard = (uint64_t)(uintptr_t)d->optional.scoreboard;
    x->other_tiles = d->out.other_views ? (uint64_t)(uintptr_t)((char *)d->out.other_views + sizeof(EfView)) : 0;
    x->other_scalars = (uint64_t)(uintptr_t)d->out.other_scalars;
    x->other_players = (uint64_t)(uintptr_t)d->out.other_players;
    x->other_tech = (uint64_t)(uintptr_t)d->out.other_tech;
    x->menu_stride = (uint64_t)d->menu_size;
    x->view_stride = (uint64_t)d->view_size;
    x->max_rows = d->caps.rows;
    x->planes = EF_VIEW_PLANES;
    x->cells = d->out.cells;
    x->techs = d->out.techs;
    x->seats = d->out.seats;
    x->pad = 0;
    return 0;
}

/* Whether `ptr` is memory on device 0 that the kernels may read (a policy's output). */
int ef_cuda_on_device(uint64_t ptr) {
    cudaPointerAttributes a;
    if (cudaPointerGetAttributes(&a, (const void *)(uintptr_t)ptr) != cudaSuccess) { cudaGetLastError(); return 0; }
    return (a.type == cudaMemoryTypeDevice || a.type == cudaMemoryTypeManaged) && a.device == 0;
}

/* One decision per slot from `actions`, int32 per slot in device memory (k_step_advance, k_step_refresh_warp), queued
 * on the batch's stream with the copy of its status word, without waiting: ef_cuda_step_wait
 * returns the word. The batch's earlier work on the default stream runs first (a blocking
 * stream); `actions` must be complete by then, written on the default stream or this batch's
 * stream (ef_cuda_random_actions) or waited for by the caller. One launch at a time. Only
 * work on non-blocking streams runs beside it: the default stream's waits for it. */
int ef_cuda_step_launch(EfDevice *d, uint64_t actions) {
    if (d->in_flight) return (int)cudaErrorInvalidValue;
    cudaError_t e = cudaMemsetAsync(d->d_word, 0, 2 * sizeof(uint32_t), d->stream);
    if (e != cudaSuccess) return (int)e;
    if (d->games > 0) {
        k_step_advance<<<(unsigned)d->games, EF_ADVANCE_BLOCK, 0, d->stream>>>(
            d->d_games, d->caps, d->games, d->d_tables, d->d_checks, d->d_menus,
            (const int32_t *)(uintptr_t)actions, d->d_applied, d->d_status, d->d_winners, d->d_results, d->d_counts,
            d->d_word, d->d_step_state);
        k_step_refresh_warp<<<dim3((unsigned)d->games, 1u, 1u), dim3(1u, 32u, 1u), 0, d->stream>>>(
            d->d_games, d->caps, d->games, d->d_tables, d->d_checks, d->d_work, d->d_menus, d->d_views, d->d_status,
            d->d_winners, d->d_results, d->d_counts, d->out, d->d_word, d->d_step_state);
    }
    e = cudaGetLastError();
    if (e == cudaSuccess) e = ef_copy_async(d, d->h_word, d->d_word, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, d->stream);
    if (e == cudaSuccess) e = cudaEventRecord(d->stepped, d->stream);
    if (e == cudaSuccess) d->in_flight = 1;
    return (int)e;
}

/* Wait for the last ef_cuda_step_launch; word[0] the slots not playing, word[1] those that
 * stopped in that call */
int ef_cuda_step_wait(EfDevice *d, uint32_t *word) {
    if (!d->in_flight) return (int)cudaErrorInvalidValue;
    cudaError_t e = cudaEventSynchronize(d->stepped);
    d->in_flight = 0;
    if (e == cudaSuccess) { word[0] = d->h_word[0]; word[1] = d->h_word[1]; }
    return (int)e;
}

/* ef_cuda_step_launch and its wait, after the work of every other user of the device (a policy
 * on another stream) */
int ef_cuda_step_device(EfDevice *d, uint64_t actions, uint32_t *word) {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return (int)e;
    int r = ef_cuda_step_launch(d, actions);
    return r != 0 ? r : ef_cuda_step_wait(d, word);
}

/* The benchmark's policy into `actions` (device memory, int32 per slot): k_random_actions, on
 * the batch's stream, so a step launched after it reads it */
int ef_cuda_random_actions(EfDevice *d, uint64_t seed, uint64_t actions, int32_t threads) {
    if (threads <= 0 || threads > 1024) return (int)cudaErrorInvalidValue;
    k_random_actions<<<(unsigned)((d->games + threads - 1) / threads), (unsigned)threads, 0, d->stream>>>(
        d->d_menus, d->caps, d->d_status, d->d_counts, d->games, seed, (int32_t *)(uintptr_t)actions);
    return (int)cudaGetLastError();
}

/* ---- whole-slot copies on the device ---- */

/* the bytes of one packed slot (a snapshot of one slot) */
uint64_t ef_cuda_slot_bytes(EfDevice *d) { return d->regions.total; }

/* room for `bytes` in the copy staging area */
static cudaError_t ef_copy_room(EfDevice *d, size_t bytes) {
    if (bytes <= d->copy_size) return cudaSuccess;
    cudaFree(d->d_copy);
    d->d_copy = NULL;
    d->copy_size = 0;
    cudaError_t e = cudaMalloc(&d->d_copy, bytes);
    if (e == cudaSuccess) d->copy_size = bytes;
    return e;
}

static int ef_slots_ok(const EfDevice *d, int32_t count, const int32_t *slots) {
    for (int32_t k = 0; k < count; k++)
        if (slots[k] < 0 || slots[k] >= d->games) return 0;
    return 1;
}

/* Pack slots `slots` (host memory; repeats allowed) into `count` packed slots at device address
 * `to` (ef_cuda_slot_bytes each): a snapshot that stays in device memory. Only the slot list
 * crosses from the host. */
int ef_cuda_save_slots(EfDevice *d, int32_t count, const int32_t *slots, uint64_t to) {
    if (count < 0 || !ef_slots_ok(d, count, slots) || (count > 0 && to == 0)) return (int)cudaErrorInvalidValue;
    if (count == 0) return 0;
    /* the arrays are read below: a launched step or other users of the device finish first */
    cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) e = ef_copy_room(d, (size_t)count * sizeof(int32_t));
    if (e == cudaSuccess) e = ef_copy(d, d->d_copy, slots, (size_t)count * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (int)e;
    k_pack_slots<<<(unsigned)count, 256>>>(d->d_regions, (const int32_t *)d->d_copy, count, (char *)(uintptr_t)to);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return (int)e;
}

/* Write packed slot which[k] of the `saved` packed slots at device address `from` into slot
 * slots[k], for each k < count (host lists; the slots distinct, which[k] < saved). */
int ef_cuda_restore_slots(EfDevice *d, int32_t count, const int32_t *slots, const int32_t *which, int32_t saved, uint64_t from) {
    if (count < 0 || saved < 0 || !ef_slots_ok(d, count, slots) || (count > 0 && from == 0)) return (int)cudaErrorInvalidValue;
    for (int32_t k = 0; k < count; k++)
        if (which[k] < 0 || which[k] >= saved) return (int)cudaErrorInvalidValue;
    if (count == 0) return 0;
    cudaError_t e = cudaDeviceSynchronize();   /* as ef_cuda_upload */
    size_t list = (size_t)count * sizeof(int32_t);
    if (e == cudaSuccess) e = ef_copy_room(d, 2 * list);
    if (e == cudaSuccess) e = ef_copy(d, d->d_copy, slots, list, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = ef_copy(d, (char *)d->d_copy + list, which, list, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (int)e;
    k_unpack_slots<<<(unsigned)count, 256>>>(d->d_regions, (const int32_t *)d->d_copy, (const int32_t *)((char *)d->d_copy + list),
                                            count, (const char *)(uintptr_t)from);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return (int)e;
}

/* Copy slots within the batch: slot dst[k] becomes slot sources[which[k]] as it stood before the
 * call, for each k < count (host lists; the destinations distinct, which[k] < nsources). The
 * `nsources` distinct sources are packed once into the staging area, then unpacked into every
 * destination: two launches whatever the count, so one root fans out to every slot of a search
 * in one call, and a destination may also be a source. Only the slot lists cross from the host. */
int ef_cuda_copy_slots(EfDevice *d, int32_t nsources, const int32_t *sources, int32_t count, const int32_t *dst, const int32_t *which) {
    if (nsources < 0 || count < 0 || !ef_slots_ok(d, nsources, sources) || !ef_slots_ok(d, count, dst))
        return (int)cudaErrorInvalidValue;
    for (int32_t k = 0; k < count; k++)
        if (which[k] < 0 || which[k] >= nsources) return (int)cudaErrorInvalidValue;
    if (count == 0) return 0;
    cudaError_t e = cudaDeviceSynchronize();   /* as ef_cuda_upload */
    size_t packed = (size_t)nsources * d->regions.total;
    size_t lists = ((size_t)nsources + 2 * (size_t)count) * sizeof(int32_t);
    if (e == cudaSuccess) e = ef_copy_room(d, packed + lists);
    char *buf = (char *)d->d_copy;
    int32_t *d_sources = (int32_t *)(buf + packed);
    int32_t *d_dst = d_sources + nsources;
    int32_t *d_which = d_dst + count;
    if (e == cudaSuccess) e = ef_copy(d, d_sources, sources, (size_t)nsources * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = ef_copy(d, d_dst, dst, (size_t)count * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = ef_copy(d, d_which, which, (size_t)count * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (int)e;
    k_pack_slots<<<(unsigned)nsources, 256>>>(d->d_regions, d_sources, nsources, buf);
    k_unpack_slots<<<(unsigned)count, 256>>>(d->d_regions, d_dst, d_which, count, buf);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return (int)e;
}

/* ---- benchmark only: a stand-in for a policy's forward pass (loop_bench's overlap mode) ---- */

/* c = a b for `rows` rows of EF_LOAD_K floats against a EF_LOAD_K x EF_LOAD_K matrix, in
 * 16 x 16 tiles */
#define EF_LOAD_K 256
__global__ void k_load(const float *a, const float *b, float *c, int rows) {
    __shared__ float ta[16][16], tb[16][16];
    int r = blockIdx.y * 16 + threadIdx.y, col = blockIdx.x * 16 + threadIdx.x;
    float sum = 0.0f;
    for (int k0 = 0; k0 < EF_LOAD_K; k0 += 16) {
        ta[threadIdx.y][threadIdx.x] = r < rows ? a[(size_t)r * EF_LOAD_K + k0 + threadIdx.x] : 0.0f;
        tb[threadIdx.y][threadIdx.x] = b[(size_t)(k0 + threadIdx.y) * EF_LOAD_K + col];
        __syncthreads();
        for (int k = 0; k < 16; k++) sum += ta[threadIdx.y][k] * tb[k][threadIdx.x];
        __syncthreads();
    }
    if (r < rows) c[(size_t)r * EF_LOAD_K + col] = sum;
}

static cudaStream_t ef_load_stream;
static float *ef_load_a, *ef_load_b, *ef_load_c;
static int32_t ef_load_rows;

/* Queue `repeats` products of `rows` rows on the load stream (non-blocking, so it runs beside
 * the batches' streams); ef_cuda_load_wait waits for them */
int ef_cuda_load(int32_t rows, int32_t repeats) {
    if (rows <= 0 || repeats < 0) return (int)cudaErrorInvalidValue;
    cudaError_t e = cudaSuccess;
    if (!ef_load_stream) e = cudaStreamCreateWithFlags(&ef_load_stream, cudaStreamNonBlocking);
    if (e == cudaSuccess && rows > ef_load_rows) {
        cudaFree(ef_load_a); cudaFree(ef_load_b); cudaFree(ef_load_c);
        e = cudaMalloc((void **)&ef_load_a, (size_t)rows * EF_LOAD_K * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc((void **)&ef_load_b, (size_t)EF_LOAD_K * EF_LOAD_K * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc((void **)&ef_load_c, (size_t)rows * EF_LOAD_K * sizeof(float));
        if (e == cudaSuccess) e = cudaMemsetAsync(ef_load_a, 0, (size_t)rows * EF_LOAD_K * sizeof(float), ef_load_stream);
        if (e == cudaSuccess) e = cudaMemsetAsync(ef_load_b, 0, (size_t)EF_LOAD_K * EF_LOAD_K * sizeof(float), ef_load_stream);
        ef_load_rows = e == cudaSuccess ? rows : 0;
    }
    dim3 grid(EF_LOAD_K / 16, (unsigned)((rows + 15) / 16)), block(16, 16);
    for (int32_t k = 0; e == cudaSuccess && k < repeats; k++) {
        k_load<<<grid, block, 0, ef_load_stream>>>(ef_load_a, ef_load_b, ef_load_c, rows);
        e = cudaGetLastError();
    }
    return (int)e;
}

int ef_cuda_load_wait(void) {
    return ef_load_stream ? (int)cudaStreamSynchronize(ef_load_stream) : 0;
}

/* `bytes` from device address `from` (one of the batch's exported arrays) to the host, counted */
int ef_cuda_read(EfDevice *d, uint64_t from, uint64_t bytes, void *to) {
    return (int)ef_copy(d, to, (const void *)(uintptr_t)from, (size_t)bytes, cudaMemcpyDeviceToHost);
}

void ef_cuda_traffic(EfDevice *d, uint64_t *to_device, uint64_t *to_host) {
    *to_device = d->to_device;
    *to_host = d->to_host;
}

/* For tests and benchmarks, outside any batch's count: device memory, and copies of it. */
int ef_cuda_alloc(uint64_t bytes, uint64_t *ptr) {
    void *p = NULL;
    cudaError_t e = cudaMalloc(&p, (size_t)bytes);
    *ptr = (uint64_t)(uintptr_t)p;
    return (int)e;
}
void ef_cuda_free(uint64_t ptr) { cudaFree((void *)(uintptr_t)ptr); }
int ef_cuda_peek(uint64_t from, uint64_t bytes, void *to) {
    return (int)cudaMemcpy(to, (const void *)(uintptr_t)from, (size_t)bytes, cudaMemcpyDeviceToHost);
}
int ef_cuda_poke(uint64_t to, uint64_t bytes, const void *from) {
    return (int)cudaMemcpy((void *)(uintptr_t)to, from, (size_t)bytes, cudaMemcpyHostToDevice);
}

}
