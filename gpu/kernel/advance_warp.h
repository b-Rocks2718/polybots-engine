/* advance_warp.h - the step on the device, a warp to a game. Lane 0 runs the rules (step.h) and the other 31 wait, but
 * for the three parts that took most of a late game's step on one thread: the route rebuild (one search per pair of
 * routers, thousands of them), the connected-cities queue (up to 10,000 entries) and the collection of freed units
 * (every slot of the block). Those all 32 lanes run together. Each stands in for a host function with the same result:
 * ef_update_routes, ef_update_city_connections (routes.h) and ef_collect (step.h).
 *
 * Every kernel that steps games launches blocks of dim3(1, 32): EF_SCRATCH_TAKE then gives a game's lanes one region. */
#ifndef EF_ADVANCE_WARP_H
#define EF_ADVANCE_WARP_H

#include "step.h"

static_assert(2 * EF_MAX_UNITS + 8 <= sizeof(EfConnectWork), "the collection's marks fit a scratch region");
static_assert(EF_MAX_TILES <= 1024 && EF_MAX_SIDE < 31, "a warp's 32 words hold a board, a step moves less than one");

#define EF_LANES 0xffffffffu
#define EF_ADVANCE_BLOCK dim3(1u, 32u, 1u)

typedef uint64_t ef_alias_u64 __attribute__((may_alias));

__device__ __forceinline__ EfResult ef_bcast_res(EfResult r) {
    r.code = __shfl_sync(EF_LANES, r.code, 0);
    r.arg = __shfl_sync(EF_LANES, r.arg, 0);
    return r;
}

__device__ __forceinline__ uint64_t ef_bcast_u64(uint64_t v, int src) {
    uint32_t lo = __shfl_sync(EF_LANES, (uint32_t)v, src);
    uint32_t hi = __shfl_sync(EF_LANES, (uint32_t)(v >> 32), src);
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

/* the lanes before this one in a ballot: its place among the lanes that voted */
__device__ __forceinline__ int ef_rank(uint32_t votes, int lane) { return __popc(votes & ((1u << lane) - 1u)); }

/* ---- the freed units (step.h ef_collect) ---- */
__device__ __noinline__ void ef_collect_warp(EfGame *g, const EfTables *t, int lane) {
    /* whether a tile reaches the slot, then the list */
    uint8_t *units = (uint8_t *)(void *)EF_SCRATCH_TAKE(EfConnectWork, t, connect_scratch);
    int32_t cap = g->unit_cap;
    uint8_t *lists = units + cap;
    ef_alias_u64 *clear = (ef_alias_u64 *)(void *)units;
    for (int32_t k = lane; k < (2 * cap + 1 + 7) / 8; k += 32) clear[k] = 0;
    __syncwarp();
    for (int32_t i = lane; i < g->tile_count; i += 32) {
        int guard = 0;
        for (int32_t u = ef_ctiles(g)[i].unit_n; u != EF_NONE && guard < 4; u = ef_cunits(g)[u].passenger_n, guard++) {
            units[u] = 1;
            lists[ef_cunits(g)[u].effects_n] = 1;
        }
    }
    __syncwarp();
    for (int32_t u = lane; u < cap; u += 32)
        if (ef_units(g)[u].used_n && !units[u]) {
            memset(&ef_units(g)[u], 0, sizeof ef_units(g)[u]);
            ef_units(g)[u].passenger_n = EF_NONE; /* narrow: a flag or constant */
        }
    for (int32_t l = lane; l <= cap; l += 32)
        if (l > 0 && ef_lists(g)[l].used_n && !lists[l]) memset(&ef_lists(g)[l], 0, sizeof ef_lists(g)[l]);
    __syncwarp();
}

/* ---- the connected cities (routes.h ef_connected) ----
 *
 * The game's queue takes a tile again and again until it is first dequeued, and stops after EF_DEQUEUE_CAP entries. A
 * tile is thus visited when one of the queue's first EF_DEQUEUE_CAP entries holds it, and entry k passes over exactly
 * the neighbours whose first entry is k or earlier. So 32 entries go at a time: each lane needs the first entries of
 * its neighbours alone, not what the other lanes add. */
#define EF_UNQUEUED 0xffffffffu

/* w->visited from the capital's tile `start`; 0 when the links cannot be read (nothing is written to the game) */
__device__ __noinline__ int ef_connected_warp(const EfGame *g, const EfTables *t, EfConnectWork *w, int32_t start, int lane) {
    const EfTile *tiles = ef_ctiles(g);
    const int32_t n = g->tile_count, width = g->width;
    uint8_t *part = w->connectable, *owner = w->waiting;   /* bit 0: connectable, bit 1: on a route */
    uint32_t *first = w->count;                            /* the first entry that holds the tile */
    int bad = 0;
    for (int32_t i = lane; i < n; i += 32) {
        int can = 0;
        if (ef_connectable(g, t, i, &can).code != EF_OK) bad = 1;
        part[i] = (uint8_t)((can ? 1 : 0) | (tiles[i].has_route_n ? 2 : 0));
        owner[i] = tiles[i].owner_n;
        first[i] = EF_UNQUEUED;
    }
    bad = __any_sync(EF_LANES, bad);
    __syncwarp();   /* before lane 0 searches alone in the same arrays: a vote orders no memory */
    if (bad) return 0;
    for (int32_t i = lane; i < n; i += 32) {
        uint8_t len = 0;
        if (part[i]) {
            int32_t x = i % width, y = i / width;
            for (int k = 0; k < 8; k++) {
                int32_t nx = x + EF_ROUTE_DX(k), ny = y + EF_ROUTE_DY(k), to = ny * width + nx;
                if (nx < 0 || nx >= width || ny < 0 || to >= n || (part[i] & part[to]) == 0) continue;
                if (owner[to] != 0 && owner[to] != owner[i] && !ef_owners_allow(g, i, to)) continue;
                w->lists[i][len++] = (uint16_t)to;
            }
        }
        w->lens[i] = len;
    }
    if (lane == 0) {
        w->queue[0] = (uint16_t)start;
        first[start] = 0;
    }
    __syncwarp();
    uint32_t head = 0, tail = 1, end = 1;   /* end: the entries there were when `found` was last reset */
    int found = 0;                          /* whether a tile got its first entry since */
    while (head < tail && tail < EF_DEQUEUE_CAP) {
        if (head >= end) {
            if (!found) break;              /* every queued tile has been dequeued, and brought no other */
            found = 0;
            end = tail;
        }
        const uint32_t now = tail - head < 32u ? tail - head : 32u, k = head + (uint32_t)lane;
        uint16_t push[8];
        uint32_t len = 0, fresh = 0;
        if ((uint32_t)lane < now) {
            int32_t from = w->queue[k];
            int links = w->lens[from];
            for (int q = 0; q < links; q++) {
                uint16_t to = w->lists[from][q];
                uint32_t f = first[to];
                if (f <= k) continue;
                fresh |= (f == EF_UNQUEUED ? 1u : 0u) << len;
                push[len++] = to;
            }
        }
        uint32_t at = len;
        for (int d = 1; d < 32; d <<= 1) {
            uint32_t before = __shfl_up_sync(EF_LANES, at, d);
            if (lane >= d) at += before;
        }
        const uint32_t all = __shfl_sync(EF_LANES, at, 31);
        at += tail - len;
        for (uint32_t q = 0; q < len; q++)
            if (at + q < EF_DEQUEUE_CAP) w->queue[at + q] = push[q];
        for (uint32_t votes = __ballot_sync(EF_LANES, fresh != 0u); votes; votes &= votes - 1u) {
            found = 1;
            if (lane == __ffs((int)votes) - 1)
                for (uint32_t q = 0; q < len; q++)
                    if (((fresh >> q) & 1u) && at + q < EF_DEQUEUE_CAP && first[push[q]] == EF_UNQUEUED) first[push[q]] = at + q;
            __syncwarp();
        }
        head += now;
        tail = tail + all < EF_DEQUEUE_CAP ? tail + all : EF_DEQUEUE_CAP;
        __syncwarp();
    }
    for (int32_t i = lane; i < n; i += 32) w->visited[i] = first[i] != EF_UNQUEUED;
    __syncwarp();
    return 1;
}

/* routes.h ef_update_city_connections for the action `a` (lane 0's) */
__device__ __noinline__ EfResult ef_update_city_connections_warp(EfGame *g, const EfTables *t, const EfAction *a, int lane) {
    EfConnectWork *w = EF_SCRATCH_TAKE(EfConnectWork, t, connect_scratch);
    int32_t count = 0;
    if (lane == 0) count = a->len;
    count = __shfl_sync(EF_LANES, count, 0);
    EfResult r = ef_ok();
    for (int32_t k = 0; k < count; k++) {
        int32_t p = 0, start = EF_NONE;
        if (lane == 0) {
            p = a->list.players[k];
            int pi;
            if (p != 0) r = ef_player(g, p, &pi);
            if (p != 0 && r.code == EF_OK) r = ef_connected_from(g, p, &start);
        }
        p = __shfl_sync(EF_LANES, p, 0);
        r = ef_bcast_res(r);
        if (r.code != EF_OK) return r;
        if (p == 0) continue;
        start = __shfl_sync(EF_LANES, start, 0);
        if (start != EF_NONE && !ef_connected_warp(g, t, w, start, lane)) {
            if (lane == 0) r = ef_connected(g, t, p, w, &start);
            __syncwarp();
            r = ef_bcast_res(r);
            if (r.code != EF_OK) return r;
        }
        for (int32_t base = 0; base < g->tile_count; base += 32) {
            int32_t i = base + lane, kind = EF_NONE;
            if (i < g->tile_count) kind = ef_connection_change(g, p, start, start != EF_NONE && w->visited[i], i);
            for (uint32_t votes = __ballot_sync(EF_LANES, kind != EF_NONE); votes; votes &= votes - 1u) {
                int src = __ffs((int)votes) - 1;
                int32_t change = __shfl_sync(EF_LANES, kind, src);
                if (lane == 0 && r.code == EF_OK)
                    r = ef_push(g, ef_action_at(change, p, ef_ctiles(g)[base + src].coordinates));
            }
        }
        __syncwarp();
        r = ef_bcast_res(r);
        if (r.code != EF_OK) return r;
    }
    return r;
}

/* ---- the route rebuild (routes.h ef_update_routes) ----
 *
 * Tiles as bits: lane k holds tiles 32 k to 32 k + 31 of every set, so a board of up to 1,024 tiles is one register of
 * the warp, and a step in one of the eight directions a shift by at most 31 with the neighbour lane's word. */
#define EF_ROUTE_SETS 4

/* the tiles the player's searches enter over one set of terrains, by the way they are entered (ef_route_entry) */
typedef struct {
    uint32_t allowed;
    uint32_t ew, ns, slant;   /* by a step west or east, north or south, along a diagonal */
    uint32_t sea;             /* only from tiles that are not land, by any step */
    int32_t any_sea;
} EfRouteSet;

/* this lane's words of the board and of the player's searches */
typedef struct {
    int32_t width, tiles, words;
    uint32_t not_west, not_east;   /* the tiles outside the first and the last column */
    uint32_t land, cheap;          /* land the search may not embark from; tiles a step onto costs 5 */
    int32_t sets, next_set;
    EfRouteSet set[EF_ROUTE_SETS];
} EfRouteBoard;

/* `yes`, asked lane by lane of tiles 32 word + lane, as the word of lane `word` */
__device__ __forceinline__ void ef_gather_word(uint32_t *into, int yes, int word, int lane) {
    uint32_t bits = __ballot_sync(EF_LANES, yes);
    if (lane == word) *into = bits;
}

__device__ __noinline__ int ef_route_set_warp(const EfRouteWork *w, EfRouteBoard *b, uint32_t allowed, int lane) {
    for (int s = 0; s < b->sets; s++)
        if (b->set[s].allowed == allowed) return s;
    int s = b->next_set;
    b->next_set = (s + 1) % EF_ROUTE_SETS;
    if (b->sets < EF_ROUTE_SETS) b->sets++;
    uint32_t any = 0, not_ew = 0, not_ns = 0, sea = 0;
    for (int word = 0; word < b->words; word++) {
        int32_t i = 32 * word + lane;
        int entry = i < b->tiles ? ef_route_entry(w, b->width, b->tiles, allowed, i) : EF_ENTRY_NONE;
        ef_gather_word(&any, entry == EF_ENTRY_ANY, word, lane);
        ef_gather_word(&not_ew, entry == EF_ENTRY_NOT_EW, word, lane);
        ef_gather_word(&not_ns, entry == EF_ENTRY_NOT_NS, word, lane);
        ef_gather_word(&sea, entry == EF_ENTRY_SEA, word, lane);
    }
    EfRouteSet *x = &b->set[s];
    x->allowed = allowed;
    x->ew = any | not_ns;
    x->ns = any | not_ew;
    x->slant = any | not_ew | not_ns;
    x->sea = sea;
    x->any_sea = __any_sync(EF_LANES, sea != 0u);
    return s;
}

/* a set moved up or down by `by` tiles, 0 < by < 32 */
__device__ __forceinline__ uint32_t ef_tiles_up(uint32_t at, uint32_t before, int by) { return __funnelshift_l(before, at, (uint32_t)by); }
__device__ __forceinline__ uint32_t ef_tiles_down(uint32_t at, uint32_t after, int by) { return __funnelshift_r(at, after, (uint32_t)by); }

/* routes.h ef_route_map */
__device__ __noinline__ void ef_route_map_warp(const EfRouteBoard *b, const EfRouteSet *x, int32_t start, int32_t levels, uint16_t *node, int lane) {
    const int32_t W = b->width;
    const uint32_t west = b->not_east, east = b->not_west;   /* what a step west, or east, can enter */
    const uint32_t c0 = x->slant & west, c1 = x->ew & west, c3 = x->ns, c5 = x->slant & east, c6 = x->ew & east;
    const uint32_t s0 = x->sea & west, s3 = x->sea, s5 = x->sea & east, land = b->land, cheap = b->cheap;
    uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0, p7 = 0;   /* by direction: entered at its lowest cost */
    uint32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, l4 = 0;                           /* the bits of the tiles' levels */
    uint32_t now = lane == (start >> 5) ? 1u << (start & 31) : 0u, later = 0, seen = now;
    for (int32_t level = 0; level < levels; level++) {
        if (!__any_sync(EF_LANES, (now | later) != 0u)) break;
        uint32_t before = __shfl_up_sync(EF_LANES, now, 1), after = __shfl_down_sync(EF_LANES, now, 1);
        if (lane == 0) before = 0;
        if (lane == 31) after = 0;
        uint32_t r0 = ef_tiles_down(now, after, W + 1) & c0, r1 = ef_tiles_down(now, after, 1) & c1, r2 = ef_tiles_up(now, before, W - 1) & c0;
        uint32_t r3 = ef_tiles_down(now, after, W) & c3, r4 = ef_tiles_up(now, before, W) & c3;
        uint32_t r5 = ef_tiles_down(now, after, W - 1) & c5, r6 = ef_tiles_up(now, before, 1) & c6, r7 = ef_tiles_up(now, before, W + 1) & c5;
        if (x->any_sea) {
            const uint32_t off = now & ~land;
            before = __shfl_up_sync(EF_LANES, off, 1);
            after = __shfl_down_sync(EF_LANES, off, 1);
            if (lane == 0) before = 0;
            if (lane == 31) after = 0;
            r0 |= ef_tiles_down(off, after, W + 1) & s0;
            r1 |= ef_tiles_down(off, after, 1) & s0;
            r2 |= ef_tiles_up(off, before, W - 1) & s0;
            r3 |= ef_tiles_down(off, after, W) & s3;
            r4 |= ef_tiles_up(off, before, W) & s3;
            r5 |= ef_tiles_down(off, after, W - 1) & s5;
            r6 |= ef_tiles_up(off, before, 1) & s5;
            r7 |= ef_tiles_up(off, before, W + 1) & s5;
        }
        const uint32_t reached = (r0 | r1 | r2 | r3 | r4 | r5 | r6 | r7) & ~seen, five = reached & cheap, ten = reached & ~cheap;
        p0 |= r0 & reached; p1 |= r1 & reached; p2 |= r2 & reached; p3 |= r3 & reached;
        p4 |= r4 & reached; p5 |= r5 & reached; p6 |= r6 & reached; p7 |= r7 & reached;
        const uint32_t a = (uint32_t)level + 1u, c = (uint32_t)level + 2u;
#define EF_LEVEL_BIT(k) ((five & (0u - ((a >> (k)) & 1u))) | (ten & (0u - ((c >> (k)) & 1u))))
        l0 |= EF_LEVEL_BIT(0); l1 |= EF_LEVEL_BIT(1); l2 |= EF_LEVEL_BIT(2); l3 |= EF_LEVEL_BIT(3); l4 |= EF_LEVEL_BIT(4);
#undef EF_LEVEL_BIT
        seen |= reached;
        now = later | five;
        later = ten;
    }
    for (int word = 0; word < b->words; word++) {
        int32_t i = 32 * word + lane;
#define EF_TILE_BIT(set, k) (((__shfl_sync(EF_LANES, set, word) >> lane) & 1u) << (k))
        uint32_t v = EF_TILE_BIT(p0, 0) | EF_TILE_BIT(p1, 1) | EF_TILE_BIT(p2, 2) | EF_TILE_BIT(p3, 3) | EF_TILE_BIT(p4, 4)
                     | EF_TILE_BIT(p5, 5) | EF_TILE_BIT(p6, 6) | EF_TILE_BIT(p7, 7) | EF_TILE_BIT(l0, 8) | EF_TILE_BIT(l1, 9)
                     | EF_TILE_BIT(l2, 10) | EF_TILE_BIT(l3, 11) | EF_TILE_BIT(l4, 12);
        uint32_t in = EF_TILE_BIT(seen, 0);
#undef EF_TILE_BIT
        if (i < b->tiles) node[i] = (uint16_t)(in ? v : EF_ROUTE_FAR);
    }
    __syncwarp();
}

/* the board's words the searches of a player share; `cheap` from w->tile_step5 */
__device__ __noinline__ void ef_route_cheap_warp(const EfRouteWork *w, EfRouteBoard *b, int lane) {
    for (int word = 0; word < b->words; word++) {
        int32_t i = 32 * word + lane;
        ef_gather_word(&b->cheap, i < b->tiles && w->tile_step5[i] != 0, word, lane);
    }
}

/* The routes of the router on `origin` to the `pairs` destinations in w->pair_dest, in their order. All 32 lanes walk
 * their pair's path on the same map; the first path with a tile on no route yet is laid, and the pairs after it start
 * over, on a new map if a step got cheaper. */
__device__ __noinline__ EfResult ef_router_routes_warp(EfGame *g, const EfTables *t, int32_t p, int32_t origin, int32_t range,
                                                       int32_t pairs, uint32_t moves, EfRouteWork *w, EfRouteBoard *b, int lane) {
    int maps = 0;   /* w->node holds the first `maps` maps, over the terrains w->node_allowed */
    int32_t at = 0;
    while (at < pairs) {
        int live = at + lane < pairs, slot = EF_NONE;
        uint32_t allowed = live ? w->pair_allowed[at + lane] : 0u;
        int32_t dest = live ? (int32_t)w->pair_dest[at + lane] : 0;
        for (int s = 0; s < maps; s++)
            if (live && w->node_allowed[s] == allowed) slot = s;
        for (;;) {
            uint32_t votes = __ballot_sync(EF_LANES, live && slot == EF_NONE);
            if (!votes) break;
            int src = __ffs((int)votes) - 1;
            if (maps == EF_ROUTE_MAPS) {
                if (src > 0) { live = live && lane < src; break; }   /* the pairs before it have their maps */
                maps = 0;
                slot = EF_NONE;
                continue;
            }
            uint32_t want = __shfl_sync(EF_LANES, allowed, src);
            int s = ef_route_set_warp(w, b, want, lane);
            ef_route_map_warp(b, &b->set[s], origin, 2 * range, w->node[maps], lane);
            if (lane == 0) w->node_allowed[maps] = want;
            __syncwarp();   /* every lane reads it in the next round: a vote alone orders no memory */
            if (live && allowed == want) slot = maps;
            maps++;
        }
        uint16_t path[EF_ROUTE_PATH_MAX];
        int len = 0, fresh = 0;
        if (live) len = ef_route_walk(w->node[slot], w->tile_step5, b->width, origin, dest, path, &fresh);
        uint32_t open = __ballot_sync(EF_LANES, len < 0), found = open | __ballot_sync(EF_LANES, len > 0 && fresh);
        if (!found) {
            at += __popc(__ballot_sync(EF_LANES, live));
            continue;
        }
        int src = __ffs((int)found) - 1;
        if ((open >> src) & 1u) {
            EfResult r = ef_ok();
            if (lane == 0) r = ef_find_path_between(g, t, p, origin, w->pair_dest[at + src], moves, w);
            __syncwarp();
            r = ef_bcast_res(r);
            if (r.code != EF_OK) return r;
            ef_route_cheap_warp(w, b, lane);
            maps = 0;
        } else {
            len = __shfl_sync(EF_LANES, len, src);
            int cheaper = 0;
            for (int k = 0; k < len; k++) {
                int32_t i = lane == src ? (int32_t)path[k] : 0;
                i = __shfl_sync(EF_LANES, i, src);
                if (lane == (i >> 5) && (b->cheap & (1u << (i & 31))) == 0u) {
                    b->cheap |= 1u << (i & 31);
                    cheaper = 1;
                }
            }
            if (lane == src) ef_route_lay(g, w, path, len);
            if (__any_sync(EF_LANES, cheaper)) maps = 0;
        }
        __syncwarp();
        at += src + 1;
    }
    return ef_ok();
}

/* routes.h ef_player_routes; *alone = 1, with nothing done, for what only the pair searches do (see there) */
__device__ __noinline__ EfResult ef_player_routes_warp(EfGame *g, const EfTables *t, int k, int32_t p, uint32_t moves, EfRouteWork *w,
                                                       int lane, int *alone) {
    const EfTile *tiles = ef_ctiles(g);
    EfRouteBoard b;
    b.width = g->width;
    b.tiles = g->tile_count;
    b.words = (b.tiles + 31) >> 5;
    b.sets = b.next_set = 0;
    int32_t nr = 0, nc = 0;
    int stop = 0;
    for (int word = 0; word < b.words; word++) {
        int32_t i = 32 * word + lane;
        int router = 0, city = 0;
        if (i < b.tiles && tiles[i].owner_n == p && tiles[i].has_improvement_n) {
            int has = 0;
            const EfImprovementData *r = 0;
            if (ef_router(t, tiles[i].improvement.kind_n, &has, &r).code != EF_OK) stop = 1;
            else if (has) {
                router = r->router_terrain != 0;
                city = tiles[i].improvement.kind_n == EF_CITY;
                stop |= router && (r->router_range < 0 || r->router_range > EF_ROUTE_RANGE_MAX);
            }
        }
        uint32_t routers = __ballot_sync(EF_LANES, router), cities = __ballot_sync(EF_LANES, city);
        if (router) w->routers[nr + ef_rank(routers, lane)] = i;
        if (city) w->cities[nc + ef_rank(cities, lane)] = i;
        nr += __popc(routers);
        nc += __popc(cities);
    }
    stop = __any_sync(EF_LANES, stop);
    __syncwarp();   /* before lane 0 works alone in the same arrays: a vote orders no memory */
    if (stop) { *alone = 1; return ef_ok(); }
    if (nr == 0) return ef_ok();
    int can_embark = 0;
    if (lane == 0) {
        ef_route_relations(&g->players[k], w);
        stop = ef_can_embark(g, t, p, &can_embark).code != EF_OK;
    }
    __syncwarp();
    can_embark = __shfl_sync(EF_LANES, can_embark, 0);
    b.not_west = b.not_east = EF_LANES;
    for (int32_t j = 0; j < 32; j++) {
        int32_t x = (32 * lane + j) % b.width;
        if (x == 0) b.not_west &= ~(1u << j);
        if (x == b.width - 1) b.not_east &= ~(1u << j);
    }
    uint32_t present = 0;   /* the terrains a search can tell apart here: all others change nothing */
    b.land = b.cheap = 0;
    for (int word = 0; word < b.words; word++) {
        int32_t i = 32 * word + lane;
        uint32_t f = 0, cheap = 0;
        if (i < b.tiles) {
            int rights = ef_route_owner(w, p, tiles[i].owner_n);
            stop |= rights == -2;
            ef_route_tile(g, t, w, p, i, 1, rights, can_embark);
            f = w->tile_flags[i];
            cheap = w->tile_step5[i];
            present |= ef_terrain_bit((int32_t)w->tile_terrain[i]) | (f & 32u ? ef_terrain_bit(EF_WETLAND) : 0u);
        }
        ef_gather_word(&b.land, (f & 16u) != 0u, word, lane);
        ef_gather_word(&b.cheap, cheap != 0u, word, lane);
    }
    stop = __any_sync(EF_LANES, stop);
    __syncwarp();   /* before lane 0 works alone in the same arrays: a vote orders no memory */
    if (stop) { *alone = 1; return ef_ok(); }
    for (int d = 16; d; d >>= 1) present |= __shfl_xor_sync(EF_LANES, present, d);
    __syncwarp();
    int own_refused = ef_route_own_city_refused(w, p);
    for (int32_t n = 0; n < nr; n++) {
        int32_t origin = w->routers[n];
        const EfImprovementData *r = &t->improvements[tiles[origin].improvement.kind_n];
        int32_t later = nr - n - 1, total = later + (r->router_connects ? nc : 0), pairs = 0;
        for (int32_t base = 0; base < total; base += 32) {
            int32_t m = base + lane, dest = 0;
            uint32_t allowed = 0;
            if (m < total) {
                dest = m < later ? w->routers[n + 1 + m] : w->cities[m - later];
                /* the table entry of `dest` was read into the lists above: no error here */
                if (ef_route_pair(g, t, r, origin, dest, moves, &allowed).code != EF_OK) allowed = 0;
                if (own_refused && origin != dest && (w->tile_flags[dest] & 128u) != 0u) allowed = 0;
            }
            uint32_t votes = __ballot_sync(EF_LANES, allowed != 0u);
            if (allowed != 0u) {
                int32_t to = pairs + ef_rank(votes, lane);
                w->pair_dest[to] = (uint16_t)dest;
                w->pair_allowed[to] = allowed & present;
            }
            pairs += __popc(votes);
        }
        __syncwarp();
        if (pairs > 0) {
            EfResult q = ef_router_routes_warp(g, t, p, origin, r->router_range, pairs, moves, w, &b, lane);
            if (q.code != EF_OK) return q;
        }
    }
    return ef_ok();
}

__device__ __noinline__ EfResult ef_update_routes_warp(EfGame *g, const EfTables *t, int lane) {
    EfRouteWork *w = EF_SCRATCH_TAKE(EfRouteWork, t, route_scratch);
    int any = 0;
    for (int32_t i = lane; i < g->tile_count; i += 32) {
        EfTile *x = &ef_tiles(g)[i];
        w->old[i] = x->has_route_n;
        if (x->has_route_n) {
            x->has_route_n = 0; /* narrow: a flag */
            x->had_route_n = 1; /* narrow: a flag */
        }
        w->cost_stamp[i] = 0;
        any |= x->has_improvement_n && x->owner_n != EF_NATURE && x->owner_n != 0;
    }
    if (lane == 0) w->cost_gen = 0;
    any = __any_sync(EF_LANES, any);
    __syncwarp();
    for (int k = 0; k < g->player_count; k++) {
        int32_t p = g->players[k].id;
        if (p == EF_NATURE) continue;
        uint32_t moves = 0;
        EfResult r = ef_ok();
        if (lane == 0) r = ef_route_movements(g, t, p, &moves);
        __syncwarp();
        r = ef_bcast_res(r);
        if (r.code == EF_OK && any) {
            int alone = 0;
            moves = __shfl_sync(EF_LANES, moves, 0);
            r = ef_player_routes_warp(g, t, k, p, moves, w, lane, &alone);
            if (alone) {
                if (lane == 0) r = ef_player_routes(g, t, k, p, moves, w);
                __syncwarp();
                r = ef_bcast_res(r);
            }
        }
        if (r.code != EF_OK) return r;
    }
    for (int32_t i = lane; i < g->tile_count; i += 32)
        if (w->old[i]) ef_tiles(g)[i].had_route_n = 0; /* narrow: a flag */
    __syncwarp();
    return ef_ok();
}

/* step.h ef_advance: one decision, its result in every lane */
__device__ __noinline__ EfResult ef_advance_warp(EfGame *g, const EfTables *t, const EfMove *move, int32_t *elapsed, int lane) {
    EfAdvance s;        /* lane 0's */
    EfAction shared;
    EfResult r = ef_ok();
    if (lane == 0) r = ef_advance_start(g, t, move, &s);
    for (;;) {
        int32_t what = EF_NONE;
        if (lane == 0 && r.code == EF_OK) {
            int stop = 0;
            r = ef_advance_run(g, t, &s, elapsed, &shared, &stop);
            if (r.code == EF_OK && stop) what = shared.kind;
        }
        __syncwarp();
        what = __shfl_sync(EF_LANES, what, 0);
        if (what == EF_NONE) break;
        EfResult q = what == EF_A_UPDATE_ROUTES ? ef_update_routes_warp(g, t, lane)
                                                : ef_update_city_connections_warp(g, t, &shared, lane);
        if (lane == 0) r = q;
        __syncwarp();
    }
    r = ef_bcast_res(r);
    if (r.code == EF_OK) ef_collect_warp(g, t, lane);
    return r;
}

#endif /* EF_ADVANCE_WARP_H */
