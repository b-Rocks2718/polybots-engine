/* routes.h - port of engine-fast/src/routes.rs: UpdateRoutes (the router path search),
 * UpdateCityConnections (the connected-cities search, with its bound on the game's
 * queue and the replay when the bound is not enough) and the CityConnection actions. */
#ifndef EF_ROUTES_H
#define EF_ROUTES_H

#include "moves.h"

#define EF_NETWORK_TASK EF_TASK_NETWORK
#define EF_DEQUEUE_CAP 10000u
#define EF_ROUTE_OPEN_MAX 1024
#define EF_CONNECTION_QUEUE ((int32_t)EF_DEQUEUE_CAP) /* ef_replay queues no more than it takes out */
#define EF_UNREACHED 0xffffu
#define EF_ROUTE_MAPS 3
#define EF_ROUTE_FAR 0xff00u        /* EfRouteWork.node: a tile the router does not reach */
#define EF_ROUTE_RANGE_MAX 15       /* a longer range (levels past five bits) takes one search per pair */
#define EF_ROUTE_PATH_MAX 32        /* the tiles of the longest path at that range, both ends included */

/* routes.rs router: *has = 0 when the kind has none (outside the catalog) */
EF_FN EfResult ef_router(const EfTables *t, int32_t kind, int *has, const EfImprovementData **d) {
    *has = 0;
    if (!ef_improvement_known(t, kind)) return ef_ok();
    const EfImprovementData *x = &t->improvements[kind];
    if (x->router_error) return ef_err(EF_ERR_TABLE, x->router_error - 1);
    *has = 1;
    *d = x;
    return ef_ok();
}

EF_FN int ef_has_terrain(uint32_t terrains, int32_t id) { return (ef_terrain_bit(id) & terrains) != 0; }

/* routes.rs movements: the terrains p's techs unlock, from the refreshed cache */
EF_FN EfResult ef_route_movements(EfGame *g, const EfTables *t, int32_t p, uint32_t *out) {
    EF_TRY(ef_refresh_tech_cache(g, t, p));
    int i;
    EF_TRY(ef_player(g, p, &i));
    const EfPlayer *x = &g->players[i];
    if (!x->has_tech_cache) return ef_err(EF_ERR_NULL_TECH_CACHE, 0);
    uint32_t terrains = 0;
    for (int k = 0; k < x->tech_cache_len; k++) {
        int32_t tech = x->tech_cache[k];
        if (tech < 0 || tech >= t->tech_count) return ef_err(EF_ERR_UNKNOWN_TECH, 0);
        if (t->techs[tech].movements_error) return ef_err(EF_ERR_TABLE, t->techs[tech].movements_error - 1);
        terrains |= t->techs[tech].movements;
    }
    if (terrains & ef_terrain_bit(EF_OCEAN)) terrains |= ef_terrain_bit(EF_WATER);
    *out = terrains;
    return ef_ok();
}

EF_FN int ef_water_terrain(int32_t terrain) { return terrain == EF_WATER || terrain == EF_OCEAN; }

/* routes.rs accessible */
EF_BIG EfResult ef_route_accessible(EfGame *g, const EfTables *t, int32_t p, uint32_t allowed, int32_t from, int32_t to, int *out) {
    *out = 0;
    int32_t owner = ef_ctiles(g)[to].owner_n;
    int32_t r = -1;
    if (owner != 0) EF_TRY(ef_relation_state_of(g, p, owner, &r));
    int owned_or_peace = owner == p || (owner != 0 && r == EF_PEACE);
    if (owner != 0 && owner != p && !owned_or_peace) return ef_ok();
    if (!(p == EF_NATURE || ef_tile_explored(&ef_ctiles(g)[to], p))) return ef_ok();
    const EfTile *target = &ef_ctiles(g)[to];
    int has_kind = target->has_improvement_n;
    int32_t kind = target->improvement.kind_n;
    if (has_kind && ef_improvement_has(t, kind, EF_AB_BRIDGE)) {
        if (kind == EF_BRIDGE && !ef_has_terrain(allowed, target->terrain_n)) {
            EfXy c = target->coordinates;
            int32_t n;
#define EF_RANCHOR(dx, dy) ((n = ef_tile_index(g, ef_xy(c.x + (dx), c.y + (dy)))) != EF_NONE && !ef_water_terrain(ef_ctiles(g)[n].terrain_n))
            int h = 0, v = 0;
            if (EF_RANCHOR(0, -1) && EF_RANCHOR(0, 1)) h = 1;
            else if (EF_RANCHOR(-1, 0) && EF_RANCHOR(1, 0)) v = 1;
#undef EF_RANCHOR
            int32_t dx = ef_ctiles(g)[from].coordinates.x - c.x, dy = ef_ctiles(g)[from].coordinates.y - c.y;
            if ((h && dy == 0 && dx != 0) || (v && dx == 0 && dy != 0)) return ef_ok();
        }
        *out = 1;
        return ef_ok();
    }
    int32_t terrain = target->terrain_n, from_terrain = ef_ctiles(g)[from].terrain_n;
    int wet = ef_wetland(target) && ef_has_terrain(allowed, EF_WETLAND);
    if (ef_water_terrain(terrain) && wet) {
        *out = 1;
        return ef_ok();
    }
    if (ef_water_terrain(terrain) && (from_terrain == EF_FIELD || from_terrain == EF_MOUNTAIN || from_terrain == EF_FOREST || from_terrain == EF_ICE)
        && !ef_wetland(&ef_ctiles(g)[from])) {
        int embark = has_kind && ef_improvement_has(t, kind, EF_AB_EMBARK);
        if (!embark || !owned_or_peace) return ef_ok();
        int can;
        EF_TRY(ef_can_embark(g, t, p, &can));
        if (!can) return ef_ok();
    }
    *out = (has_kind && kind == EF_CITY) || ef_has_terrain(allowed, terrain) || wet;
    return ef_ok();
}

/* the route searches' working arrays (reused across all pairs in one ef_update_routes call) */
typedef struct {
    int32_t costs[EF_MAX_TILES], came_from[EF_MAX_TILES];
    uint32_t cost_stamp[EF_MAX_TILES];
    int32_t path[EF_MAX_TILES + 2], path_len;
    int32_t open_len;
    uint32_t cost_gen, open_seq_next;
    int32_t open_tile[EF_ROUTE_OPEN_MAX];
    float open_priority[EF_ROUTE_OPEN_MAX];
    uint32_t open_seq[EF_ROUTE_OPEN_MAX];
    int32_t routers[EF_MAX_TILES], cities[EF_MAX_TILES], old[EF_MAX_TILES];
    int32_t rel_id[EF_MAX_PLAYERS], rel_st[EF_MAX_PLAYERS];
    int32_t rel_len, cached_can_embark;
    uint8_t tile_flags[EF_MAX_TILES];   /* bit 0: explored, 1: bridge_ab, 2: bridge_kind, 3: water, 4: land_nonwet, 5: wetland, 6: embark_ab, 7: city */
    uint8_t tile_step5[EF_MAX_TILES];   /* bit 0: road|city|bridge_kind, bit 1: has_route */
    uint8_t tile_owner[EF_MAX_TILES];
    uint8_t tile_terrain[EF_MAX_TILES];
    /* the predecessor maps of one router (ef_route_map), one per set of terrains */
    uint16_t node[EF_ROUTE_MAPS][EF_MAX_TILES];
    uint32_t node_allowed[EF_ROUTE_MAPS];
    /* the device's rebuild (advance_warp.h ef_update_routes_warp): a router's destinations, their terrains */
    uint32_t pair_allowed[2 * EF_MAX_TILES];
    uint16_t pair_dest[2 * EF_MAX_TILES];
} EfRouteWork;

/* Binary min-heap helpers for ef_router_path: exact FIFO tie-breaking via (priority, seq). */
EF_FN int ef_rheap_less(const EfRouteWork *w, int a, int b) {
    float pa = w->open_priority[a], pb = w->open_priority[b];
    return pa < pb || (pa == pb && w->open_seq[a] < w->open_seq[b]);
}
EF_FN void ef_rheap_push(EfRouteWork *w, int32_t tile, float prio) {
    int i = w->open_len++;
    uint32_t seq = w->open_seq_next++;
    while (i > 0) {
        int par = (i - 1) >> 1;
        float pp = w->open_priority[par];
        if (pp < prio || (pp == prio && w->open_seq[par] < seq)) break;
        w->open_tile[i] = w->open_tile[par];
        w->open_priority[i] = pp;
        w->open_seq[i] = w->open_seq[par];
        i = par;
    }
    w->open_tile[i] = tile;
    w->open_priority[i] = prio;
    w->open_seq[i] = seq;
}
EF_FN int32_t ef_rheap_pop(EfRouteWork *w) {
    int32_t top = w->open_tile[0];
    int n = --w->open_len;
    if (n > 0) {
        int32_t lt = w->open_tile[n];
        float lp = w->open_priority[n];
        uint32_t ls = w->open_seq[n];
        int i = 0;
        for (;;) {
            int l = (i << 1) + 1;
            if (l >= n) break;
            int best = l;
            if (l + 1 < n && ef_rheap_less(w, l + 1, l)) best = l + 1;
            float bp = w->open_priority[best];
            if (lp < bp || (lp == bp && ls < w->open_seq[best])) break;
            w->open_tile[i] = w->open_tile[best];
            w->open_priority[i] = bp;
            w->open_seq[i] = w->open_seq[best];
            i = best;
        }
        w->open_tile[i] = lt;
        w->open_priority[i] = lp;
        w->open_seq[i] = ls;
    }
    return top;
}

/* Lazy cached relation lookup: only calls ef_relation_state_of (which inserts defaults) on first unseen owner. */
EF_FN EfResult ef_route_rel_cached(EfGame *g, EfRouteWork *w, int32_t p, int32_t owner, int32_t *out) {
    for (int k = 0; k < w->rel_len; k++) {
        if (w->rel_id[k] == owner) { *out = w->rel_st[k]; return ef_ok(); }
    }
    int32_t r = -1;
    EF_TRY(ef_relation_state_of(g, p, owner, &r));
    if (w->rel_len < EF_MAX_PLAYERS) {
        w->rel_id[w->rel_len] = owner;
        w->rel_st[w->rel_len] = r;
        w->rel_len++;
    }
    *out = r;
    return ef_ok();
}

/* Fast cached version of ef_route_accessible using per-player tile flags precomputed in EfRouteWork. */
EF_FN EfResult ef_route_accessible_fast(EfGame *g, const EfTables *t, EfRouteWork *w, int32_t p, uint32_t allowed,
                                        int32_t from, int32_t to, int *out) {
    *out = 0;
    int32_t owner = (int32_t)w->tile_owner[to];
    int32_t r = -1;
    if (owner != 0) EF_TRY(ef_route_rel_cached(g, w, p, owner, &r));
    int owned_or_peace = owner == p || (owner != 0 && r == EF_PEACE);
    if (owner != 0 && owner != p && !owned_or_peace) return ef_ok();
    uint8_t tf = w->tile_flags[to];
    if ((tf & 1u) == 0u) return ef_ok();
    int32_t terrain = (int32_t)w->tile_terrain[to];
    if (tf & 2u) { /* bridge ability */
        if ((tf & 4u) && !ef_has_terrain(allowed, terrain)) {
            EfXy c = ef_ctiles(g)[to].coordinates;
            int32_t n;
#define EF_RANCHOR_F(dx, dy) ((n = ef_tile_index(g, ef_xy(c.x + (dx), c.y + (dy)))) != EF_NONE && ((w->tile_flags[n] & 8u) == 0u))
            int h = 0, v = 0;
            if (EF_RANCHOR_F(0, -1) && EF_RANCHOR_F(0, 1)) h = 1;
            else if (EF_RANCHOR_F(-1, 0) && EF_RANCHOR_F(1, 0)) v = 1;
#undef EF_RANCHOR_F
            int32_t dx = ef_ctiles(g)[from].coordinates.x - c.x, dy = ef_ctiles(g)[from].coordinates.y - c.y;
            if ((h && dy == 0 && dx != 0) || (v && dx == 0 && dy != 0)) return ef_ok();
        }
        *out = 1;
        return ef_ok();
    }
    int wet = (tf & 32u) && ef_has_terrain(allowed, EF_WETLAND);
    if ((tf & 8u) && wet) {
        *out = 1;
        return ef_ok();
    }
    if ((tf & 8u) && (w->tile_flags[from] & 16u)) {
        if ((tf & 64u) == 0u || !owned_or_peace) return ef_ok();
        if (w->cached_can_embark < 0) {
            int can;
            EF_TRY(ef_can_embark(g, t, p, &can));
            w->cached_can_embark = can;
        }
        if (!w->cached_can_embark) return ef_ok();
    }
    *out = ((tf & 128u) != 0u) || ef_has_terrain(allowed, terrain) || wet;
    return ef_ok();
}

/* routes.rs router_path: whether there is a path; it is left in w->path, destination first */
EF_BIG EfResult ef_router_path(EfGame *g, const EfTables *t, int32_t p, int32_t start, int32_t dest, uint32_t allowed,
                              int32_t max_cost, EfRouteWork *w, int *found) {
    *found = 0;
    w->path_len = 1;
    w->path[0] = dest;
    if (start == dest) { *found = 1; return ef_ok(); }
    if (w->tile_flags[dest] & 128u) {
        int32_t d_owner = (int32_t)w->tile_owner[dest];
        if (d_owner != 0) {
            int32_t r;
            EF_TRY(ef_route_rel_cached(g, w, p, d_owner, &r));
            if (r == EF_PEACE || r == EF_COOL_DOWN) return ef_ok();
        }
    }
    int32_t width = g->width, tile_count = g->tile_count;
    EfXy s = ef_ctiles(g)[start].coordinates, d = ef_ctiles(g)[dest].coordinates;
    int32_t mx = d.x - s.x, my = d.y - s.y;
    uint32_t gen = ++w->cost_gen;
    w->open_len = 1;
    w->open_seq_next = 1;
    w->open_tile[0] = start;
    w->open_priority[0] = (float)((mx < 0 ? -mx : mx) + (my < 0 ? -my : my));
    w->open_seq[0] = 0;
    w->cost_stamp[start] = gen;
    w->costs[start] = 0;
    w->came_from[start] = 0;
    for (int iteration = 0; iteration < 1000; iteration++) {
        if (w->open_len == 0) return ef_ok();
        int32_t current = ef_rheap_pop(w);
        if (current == dest) {
            int32_t c = dest;
            for (int k = 0; k <= tile_count; k++) {
                c = (w->cost_stamp[c] == gen) ? w->came_from[c] : 0;
                w->path[w->path_len++] = c;
                if (c == start) { *found = 1; return ef_ok(); }
            }
            return ef_err(EF_ERR_ROUTER_CHAIN, 0);
        }
        int32_t cost = (w->cost_stamp[current] == gen) ? w->costs[current] : 0;
        if (ef_under_limit(cost, max_cost) && allowed != 0) {
            int32_t cx = current % width, cy = current / width;
            for (int32_t dx = -1; dx <= 1; dx++) {
                int32_t nx = cx + dx;
                if (nx < 0 || nx >= width) continue;
                for (int32_t dy = -1; dy <= 1; dy++) {
                    if (dx == 0 && dy == 0) continue;
                    int32_t ny = cy + dy;
                    if (ny < 0) continue;
                    int32_t next = ny * width + nx;
                    if (next >= tile_count) continue;
                    int ok;
                    EF_TRY(ef_route_accessible_fast(g, t, w, p, allowed, current, next, &ok));
                    if (!ok) continue;
                    int32_t step = w->tile_step5[next] ? 5 : 10;
                    int32_t new_cost = ef_wadd(cost, step);
                    int32_t old_cost = (w->cost_stamp[next] == gen) ? w->costs[next] : 0;
                    if (old_cost < 1 || new_cost < old_cost) {
                        w->cost_stamp[next] = gen;
                        w->costs[next] = new_cost;
                        w->came_from[next] = current;
                        float priority = ef_route_priority(d.x - nx, d.y - ny, new_cost);
                        if (w->open_len >= EF_ROUTE_OPEN_MAX) return ef_err(EF_ERR_ROUTE_OPEN_FULL, 0);
                        ef_rheap_push(w, next, priority);
                    }
                }
            }
        }
    }
    return ef_ok();
}

/* routes.rs find_path_between */
EF_FN EfResult ef_find_path_between(EfGame *g, const EfTables *t, int32_t p, int32_t origin, int32_t dest, uint32_t moves, EfRouteWork *w) {
    int32_t ok = ef_ctiles(g)[origin].improvement.kind_n, dk = ef_ctiles(g)[dest].improvement.kind_n;
    int has_o, has_d;
    const EfImprovementData *o = 0, *dd = 0;
    EF_TRY(ef_router(t, ok, &has_o, &o));
    EF_TRY(ef_router(t, dk, &has_d, &dd));
    if (!has_o || !has_d) return ef_ok();
    EfXy a = ef_ctiles(g)[origin].coordinates, b = ef_ctiles(g)[dest].coordinates;
    int32_t ax = a.x - b.x, ay = a.y - b.y;
    ax = ax < 0 ? -ax : ax;
    ay = ay < 0 ? -ay : ay;
    if ((ax > ay ? ax : ay) > o->router_range) return ef_ok();
    uint32_t allowed = dk == EF_CITY ? o->router_terrain : (o->router_terrain & dd->router_terrain & moves);
    if (allowed == 0) return ef_ok();
    int found;
    EF_TRY(ef_router_path(g, t, p, origin, dest, allowed, o->router_range, w, &found));
    if (found)
        for (int k = 0; k < w->path_len; k++) {
            int32_t idx = w->path[k];
            ef_tiles(g)[idx].has_route_n = 1; /* narrow: a flag */
            w->tile_step5[idx] = (uint8_t)(w->tile_step5[idx] | 2u);
        }
    return ef_ok();
}

/* routes.rs update_routes */
#ifndef __CUDA_ARCH__
static EF_THREAD_LOCAL EfRouteWork ef_tls_route_scratch;
#endif

/* ---- every destination of a router from one map ----
 *
 * The game searches each pair of routers on its own (ef_router_path), up to thousands of searches a rebuild. Its costs
 * and its estimate allow the same paths from one map per router:
 *  - a step costs 5 or 10, by the tile it enters alone; the estimate, the straight-line distance to the destination,
 *    falls by at most sqrt(2) a step. So priorities only rise, and a tile leaves the open list at its lowest cost.
 *  - two predecessors of a tile lie at most 2 sqrt(2) < 5 apart: the one that leaves the list first has the lowest cost
 *    of them all. A tile is therefore reached once, at its final cost, by its first predecessor (the start once more,
 *    when nothing is left to gain): at most tile_count + 1 pops, within the search's 1,000 and its open list.
 *  - the costs and the lowest-cost predecessors do not depend on the destination. Only the choice among those
 *    predecessors does: costs being equal, the one nearest to the destination leaves first; of two as near, the one
 *    pushed first (ef_route_before).
 * The map holds per tile its level (cost / 5) and the directions its lowest-cost predecessors step in; a walk back from
 * the destination reads off the search's path. tests/step_lockstep.rs `crowded_routes_*` holds both
 * against the engine's searches. */

/* the lowest set bit's number */
EF_FN int ef_low_bit(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __ffs((int)x) - 1;
#else
    return __builtin_ctz(x);
#endif
}

/* direction k = 0..7 of the searches' neighbour loops (dx outside, dy inside, each -1 to 1) */
#define EF_ROUTE_DX(k) ((int32_t)((0xa940u >> (2 * (k))) & 3u) - 1)
#define EF_ROUTE_DY(k) ((int32_t)((0x9224u >> (2 * (k))) & 3u) - 1)

/* How the router search enters a tile (ef_route_accessible_fast by the tile entered): never, from everywhere, not from
 * west and east or not from north and south (a bridge between two banks), or only from tiles that are not land (water
 * without a port the player may use) */
enum { EF_ENTRY_NONE, EF_ENTRY_ANY, EF_ENTRY_NOT_EW, EF_ENTRY_NOT_NS, EF_ENTRY_SEA };

EF_FN int ef_route_entry(const EfRouteWork *w, int32_t width, int32_t tiles, uint32_t allowed, int32_t i) {
    uint32_t f = w->tile_flags[i];
    if ((f & 1u) == 0u) return EF_ENTRY_NONE;
    int on = ef_has_terrain(allowed, (int32_t)w->tile_terrain[i]);
    if (f & 2u) { /* bridge ability */
        if ((f & 4u) == 0u || on) return EF_ENTRY_ANY;
        int32_t x = i % width;
#define EF_BANK(in, j) ((in) && (w->tile_flags[j] & 8u) == 0u)
        if (EF_BANK(i >= width, i - width) && EF_BANK(i + width < tiles, i + width)) return EF_ENTRY_NOT_EW;
        if (EF_BANK(x > 0, i - 1) && EF_BANK(x + 1 < width && i + 1 < tiles, i + 1)) return EF_ENTRY_NOT_NS;
#undef EF_BANK
        return EF_ENTRY_ANY;
    }
    int wet = (f & 32u) != 0u && ef_has_terrain(allowed, EF_WETLAND);
    if ((f & 8u) && wet) return EF_ENTRY_ANY;
    if ((f & 128u) == 0u && !on && !wet) return EF_ENTRY_NONE;
    return (f & 8u) != 0u && (f & 64u) == 0u ? EF_ENTRY_SEA : EF_ENTRY_ANY;
}

/* whether a step in direction k from tile `from` enters a tile of kind `entry` */
EF_FN int ef_route_enters(const EfRouteWork *w, int entry, int k, int32_t from) {
    switch (entry) {
    case EF_ENTRY_ANY: return 1;
    case EF_ENTRY_NOT_EW: return k != 1 && k != 6;
    case EF_ENTRY_NOT_NS: return k != 3 && k != 4;
    case EF_ENTRY_SEA: return (w->tile_flags[from] & 16u) == 0u;
    default: return 0;
    }
}

/* the map of the router on `start` over terrains `allowed`: tiles below `levels` are left (cost < 10 per tile of range) */
EF_FN void ef_route_map(const EfGame *g, EfRouteWork *w, uint32_t allowed, int32_t start, int32_t levels, uint16_t *node) {
    int32_t width = g->width, tiles = g->tile_count;
    int32_t *ring[3] = { w->costs, w->came_from, w->path };   /* the tiles of this level and the next two */
    int32_t len[3] = { 1, 0, 0 };
    for (int32_t i = 0; i < tiles; i++) node[i] = EF_ROUTE_FAR;
    node[start] = 0;
    ring[0][0] = start;
    for (int32_t level = 0; level < levels && (len[0] | len[1]) != 0; level++) {
        for (int32_t n = 0; n < len[0]; n++) {
            int32_t from = ring[0][n], x = from % width, y = from / width;
            for (int k = 0; k < 8; k++) {
                int32_t nx = x + EF_ROUTE_DX(k), ny = y + EF_ROUTE_DY(k), to = ny * width + nx;
                if (nx < 0 || nx >= width || ny < 0 || to >= tiles) continue;
                int up = w->tile_step5[to] ? 1 : 2;
                if ((node[to] >> 8) < level + up) continue;
                if (!ef_route_enters(w, ef_route_entry(w, width, tiles, allowed, to), k, from)) continue;
                if (node[to] == EF_ROUTE_FAR) {
                    node[to] = (uint16_t)((uint32_t)(level + up) << 8); /* narrow: a level is at most 2 EF_ROUTE_RANGE_MAX + 1 */
                    ring[up][len[up]++] = to;
                }
                node[to] = (uint16_t)(node[to] | 1u << k); /* narrow: a bit below the level */
            }
        }
        int32_t *done = ring[0];
        ring[0] = ring[1]; ring[1] = ring[2]; ring[2] = done;
        len[0] = len[1]; len[1] = len[2]; len[2] = 0;
    }
}

/* of the predecessors `from` (directions) of a tile (ex, ey) away from the destination, those nearest to it */
EF_FN uint32_t ef_route_nearest(uint32_t from, int32_t ex, int32_t ey) {
    if ((from & (from - 1u)) == 0u) return from;
    uint32_t best = 0;
    int32_t low = INT32_MAX;
    for (uint32_t m = from; m; m &= m - 1u) {
        int k = ef_low_bit(m);
        int32_t dx = ex - EF_ROUTE_DX(k), dy = ey - EF_ROUTE_DY(k), e = dx * dx + dy * dy;
        if (e < low) { low = e; best = 1u << k; }
        else if (e == low) best |= 1u << k;
    }
    return best;
}

/* Of tiles a and b, at one priority: whether a leaves the open list before b, 1 or 0, on the way to (tx, ty). Every
 * tile of a priority is in the list before the first of them leaves it, so they leave in the order they were pushed:
 * the order in which their predecessors left, or the neighbour loop's for a common one. -1: that rests on another such
 * tie, which only the search itself settles here. */
EF_FN int ef_route_before(const uint16_t *node, int32_t width, int32_t start, int32_t ax, int32_t ay, int32_t bx, int32_t by,
                          int32_t tx, int32_t ty) {
    for (;;) {
        uint32_t na = node[ay * width + ax], nb = node[by * width + bx];
        uint32_t fa = ef_route_nearest(na & 255u, ax - tx, ay - ty), fb = ef_route_nearest(nb & 255u, bx - tx, by - ty);
        if ((fa & (fa - 1u)) != 0u || (fb & (fb - 1u)) != 0u) return -1;
        int ka = ef_low_bit(fa), kb = ef_low_bit(fb);
        int32_t px = ax - EF_ROUTE_DX(ka), py = ay - EF_ROUTE_DY(ka), qx = bx - EF_ROUTE_DX(kb), qy = by - EF_ROUTE_DY(kb);
        if (px == qx && py == qy) return ka < kb;
        if (py * width + px == start) return 1;
        if (qy * width + qx == start) return 0;
        float pa = ef_route_priority(tx - px, ty - py, 5 * (int32_t)(node[py * width + px] >> 8));
        float pb = ef_route_priority(tx - qx, ty - qy, 5 * (int32_t)(node[qy * width + qx] >> 8));
        if (pa != pb) return pa < pb;
        ax = px; ay = py; bx = qx; by = qy;
    }
}

/* The search's path from `start` to `dest` read off the map of `start`, destination first: its number of tiles, 0 when
 * there is none, -1 when the map does not settle it. *fresh: whether a tile of it is on no route yet. */
EF_FN int ef_route_walk(const uint16_t *node, const uint8_t *step5, int32_t width, int32_t start, int32_t dest, uint16_t *path,
                        int *fresh) {
    int32_t tx = dest % width, ty = dest / width, x = tx, y = ty, i = dest;
    int len = 0;
    *fresh = 0;
    if (dest != start && node[dest] == EF_ROUTE_FAR) return 0;
    for (;;) {
        if (len == EF_ROUTE_PATH_MAX) return -1;
        path[len++] = (uint16_t)i; /* narrow: a tile */
        if ((step5[i] & 2u) == 0u) *fresh = 1;
        if (i == start) return len;
        uint32_t ties = ef_route_nearest(node[i] & 255u, x - tx, y - ty);
        int k = ef_low_bit(ties);
        for (ties &= ties - 1u; ties; ties &= ties - 1u) {
            int j = ef_low_bit(ties);
            int first = ef_route_before(node, width, start, x - EF_ROUTE_DX(j), y - EF_ROUTE_DY(j), x - EF_ROUTE_DX(k),
                                        y - EF_ROUTE_DY(k), tx, ty);
            if (first < 0) return -1;
            if (first) k = j;
        }
        x -= EF_ROUTE_DX(k);
        y -= EF_ROUTE_DY(k);
        i = y * width + x;
    }
}

/* The relation of a tile's owner to the searching player, from the copy in w: 1 for its own or one at peace, 0 for a
 * tile nobody owns, -1 for any other's (never entered), -2 when the player holds no record of the owner (the search
 * would insert one when it first meets such a tile) */
EF_FN int ef_route_owner(const EfRouteWork *w, int32_t p, int32_t owner) {
    if (owner == 0) return 0;
    for (int k = 0; k < w->rel_len; k++)
        if (w->rel_id[k] == owner) return owner == p || w->rel_st[k] == EF_PEACE ? 1 : -1;
    return -2;
}

/* What the searches of player p ask of tile i, in w. With `rights` (ef_route_owner of the owner, 0 off) the flags also
 * hold the player's rights: a tile of another player reads as unexplored, a port it may not use as none. */
EF_FN void ef_route_tile(const EfGame *g, const EfTables *t, EfRouteWork *w, int32_t p, int32_t i, int by_rights, int rights,
                         int can_embark) {
    const EfTile *x = &ef_ctiles(g)[i];
    uint32_t f = 0;
    if (ef_tile_explored(x, p) && !(by_rights && rights < 0)) f |= 1u;
    int32_t ter = x->terrain_n;
    int is_w = ef_water_terrain(ter);
    int wet = ef_wetland(x);
    if (is_w) f |= 8u;
    else if (!wet && (ter == EF_FIELD || ter == EF_MOUNTAIN || ter == EF_FOREST || ter == EF_ICE)) f |= 16u;
    if (wet) f |= 32u;
    uint32_t s5 = x->has_road_n != 0 ? 1u : 0u;
    if (x->has_route_n) s5 |= 2u;
    if (x->has_improvement_n) {
        int32_t ik = x->improvement.kind_n;
        if (ef_improvement_has(t, ik, EF_AB_BRIDGE)) f |= 2u;
        if (ik == EF_BRIDGE) { f |= 4u; s5 |= 1u; }
        if (ef_improvement_has(t, ik, EF_AB_EMBARK) && !(by_rights && (rights != 1 || !can_embark))) f |= 64u;
        if (ik == EF_CITY) { f |= 128u; s5 |= 1u; }
    }
    w->tile_flags[i] = (uint8_t)f; /* narrow: eight flags */
    w->tile_step5[i] = (uint8_t)s5; /* narrow: two flags */
    w->tile_owner[i] = x->owner_n;
    w->tile_terrain[i] = (uint8_t)(ter >= 0 && ter < 256 ? ter : 0);
}

/* the player's relations as the searches read them */
EF_FN void ef_route_relations(const EfPlayer *x, EfRouteWork *w) {
    w->rel_len = 0;
    for (int q = 0; q < x->relations_len && q < EF_MAX_PLAYERS; q++) {
        w->rel_id[w->rel_len] = x->relation_ids[q];
        w->rel_st[w->rel_len] = x->relations[q].state;
        w->rel_len++;
    }
    w->cached_can_embark = -1;
}

/* whether the search refuses p's own cities as destinations (a player at peace with itself; no game makes one) */
EF_FN int ef_route_own_city_refused(const EfRouteWork *w, int32_t p) {
    for (int k = 0; k < w->rel_len; k++)
        if (w->rel_id[k] == p) return w->rel_st[k] == EF_PEACE || w->rel_st[k] == EF_COOL_DOWN;
    return 0;
}

/* find_path_between's checks before the search, for the router o on `origin`: the terrains of a route to `dest`, 0 when
 * none is looked for */
EF_FN EfResult ef_route_pair(const EfGame *g, const EfTables *t, const EfImprovementData *o, int32_t origin, int32_t dest,
                             uint32_t moves, uint32_t *allowed) {
    *allowed = 0;
    int32_t dk = ef_ctiles(g)[dest].improvement.kind_n;
    int has;
    const EfImprovementData *d = 0;
    EF_TRY(ef_router(t, dk, &has, &d));
    if (!has) return ef_ok();
    int32_t width = g->width, ax = origin % width - dest % width, ay = origin / width - dest / width;
    ax = ax < 0 ? -ax : ax;
    ay = ay < 0 ? -ay : ay;
    if ((ax > ay ? ax : ay) > o->router_range) return ef_ok();
    *allowed = dk == EF_CITY ? o->router_terrain : (o->router_terrain & d->router_terrain & moves);
    return ef_ok();
}

/* put a path on the board; 1 when a step onto one of its tiles got cheaper */
EF_FN int ef_route_lay(EfGame *g, EfRouteWork *w, const uint16_t *path, int len) {
    int cheaper = 0;
    for (int k = 0; k < len; k++) {
        ef_tiles(g)[path[k]].has_route_n = 1; /* narrow: a flag */
        if (w->tile_step5[path[k]] == 0u) cheaper = 1;
        w->tile_step5[path[k]] = (uint8_t)(w->tile_step5[path[k]] | 2u); /* narrow: a flag */
    }
    return cheaper;
}

/* the routes of g->players[k], id p, whose techs unlock the terrains `moves` */
EF_BIG EfResult ef_player_routes(EfGame *g, const EfTables *t, int k, int32_t p, uint32_t moves, EfRouteWork *w) {
    int32_t nr = 0, nc = 0, tc = g->tile_count;
    for (int i = 0; i < tc; i++) {
        const EfTile *x = &ef_ctiles(g)[i];
        if (x->owner_n != p || !x->has_improvement_n) continue;
        int has;
        const EfImprovementData *r = 0;
        EF_TRY(ef_router(t, x->improvement.kind_n, &has, &r));
        if (!has) continue;
        if (r->router_terrain != 0) w->routers[nr++] = i;
        if (x->improvement.kind_n == EF_CITY) w->cities[nc++] = i;
    }
    if (nr == 0) return ef_ok();
    ef_route_relations(&g->players[k], w);
    /* the maps need the player's rights beforehand: a missing record or an unreadable table leaves the pair searches,
     * which insert the one and report the other when they get there */
    int maps = 1, can_embark = 0;
    for (int i = 0; i < tc && maps; i++) maps = ef_route_owner(w, p, ef_ctiles(g)[i].owner_n) != -2;
    if (maps) maps = ef_can_embark(g, t, p, &can_embark).code == EF_OK;
    for (int i = 0; i < tc; i++)
        ef_route_tile(g, t, w, p, i, maps, maps ? ef_route_owner(w, p, ef_ctiles(g)[i].owner_n) : 0, can_embark);
    int own_refused = ef_route_own_city_refused(w, p);
    for (int n = 0; n < nr; n++) {
        int32_t origin = w->routers[n];
        int has;
        const EfImprovementData *r = 0;
        EF_TRY(ef_router(t, ef_ctiles(g)[origin].improvement.kind_n, &has, &r));
        if (!has) continue;
        int32_t later = nr - n - 1, total = later + (r->router_connects ? nc : 0);
        int by_map = maps && r->router_range >= 0 && r->router_range <= EF_ROUTE_RANGE_MAX, kept = 0;
        for (int m = 0; m < total; m++) {
            int32_t dest = m < later ? w->routers[n + 1 + m] : w->cities[m - later];
            uint16_t path[EF_ROUTE_PATH_MAX];
            int len = -1, fresh = 0;
            if (by_map) {
                uint32_t allowed;
                EF_TRY(ef_route_pair(g, t, r, origin, dest, moves, &allowed));
                if (allowed == 0 || (own_refused && origin != dest && (w->tile_flags[dest] & 128u) != 0u)) continue;
                int slot = 0;
                while (slot < kept && w->node_allowed[slot] != allowed) slot++;
                if (slot == kept) {
                    if (kept == EF_ROUTE_MAPS) slot = kept = 0;
                    ef_route_map(g, w, allowed, origin, 2 * r->router_range, w->node[slot]);
                    w->node_allowed[slot] = allowed;
                    kept++;
                }
                len = ef_route_walk(w->node[slot], w->tile_step5, g->width, origin, dest, path, &fresh);
            }
            if (len < 0) {
                EF_TRY(ef_find_path_between(g, t, p, origin, dest, moves, w));
                kept = 0;
            } else if (fresh && ef_route_lay(g, w, path, len)) {
                kept = 0;
            }
        }
    }
    return ef_ok();
}

EF_BIG EfResult ef_update_routes(EfGame *g, const EfTables *t, EfRouteWork *w) {
    int32_t olds = 0;
    int32_t tc = g->tile_count;
    int any_router_tile = 0;
    for (int i = 0; i < tc; i++) {
        EfTile *x = &ef_tiles(g)[i];
        if (x->has_route_n) {
            x->has_route_n = 0; /* narrow: a flag */
            x->had_route_n = 1; /* narrow: a flag */
            w->old[olds++] = i;
        }
        w->cost_stamp[i] = 0;
        if (x->has_improvement_n && x->owner_n != EF_NATURE && x->owner_n != 0) any_router_tile = 1;
    }
    w->cost_gen = 0;
    for (int k = 0; k < g->player_count; k++) {
        int32_t p = g->players[k].id;
        if (p == EF_NATURE) continue;
        uint32_t moves;
        EF_TRY(ef_route_movements(g, t, p, &moves));
        if (any_router_tile) EF_TRY(ef_player_routes(g, t, k, p, moves, w));
    }
    for (int k = 0; k < olds; k++) ef_tiles(g)[w->old[k]].had_route_n = 0; /* narrow: a flag */
    return ef_ok();
}

/* the connected-cities search's working arrays */
typedef struct {
    uint16_t distance[EF_MAX_TILES];
    uint16_t lists[EF_MAX_TILES][8];
    uint8_t lens[EF_MAX_TILES];
    uint8_t connectable[EF_MAX_TILES];   /* 0 not asked yet, 1 no, 2 yes */
    uint8_t visited[EF_MAX_TILES], waiting[EF_MAX_TILES];
    int32_t order[EF_MAX_TILES], order_len;
    uint32_t count[EF_MAX_TILES], queued[EF_MAX_TILES];
    uint16_t queue[EF_CONNECTION_QUEUE];
} EfConnectWork;

/* routes.rs connectable */
EF_FN EfResult ef_connectable(const EfGame *g, const EfTables *t, int32_t i, int *out) {
    const EfTile *x = &ef_ctiles(g)[i];
    *out = 0;
    if (x->has_road_n) { *out = 1; return ef_ok(); }
    if (x->has_improvement_n) {
        int has;
        const EfImprovementData *r = 0;
        EF_TRY(ef_router(t, x->improvement.kind_n, &has, &r));
        if (has) *out = x->improvement.kind_n == EF_CITY || r->router_terrain != 0;
    }
    return ef_ok();
}

/* routes.rs owners_allow */
EF_FN int ef_owners_allow(const EfGame *g, int32_t from, int32_t to) {
    int32_t fo = ef_ctiles(g)[from].owner_n, to_owner = ef_ctiles(g)[to].owner_n;
    return to_owner == 0 || to_owner == fo || ef_player_index(g, fo) == EF_NONE || ef_relation(g, fo, to_owner) == EF_PEACE;
}

/* routes.rs Links::open */
EF_FN EfResult ef_link_open(const EfGame *g, const EfTables *t, EfConnectWork *w, int32_t from, int32_t to, int *out) {
    *out = 0;
    if (!ef_owners_allow(g, from, to)) return ef_ok();
    int32_t both[2] = { from, to };
    int all = 1;
    for (int k = 0; k < 2 && all; k++) {
        int32_t i = both[k];
        if (w->connectable[i] == 0) {
            int c;
            EF_TRY(ef_connectable(g, t, i, &c));
            w->connectable[i] = (uint8_t)(1 + c);
        }
        all = w->connectable[i] == 2;
    }
    if (all) { *out = 1; return ef_ok(); }
    *out = ef_ctiles(g)[from].has_route_n && ef_ctiles(g)[to].has_route_n;
    return ef_ok();
}

/* routes.rs dequeues_at_most: an upper bound on the dequeues of the game's queue */
EF_FN uint32_t ef_dequeues_at_most(EfConnectWork *w, int32_t tiles) {
    for (int i = 0; i < tiles; i++) { w->count[i] = 0; w->queued[i] = 0; }
    w->count[w->order[0]] = 1;
    uint32_t total = 1;
    int32_t from = 0;
    for (uint32_t generation = 0;; generation++) {
        int any = 0;
        for (int32_t i = from; i < w->order_len; i++) {
            int32_t tile = w->order[i];
            if (w->distance[tile] > generation) break;
            if (w->count[tile] == 0) continue;
            for (int k = 0; k < w->lens[tile]; k++) {
                int32_t n = w->lists[tile][k];
                if (w->distance[n] == generation || w->distance[n] == generation + 1) {
                    uint32_t sum = w->queued[n] + w->count[tile];
                    w->queued[n] = sum < w->queued[n] ? 0xffffffffu : sum;
                    any = 1;
                }
            }
        }
        if (!any) break;
        while (from < w->order_len && w->distance[w->order[from]] < generation) from += 1;
        for (int32_t i = from; i < w->order_len; i++) {
            int32_t tile = w->order[i];
            if (w->distance[tile] > generation + 1) break;
            w->count[tile] = w->queued[tile];
            w->queued[tile] = 0;
            uint32_t sum = total + w->count[tile];
            total = sum < total ? 0xffffffffu : sum;
        }
        if (total > EF_DEQUEUE_CAP) break;
    }
    return total;
}

/* routes.rs replay: the game's queue, entry by entry, up to its cap.
 * Fast path for tiles <= 256 keeps visited/waiting/dead in 256-bit register bitsets, skips
 * already-saturated nodes (all neighbors visited), and fast-forwards the frozen tail once
 * size >= EF_DEQUEUE_CAP - (k + 1) (where no further pushes can ever occur).
 * An entry is added only while the k + 1 taken out and those waiting are fewer than EF_DEQUEUE_CAP,
 * so the queue ends before its array does and never wraps. */
EF_FN EfResult ef_replay(EfConnectWork *w, int32_t tiles, int32_t start) {
    if (tiles <= 256) {
        uint64_t vis[4] = { 0, 0, 0, 0 };
        uint64_t wait[4] = { 0, 0, 0, 0 };
        uint64_t dead[4] = { 0, 0, 0, 0 };
        wait[start >> 6] |= 1ull << (start & 63);
        int32_t unvisited_waiting = 1;
        uint32_t head = 0, tail = 1, size = 1;
        w->queue[0] = (uint16_t)start;
        for (uint32_t k = 0; k < EF_DEQUEUE_CAP; k++) {
            if (size == 0u) break;
            int32_t i = (int32_t)w->queue[head];
            head += 1u;
            size -= 1u;
            uint64_t ibit = 1ull << (i & 63);
            if ((vis[i >> 6] & ibit) == 0ull) {
                vis[i >> 6] |= ibit;
                unvisited_waiting -= 1;
            }
            if ((dead[i >> 6] & ibit) == 0ull) {
                uint32_t rem = EF_DEQUEUE_CAP - (k + 1u);
                if (size >= rem) {
                    /* Queue tail is frozen: no future pop can push anything; mark remaining entries visited. */
                    for (uint32_t j = 0; j < size; j++) {
                        int32_t u = (int32_t)w->queue[head + j];
                        vis[u >> 6] |= 1ull << (u & 63);
                    }
                    break;
                }
                int pushed = 0, hit_cap = 0;
                int len = (int)w->lens[i];
                for (int q = 0; q < len; q++) {
                    int32_t n = (int32_t)w->lists[i][q];
                    uint64_t nbit = 1ull << (n & 63);
                    if ((vis[n >> 6] & nbit) == 0ull) {
                        if (size >= rem) { hit_cap = 1; break; }
                        w->queue[tail] = (uint16_t)n;
                        tail += 1u;
                        size += 1u;
                        pushed = 1;
                        if ((wait[n >> 6] & nbit) == 0ull) {
                            wait[n >> 6] |= nbit;
                            unvisited_waiting += 1;
                        }
                    }
                }
                if (!pushed && !hit_cap) dead[i >> 6] |= ibit;
            }
            if (unvisited_waiting == 0) break;
        }
        for (int i = 0; i < tiles; i++) w->visited[i] = (uint8_t)((vis[i >> 6] >> (i & 63)) & 1ull);
        return ef_ok();
    }
    for (int i = 0; i < tiles; i++) { w->visited[i] = 0; w->waiting[i] = 0; }
    w->waiting[start] = 1;
    int32_t unvisited_waiting = 1;
    uint32_t head = 0, tail = 1, size = 1;
    w->queue[0] = (uint16_t)start;
    for (uint32_t k = 0; k < EF_DEQUEUE_CAP; k++) {
        if (size == 0u) break;
        int32_t i = (int32_t)w->queue[head];
        head += 1u;
        size -= 1u;
        if (!w->visited[i]) { w->visited[i] = 1; unvisited_waiting -= 1; }
        uint32_t rem = EF_DEQUEUE_CAP - (k + 1u);
        if (size >= rem) {
            for (uint32_t j = 0; j < size; j++) w->visited[w->queue[head + j]] = 1;
            break;
        }
        for (int q = 0; q < w->lens[i]; q++) {
            int32_t n = w->lists[i][q];
            if (!w->visited[n]) {
                /* k + 1 entries are out and at most EF_DEQUEUE_CAP come out, so an entry behind
                 * the rest of them is never visited: leave it out, or a dense road network fills
                 * the queue, which the engine's grows for */
                if (size >= rem) break;
                w->queue[tail] = (uint16_t)n; tail += 1u; size += 1u;
                if (!w->waiting[n]) { w->waiting[n] = 1; unvisited_waiting += 1; }
            }
        }
        if (unvisited_waiting == 0) break;
    }
    return ef_ok();
}

/* where the search for p's connected cities starts: its capital's tile while p holds it, else EF_NONE */
EF_FN EfResult ef_connected_from(const EfGame *g, int32_t p, int32_t *start) {
    *start = EF_NONE;
    if (p == EF_NATURE) return ef_ok();
    int pi = ef_player_index(g, p);
    if (pi == EF_NONE) return ef_ok();
    int32_t s = ef_tile_index(g, g->players[pi].start_tile);
    if (s == EF_NONE) return ef_err(EF_ERR_START_TILE, 0);
    if (ef_ctiles(g)[s].owner_n == p) *start = s;
    return ef_ok();
}

/* routes.rs connected: w->visited marks the tiles the search
 * from p's capital visits; *start = EF_NONE when the player has no capital to search from */
EF_BIG EfResult ef_connected(const EfGame *g, const EfTables *t, int32_t p, EfConnectWork *w, int32_t *start) {
    int32_t s;
    EF_TRY(ef_connected_from(g, p, start));
    s = *start;
    if (s == EF_NONE) return ef_ok();
    int32_t tiles = g->tile_count;
    for (int i = 0; i < tiles; i++) { w->distance[i] = EF_UNREACHED; w->lens[i] = 0; w->connectable[i] = 0; }
    w->order[0] = s;
    w->order_len = 1;
    w->distance[s] = 0;
    for (int32_t next = 0; next < w->order_len; next++) {
        int32_t i = w->order[next];
        EfXy c = ef_ctiles(g)[i].coordinates;
        uint8_t len = 0;
        for (int32_t dx = -1; dx <= 1; dx++) {
            for (int32_t dy = -1; dy <= 1; dy++) {
                if (dx == 0 && dy == 0) continue;
                int32_t n = ef_tile_index(g, ef_xy(c.x + dx, c.y + dy));
                if (n == EF_NONE) continue;
                int open;
                EF_TRY(ef_link_open(g, t, w, i, n, &open));
                if (open) w->lists[i][len++] = (uint16_t)n;
            }
        }
        w->lens[i] = len;
        for (int k = 0; k < len; k++) {
            int32_t n = w->lists[i][k];
            if (w->distance[n] == EF_UNREACHED) {
                w->distance[n] = (uint16_t)(w->distance[i] + 1);
                w->order[w->order_len++] = n;
            }
        }
    }
    if (ef_dequeues_at_most(w, tiles) <= EF_DEQUEUE_CAP) {
        for (int i = 0; i < tiles; i++) w->visited[i] = w->distance[i] != EF_UNREACHED;
    } else {
        EF_TRY(ef_replay(w, tiles, s));
    }
    return ef_ok();
}

/* the action the city on tile i needs, EF_NONE for none (or no city of p there); visited: whether the search from
 * `start` came by */
EF_FN int32_t ef_connection_change(const EfGame *g, int32_t p, int32_t start, int visited, int32_t i) {
    const EfTile *x = &ef_ctiles(g)[i];
    if (x->owner_n != p || !x->has_improvement_n || x->improvement.kind_n != EF_CITY) return EF_NONE;
    int32_t to = x->improvement.connected_to_capital_of_player_n;
    if (start != EF_NONE && start != i && visited) return to == 0 ? EF_A_CONNECT : to != p ? EF_A_CHANGE : EF_NONE;
    return to != 0 ? EF_A_DISCONNECT : EF_NONE;
}

#ifndef __CUDA_ARCH__
static EF_THREAD_LOCAL EfConnectWork ef_tls_connect_scratch;
#endif

/* routes.rs update_city_connections */
EF_BIG EfResult ef_update_city_connections(EfGame *g, const EfTables *t, const int32_t *players, int32_t count, EfConnectWork *w) {
    for (int k = 0; k < count; k++) {
        int32_t p = players[k];
        if (p == 0) continue;
        int pi;
        EF_TRY(ef_player(g, p, &pi));
        int32_t start;
        EF_TRY(ef_connected(g, t, p, w, &start));
        for (int i = 0; i < g->tile_count; i++) {
            int32_t kind = ef_connection_change(g, p, start, start != EF_NONE && w->visited[i], i);
            if (kind != EF_NONE) EF_TRY(ef_push(g, ef_action_at(kind, p, ef_ctiles(g)[i].coordinates)));
        }
    }
    return ef_ok();
}

/* routes.rs start_tile */
EF_FN EfResult ef_start_tile(const EfGame *g, int32_t p, EfXy *out) {
    int i = ef_player_index(g, p);
    if (i == EF_NONE) return ef_err(EF_ERR_MISSING_PLAYER_ID, p);
    *out = g->players[i].start_tile;
    return ef_ok();
}

EF_FN EfAction ef_population(int32_t kind, int32_t player, EfXy source, EfXy target) {
    EfAction a = ef_action(kind, player);
    if (kind == EF_A_INCREASE_POPULATION) { a.p[0] = source; a.p[1] = target; }
    else a.p[0] = target;
    a.i[0] = 60;
    return a;
}

/* routes.rs city_connection (the CityConnection actions) */
EF_BIG EfResult ef_city_connection(EfGame *g, const EfTables *t, int32_t effect, int32_t p, EfXy c) {
    int32_t i = ef_tile_index(g, c);
    if (i == EF_NONE) return ef_err(EF_ERR_CONNECTION_TILE, 0);
    if (!ef_ctiles(g)[i].has_improvement_n) return effect == EF_A_CHANGE ? ef_err(EF_ERR_CONNECTION_IMPROVEMENT, 0) : ef_ok();
    int32_t to = ef_ctiles(g)[i].improvement.connected_to_capital_of_player_n;
    if ((effect == EF_A_CONNECT && to == p) || (effect == EF_A_DISCONNECT && to == 0)) return ef_ok();
    int pi = ef_player_index(g, p);
    if (effect == EF_A_CONNECT) {
        EfXy start;
        EF_TRY(ef_start_tile(g, p, &start));
        if (pi == EF_NONE) return ef_err(EF_ERR_MISSING_PLAYER_ID, p);
        if (ef_task_slot(&g->players[pi], EF_NETWORK_TASK) < 0) {
            EfAction e = ef_action(EF_A_ENABLE_TASK, p);
            e.i[0] = EF_NETWORK_TASK;
            EF_TRY(ef_push(g, e));
        }
        EF_TRY(ef_push(g, ef_population(EF_A_INCREASE_POPULATION, p, start, start)));
        EF_TRY(ef_push(g, ef_population(EF_A_INCREASE_POPULATION, p, c, c)));
        EF_PUT(ef_tiles(g)[i].improvement.connected_to_capital_of_player_n, p, uint8_t);
        return ef_check_task(g, t, pi, EF_NETWORK_TASK);
    }
    if (effect == EF_A_CHANGE) {
        EfXy start, old;
        EF_TRY(ef_start_tile(g, p, &start));
        EF_TRY(ef_start_tile(g, to, &old));
        EF_TRY(ef_push(g, ef_population(EF_A_INCREASE_POPULATION, p, start, start)));
        EF_TRY(ef_push(g, ef_population(EF_A_DECREASE_POPULATION, p, old, old)));
        EF_PUT(ef_tiles(g)[i].improvement.connected_to_capital_of_player_n, p, uint8_t);
        if (pi == EF_NONE) return ef_err(EF_ERR_MISSING_PLAYER_ID, p);
        return ef_check_task(g, t, pi, EF_NETWORK_TASK);
    }
    EfXy old;
    EF_TRY(ef_start_tile(g, to, &old));
    EF_TRY(ef_push(g, ef_population(EF_A_DECREASE_POPULATION, p, old, old)));
    EF_TRY(ef_push(g, ef_population(EF_A_DECREASE_POPULATION, p, c, c)));
    ef_tiles(g)[i].improvement.connected_to_capital_of_player_n = 0; /* narrow: none */
    return ef_ok();
}

#endif /* EF_ROUTES_H */
