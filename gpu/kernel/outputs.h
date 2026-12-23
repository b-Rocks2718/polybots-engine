/* outputs.h - the batch's optional outputs beside the view and the legal list
 * (engine outputs every model may read, the public state the view leaves out;
 * engine-fast/batch/src/outputs.rs). Each is computed only when a caller asks. Some show what
 * the view hides; engine-fast/src/queries.rs lists which. */
#ifndef EF_OUTPUTS_H
#define EF_OUTPUTS_H

#include "menu.h"

/* the outputs that are one int16 plane over the tiles, in outputs.rs Plane order */
enum {
    EF_PLANE_DEFENCE, EF_PLANE_MAX_HEALTH, EF_PLANE_MOVEMENT, EF_PLANE_ATTACK_MODIFIER, EF_PLANE_CITY_WORK,
    EF_PLANE_CITY_UNITS, EF_PLANE_CITY_SIEGE, EF_PLANE_BORDER_EDGES, EF_PLANE_HIDDEN_ENEMY_NEARBY, EF_PLANES
};
/* outputs.rs PROGRESSION: units lost, start tile, revealed resources; monuments; tasks of three;
 * lighthouses of a tile and an explorer per seat and Nature; embassies of two per player row.
 * `seats` is the batch's max_seats, 4 to 6 (EF_VIEW_SEATS to EF_MAX_PLAYERS - 1) */
#define EF_VIEW_SEATS 4
#define EF_PROGRESSION_MONUMENTS 8
#define EF_PROGRESSION_LIGHTHOUSES 4
#define EF_PROGRESSION_LEN(seats) (3 + EF_PROGRESSION_MONUMENTS + EF_MAX_TASKS * 3 + EF_PROGRESSION_LIGHTHOUSES * (2 + (seats)) + (seats) * 2)
/* outputs.rs SCOREBOARD: (seat, score) per non-Nature player, viewer first then ascending by seat */
#define EF_SCOREBOARD_FIELDS 2
#define EF_SCOREBOARD_LEN(seats) ((seats) * EF_SCOREBOARD_FIELDS)

/* where one slot's optional outputs from the game go, NULL for one not asked for: per plane
 * one int16 per tile, the income (one int32), the city score (one int32 per tile) */
typedef struct {
    int16_t *planes[EF_PLANES];
    int32_t *income, *city_score;
} EfQueryOut;

EF_FN int ef_query_asked(const EfQueryOut *o) {
    for (int k = 0; k < EF_PLANES; k++)
        if (o->planes[k]) return 1;
    return o->income || o->city_score;
}

/* queries.rs as_shown: the unit on tile x as `viewer` is shown the game, EF_NONE where there is
 * none or it cannot see it (menu.rs visible_unit) */
EF_FN int32_t ef_shown_unit(const EfGame *g, const EfTile *x, int32_t viewer) {
    return ef_visible_unit(g, x, viewer) ? x->unit_n : EF_NONE;
}

/* queries.rs shown_city: a city on an explored tile */
EF_FN int ef_shown_city(const EfTile *x, int32_t viewer) {
    return x->has_improvement_n && x->improvement.kind_n == EF_CITY && ef_tile_explored(x, viewer);
}

/* queries.rs unit_stats (panel): the planes asked for of every unit with an info panel for
 * `viewer` (combat.rs visible_root), -1 (queries UNKNOWN) elsewhere. Can show a foreign unit's
 * effects and its owner's techs. */
EF_BIG EfResult ef_unit_stats(const EfGame *g, const EfTables *t, int32_t viewer, int16_t *const *planes) {
    int16_t *defence = planes[EF_PLANE_DEFENCE], *max_health = planes[EF_PLANE_MAX_HEALTH];
    int16_t *movement = planes[EF_PLANE_MOVEMENT], *attack = planes[EF_PLANE_ATTACK_MODIFIER];
    if (!defence && !max_health && !movement && !attack) return ef_ok();
    for (int i = 0; i < g->tile_count; i++) {
        if (defence) defence[i] = -1;
        if (max_health) max_health[i] = -1;
        if (movement) movement[i] = -1;
        if (attack) attack[i] = -1;
        const EfUnit *u = ef_visible_root(g, &ef_ctiles(g)[i], viewer);
        if (!u) continue;
        const EfUnitData *d = ef_unit_data(t, u->kind_n);
        if (!d) return ef_err(EF_ERR_UNKNOWN_UNIT_KIND, 0);
        const EfEffectList *fx = ef_effect_list(g, u->effects_n);
        /* the panel's figures narrowed as queries.rs narrows them */
        if (max_health) {
            int32_t max;
            EF_TRY(ef_max_health(g, t, u, &max));
            max_health[i] = ef_i16(ef_tenths_up(max));
        }
        if (attack) attack[i] = ef_has_effect(fx, EF_BOOSTED) ? 50 : 0;
        if (movement) movement[i] = ef_i16(ef_unit_movement(fx, d));
        if (defence) {
            int32_t bonus;
            EF_TRY(ef_defence_bonus(g, t, u, &bonus));
            defence[i] = ef_i16(bonus);
        }
    }
    return ef_ok();
}

/* queries.rs city_work, masked: each city the viewer sees, the stars it gives the viewer as it
 * displays them (0 when robbed or none) */
EF_BIG EfResult ef_city_work(const EfGame *g, const EfTables *t, int32_t viewer, int16_t *out) {
    for (int i = 0; i < g->tile_count; i++) {
        const EfTile *x = &ef_ctiles(g)[i];
        out[i] = -1;
        if (!ef_shown_city(x, viewer)) continue;
        const EfImprovement *m = &x->improvement;
        int32_t w = 0;
        if (!ef_contains_i8(m->effects_n, m->effects_len_n, EF_ROBBED))
            EF_TRY(ef_player_work_with(g, t, x->coordinates, viewer, m->level_n, ef_shown_unit(g, x, viewer), &w));
        out[i] = ef_i16(w > 0 ? w : 0);
    }
    return ef_ok();
}

/* queries.rs income, masked: the viewer's stars per turn, every improvement tile in map order at
 * its stored level */
EF_BIG EfResult ef_shown_income(const EfGame *g, const EfTables *t, int32_t viewer, int32_t *out) {
    int32_t income = 0;
    for (int i = 0; i < g->tile_count; i++) {
        const EfTile *x = &ef_ctiles(g)[i];
        if (!x->has_improvement_n) continue;
        int32_t w;
        EF_TRY(ef_player_work_with(g, t, x->coordinates, viewer, x->improvement.level_n, ef_shown_unit(g, x, viewer), &w));
        income = ef_wadd(income, w);
    }
    *out = income;
    return ef_ok();
}

/* queries.rs city_units, masked: per own city the viewer sees, the population slots (level + 1)
 * taken by the units homed there that it sees, counted in map order up to the slots */
EF_FN void ef_city_units(const EfGame *g, int32_t viewer, int16_t *out) {
    int n = g->tile_count;
    for (int i = 0; i < n; i++) out[i] = 0;
    for (int j = 0; j < n; j++) {
        int32_t u = ef_shown_unit(g, &ef_ctiles(g)[j], viewer);
        if (u != EF_NONE) {
            int32_t h = ef_tile_index(g, ef_cunits(g)[u].home);
            if (h != EF_NONE) out[h]++;
        }
    }
    for (int i = 0; i < n; i++) {
        const EfTile *x = &ef_ctiles(g)[i];
        if (!ef_shown_city(x, viewer) || x->owner_n != viewer) {
            out[i] = -1;
            continue;
        }
        int32_t slots = ef_wadd(x->improvement.level_n, 1);
        int32_t used = (int32_t)out[i];
        if (slots > 0 && used > slots) used = slots;
        out[i] = ef_i16(used);
    }
}

/* queries.rs city_siege, masked: 1 on an explored, owned city with another player's unit the
 * viewer sees in it, else 0; not who */
EF_FN void ef_city_siege(const EfGame *g, int32_t viewer, int16_t *out) {
    for (int i = 0; i < g->tile_count; i++) {
        const EfTile *x = &ef_ctiles(g)[i];
        out[i] = -1;
        if (!ef_tile_explored(x, viewer)) continue;
        int owned = x->owner_n != 0 && x->owner_n != EF_NATURE;
        int32_t n = ef_shown_unit(g, x, viewer);
        int city = x->has_improvement_n && x->improvement.kind_n == EF_CITY;
        out[i] = (int16_t)(owned && city && n != EF_NONE && ef_cunits(g)[n].owner_n != x->owner_n);
    }
}

/* queries.rs border_edges: the sides of each explored tile where its owner's territory ends, as
 * bits (north y + 1, south, east, west: 1, 2, 4, 8) */
EF_FN void ef_border_edges(const EfGame *g, int32_t viewer, int16_t *out) {
    const int32_t dx[4] = { 0, 0, 1, -1 }, dy[4] = { 1, -1, 0, 0 };
    for (int i = 0; i < g->tile_count; i++) {
        const EfTile *x = &ef_ctiles(g)[i];
        out[i] = -1;
        if (!ef_tile_explored(x, viewer)) continue;
        int owned = x->owner_n != 0 && x->owner_n != EF_NATURE;
        int16_t bits = 0;
        for (int k = 0; owned && k < 4; k++) {
            const EfTile *n = ef_tile_c(g, ef_xy(x->coordinates.x + dx[k], x->coordinates.y + dy[k]));
            if (!n || n->owner_n != x->owner_n) bits = (int16_t)(bits | (1 << k));
        }
        out[i] = bits;
    }
}

/* queries.rs hidden_enemy_nearby on tile i: 1 on one of the viewer's own panel units adjacent to
 * an invisible foreign unit not at peace (its tile need not be explored), 0 on its other panel
 * units, -1 elsewhere. Reads the unit's eight neighbours only, so a warp can take a tile a lane. */
EF_FN int16_t ef_hidden_enemy_nearby_tile(const EfGame *g, int32_t viewer, int i) {
    const EfUnit *u = ef_visible_root(g, &ef_ctiles(g)[i], viewer);
    if (!u || u->owner_n != viewer) return -1;
    for (int dx = -1; dx <= 1; dx++) {
        for (int dy = -1; dy <= 1; dy++) {
            if (dx == 0 && dy == 0) continue;
            const EfTile *n = ef_tile_c(g, ef_xy(u->coordinates.x + dx, u->coordinates.y + dy));
            if (!n || n->unit_n == EF_NONE) continue;
            const EfUnit *head = &ef_cunits(g)[n->unit_n];
            if (head->owner_n == viewer || !ef_unit_effect(g, head, EF_INVISIBLE_EFFECT)) continue;
            if (head->owner_n != 0 && ef_relation(g, viewer, head->owner_n) == EF_PEACE) continue;
            return 1;
        }
    }
    return 0;
}

/* queries.rs hidden_enemy_nearby over the board */
EF_FN void ef_hidden_enemy_nearby(const EfGame *g, int32_t viewer, int16_t *out) {
    for (int i = 0; i < g->tile_count; i++) out[i] = ef_hidden_enemy_nearby_tile(g, viewer, i);
}

/* queries.rs city_score: the score of each city the viewer sees */
EF_FN void ef_city_score(const EfGame *g, const EfTables *t, int32_t viewer, int32_t *out) {
    for (int i = 0; i < g->tile_count; i++)
        out[i] = ef_shown_city(&ef_ctiles(g)[i], viewer) ? ef_improvement_score(t, g, i) : -1;
}

/* Precompute per-player terrain defence-bonus (>1 -> 15) bitmasks once per game. */
EF_FN void ef_query_outputs_prep_def(const EfGame *g, const EfTables *t, uint32_t *def15_mask, int32_t *p_ids) {
    int np = g->player_count;
    for (int pi = 0; pi < np; pi++) {
        const EfPlayer *pl = &g->players[pi];
        p_ids[pi] = pl->id;
        uint32_t seen = 0u, b15 = 0u;
        for (int k = 0; k < pl->available_tech_len; k++) {
            const EfTechData *td = ef_tech_data(t, pl->available_tech[k]);
            if (!td) continue;
            uint32_t fresh = td->defence_terrains & ~seen;
            if (fresh) {
                for (int ter = 0; ter < EF_MAX_TERRAINS; ter++) {
                    if (((fresh >> (uint32_t)ter) & 1u) && td->defence_value[ter] > 1)
                        b15 |= 1u << (uint32_t)ter;
                }
                seen |= fresh;
            }
        }
        def15_mask[pi] = b15;
    }
}

/* Evaluate all requested tile outputs for tile i; writes home tile index into *cu_home (or EF_NONE)
 * and accumulates shown_income contribution into *income_acc. */
EF_FN EfResult ef_query_outputs_tile(const EfGame *g, const EfTables *t, int32_t viewer, const EfQueryOut *o,
                                     int32_t width, int32_t height, int np, const uint32_t *def15_mask,
                                     const int32_t *p_ids, int i, int32_t *income_acc, int32_t *cu_home) {
    int16_t *defence = o->planes[EF_PLANE_DEFENCE], *max_health = o->planes[EF_PLANE_MAX_HEALTH];
    int16_t *movement = o->planes[EF_PLANE_MOVEMENT], *attack = o->planes[EF_PLANE_ATTACK_MODIFIER];
    int16_t *city_work = o->planes[EF_PLANE_CITY_WORK], *city_units = o->planes[EF_PLANE_CITY_UNITS];
    int16_t *city_siege = o->planes[EF_PLANE_CITY_SIEGE], *border_edges = o->planes[EF_PLANE_BORDER_EDGES];
    int16_t *hidden_enemy = o->planes[EF_PLANE_HIDDEN_ENEMY_NEARBY];
    int32_t *income_out = o->income, *city_score = o->city_score;
    int want_unit = defence || max_health || movement || attack;

    *cu_home = EF_NONE;
    const EfTile *x = &ef_ctiles(g)[i];
    int explored = ef_tile_explored(x, viewer);
    int has_imp = x->has_improvement_n != 0;
    int is_city = has_imp && x->improvement.kind_n == EF_CITY;
    int shown_city = explored && is_city;

    int32_t shown_u_idx = EF_NONE;
    const EfUnit *shown_u = 0;
    if (explored && x->unit_n != EF_NONE) {
        const EfUnit *u = &ef_cunits(g)[x->unit_n];
        int hidden = u->owner_n != viewer && ef_unit_effect(g, u, EF_INVISIBLE_EFFECT)
                     && ef_relation(g, viewer, u->owner_n) != EF_PEACE;
        if (!hidden) {
            shown_u_idx = x->unit_n;
            shown_u = u;
        }
    }

    if (want_unit) {
        if (defence) defence[i] = -1;
        if (max_health) max_health[i] = -1;
        if (movement) movement[i] = -1;
        if (attack) attack[i] = -1;
        if (shown_u && shown_u->health_n != 0 && !shown_u->is_temporary_explorer_n) {
            const EfUnitData *d = ef_unit_data(t, shown_u->kind_n);
            if (!d) return ef_err(EF_ERR_UNKNOWN_UNIT_KIND, 0);
            const EfEffectList *fx = ef_effect_list(g, shown_u->effects_n);
            if (max_health) {
                int32_t mx;
                EF_TRY(ef_max_health(g, t, shown_u, &mx));
                max_health[i] = ef_i16(ef_tenths_up(mx));
            }
            if (attack) attack[i] = ef_has_effect(fx, EF_BOOSTED) ? 50 : 0;
            if (movement) movement[i] = ef_i16(ef_unit_movement(fx, d));
            if (defence) {
                int32_t bonus = 10;
                const EfTile *ut = ef_xy_eq(shown_u->coordinates, x->coordinates) ? x : ef_tile_c(g, shown_u->coordinates);
                if (ut) {
                    if (shown_u->owner_n != 0) {
                        int pi = EF_NONE;
                        for (int pk = 0; pk < np; pk++) {
                            if (p_ids[pk] == shown_u->owner_n) { pi = pk; break; }
                        }
                        if (pi != EF_NONE) {
                            int32_t ter = ut->terrain_n;
                            if (ter < 0 || ter >= t->terrain_count || !t->terrain_known[ter])
                                return ef_err(EF_ERR_CATALOG_ENTRY, ter);
                            if (ter < EF_MAX_TERRAINS && ((def15_mask[pi] >> (uint32_t)ter) & 1u)) bonus = 15;
                        }
                    }
                    if (ut->has_improvement_n && ut->improvement.kind_n == EF_CITY && ut->owner_n == shown_u->owner_n) {
                        int fortify;
                        EF_TRY(ef_kind_has(t, shown_u->kind_n, EF_AB_FORTIFY, &fortify));
                        if (fortify) bonus = ut->improvement.rewards_n[EF_CITY_WALL] > 0 ? 40 : 15;
                    }
                }
                if (ef_has_effect(fx, EF_POISONED)) bonus >>= 1;
                defence[i] = ef_i16(bonus);
            }
        }
    }

    if (city_units && shown_u) *cu_home = ef_tile_index(g, shown_u->home);

    int have_pw = 0;
    int32_t pw_val = 0;
    if (city_work) {
        if (!shown_city) {
            city_work[i] = -1;
        } else {
            const EfImprovement *m = &x->improvement;
            int32_t w = 0;
            if (!ef_contains_i8(m->effects_n, m->effects_len_n, EF_ROBBED)) {
                EF_TRY(ef_player_work_with(g, t, x->coordinates, viewer, m->level_n, shown_u_idx, &w));
                have_pw = 1;
                pw_val = w;
            }
            city_work[i] = ef_i16(w > 0 ? w : 0);
        }
    }

    if (income_out && has_imp) {
        int32_t w;
        if (have_pw) {
            w = pw_val;
        } else {
            EF_TRY(ef_player_work_with(g, t, x->coordinates, viewer, x->improvement.level_n, shown_u_idx, &w));
        }
        *income_acc = ef_wadd(*income_acc, w);
    }

    if (city_siege) {
        if (!explored) {
            city_siege[i] = -1;
        } else {
            int owned = x->owner_n != 0 && x->owner_n != EF_NATURE;
            city_siege[i] = (int16_t)(owned && is_city && shown_u && shown_u->owner_n != x->owner_n);
        }
    }

    if (border_edges) {
        if (!explored) {
            border_edges[i] = -1;
        } else if (x->owner_n == 0 || x->owner_n == EF_NATURE) {
            border_edges[i] = 0;
        } else {
            int32_t cx = x->coordinates.x, cy = x->coordinates.y;
            uint8_t own = x->owner_n;
            int16_t bits = 0;
            if (cy + 1 >= height || ef_ctiles(g)[i + width].owner_n != own) bits |= 1;
            if (cy - 1 < 0 || ef_ctiles(g)[i - width].owner_n != own) bits |= 2;
            if (cx + 1 >= width || ef_ctiles(g)[i + 1].owner_n != own) bits |= 4;
            if (cx - 1 < 0 || ef_ctiles(g)[i - 1].owner_n != own) bits |= 8;
            border_edges[i] = bits;
        }
    }

    if (hidden_enemy) hidden_enemy[i] = ef_hidden_enemy_nearby_tile(g, viewer, i);

    if (city_score) {
        city_score[i] = shown_city ? ef_improvement_score(t, g, i) : -1;
    }
    return ef_ok();
}

EF_FN void ef_query_outputs_finish_cu_tile(const EfGame *g, int32_t viewer, int16_t *city_units, int i) {
    const EfTile *x = &ef_ctiles(g)[i];
    if (!ef_shown_city(x, viewer) || x->owner_n != viewer) {
        city_units[i] = -1;
        return;
    }
    int32_t slots = ef_wadd(x->improvement.level_n, 1);
    int32_t used = (int32_t)city_units[i];
    if (slots > 0 && used > slots) used = slots;
    city_units[i] = ef_i16(used);
}

EF_FN EfResult ef_query_outputs_fallback(const EfGame *g, const EfTables *t, int32_t viewer, const EfQueryOut *o) {
    EF_TRY(ef_unit_stats(g, t, viewer, o->planes));
    if (o->planes[EF_PLANE_CITY_WORK]) EF_TRY(ef_city_work(g, t, viewer, o->planes[EF_PLANE_CITY_WORK]));
    if (o->planes[EF_PLANE_CITY_UNITS]) ef_city_units(g, viewer, o->planes[EF_PLANE_CITY_UNITS]);
    if (o->planes[EF_PLANE_CITY_SIEGE]) ef_city_siege(g, viewer, o->planes[EF_PLANE_CITY_SIEGE]);
    if (o->planes[EF_PLANE_BORDER_EDGES]) ef_border_edges(g, viewer, o->planes[EF_PLANE_BORDER_EDGES]);
    if (o->planes[EF_PLANE_HIDDEN_ENEMY_NEARBY]) ef_hidden_enemy_nearby(g, viewer, o->planes[EF_PLANE_HIDDEN_ENEMY_NEARBY]);
    if (o->income) EF_TRY(ef_shown_income(g, t, viewer, o->income));
    if (o->city_score) ef_city_score(g, t, viewer, o->city_score);
    return ef_ok();
}

/* Every output of `o` from the game, for `viewer`.
 * Fuses all tile-level queries into a single pass over EfTile[0..n) with precomputed per-player
 * terrain defence bitmasks and shared city-work/income evaluation. On any unexpected table error,
 * falls back to the exact sequential order so error precedence stays bit-exact. */
EF_BIG EfResult ef_query_outputs(const EfGame *g, const EfTables *t, int32_t viewer, const EfQueryOut *o) {
    int16_t *city_units = o->planes[EF_PLANE_CITY_UNITS];
    int n = g->tile_count;
    int32_t width = g->width, height = n / width;
    uint32_t def15_mask[EF_MAX_PLAYERS];
    int32_t p_ids[EF_MAX_PLAYERS];
    int np = g->player_count;
    if (o->planes[EF_PLANE_DEFENCE]) ef_query_outputs_prep_def(g, t, def15_mask, p_ids);
    if (city_units) {
        for (int i = 0; i < n; i++) city_units[i] = 0;
    }
    int32_t income_acc = 0;
    EfResult err = ef_ok();
    for (int i = 0; i < n; i++) {
        int32_t cu_home = EF_NONE;
        err = ef_query_outputs_tile(g, t, viewer, o, width, height, np, def15_mask, p_ids, i, &income_acc, &cu_home);
        if (err.code != EF_OK) break;
        if (cu_home != EF_NONE) city_units[cu_home]++;
    }
    if (err.code != EF_OK) return ef_query_outputs_fallback(g, t, viewer, o);
    if (o->income) *o->income = income_acc;
    if (city_units) {
        for (int i = 0; i < n; i++) ef_query_outputs_finish_cu_tile(g, viewer, city_units, i);
    }
    return ef_ok();
}

/* the embassy level player `of` keeps in its relation record of `other` (0 without one; writes
 * no default record, unlike capture.h ef_embassy_level) */
EF_FN int32_t ef_embassy_read(const EfGame *g, int32_t of, int32_t other) {
    int i = ef_player_index(g, of);
    return i == EF_NONE ? 0 : ef_relation_read(g, i, other).embassy_level;
}

/* outputs.rs progression_row: view `v` of `g` laid out in EF_PROGRESSION_LEN(seats) int32, -1 past
 * each list's end (lists longer than their rows are cut, as the view's exports are) */
EF_FN void ef_progression_row(const EfGame *g, const EfView *v, int32_t seats, int32_t *out) {
    for (int k = 0; k < EF_PROGRESSION_LEN(seats); k++) out[k] = -1;
    out[0] = v->units_lost;
    out[1] = v->start_tile;
    out[2] = (int32_t)v->revealed_resources;
    int32_t *at = out + 3;
    for (int k = 0; k < v->monuments_len && k < EF_PROGRESSION_MONUMENTS; k++) at[k] = v->monuments[k];
    at += EF_PROGRESSION_MONUMENTS;
    for (int k = 0; k < v->tasks_len && k < EF_MAX_TASKS; k++) {
        at[3 * k] = v->tasks[k].kind;
        at[3 * k + 1] = v->tasks[k].completed;
        at[3 * k + 2] = v->tasks[k].counter;
    }
    at += 3 * EF_MAX_TASKS;
    for (int k = 0; k < v->lighthouses_len && k < EF_PROGRESSION_LIGHTHOUSES; k++) {
        at[(2 + seats) * k] = v->lighthouses[k].tile;
        for (int e = 0; e <= seats && e < EF_MAX_PLAYERS; e++) at[(2 + seats) * k + 1 + e] = v->lighthouses[k].explorers[e];
    }
    at += (2 + seats) * EF_PROGRESSION_LIGHTHOUSES;
    for (int k = 0; k < v->players_len && k < seats; k++) {
        int32_t seat = v->players[k].seat;
        at[2 * k] = ef_embassy_read(g, v->viewer, seat);
        at[2 * k + 1] = ef_embassy_read(g, seat, v->viewer);
    }
}

/* outputs.rs scoreboard_row: (seat, score) for every non-Nature player in the match, viewer
 * first then remaining players ascending by seat, -1 past the end. Reads strictly player ids
 * and scores (never tribe, relation, stars, cities, or tiles). */
EF_FN EfResult ef_scoreboard_row(const EfGame *g, int32_t viewer, int32_t seats, int64_t *out) {
    for (int k = 0; k < EF_SCOREBOARD_LEN(seats); k++) out[k] = -1;
    if (viewer == EF_NATURE) return ef_err(EF_ERR_VIEW_PLAYER, 0);
    int mi = ef_player_index(g, viewer);
    if (mi == EF_NONE) return ef_err(EF_ERR_VIEW_PLAYER, 0);
    int total = 1;
    for (int i = 0; i < g->player_count; i++) {
        int32_t id = g->players[i].id;
        if (id != viewer && id != EF_NATURE) total++;
    }
    if (total > seats) return ef_err(EF_ERR_SCOREBOARD_ROWS, 0);
    out[0] = (int64_t)g->players[mi].id;
    out[1] = g->players[mi].score;
    int count = 1;
    for (int i = 0; i < g->player_count; i++) {
        const EfPlayer *p = &g->players[i];
        if (p->id == viewer || p->id == EF_NATURE) continue;
        int k = count++;
        int64_t seat = (int64_t)p->id;
        int64_t score = p->score;
        /* stable insertion by ascending seat (index 0 is the viewer) */
        while (k > 1 && out[2 * (k - 1)] > seat) {
            out[2 * k] = out[2 * (k - 1)];
            out[2 * k + 1] = out[2 * (k - 1) + 1];
            k--;
        }
        out[2 * k] = seat;
        out[2 * k + 1] = score;
    }
    return ef_ok();
}

/* turns.rs other_seat: the next player after the one to move in turn order that is alive and
 * not Nature, else (every other player dead) the next that is not Nature; EF_NONE in a game of
 * one player */
EF_FN int32_t ef_other_seat(const EfGame *g) {
    int32_t n = g->player_count, from = g->current_player_index, mover = g->players[from].id;
    int32_t dead = EF_NONE;
    for (int32_t d = 1; d < n; d++) {
        int32_t p = g->players[(from + d) % n].id;
        if (p == mover || p == EF_NATURE) continue;
        if (ef_alive(g, p)) return p;
        if (dead == EF_NONE) dead = p;
    }
    return dead;
}

/* outputs.rs other_view, the privileged critic's input: the view of
 * ef_other_seat into `out`; with no other seat only the viewer is written, EF_NONE, and the
 * view's exports are -1 */
EF_BIG EfResult ef_other_view(const EfGame *g, const EfTables *t, EfView *out) {
    int32_t seat = ef_other_seat(g);
    if (seat == EF_NONE) {
        out->viewer = EF_NONE;
        return ef_ok();
    }
    return ef_view_write(g, t, seat, out);
}

#endif /* EF_OUTPUTS_H */
