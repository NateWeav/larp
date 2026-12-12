// The indirect-argument clamp (crate::indirect). Written for both compilers D3DCompile may be: Microsoft's and, under
// Wine, vkd3d-shader's, which lacks `ByteAddressBuffer`/`RWByteAddressBuffer` methods, `[allow_uav_condition]`, and
// embedded `[RootSignature(...)]`. Root SRVs/UAVs take structured word buffers identically. Root signature:
// crate::indirect::root_signature.
#define RECORD \
    LARP_MEMBER(uint, kind) \
    LARP_MEMBER(uint, stride) \
    LARP_MEMBER(uint, records) \
    LARP_MEMBER(uint, args_offset) \
    /* Bit 0: a count buffer bounds the records. Bit 2: one dispatch, written as SPLIT records of at most 65,535 */ \
    /* groups in x each. Bit 3: the check below. */ \
    LARP_MEMBER(uint, has_count) \
    /* (In the check: the program's tag.) */ \
    LARP_MEMBER(uint, count_offset)
// budget: the list's work so far (vertex instances, threads): past the budget, records run empty.
#define ROOT \
    LARP_CONSTANTS(Record, b0, RECORD) \
    LARP_VIEW(SRV_WORDS, src_args, t0) \
    LARP_VIEW(SRV_WORDS, count_buf, t1) \
    LARP_VIEW(UAV_WORDS, dst_args, u0) \
    LARP_VIEW(UAV_WORDS, budget, u1)
LARP_ROOT(ROOT)
static const uint BUDGET = 1u << 27;
// The vertices or indices an instance from which a draw record runs empty.
static const uint MOST_DRAW = 1u << 23;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
static const uint SPLIT = 4;
// Each group charges the budget once: the costs of its records go here,
// one thread charges their sum, saturating as each record would in lane
// order, and every thread then reads whether its own record fitted. A
// compare and swap per record, 64 threads racing for one word, cost a
// round for each record, and in memory the CPU maps (where the
// budget was) every atomic crosses the bus on a card of its own.
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint group_all_fit;
groupshared uint largest_asked;
groupshared uint all_asked;
groupshared uint changed_count;
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint eff_count = records;
    // Bit 3: the check of one dispatch record executed as made (one group,
    // diagnostics): budget word 7 counts a record that asks more than
    // 65,535 groups in a dimension, word 8 takes the largest x, word 9 the
    // tag of a program whose record did. No record is active then: nothing
    // else is charged or written.
    if ((has_count & 8u) != 0) {
        if (id.x == 0) {
            uint at = args_offset / 4u;
            uint3 given = uint3(LARP_AT(src_args, at), LARP_AT(src_args, at + 1u), LARP_AT(src_args, at + 2u));
            uint was;
            if (max(given.x, max(given.y, given.z)) > 65535u) {
                InterlockedAdd(LARP_AT(budget, 7), 1u, was);
                InterlockedMax(LARP_AT(budget, 9), count_offset, was);
            }
            InterlockedMax(LARP_AT(budget, 8), given.x, was);
        }
        eff_count = 0;
    }
    bool split = (has_count & 4u) != 0;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, LARP_AT(count_buf, count_offset / 4u));
    }
    // Threads past the records take part in the group's charge (cost 0)
    // and store nothing.
    bool active = id.x < eff_count;
    uint stride_words = stride / 4u;
    uint src_at = (args_offset / 4u) + id.x * stride_words;
    uint dst_at = id.x * stride_words;
    uint rkind = kind;
    uint cost = 0;
    uint asked = 0;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    uint3 orig = uint3(0, 0, 0);
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
        changed_count = 0;
        group_all_fit = 0;
    }
    if (active && rkind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 want = uint2(LARP_AT(src_args, src_at), LARP_AT(src_args, src_at + 1u));
        orig = uint3(want.x, want.y, 0u);
        // A record of MOST_DRAW vertices or indices an instance, or more, is
        // no draw of the title's (a slot it has not filled): it runs empty
        // and charges nothing (a window checker found 90 records of 2^24
        // vertices in one list).
        if (want.x >= MOST_DRAW) {
            want = uint2(0, 0);
        }
        uint count = want.x;
        uint instances = min(want.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else if (active && rkind == 2) {
        uint3 given = uint3(LARP_AT(src_args, src_at), LARP_AT(src_args, src_at + 1u), LARP_AT(src_args, src_at + 2u));
        orig = given;
        uint3 g = min(given, uint3(65535u, 65535u, 65535u));
        // In parts: one dimension, and not the garbage of an argument
        // nothing wrote.
        if (split && g.y <= 1u && g.z <= 1u && given.x <= SPLIT * 65535u) {
            g.x = given.x;
        }
        // x * y fits 32 bits; the whole count may not.
        if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else if (active) {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = uint3(LARP_AT(src_args, src_at), LARP_AT(src_args, src_at + 1u), LARP_AT(src_args, src_at + 2u));
        orig = g;
        // A record over the most a dispatch runs is a slot the title has
        // not filled (all ones): empty, and not counted as asked either.
        // As 65,535 groups, its meshlets would read through the garbage
        // beside it, past every buffer.
        if (g.x > 65535u) {
            g = uint3(0, 0, 0);
        }
        asked = g.x;
        g = uint3(g.x, min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128u;
        groups = g;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && rkind > 2 && asked != 0) {
        // Diagnostics, in the budget buffer's next words (below): the
        // largest group count a mesh record asked for, and the groups
        // asked in all.
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    // The group's own records: none for a group past a count buffer's
    // count (an execution may ask for thousands and count a few), which
    // touches the budget not at all, as its threads did not before.
    uint first = id.x - gi;
    uint n = eff_count > first ? min(64u, eff_count - first) : 0u;
    if (gi == 0 && n > 0) {
        // Pre-sum the group's cost once, breaking immediately with sticky
        // `BUDGET + 1u` on overflow so `BUDGET - total_cost` can never
        // underflow or wrap 32-bit unsigned arithmetic. When the whole group
        // fits, the CAS retries in O(1) and skips the per-record `fits[]`
        // pass; otherwise we fall back to the exact lane-order saturating walk.
        uint total_cost = 0;
        for (uint j = 0; j < n; j++) {
            uint c = costs[j];
            if (c > BUDGET - total_cost) {
                total_cost = BUDGET + 1u;
                break;
            }
            total_cost += c;
        }
        if (total_cost == 0) {
            group_all_fit = 1u;
        } else {
            uint before;
            InterlockedOr(LARP_AT(budget, 0), 0, before);
            bool all_fit = false;
            while (before < BUDGET) {
                uint next;
                if (total_cost <= BUDGET - before) {
                    next = before + total_cost;
                    all_fit = true;
                } else {
                    all_fit = false;
                    next = before;
                    for (uint j = 0; j < n; j++) {
                        uint c = costs[j];
                        if (c > 0 && next < BUDGET) {
                            next = (BUDGET - next <= c) ? BUDGET : (next + c);
                        }
                    }
                }
                if (next == before) break;
                uint prev;
                InterlockedCompareExchange(LARP_AT(budget, 0), before, next, prev);
                if (prev == before) break;
                before = prev;
            }
            if (all_fit && before < BUDGET) {
                group_all_fit = 1u;
            } else {
                uint at = before;
                for (uint k = 0; k < n; k++) {
                    uint c = costs[k];
                    uint fit = 1;
                    if (c > 0) {
                        fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                        at = (at >= BUDGET || BUDGET - at <= c) ? BUDGET : (at + c);
                    }
                    fits[k] = fit;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    bool over = active && group_all_fit == 0u && fits[gi] == 0u;
    if (active) {
        // Diagnostics, budget words 5 and 6: aggregate changed records in
        // group-shared memory instead of issuing per-thread global atomics,
        // reusing the cached original words instead of re-reading src_args.
        bool changed;
        if (rkind <= 1) {
            uint2 out2 = over ? uint2(0, 0) : draw_counts;
            changed = out2.x != orig.x || out2.y != orig.y;
        } else {
            uint3 out3 = over ? uint3(0, 0, 0) : groups;
            changed = out3.x != orig.x || out3.y != orig.y || out3.z != orig.z;
        }
        if (changed) {
            uint was;
            InterlockedAdd(changed_count, 1u, was);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0) {
        uint was;
        if (rkind > 2 && all_asked != 0) {
            InterlockedMax(LARP_AT(budget, 1), largest_asked, was);
            InterlockedAdd(LARP_AT(budget, 2), all_asked, was);
        }
        InterlockedAdd(LARP_AT(budget, 6), n, was);
        if (changed_count != 0) {
            InterlockedAdd(LARP_AT(budget, 5), changed_count, was);
        }
    }
    if (!active) {
        return;
    }
    if (rkind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        LARP_AT(dst_args, dst_at) = draw_counts.x;
        LARP_AT(dst_args, dst_at + 1u) = draw_counts.y;
        for (uint off = 2u; off < stride_words; off += 1u) {
            LARP_AT(dst_args, dst_at + off) = LARP_AT(src_args, src_at + off);
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        if (split) {
            for (uint part = 0; part < SPLIT; part++) {
                uint before = part * 65535u;
                uint x = groups.x > before ? min(groups.x - before, 65535u) : 0u;
                LARP_AT(dst_args, dst_at + part * 3u) = x;
                LARP_AT(dst_args, dst_at + part * 3u + 1u) = groups.y;
                LARP_AT(dst_args, dst_at + part * 3u + 2u) = groups.z;
            }
            return;
        }
        LARP_AT(dst_args, dst_at) = groups.x;
        LARP_AT(dst_args, dst_at + 1u) = groups.y;
        LARP_AT(dst_args, dst_at + 2u) = groups.z;
        for (uint off = 3u; off < stride_words; off += 1u) {
            LARP_AT(dst_args, dst_at + off) = LARP_AT(src_args, src_at + off);
        }
    }
}
