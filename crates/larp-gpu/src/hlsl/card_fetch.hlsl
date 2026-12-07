// The fetch inside a flight (crate::host, CARD_FETCH says what it does). Root signature:
// crate::host::card_fetch_root_signature.
#define SLOT 65552u
#define NONE 0xffffffffu
#define SPAN \
    LARP_MEMBER(uint, first)  /* the first piece */ \
    LARP_MEMBER(uint, skew)   /* where the copy starts in its piece 0 */ \
    LARP_MEMBER(uint, size)   /* the copy's buffer, in bytes (a multiple of 64 KiB) */ \
    LARP_MEMBER(uint, pieces) \
    LARP_MEMBER(uint, out_at) /* the first piece's dword in `differs`, in bytes */ \
    LARP_MEMBER(uint, landed) /* every ticket below it is landed */ \
    LARP_MEMBER(uint, slots)  /* slots of `fetched` */ \
    LARP_MEMBER(uint, groups) /* groups dispatched */
#define ROOT \
    LARP_CONSTANTS(Span, b0, SPAN) \
    LARP_VIEW(SRV_WORDS, now, t0) \
    LARP_VIEW(UAV_WORDS, differs, u0) \
    LARP_VIEW(UAV_WORDS, table, u1) \
    LARP_VIEW(UAV_WORDS, fetched, u2)
LARP_ROOT(ROOT)
groupshared uint ticket;
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    [loop]
    for (uint i = group.x; i < pieces; i += groups) {
        if (t == 0u) {
            uint entry = NONE;
            if (LARP_AT(differs, (out_at / 4u) + i) != 0u) {
                uint k;
                InterlockedAdd(LARP_AT(table, 0), 1u, k);
                entry = k;
            }
            LARP_AT(table, 1u + (out_at / 4u) + i) = entry;
            ticket = entry;
        }
        GroupMemoryBarrierWithGroupSync();
        uint k = ticket;
        GroupMemoryBarrierWithGroupSync();
        if (k != NONE && (k - landed) < slots) {
            uint piece = first + i;
            uint lo = piece * 65536u;
            lo = lo > skew ? lo - skew : 0u;
            uint hi = min((piece + 1u) * 65536u - skew, size);
            lo = lo & ~15u;
            hi = (hi + 15u) & ~15u;
            uint into = (k % slots) * (SLOT / 4u);
            [loop]
            for (uint at = lo + t * 16u; at < hi; at += 1024u) {
                uint w = at / 4u;
                uint d = into + (at - lo) / 4u;
                LARP_AT(fetched, d) = LARP_AT(now, w);
                LARP_AT(fetched, d + 1u) = LARP_AT(now, w + 1u);
                LARP_AT(fetched, d + 2u) = LARP_AT(now, w + 2u);
                LARP_AT(fetched, d + 3u) = LARP_AT(now, w + 3u);
            }
        }
    }
}
