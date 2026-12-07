// The compare of a declared range of a copy in the card's memory with its bytes from before (crate::host,
// CARD_COMPARE_WIDE says what it computes). Root signature: crate::host::card_compare_root_signature.
#define SPAN \
    LARP_MEMBER(uint, first) LARP_MEMBER(uint, skew) LARP_MEMBER(uint, size) LARP_MEMBER(uint, pieces) \
    LARP_MEMBER(uint, out_at) LARP_MEMBER(uint, compare)
#define ROOT \
    LARP_CONSTANTS(Span, b0, SPAN) \
    LARP_VIEW(SRV_WORDS, now, t0) \
    LARP_VIEW(UAV_WORDS, hashes, u0) \
    LARP_VIEW(UAV_WORDS, differs, u1)
LARP_ROOT(ROOT)
groupshared uint4 part[64];
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint piece = first + group.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) ^ ((t + 1u) * 0x9E3779B1u);
    [loop]
    for (uint at = lo + t * 16u; at < hi; at += 1024u) {
        uint w = at / 4u;
        uint4 v = uint4(LARP_AT(now, w), LARP_AT(now, w + 1u), LARP_AT(now, w + 2u), LARP_AT(now, w + 3u));
        h = (h ^ v) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    // Two rounds in which every word goes into every other.
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h += h.yzwx;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h += h.zwxy;
    h ^= h >> 16;
    part[t] = h;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0u || group.x >= pieces) return;
    uint4 all = uint4(0u, 0u, 0u, 0u);
    [loop]
    for (uint i = 0u; i < 64u; i++) {
        all += part[i];
    }
    uint hw = piece * 4u;
    if (compare != 0u) {
        uint4 old = uint4(LARP_AT(hashes, hw), LARP_AT(hashes, hw + 1u), LARP_AT(hashes, hw + 2u), LARP_AT(hashes, hw + 3u));
        LARP_AT(differs, (out_at / 4u) + group.x) = any(all != old) ? 1u : 0u;
        if (compare == 2u) {
            LARP_AT(hashes, hw) = all.x;
            LARP_AT(hashes, hw + 1u) = all.y;
            LARP_AT(hashes, hw + 2u) = all.z;
            LARP_AT(hashes, hw + 3u) = all.w;
        }
    } else {
        LARP_AT(hashes, hw) = all.x;
        LARP_AT(hashes, hw + 1u) = all.y;
        LARP_AT(hashes, hw + 2u) = all.z;
        LARP_AT(hashes, hw + 3u) = all.w;
    }
}
