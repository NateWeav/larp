// The title's instance descriptions with their host structures (crate::rt, INSTANCES says how). Root signature:
// crate::rt's INSTANCES_ROOT: the constants, the root SRVs t0-t2, the root UAVs u0-u2.
#define MEMBERS LARP_MEMBER(uint, count) LARP_MEMBER(uint, entries) LARP_MEMBER(uint, bias) LARP_MEMBER(uint, unused)
#define ROOT \
    LARP_CONSTANTS(C, b0, MEMBERS) \
    LARP_VIEW(SRV_BYTES, src, t0) \
    LARP_VIEW(SRV_BYTES, table, t1) \
    LARP_VIEW(SRV_BYTES, copies, t2) \
    LARP_VIEW(UAV_BYTES, outb, u0) \
    LARP_VIEW(UAV_BYTES, misses, u1) \
    LARP_VIEW(UAV_BYTES, arrayb, u2)
LARP_ROOT(ROOT)
bool before(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= count) return;
    uint at = bias + 64u * i;
    uint4 d0 = src.Load4(at);
    uint4 d1 = src.Load4(at + 16u);
    uint4 d2 = src.Load4(at + 32u);
    uint4 d3 = src.Load4(at + 48u);
    // Of the flags byte only the four D3D12 instance flags: the title's can hold 0xC0.
    d3.y &= 0x0FFFFFFFu;
    uint2 blas = d3.zw;
    uint copy = 4294967295u;
    if (blas.x != 0u || blas.y != 0u) {
        uint lo = 0u;
        uint hi = entries;
        while (lo < hi) {
            uint mid = (lo + hi) / 2u;
            if (before(table.Load2(16u * mid), blas)) lo = mid + 1u; else hi = mid;
        }
        bool found = false;
        if (lo < entries) {
            uint2 k = table.Load2(16u * lo);
            found = k.x == blas.x && k.y == blas.y;
        }
        if (found) {
            d3.zw = table.Load2(16u * lo + 8u);
            copy = copies.Load(4u * lo);
        } else {
            d3.x &= 0x00FFFFFFu;
            d3.zw = uint2(0u, 0u);
            uint was;
            misses.InterlockedAdd(0, 1u, was);
        }
    }
    outb.Store4(64u * i, d0);
    outb.Store4(64u * i + 16u, d1);
    outb.Store4(64u * i + 32u, d2);
    outb.Store4(64u * i + 48u, d3);
    arrayb.Store(4u * i, copy);
}
