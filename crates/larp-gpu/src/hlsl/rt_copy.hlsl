// A range of the pool copied to another (crate::rt, COPY says how). Root signature: crate::rt's COPY_ROOT.
#define MEMBERS LARP_MEMBER(uint, source) LARP_MEMBER(uint, dest) LARP_MEMBER(uint, quads) LARP_MEMBER(uint, threads)
#define ROOT \
    LARP_CONSTANTS(C, b0, MEMBERS) \
    LARP_VIEW(UAV_BYTES, pool, u0)
LARP_ROOT(ROOT)
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    for (uint q = id.x; q < quads; q += threads) {
        pool.Store4(dest + 16u * q, pool.Load4(source + 16u * q));
    }
}
