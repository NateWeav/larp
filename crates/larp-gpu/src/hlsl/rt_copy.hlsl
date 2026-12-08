// A range of the pool copied to another (crate::rt, COPY says how). Root signature: crate::rt's COPY_ROOT.
//
// The pool is a structured buffer of words (as in the clamp and host.rs's passes), not a raw buffer: Wine's builtin
// d3dcompiler_47 (vkd3d-shader) does not implement `Load4` on `RWByteAddressBuffer`, which would fail the compile and
// leave the host without ray tracing on Linux/Proton unless Microsoft's d3dcompiler_47.dll is installed.
#define MEMBERS LARP_MEMBER(uint, source) LARP_MEMBER(uint, dest) LARP_MEMBER(uint, quads) LARP_MEMBER(uint, threads)
#define ROOT     LARP_CONSTANTS(C, b0, MEMBERS)     LARP_VIEW(UAV_WORDS, pool, u0)
LARP_ROOT(ROOT)
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint s = source >> 2;
    uint d = dest >> 2;
    for (uint q = id.x; q < quads; q += threads) {
        uint off = 4u * q;
        LARP_AT(pool, d + off) = LARP_AT(pool, s + off);
        LARP_AT(pool, d + off + 1u) = LARP_AT(pool, s + off + 1u);
        LARP_AT(pool, d + off + 2u) = LARP_AT(pool, s + off + 2u);
        LARP_AT(pool, d + off + 3u) = LARP_AT(pool, s + off + 3u);
    }
}
