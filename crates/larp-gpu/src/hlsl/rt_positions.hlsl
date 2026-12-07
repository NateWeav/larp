// The console's quantised vertex format 16 as R32G32B32_FLOAT (crate::rt, POSITIONS says how). Root signature:
// crate::rt's DECODE_ROOT.
#define MEMBERS LARP_MEMBER(uint, vertices) LARP_MEMBER(uint, stride) LARP_MEMBER(uint, bias) LARP_MEMBER(uint, unused)
#define ROOT \
    LARP_CONSTANTS(C, b0, MEMBERS) \
    LARP_VIEW(SRV_BYTES, vb, t0) \
    LARP_VIEW(UAV_BYTES, outb, u0)
LARP_ROOT(ROOT)
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint v = id.x;
    if (v >= vertices) return;
    uint4 head = vb.Load4(bias);
    float3 offset = asfloat(head.xyz);
    float3 scale = asfloat(vb.Load3(bias + 16u));
    uint2 d = vb.Load2(bias + 32u + stride * v);
    float3 q = float3(float(d.x >> 8), float(((d.y & 0xFFFFu) << 8) | (d.x & 0xFFu)), float(d.y >> 16));
    float3 p = q * scale + offset;
    float3 o = head.w == 0u ? p.zyx : (head.w == 1u ? p.yzx : p);
    outb.Store3(12u * v, asuint(o));
}
