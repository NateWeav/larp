// The pass that draws the twin of a depth plane into the plane (crate::host, PLANE_CORNERS says why): one triangle
// over the target, its pixel shader writing the twin's texel as the depth. STEPS: a twin of 16-bit steps, else of
// floats. Root signature (crate::host, PlanePass::make): one table of t0, seen by the pixel stage.
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
#if STEPS
#define VIEWS LARP_ONE(views, Texture2DArray<uint>, twin, t0, 0, sampled_array_uint)
LARP_HEAP(Texture2DArray<uint>, sampled_array_uint, SAMPLED_IMAGE)
#else
#define VIEWS LARP_ONE(views, Texture2DArray<float>, twin, t0, 0, sampled_array_float)
LARP_HEAP(Texture2DArray<float>, sampled_array_float, SAMPLED_IMAGE)
#endif
#define ROOT LARP_TABLE(views, VIEWS)
LARP_ROOT(ROOT)
#if STEPS
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
#else
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
#endif
