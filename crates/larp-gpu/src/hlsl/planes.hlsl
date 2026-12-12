// The display planes drawn into the window's back buffer (crate::planes). Root signature (crate::planes, Pass::new):
// one table of t0, then 4 constants at b0, and the static sampler s0, all seen by the pixel stage.
#define VIEWS LARP_ONE(views, Texture2D<float4>, plane, t0, 0, sampled_float4)
#define PARAMS \
    LARP_MEMBER(float, exposure_mul) LARP_MEMBER(float, paper_white_nits) LARP_MEMBER(uint, flags) LARP_MEMBER(float, bar_u_scale)
#define ROOT \
    LARP_TABLE(views, VIEWS) \
    LARP_SAMPLER(stretch, s0, 0) \
    LARP_CONSTANTS(Params, b0, PARAMS)
LARP_HEAP(Texture2D<float4>, sampled_float4, SAMPLED_IMAGE)
LARP_ROOT(ROOT)
struct Corner {
    float4 at : SV_Position;
    // The location of its signature register (larp-bind): v1/o1, after the position.
    LARP_LOCATION(1) float2 uv : TEXCOORD0;
};
Corner corner(uint i : SV_VertexID) {
    Corner c;
    c.uv = float2(float(i & 1), float(i >> 1)) * 2.0;
    c.at = float4(c.uv.x * 2.0 - 1.0, 1.0 - c.uv.y * 2.0, 0.0, 1.0);
    return c;
}
float3 pq_to_linear(float3 pq) {
    float3 p = pow(max(pq, 0.0), 1.0 / 78.84375);
    float3 num = max(p - 0.8359375, 0.0);
    float3 den = max(18.8515625 - 18.6875 * p, 1e-6);
    return pow(num / den, 1.0 / 0.1593017578125) * 10000.0;
}
float3 linear_to_pq(float3 nits) {
    float3 y = saturate(nits / 10000.0);
    float3 p = pow(y, 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
}
float4 texel(Corner c) : SV_Target {
    // bar_u_scale != 0: a 16:9 interface plane over a native output of
    // another aspect, drawn over the whole width. The plane's 16:9 area is
    // the middle: on a taller output (16:10) its sides are cropped; on a
    // wider one (21:9, 32:9), past it only the rows that are opaque black at
    // both of the plane's edges (a cinematic's bars) go on, so the bars span
    // the output (issue #1266). A row black at one edge only is left out, so
    // a dark texel at one edge cannot paint a line across that side.
    float2 uv = c.uv;
    if (bar_u_scale != 0.0) {
        uv.x = (uv.x - 0.5) * bar_u_scale + 0.5;
    }
    float4 col = plane.Sample(stretch, saturate(uv));
    if (uv.x < 0.0 || uv.x > 1.0) {
        float4 l = plane.SampleLevel(stretch, float2(0.0, uv.y), 0);
        float4 r = plane.SampleLevel(stretch, float2(1.0, uv.y), 0);
        float a = min(l.a, r.a);
        float m = max(max(l.r, max(l.g, l.b)), max(r.r, max(r.g, r.b)));
        if (a < 0.90 || m > 0.03) {
            discard;
        }
        col = float4(0.0, 0.0, 0.0, a);
    }
    // flags & 2: SDR UI plane over HDR10 PQ back buffer
    if ((flags & 2u) != 0u) {
        float3 lin709 = pow(saturate(col.rgb), 2.2);
        float3 lin2020 = float3(
            0.6274039 * lin709.r + 0.3292830 * lin709.g + 0.0433131 * lin709.b,
            0.0690973 * lin709.r + 0.9195404 * lin709.g + 0.0113623 * lin709.b,
            0.0163914 * lin709.r + 0.0880133 * lin709.g + 0.8955953 * lin709.b
        );
        col.rgb = linear_to_pq(lin2020 * paper_white_nits);
        return col;
    }
    if (exposure_mul != 1.0) {
        if ((flags & 1u) != 0u) {
            col.rgb = linear_to_pq(pq_to_linear(col.rgb) * exposure_mul);
        } else {
            float3 lin = pow(max(col.rgb, 0.0), 2.2) * exposure_mul;
            col.rgb = pow(saturate(lin), 1.0 / 2.2);
        }
    }
    return col;
}
