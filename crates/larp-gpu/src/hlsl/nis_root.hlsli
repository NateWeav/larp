// NVIDIA Image Scaling's resources in its sharpen-only mode (NIS_SCALER 0, no NV12), as nis/NIS_Main.hlsl declares
// them, through larp.hlsli for either host; nis/NIS_Main.hlsl skips its own (NIS_RESOURCES_DECLARED). The root
// signature is crate::sharpen's: NISConfig's 28 constants at b0, one table of t0 (the picture read) then u0 (the
// picture written), the static sampler s0.
#define NIS_RESOURCES_DECLARED 1
#define NIS_CONFIG \
    LARP_MEMBER(float, kDetectRatio) LARP_MEMBER(float, kDetectThres) LARP_MEMBER(float, kMinContrastRatio) \
    LARP_MEMBER(float, kRatioNorm) LARP_MEMBER(float, kContrastBoost) LARP_MEMBER(float, kEps) \
    LARP_MEMBER(float, kSharpStartY) LARP_MEMBER(float, kSharpScaleY) LARP_MEMBER(float, kSharpStrengthMin) \
    LARP_MEMBER(float, kSharpStrengthScale) LARP_MEMBER(float, kSharpLimitMin) LARP_MEMBER(float, kSharpLimitScale) \
    LARP_MEMBER(float, kScaleX) LARP_MEMBER(float, kScaleY) LARP_MEMBER(float, kDstNormX) \
    LARP_MEMBER(float, kDstNormY) LARP_MEMBER(float, kSrcNormX) LARP_MEMBER(float, kSrcNormY) \
    LARP_MEMBER(uint, kInputViewportOriginX) LARP_MEMBER(uint, kInputViewportOriginY) \
    LARP_MEMBER(uint, kInputViewportWidth) LARP_MEMBER(uint, kInputViewportHeight) \
    LARP_MEMBER(uint, kOutputViewportOriginX) LARP_MEMBER(uint, kOutputViewportOriginY) \
    LARP_MEMBER(uint, kOutputViewportWidth) LARP_MEMBER(uint, kOutputViewportHeight) LARP_MEMBER(float, reserved0) \
    LARP_MEMBER(float, reserved1)
#define NIS_VIEWS \
    LARP_ONE(views, Texture2D, in_texture, t0, 0, sampled_float4) \
    LARP_ONE(views, RWTexture2D<float4>, out_texture, u0, 1, storage_float4)
#define NIS_ROOT \
    LARP_CONSTANTS(cb, b0, NIS_CONFIG) \
    LARP_SAMPLER(samplerLinearClamp, s0, 0) \
    LARP_TABLE(views, NIS_VIEWS)
LARP_HEAP(Texture2D<float4>, sampled_float4, SAMPLED_IMAGE)
LARP_HEAP(RWTexture2D<float4>, storage_float4, STORAGE_IMAGE)
LARP_ROOT(NIS_ROOT)
