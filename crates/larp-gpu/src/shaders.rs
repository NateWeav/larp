//! The layer's own shaders: the passes larp-gpu adds to the title's work, for either host.
//!
//! The title's shaders are translated (`larp-shader`); these are ours, written in HLSL, and bound by register through
//! small root signatures of our own. The D3D12 host compiles each at run time with `D3DCompile` (FXC, shader model
//! 5.1) into DXBC, as it always has. The Vulkan host (`larp-vk`, D3D12 on Vulkan) takes SPIR-V laid out as
//! `larp-bind` says, which `build.rs` compiles from the same source with DXC when larp-gpu is built and embeds here;
//! [`crate::host::on_vulkan`] says which a pipeline is made from ([`code`]).
//!
//! # One source, two hosts
//!
//! Each pass's source begins with `hlsl/larp.hlsli`, which hides how the two hosts reach a resource. A pass names its
//! root signature once, as a list of its parameters in their order (`LARP_ROOT`): on D3D12 that expands to the very
//! declarations the pass had (`cbuffer Span : register(b0) { ... };`, `StructuredBuffer<uint> now : register(t0);`),
//! so FXC's bytes are what they were; on Vulkan to a block of push constants at the stage's offset holding the root
//! arguments where `larp_bind::block` puts them (root constants as they are, a root view as the buffer's device
//! address, read and written through `vk::RawBufferLoad`/`Store` and `vk::BufferPointer`, a table as the heap index of
//! its first descriptor), globals of the names the code reads taken from it, the view heap as arrays without a size,
//! one a descriptor type, at the heap's binding in the set of their kind, and the stage's immediate samplers in its
//! set. Where an access differs it is a macro (`LARP_AT` for a word of a structured buffer in a root view,
//! `LARP_INDEX` for a descriptor of an array in a table). Depth range, Y direction and winding are D3D12's on both
//! (the Vulkan host flips the viewport), so no shader says anything of them.
//!
//! DXC is given (`build.rs` says why for each): `-spirv -T <cs|vs|ps>_6_6 -E <entry> -fspv-entrypoint-name=main
//! -fspv-target-env=vulkan1.3 -HV 2021 -fspv-use-unknown-image-format`, `-fvk-use-dx-position-w` for pixel shaders,
//! and the layout's numbers from `larp-bind` as `-D` definitions. Its modules are checked by `spirv-val --target-env
//! vulkan1.3`, their blocks against `larp_bind::block` and D3D12's packing of the root constants, and carry the
//! `larp_bind::Notes` (the block's size, the immediate samplers) the host checks a module by.
//!
//! # The passes
//!
//! | key | stage | root signature (its order) | made in | recorded in |
//! |---|---|---|---|---|
//! | `card_compare` | compute | 6 constants b0, SRV t0, UAV u0, UAV u1 | [`crate::host::card_compare_pipeline`] | `Host::card_before` (host.rs) |
//! | `card_fetch` | compute | 8 constants b0, SRV t0, UAV u0, u1, u2 | [`crate::host::card_fetch_pipeline`] | `Host::card_before` (host.rs) |
//! | `clamp` | compute | 6 constants b0, SRV t0, t1, UAV u0, u1 | [`crate::indirect::make_with`] | `indirect::record_check`, `record_passes` |
//! | `rt_decode`, `rt_positions` | compute | 5 / 4 constants b0, SRV t0, UAV u0 | [`crate::rt`]'s `pass` | `rt.rs` |
//! | `rt_instances` | compute | 4 constants b0, SRV t0-t2, UAV u0-u2 | [`crate::rt`]'s `pass` | `rt.rs` |
//! | `rt_triangles` | compute | 16 constants b0, SRV t0-t2, UAV u0 | [`crate::rt`]'s `pass` | `rt.rs` |
//! | `rt_copy` | compute | 4 constants b0, UAV u0 | [`crate::rt`]'s `pass` | `rt.rs` |
//! | `mvfg_pass0`-`7` | compute | 16 constants b0, table (t0-t5, u0-u9), sampler s0 | [`crate::mvfg::pipelines`] | `mvfg::Context::generate`, `mvfg::interface` |
//! | `nis_sdr`, `nis_hdr` | compute | 28 constants b0, table (t0, u0), sampler s0 | [`crate::sharpen::pipeline`] | `sharpen::record` |
//! | `depth_plane_vs`, `depth_plane_steps_ps`, `depth_plane_floats_ps` | vertex, pixel | table (t0), pixel | [`crate::host::plane_pipeline`] | `host::record_plane_pass` |
//! | `planes_vs`, `planes_ps` | vertex, pixel | table (t0), 4 constants b0, sampler s0, pixel | [`crate::planes::pipeline`] | `planes::record` |
//! | `overlay_vs`, `overlay_ps` | vertex, pixel | 8 constants b0, SRV t0, all (inside the DXBC) | [`crate::overlay::blend::make`] | `overlay`'s `blend::draw` |

use std::borrow::Cow;

/// What this build has of the SPIR-V passes (`build.rs`).
#[allow(dead_code)]
pub(crate) enum Built {
    /// All of them, by the compiler named.
    Yes(&'static str),
    /// None: no DXC was found, where it was looked for.
    NoCompiler(&'static str),
    /// None: DXC failed, how.
    Failed(&'static str),
}

include!(concat!(env!("OUT_DIR"), "/own_spirv.rs"));

/// The SPIR-V module of the pass `name` (a key of the table above), as built in; an error naming it, and why this
/// build has no SPIR-V passes, where it has none.
pub(crate) fn spirv(name: &str) -> windows::core::Result<&'static [u8]> {
    spirv_detail(name)
        .map_err(|why| windows::core::Error::new(windows::Win32::Foundation::E_NOTIMPL, why))
}

fn spirv_detail(name: &str) -> Result<&'static [u8], String> {
    if let Some((_, module)) = MODULES.iter().find(|(n, _)| *n == name) {
        return Ok(module);
    }
    let why = match BUILT {
        Built::Yes(_) => "it has the others, but not this one".to_owned(),
        Built::NoCompiler(why) => format!("it was built without them ({why})"),
        Built::Failed(why) => format!("it was built without them ({why})"),
    };
    Err(format!(
        "the pass `{name}` has no SPIR-V for the Vulkan host in this build: {why}"
    ))
}

/// A pass's code for the host it is made on: on the Vulkan host (`vulkan`) the module `name` built in, else the DXBC
/// `dxbc` compiles (the D3D12 host, as before).
pub(crate) fn code(
    vulkan: bool,
    name: &str,
    dxbc: impl FnOnce() -> windows::core::Result<Vec<u8>>,
) -> windows::core::Result<Cow<'static, [u8]>> {
    if vulkan {
        spirv(name).map(Cow::Borrowed)
    } else {
        dxbc().map(Cow::Owned)
    }
}

/// The bytes of a blob `D3DCompile` gave.
pub(crate) fn blob_bytes(blob: &windows::Win32::Graphics::Direct3D::ID3DBlob) -> Vec<u8> {
    // SAFETY: the blob owns its bytes until it is released, after this call.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
            .to_vec()
    }
}

// (Its harness, `tests::d3d12_common`, is the FidelityFX tests' too:
// `crate::ffx::tests`.)
#[cfg(test)]
pub(crate) mod tests;
