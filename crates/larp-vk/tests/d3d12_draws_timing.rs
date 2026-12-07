//! What a draw (and a dispatch) costs the CPU on ours and on real D3D12,
//! recording a few thousand of them with state changes between them,
//! validation off on both. Ignored by default; run with
//! `cargo test --release -p larp-vk --test d3d12_draws_timing -- --ignored --nocapture`.

mod d3d12_common;

use std::time::{Duration, Instant};

use d3d12_common::draws::*;
use d3d12_common::pipelines::{compute_pso, constants, hlsl, root_signature, spirv};
use d3d12_common::*;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory4,
};

const DRAWS: u32 = 4000;
const ROUNDS: usize = 7;
const SIZE: (u32, u32) = (64, 64);

/// Ours without validation, and real D3D12 on the same adapter without
/// its debug layer; then ours with the blend states static (each blend a
/// pipeline of its own, where the device lets them be dynamic), named.
fn devices() -> Vec<(Host, &'static str, ID3D12Device)> {
    let mut out = Vec::new();
    let ours = match larp_vk::d3d12::create_device(&larp_vk::d3d12::Options::default()) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipped on vulkan: {e:#}");
            return out;
        }
    };
    // SAFETY: a live device.
    let luid = unsafe { ours.GetAdapterLuid() };
    // SAFETY: plain object creation.
    let theirs = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| {
                f.EnumAdapterByLuid::<windows::Win32::Graphics::Dxgi::IDXGIAdapter1>(luid)
            })
            .ok()
            .and_then(|a| {
                let mut d: Option<ID3D12Device> = None;
                D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_12_0, &mut d)
                    .ok()
                    .and(d)
            })
    };
    match theirs {
        Some(d) => out.push((Host::D3d12, "D3D12", d)),
        None => eprintln!("skipped on d3d12"),
    }
    out.push((Host::Vulkan, "Vulkan", ours));
    let options = larp_vk::d3d12::Options::default();
    let mut engine = larp_vk::pipeline::EngineOptions::default();
    let caps = larp_vk::Instance::new(false)
        .and_then(|i| i.default_adapter())
        .map(|a| a.caps);
    if let Ok(caps) = caps {
        let mut dynamics = larp_vk::pipeline::Dynamics::of(&caps);
        if dynamics.blend_enable || dynamics.blend_equation || dynamics.write_mask {
            dynamics.blend_enable = false;
            dynamics.blend_equation = false;
            dynamics.write_mask = false;
            engine.dynamics = Some(dynamics);
            if let Ok(d) = larp_vk::d3d12::create_device_with(&options, &engine) {
                out.push((Host::Vulkan, "Vulkan, static blend", d));
            }
        }
    }
    out
}

/// The best time of [`ROUNDS`] to record [`DRAWS`] draws, each after
/// what `change` sets for draw `i`.
fn record(
    device: &ID3D12Device,
    rs: &ID3D12RootSignature,
    psos: &[ID3D12PipelineState; 2],
    vbs: &[D3D12_VERTEX_BUFFER_VIEW; 2],
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    change: impl Fn(&ID3D12GraphicsCommandList, u32),
) -> Duration {
    let mut best = Duration::MAX;
    let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let f = fence(device, 0);
    for round in 0..ROUNDS {
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        unsafe {
            list.SetGraphicsRootSignature(rs);
            list.SetPipelineState(&psos[0]);
            whole(&list, SIZE);
            ia(&list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &vbs[0]);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.DrawInstanced(3, 1, 0, 0);
            let began = Instant::now();
            for i in 0..DRAWS {
                change(&list, i);
                list.DrawInstanced(3, 1, 0, 0);
            }
            best = best.min(began.elapsed());
        }
        submit(&q, &list, &f, round as u64 + 1);
        wait(&f, round as u64 + 1);
    }
    best
}

/// A compute shader that reads two root constants and does nothing.
fn idle_cs(host: Host) -> Vec<u8> {
    match host {
        Host::D3d12 => hlsl(
            "cbuffer C : register(b0) { uint k; uint b; };
            [numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {}",
            "cs_5_1",
        ),
        Host::Vulkan => spirv(
            "OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main \"main\"
OpExecutionMode %main LocalSize 64 1 1
OpModuleProcessed \"larp.block 8 0\"
%void = OpTypeVoid
%fn = OpTypeFunction %void
%main = OpFunction %void None %fn
%entry = OpLabel
OpReturn
OpFunctionEnd
",
        ),
    }
}

/// The best time of [`ROUNDS`] to record [`DRAWS`] dispatches of one
/// group, each after what `change` sets for dispatch `i`.
fn dispatches(
    device: &ID3D12Device,
    rs: &ID3D12RootSignature,
    pso: &ID3D12PipelineState,
    change: impl Fn(&ID3D12GraphicsCommandList, u32),
) -> Duration {
    let mut best = Duration::MAX;
    let q = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let f = fence(device, 0);
    for round in 0..ROUNDS {
        let (_alloc, list) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        unsafe {
            list.SetComputeRootSignature(rs);
            list.SetPipelineState(pso);
            list.SetComputeRoot32BitConstants(0, 2, [0u32, 0].as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            let began = Instant::now();
            for i in 0..DRAWS {
                change(&list, i);
                list.Dispatch(1, 1, 1);
            }
            best = best.min(began.elapsed());
        }
        submit(&q, &list, &f, round as u64 + 1);
        wait(&f, round as u64 + 1);
    }
    best
}

#[test]
#[ignore = "a measurement; run in release with --ignored --nocapture"]
fn the_cpu_cost_of_a_draw_with_and_without_state_changes() {
    let (vs, ps) = (colored_vs(), colored_ps());
    for (host, name, device) in devices() {
        let rs = ia_root(&device);
        let base = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        };
        let mut blended = base.clone();
        blended.blend.RenderTarget[0].BlendEnable = true.into();
        blended.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_BLEND_FACTOR;
        blended.blend.RenderTarget[0].DestBlend = D3D12_BLEND_INV_BLEND_FACTOR;
        let psos = [
            base.make(&device, host, &rs).expect("a pipeline"),
            blended.make(&device, host, &rs).expect("a pipeline"),
        ];
        let t = render_target(&device, DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, 1);
        let views = rtvs(&device, &[&t]);
        let (_a, va) = vertices(
            &device,
            &[
                v(-1.0, 1.0, 0.5, [1.0, 0.0, 0.0, 1.0]),
                v(1.0, 1.0, 0.5, [1.0, 0.0, 0.0, 1.0]),
                v(-1.0, -1.0, 0.5, [1.0, 0.0, 0.0, 1.0]),
            ],
        );
        let (_b, vb) = vertices(
            &device,
            &[
                v(1.0, 1.0, 0.5, [0.0, 1.0, 0.0, 1.0]),
                v(1.0, -1.0, 0.5, [0.0, 1.0, 0.0, 1.0]),
                v(-1.0, -1.0, 0.5, [0.0, 1.0, 0.0, 1.0]),
            ],
        );
        let vbs = [va, vb];
        let rtv = views.handles[0];
        let same = record(&device, &rs, &psos, &vbs, rtv, |_, _| {});
        // SAFETY (each closure): a live list in the state set above.
        let dynamic = record(&device, &rs, &psos, &vbs, rtv, |l, i| unsafe {
            l.OMSetBlendFactor(Some(&[i as f32 / DRAWS as f32, 0.5, 0.5, 1.0]));
            l.OMSetStencilRef(i & 0xff);
            l.IASetVertexBuffers(0, Some(&[vbs[(i & 1) as usize]]));
            let x = (i % 8) as f32;
            l.RSSetViewports(&[viewport(x, 0.0, 56.0, 64.0)]);
        });
        let pipelines = record(&device, &rs, &psos, &vbs, rtv, |l, i| unsafe {
            l.SetPipelineState(&psos[(i & 1) as usize]);
            l.OMSetBlendFactor(Some(&[i as f32 / DRAWS as f32, 0.5, 0.5, 1.0]));
            l.IASetVertexBuffers(0, Some(&[vbs[(i & 1) as usize]]));
        });
        let crs = root_signature(
            &device,
            &[constants(0, 0, 2)],
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let cpso = compute_pso(&device, &crs, &idle_cs(host), &[]).expect("a compute pipeline");
        let idle = dispatches(&device, &crs, &cpso, |_, _| {});
        // SAFETY: a live list in the state set above.
        let set = dispatches(&device, &crs, &cpso, |l, i| unsafe {
            l.SetComputeRoot32BitConstant(0, i, 0);
        });
        let per = |d: Duration| d.as_nanos() as f64 / f64::from(DRAWS);
        eprintln!(
            "{name}: per dispatch, nothing changed {:.0} ns; a root constant changed {:.0} ns",
            per(idle),
            per(set)
        );
        eprintln!(
            "{name}: per draw, nothing changed {:.0} ns; blend factor, stencil reference, \
             vertex buffer and viewport changed {:.0} ns; pipeline, blend factor and vertex \
             buffer changed {:.0} ns",
            per(same),
            per(dynamic),
            per(pipelines)
        );
    }
}
