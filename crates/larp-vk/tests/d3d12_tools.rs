//! The tools for narrowing a lost device, without losing one: the
//! breadcrumbs' `each` level, whose `done` follows every command
//! ([`larp_vk::d3d12::crumbs::Level::Each`]), and `LARP_VK_ISOLATE`'s
//! barriers around the draws and dispatches of the shaders it names.
//! Ours alone: D3D12 has neither.

mod d3d12_common;

use d3d12_common::pipelines::{
    address, compute_pso, output, root_signature, root_view, spirv, upload,
};
use d3d12_common::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::Interface;

/// Spins while the dword at the root view's address is 0, at most
/// 2^19 reads (each read made again: volatile), one thread.
fn spin_spirv() -> Vec<u8> {
    spirv(
        "OpCapability Shader
OpCapability PhysicalStorageBufferAddresses
OpMemoryModel PhysicalStorageBuffer64 GLSL450
OpEntryPoint GLCompute %main \"main\" %pc
OpExecutionMode %main LocalSize 1 1 1
OpModuleProcessed \"larp.block 8 0\"
OpDecorate %arr ArrayStride 4
OpDecorate %Buf Block
OpMemberDecorate %Buf 0 Offset 0
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%arr = OpTypeRuntimeArray %uint
%Buf = OpTypeStruct %arr
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%limit = OpConstant %uint 524288
%pBuf = OpTypePointer PhysicalStorageBuffer %Buf
%pElem = OpTypePointer PhysicalStorageBuffer %uint
%Push = OpTypeStruct %pBuf
%pPush = OpTypePointer PushConstant %Push
%pPushB = OpTypePointer PushConstant %pBuf
%pc = OpVariable %pPush PushConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%pflag = OpAccessChain %pPushB %pc %c0
%flags = OpLoad %pBuf %pflag
%pf = OpAccessChain %pElem %flags %c0 %c0
OpBranch %header
%header = OpLabel
%i = OpPhi %uint %c0 %entry %next %continue
OpLoopMerge %merge %continue None
OpBranch %body
%body = OpLabel
%f = OpLoad %uint %pf VolatileAligned 4
%unset = OpIEqual %bool %f %c0
%more = OpULessThan %bool %i %limit
%go = OpLogicalAnd %bool %unset %more
OpBranchConditional %go %continue %merge
%continue = OpLabel
%next = OpIAdd %uint %i %c1
OpBranch %header
%merge = OpLabel
OpReturn
OpFunctionEnd
",
    )
}

/// What the breadcrumbs say of a list whose first dispatch returns at
/// once and whose second spins until the CPU lets it go, read while the
/// second spins, on a device whose breadcrumbs keep `level`; `None` where
/// the device has none.
fn while_the_second_spins(level: larp_vk::d3d12::crumbs::Level) -> Option<String> {
    let options = larp_vk::d3d12::Options {
        breadcrumbs: level,
        ..Default::default()
    };
    let device = match larp_vk::d3d12::create_device(&options) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipped on vulkan: {e:#}");
            return None;
        }
    };
    let vk = larp_vk::vendor::vulkan_device(&device).expect("ours");
    if !vk.caps().buffer_marker {
        eprintln!("skipped: no VK_AMD_buffer_marker");
        return None;
    }
    let rs = root_signature(
        &device,
        &[root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 0)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    );
    let pso = compute_pso(&device, &rs, &spin_spirv(), &[]).expect("a pipeline");
    let set = upload(&device, &[1]);
    let unset = upload(&device, &[0]);
    let (_allocator, list) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    // SAFETY: a live list and objects of its device.
    unsafe {
        list.SetName(&windows_core::HSTRING::from("spins"))
            .expect("named");
        list.SetComputeRootSignature(&rs);
        list.SetPipelineState(&pso);
        list.SetComputeRootShaderResourceView(0, address(&set));
        list.Dispatch(1, 1, 1);
        list.SetComputeRootShaderResourceView(0, address(&unset));
        list.Dispatch(1, 1, 1);
    }
    let q = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let f = fence(&device, 0);
    submit(&q, &list, &f, 1);
    // Until the second has started (or long enough that it has).
    let start = std::time::Instant::now();
    let mut said = String::new();
    while start.elapsed() < std::time::Duration::from_millis(500) {
        said = larp_vk::d3d12::crumbs::crumbs_now(&device).unwrap_or_default();
        if said.contains("started up to #2") {
            break;
        }
        std::thread::yield_now();
    }
    write(&unset, 0, &1u32.to_le_bytes());
    wait(&f, 1);
    Some(said)
}

/// At `each`, a command's `done` is written as it finishes: while the
/// second of two dispatches with no barrier between them runs, the first
/// is said done. At `args`, `done` follows barriers alone, and both are
/// said in flight. (If the second ends before it is read, both levels say
/// nothing: the test then says so and checks nothing.)
#[test]
fn at_each_the_command_before_the_one_running_is_said_done_without_a_barrier() {
    use larp_vk::d3d12::crumbs::Level;
    let _serial = serial();
    let Some(each) = while_the_second_spins(Level::Each) else {
        return;
    };
    let Some(args) = while_the_second_spins(Level::Arguments) else {
        return;
    };
    eprintln!("each: {each}\nargs: {args}");
    if !each.contains("started up to #2") || !args.contains("started up to #2") {
        return eprintln!("the second dispatch was not seen running: nothing checked");
    }
    assert!(
        each.contains("2 commands, started up to #2, done up to #1"),
        "{each}"
    );
    assert!(each.contains("#1 done"), "{each}");
    assert!(
        args.contains("2 commands, started up to #2, done up to #0"),
        "{args}"
    );
}

/// `dst[i] = i` for 64 threads, at the root view's address.
fn iota_spirv() -> Vec<u8> {
    spirv(
        "OpCapability Shader
OpCapability PhysicalStorageBufferAddresses
OpMemoryModel PhysicalStorageBuffer64 GLSL450
OpEntryPoint GLCompute %main \"main\" %gid %pc
OpExecutionMode %main LocalSize 64 1 1
OpModuleProcessed \"larp.block 8 0\"
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %arr ArrayStride 4
OpDecorate %Buf Block
OpMemberDecorate %Buf 0 Offset 0
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%v3uint = OpTypeVector %uint 3
%arr = OpTypeRuntimeArray %uint
%Buf = OpTypeStruct %arr
%pIn = OpTypePointer Input %v3uint
%gid = OpVariable %pIn Input
%c0 = OpConstant %uint 0
%pBuf = OpTypePointer PhysicalStorageBuffer %Buf
%pElem = OpTypePointer PhysicalStorageBuffer %uint
%Push = OpTypeStruct %pBuf
%pPush = OpTypePointer PushConstant %Push
%pPushB = OpTypePointer PushConstant %pBuf
%pc = OpVariable %pPush PushConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%id3 = OpLoad %v3uint %gid
%i = OpCompositeExtract %uint %id3 0
%pdst = OpAccessChain %pPushB %pc %c0
%dst = OpLoad %pBuf %pdst
%pout = OpAccessChain %pElem %dst %c0 %i
OpStore %pout %i Aligned 4
OpReturn
OpFunctionEnd
",
    )
}

/// `LARP_VK_ISOLATE`'s hashes (set here as the variable sets them when
/// the device is made): the dispatches of the pipeline state named by
/// one, in any case, are recorded between full barriers, the others are
/// not, and every dispatch still writes what it writes; with none set,
/// none is.
#[test]
fn dispatches_of_the_shaders_isolate_names_are_counted_and_still_compute() {
    on_vulkan_alone(|device| {
        let rs = root_signature(
            &device,
            &[root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0)],
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let code = iota_spirv();
        let named = |name: &str| {
            let pso = compute_pso(&device, &rs, &code, &[]).expect("a pipeline");
            // SAFETY: a live object.
            unsafe { pso.SetName(&windows_core::HSTRING::from(name)) }.expect("named");
            pso
        };
        let hit = named("cs 0123456789ABCDEF ps 0000000000000000");
        let miss = named("cs fedcba9876543210");
        let run = |isolate: &str| {
            assert!(larp_vk::d3d12::crumbs::set_isolate(&device, isolate));
            let before = larp_vk::d3d12::crumbs::isolated_commands(&device).expect("ours");
            let outs: Vec<ID3D12Resource> = (0..3).map(|_| output(&device, 64)).collect();
            let (_allocator, list) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            // SAFETY: a live list and objects of its device.
            unsafe {
                list.SetComputeRootSignature(&rs);
                for (pso, out) in [&hit, &miss, &hit].into_iter().zip(&outs) {
                    list.SetPipelineState(pso);
                    list.SetComputeRootUnorderedAccessView(0, address(out));
                    list.Dispatch(1, 1, 1);
                }
            }
            let got = d3d12_common::pipelines::finish(
                &device,
                &list,
                &outs.iter().map(|o| (o, 64)).collect::<Vec<_>>(),
            );
            for g in got {
                assert_eq!(g, (0..64).collect::<Vec<u32>>());
            }
            larp_vk::d3d12::crumbs::isolated_commands(&device).expect("ours") - before
        };
        assert_eq!(run("0123456789abcdef, not-a-hash"), 2);
        assert_eq!(run(""), 0);
        let _ = device.cast::<ID3D12Device>();
    });
}

/// A command signature of one argument of `kind`, of `stride` bytes.
fn indirect_signature(
    device: &ID3D12Device,
    kind: D3D12_INDIRECT_ARGUMENT_TYPE,
    stride: u32,
) -> ID3D12CommandSignature {
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: kind,
        ..Default::default()
    };
    let mut made: Option<ID3D12CommandSignature> = None;
    // SAFETY: plain object creation; the description points at a live
    // argument.
    unsafe {
        device.CreateCommandSignature(
            &D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &argument,
                NodeMask: 0,
            },
            None::<&ID3D12RootSignature>,
            &mut made,
        )
    }
    .expect("a command signature");
    made.expect("a command signature")
}

/// The draws and dispatches of an `ExecuteIndirect` of a pipeline state
/// `LARP_VK_ISOLATE` names are isolated as direct ones are: each
/// `ExecuteIndirect` counted once, and it still draws and computes.
#[test]
fn indirect_draws_and_dispatches_of_a_shader_isolate_names_are_isolated() {
    use d3d12_common::draws::*;
    let (vs, ps) = (colored_vs(), colored_ps());
    on_vulkan_alone(|device| {
        let rs = ia_root(&device);
        let gfx = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(&device, Host::Vulkan, &rs)
        .expect("a pipeline");
        // SAFETY: a live object.
        unsafe {
            gfx.SetName(&windows_core::HSTRING::from(
                "vs 00000000000000bb ps 2222222222222222",
            ))
        }
        .expect("named");
        let crs = root_signature(
            &device,
            &[root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0)],
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        );
        let cs = compute_pso(&device, &crs, &iota_spirv(), &[]).expect("a pipeline");
        // SAFETY: a live object.
        unsafe { cs.SetName(&windows_core::HSTRING::from("cs 2222222222222222")) }.expect("named");
        assert!(larp_vk::d3d12::crumbs::set_isolate(
            &device,
            "2222222222222222"
        ));
        let draws = indirect_signature(&device, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 16);
        let dispatches = indirect_signature(&device, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12);
        let args = upload(&device, &[6, 1, 0, 0, 1, 1, 1]);
        let t = render_target(
            &device,
            windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            (8, 8),
            1,
        );
        let views = rtvs(&device, &[&t]);
        let green = [0.0, 1.0, 0.0, 1.0];
        let (_vb, vb) = vertices(
            &device,
            &[
                v(-1.0, 1.0, 0.5, green),
                v(1.0, 1.0, 0.5, green),
                v(-1.0, -1.0, 0.5, green),
                v(1.0, 1.0, 0.5, green),
                v(1.0, -1.0, 0.5, green),
                v(-1.0, -1.0, 0.5, green),
            ],
        );
        let out = output(&device, 64);
        let before = larp_vk::d3d12::crumbs::isolated_commands(&device).expect("ours");
        let (_alloc, list) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects; the arguments lie in the buffer.
        let back = unsafe {
            clear(&list, &views, [0.0; 4]);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&gfx);
            whole(&list, (8, 8));
            ia(
                &list,
                windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
                &vb,
            );
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.ExecuteIndirect(&draws, 1, &args, 0, None, 0);
            list.SetComputeRootSignature(&crs);
            list.SetPipelineState(&cs);
            list.SetComputeRootUnorderedAccessView(0, address(&out));
            list.ExecuteIndirect(&dispatches, 1, &args, 16, None, 0);
            barrier(
                &list,
                &t,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            ReadBack::record(&device, &list, &t)
        };
        let computed = d3d12_common::pipelines::finish(&device, &list, &[(&out, 64)]);
        assert_eq!(
            larp_vk::d3d12::crumbs::isolated_commands(&device).expect("ours") - before,
            2
        );
        assert!(
            back.pixels().chunks(4).all(|p| p == [0, 255, 0, 255]),
            "drawn"
        );
        assert_eq!(computed[0], (0..64).collect::<Vec<u32>>());
    });
}

/// A draw of a pipeline state `LARP_VK_ISOLATE` names ends the rendering
/// scope before and after it for its barriers, and still draws.
#[test]
fn a_draw_of_a_shader_isolate_names_draws_between_its_barriers() {
    use d3d12_common::draws::*;
    let (vs, ps) = (colored_vs(), colored_ps());
    on_vulkan_alone(|device| {
        let rs = ia_root(&device);
        let pso = Pso {
            vs: Some(&vs),
            ps: Some(&ps),
            input: colored_input(),
            ..Default::default()
        }
        .make(&device, Host::Vulkan, &rs)
        .expect("a pipeline");
        // SAFETY: a live object.
        unsafe {
            pso.SetName(&windows_core::HSTRING::from(
                "vs 00000000000000aa ps 1111111111111111",
            ))
        }
        .expect("named");
        assert!(larp_vk::d3d12::crumbs::set_isolate(
            &device,
            "1111111111111111"
        ));
        let t = render_target(
            &device,
            windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            (8, 8),
            1,
        );
        let views = rtvs(&device, &[&t]);
        let green = [0.0, 1.0, 0.0, 1.0];
        let quad = |l: f32, r: f32| {
            [
                v(l, 1.0, 0.5, green),
                v(r, 1.0, 0.5, green),
                v(l, -1.0, 0.5, green),
                v(r, 1.0, 0.5, green),
                v(r, -1.0, 0.5, green),
                v(l, -1.0, 0.5, green),
            ]
        };
        let mut geometry = quad(-1.0, 0.0).to_vec();
        geometry.extend(quad(0.0, 1.0));
        let (_vb, vb) = vertices(&device, &geometry);
        let before = larp_vk::d3d12::crumbs::isolated_commands(&device).expect("ours");
        let (_alloc, list) = list(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects.
        let back = unsafe {
            clear(&list, &views, [0.0; 4]);
            list.SetGraphicsRootSignature(&rs);
            list.SetPipelineState(&pso);
            whole(&list, (8, 8));
            ia(
                &list,
                windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
                &vb,
            );
            list.OMSetRenderTargets(1, Some(&views.handles[0]), false, None);
            list.DrawInstanced(6, 1, 0, 0);
            list.DrawInstanced(6, 1, 6, 0);
            barrier(
                &list,
                &t,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            ReadBack::record(&device, &list, &t)
        };
        execute(&device, &list);
        assert_eq!(
            larp_vk::d3d12::crumbs::isolated_commands(&device).expect("ours") - before,
            2
        );
        let image = back.pixels();
        assert!(
            image.chunks(4).all(|p| p == [0, 255, 0, 255]),
            "both halves drawn"
        );
    });
}
