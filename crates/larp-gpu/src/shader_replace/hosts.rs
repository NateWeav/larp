//! The replacements on both hosts, on devices: every SPIR-V replacement the build wrote made into a pipeline on the
//! Vulkan host's driver, laid out by the loader; and, for programs whose inputs can be built here, the DXIL
//! replacement on real D3D12 against the SPIR-V one on the Vulkan host, from synthetic inputs built to the program's
//! interface, with the same root signature, heap and buffers on both (larp-vk's harness, `d3d12_common`).
//!
//! The replacements are the build's (`target/shader-replace`, `apps/larp/build.rs`); nothing here reads the title's
//! files. A test is skipped, said on stderr, where the build wrote no SPIR-V (no DXC with its SPIR-V back end), where
//! there is no Vulkan device or validation layer, no D3D12 device, or no ray queries; the harness fails a test on any
//! error of D3D12's debug layer or Vulkan's validation layer.
//!
//! The programs a differential test covers, and why the others are not:
//! - `a1bf269d5b19f025` (a radix sort of a list, buffers and LDS, no ray query): bit for bit, and against a sort on
//!   the CPU;
//! - `32ed072b9f845048` (a ray query through the structure a root view names by address): the hits and misses
//!   alike, a hit's distance within 4 units in the last place, and against the distances the CPU expects;
//! - the replacements that trace structures from the view heap are the five of `trace_shadow_rays.hlsli`, which are
//!   also the five programs that do not translate (an `.interface`): their inputs (a light list, records in the
//!   title's formats, typed views of several kinds, two traces per light) are past what is built here, so they, the
//!   two pixel programs and the other compute programs are covered by the pipeline test alone.

use std::path::PathBuf;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_core::Interface;

use super::*;
use crate::shaders::tests::d3d12_common::draws::Pso;
use crate::shaders::tests::d3d12_common::pipelines::{
    Code as Both, address, compute_pso, finish, gpu_handle, heaps_of, output, upload, view_heap,
};
use crate::shaders::tests::d3d12_common::{self, Host, list, run};

// ---------------------------------------------------------------------------------------------------------------------
// The build's replacements.

/// The build's folder of replacements, where it wrote SPIR-V ones (else `None`, said on stderr).
fn built(what: &str) -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("target")
        .join("shader-replace");
    let any = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| e.path().extension().is_some_and(|x| x == "spv"));
    if !any {
        eprintln!(
            "{what}: skipped: no SPIR-V replacements in {} (the build found no DXC with a SPIR-V back end)",
            dir.display()
        );
        return None;
    }
    Some(dir)
}

/// The folder's replacements read as `code`, keyed by `<hash>.<stage>`.
fn replacements(dir: &Path, code: Code) -> Vec<(String, File)> {
    let mut files: Vec<(String, File)> = read(dir, code)
        .expect("the build's folder reads")
        .into_iter()
        .map(|((hash, stage), f)| (format!("{hash}.{stage}"), f))
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

/// An interface a SPIR-V replacement fits, made from the module itself (no translation is here to give one): user
/// data of the dwords its `larp_user` takes, its root views in the order of its block, the immediate samplers it
/// declares; the structure views of its `.views` are added by the loader, as for a translation.
fn interface_of(f: &File) -> HostShader {
    let FileCode::Spirv { module, .. } = &f.code else {
        panic!("a SPIR-V replacement")
    };
    let stage = match module.stage {
        Some(larp_bind::Stage::Pixel) => HwStage::Ps,
        Some(larp_bind::Stage::Vertex) => HwStage::Vs,
        Some(larp_bind::Stage::Mesh) => HwStage::Ms,
        _ => HwStage::Cs,
    };
    let mut host = HostShader {
        stage,
        dxil: Vec::new(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    };
    for m in &module.members {
        match spirv::member_register(&m.name).flatten() {
            None => {
                let dwords = m.bytes.unwrap_or(0).div_ceil(4);
                host.user_data = (0..dwords)
                    .map(|index| UserData {
                        index,
                        slot: 0,
                        root: RootType::Constants,
                        dword: index,
                    })
                    .collect();
            }
            Some(('b', n)) => host.root_cbvs.push(n),
            Some(('t', n)) => host.root_srvs.push(n),
            Some((_, n)) => host.root_uavs.push(n),
        }
    }
    for _ in 0..module.notes.static_samplers {
        host.samplers.push([0; 4]);
        host.static_samplers.push(StaticSampler::from_words([0; 4]));
    }
    host
}

/// The root signature the host makes for an interface (`pipeline::host`'s, one stage): user data as root constants
/// at `b0 space0`, then the root CBVs, SRVs and UAVs `space1` in that order, each a root descriptor or a table of
/// one view as the host binds it, then the immediate samplers.
struct Root {
    params: Vec<D3D12_ROOT_PARAMETER1>,
    /// The ranges the tables point at, alive while `params` is: boxed, as the parameters point at them while the
    /// list grows.
    #[allow(clippy::vec_box)]
    _ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>>,
    samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
    /// The parameter of the user data, and of each root view by class and register.
    user: Option<u32>,
    views: Vec<(char, u8, u32, bool)>,
}

impl Root {
    fn of(host: &HostShader) -> Self {
        let visibility = match host.stage {
            HwStage::Ps => D3D12_SHADER_VISIBILITY_PIXEL,
            HwStage::Vs => D3D12_SHADER_VISIBILITY_VERTEX,
            HwStage::Ms => D3D12_SHADER_VISIBILITY_MESH,
            _ => D3D12_SHADER_VISIBILITY_ALL,
        };
        let mut params = Vec::new();
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut user = None;
        let mut views = Vec::new();
        let dwords = host.user_data_dwords();
        if dwords > 0 {
            user = Some(params.len() as u32);
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: USER_DATA_SPACE,
                        Num32BitValues: dwords,
                    },
                },
                ShaderVisibility: visibility,
            });
        }
        for (slots, class, kind) in [
            (&host.root_cbvs, 'b', D3D12_ROOT_PARAMETER_TYPE_CBV),
            (&host.root_srvs, 't', D3D12_ROOT_PARAMETER_TYPE_SRV),
            (&host.root_uavs, 'u', D3D12_ROOT_PARAMETER_TYPE_UAV),
        ] {
            for &slot in slots {
                let rv = match class {
                    'b' => larp_shader::emit::RootView::Cbv,
                    't' => larp_shader::emit::RootView::Srv,
                    _ => larp_shader::emit::RootView::Uav,
                };
                let tabled =
                    larp_shader::emit::root_view_is_table(rv, slot, crate::rt::is_positions_slot);
                views.push((class, slot, params.len() as u32, tabled));
                if tabled {
                    ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: if class == 'u' {
                            D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                        } else {
                            D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                        },
                        NumDescriptors: 1,
                        BaseShaderRegister: u32::from(slot),
                        RegisterSpace: ROOT_CBV_SPACE,
                        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                            | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                        OffsetInDescriptorsFromTableStart: 0,
                    }));
                    let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last().unwrap();
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                NumDescriptorRanges: 1,
                                pDescriptorRanges: range,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                } else {
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
        }
        let samplers = host
            .static_samplers
            .iter()
            .enumerate()
            .map(|(n, s)| D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER(s.filter as i32),
                AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                MipLODBias: s.mip_lod_bias,
                MaxAnisotropy: s.max_anisotropy,
                ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                MinLOD: s.min_lod,
                MaxLOD: s.max_lod,
                ShaderRegister: n as u32,
                RegisterSpace: SAMPLER_SPACE,
                ShaderVisibility: visibility,
            })
            .collect();
        Root {
            params,
            _ranges: ranges,
            samplers,
            user,
            views,
        }
    }

    /// The root parameter of root view `class``slot` (`'t'`, 253), and whether it is a table.
    fn view(&self, class: char, slot: u8) -> (u32, bool) {
        let v = self
            .views
            .iter()
            .find(|v| v.0 == class && v.1 == slot)
            .expect("a root view of the interface");
        (v.2, v.3)
    }

    /// Made on `device`, with the flags the host's have (`pipeline::host`'s `root_signature`).
    fn make(&self, device: &ID3D12Device, compute: bool) -> ID3D12RootSignature {
        let input = if compute {
            D3D12_ROOT_SIGNATURE_FLAG_NONE
        } else {
            D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
        };
        d3d12_common::pipelines::root_signature(
            device,
            &self.params,
            &self.samplers,
            input
                | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
        )
    }
}

/// The Vulkan SDK's tool `name`, for the vertex stage a pixel replacement's pipeline needs.
fn sdk_tool(name: &str) -> Option<PathBuf> {
    let sdk = PathBuf::from(std::env::var_os("VULKAN_SDK")?);
    [
        sdk.join("Bin").join(format!("{name}.exe")),
        sdk.join("bin").join(name),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

/// A vertex stage that writes what a pixel module reads, at the same locations and of the same types, compiled to
/// SPIR-V by DXC (`None`, said, without one).
fn vertex_for(pixel: &spirv::Module) -> Option<Vec<u8>> {
    let Some(dxc) = sdk_tool("dxc") else {
        eprintln!("pixel replacements' pipelines: skipped: no dxc in the Vulkan SDK (VULKAN_SDK)");
        return None;
    };
    let mut fields = String::new();
    for (io, ty) in pixel.io_types.iter().filter(|(io, _)| !io.output) {
        assert_eq!(io.component, 0, "an input from a component past the first");
        fields.push_str(&format!(
            "[[vk::location({0})]] {ty} v{0} : TEXCOORD{0};\n",
            io.location
        ));
    }
    let source = format!(
        "struct Out {{ float4 position : SV_Position;\n{fields}}};\n\
         Out main(uint id : SV_VertexID) {{ Out o = (Out)0; \
         o.position = float4(float(id & 1u) * 4.0 - 1.0, float(id >> 1u) * 4.0 - 1.0, 0.5, 1.0); return o; }}\n"
    );
    let dir = std::env::temp_dir().join(format!("larp-replace-vs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let (src, out) = (dir.join("vs.hlsl"), dir.join("vs.spv"));
    std::fs::write(&src, source).ok()?;
    let run = std::process::Command::new(dxc)
        .args([
            "-nologo",
            "-spirv",
            "-T",
            "vs_6_6",
            "-E",
            "main",
            "-fspv-target-env=vulkan1.3",
        ])
        .arg(&src)
        .arg("-Fo")
        .arg(&out)
        .output()
        .expect("dxc runs");
    assert!(
        run.status.success(),
        "the vertex stage: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let bytes = std::fs::read(&out).ok();
    let _ = std::fs::remove_dir_all(&dir);
    bytes
}

/// Whether `device` traces ray queries (ray tracing tier 1.1).
fn ray_queries(device: &ID3D12Device) -> bool {
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut o5).cast(),
            size_of_val(&o5) as u32,
        )
    };
    asked.is_ok() && o5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0
}

// ---------------------------------------------------------------------------------------------------------------------
// Every replacement as a pipeline.

#[test]
fn every_spirv_replacement_the_build_wrote_is_a_pipeline_on_the_vulkan_host_s_driver() {
    const WHAT: &str = "every SPIR-V replacement as a pipeline";
    let Some(dir) = built(WHAT) else { return };
    let files = replacements(&dir, Code::Spirv);
    d3d12_common::on_vulkan_alone(|device| {
        let traces = ray_queries(&device);
        let mut made = 0;
        let mut skipped = Vec::new();
        let mut failed = Vec::new();
        for (name, base) in &files {
            for (variant, f) in [("", Some(base)), (" (heap-2097152)", base.wide.as_deref())] {
                let Some(f) = f else {
                    failed.push(format!("{name}: no heap-2097152 variant"));
                    continue;
                };
                let FileCode::Spirv { module, .. } = &f.code else {
                    unreachable!()
                };
                if module.ray_queries && !traces {
                    skipped.push(name.clone());
                    continue;
                }
                let host = interface_of(f);
                let (with, code) = match replaced(f, &host) {
                    Ok(done) => done,
                    Err(why) => {
                        failed.push(format!("{name}{variant}: laid out: {why}"));
                        continue;
                    }
                };
                let root = Root::of(&with);
                let compute = with.stage == HwStage::Cs;
                let rs = root.make(&device, compute);
                let pso = if compute {
                    compute_pso(&device, &rs, &code, &[])
                } else {
                    let Some(vs) = vertex_for(module) else {
                        continue;
                    };
                    let vs = Both {
                        hlsl: Vec::new(),
                        spirv: vs,
                    };
                    let ps = Both {
                        hlsl: Vec::new(),
                        spirv: code.clone(),
                    };
                    let targets = module
                        .io
                        .iter()
                        .filter(|io| io.output)
                        .map(|_| DXGI_FORMAT_R32G32B32A32_FLOAT)
                        .collect();
                    Pso {
                        vs: Some(&vs),
                        ps: Some(&ps),
                        targets,
                        ..Pso::default()
                    }
                    .make(&device, Host::Vulkan, &rs)
                };
                match pso {
                    Ok(_) => made += 1,
                    Err(e) => failed.push(format!("{name}{variant}: {e}")),
                }
            }
        }
        if !skipped.is_empty() {
            eprintln!(
                "{WHAT}: {} skipped: the device has no ray queries",
                skipped.len()
            );
        }
        eprintln!(
            "{WHAT}: {made} pipelines made from {} replacements",
            files.len()
        );
        assert!(failed.is_empty(), "{WHAT}:\n{}", failed.join("\n"));
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// One program on both hosts.

/// A program's replacement for each host: the DXIL the D3D12 host takes and the SPIR-V the Vulkan host takes, each
/// as the loader gives it for `interface`, and the root signature the host makes for it. `None`, said, where the
/// build wrote either not.
struct Program {
    code: Both,
    root: Root,
}

impl Program {
    fn new(what: &str, name: &str, interface: &HostShader) -> Option<Self> {
        let dir = built(what)?;
        let take = |code: Code| -> Option<(HostShader, Vec<u8>)> {
            let files = replacements(&dir, code);
            let (_, f) = files.into_iter().find(|(n, _)| n == name)?;
            Some(replaced(&f, interface).unwrap_or_else(|e| panic!("{name} as {code:?}: {e}")))
        };
        let Some((with, dxil)) = take(Code::Dxil) else {
            eprintln!("{what}: skipped: no {name}.dxil in {}", dir.display());
            return None;
        };
        let (_, spirv) = take(Code::Spirv)?;
        Some(Program {
            code: Both { hlsl: dxil, spirv },
            root: Root::of(&with),
        })
    }
}

/// The view heap `heap` and a sampler heap of one sampler, as `SetDescriptorHeaps` takes them: a root signature that
/// indexes the sampler heap directly needs one bound, used or not.
fn with_samplers(
    device: &ID3D12Device,
    heap: &ID3D12DescriptorHeap,
) -> [Option<ID3D12DescriptorHeap>; 2] {
    // SAFETY: plain object creation.
    let samplers: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    }
    .expect("a sampler heap");
    [heaps_of(heap)[0].clone(), Some(samplers)]
}

/// A view a slot of the heap shows.
enum View<'a> {
    /// Raw, read (`ByteAddressBuffer`) or written (`RWByteAddressBuffer`), of a buffer's `dwords`.
    Raw(&'a ID3D12Resource, u32, bool),
    /// Typed, of `format` and `elements`, read (`Buffer<float4>`) or written (`RWBuffer<float4>`).
    Typed(&'a ID3D12Resource, DXGI_FORMAT, u32, bool),
}

/// Puts `view` at slot `slot` of `heap`.
fn put(device: &ID3D12Device, heap: &ID3D12DescriptorHeap, slot: u32, view: View) {
    // SAFETY: a live heap and device.
    let cpu = unsafe {
        let start = heap.GetCPUDescriptorHandleForHeapStart();
        let inc = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + slot as usize * inc as usize,
        }
    };
    let (b, format, n, flags_raw, written) = match view {
        View::Raw(b, n, w) => (b, DXGI_FORMAT_R32_TYPELESS, n, true, w),
        View::Typed(b, f, n, w) => (b, f, n, false, w),
    };
    // SAFETY: live objects; the handle is in the heap.
    unsafe {
        if written {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: n,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: if flags_raw {
                            D3D12_BUFFER_UAV_FLAG_RAW
                        } else {
                            D3D12_BUFFER_UAV_FLAG_NONE
                        },
                    },
                },
            };
            device.CreateUnorderedAccessView(b, None, Some(&desc), cpu);
        } else {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: n,
                        StructureByteStride: 0,
                        Flags: if flags_raw {
                            D3D12_BUFFER_SRV_FLAG_RAW
                        } else {
                            D3D12_BUFFER_SRV_FLAG_NONE
                        },
                    },
                },
            };
            device.CreateShaderResourceView(b, Some(&desc), cpu);
        }
    }
}

/// A buffer shaders write, holding `data` when `l` runs (copied from an upload buffer kept with it), in the
/// unordered access state.
fn written(
    device: &ID3D12Device,
    l: &ID3D12GraphicsCommandList,
    data: &[u32],
) -> (ID3D12Resource, ID3D12Resource) {
    let from = upload(device, data);
    let to = output(device, data.len());
    // SAFETY: live buffers of one size; the copy promotes `to` from the common state.
    unsafe { l.CopyBufferRegion(&to, 0, &from, 0, (data.len() * 4) as u64) };
    d3d12_common::pipelines::transition(
        l,
        &to,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    (to, from)
}

/// A compute interface of `dwords` of user data and root SRVs `srvs`, the user data's dwords plain constants.
fn compute_interface(dwords: u32, srvs: &[u8]) -> HostShader {
    let mut host = HostShader {
        stage: HwStage::Cs,
        dxil: Vec::new(),
        user_data: (0..dwords)
            .map(|i| UserData {
                index: i,
                slot: 0,
                root: RootType::Constants,
                dword: i,
            })
            .collect(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: srvs.to_vec(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    };
    host.user_data.sort_by_key(|u| u.index);
    host
}

/// The results of both hosts, or `None` (said on stderr) where one did not run.
fn both<R>(what: &str, results: Vec<(Host, R)>) -> Option<(R, R)> {
    if results.len() < 2 {
        eprintln!(
            "{what}: skipped: it ran on {:?} alone",
            results.iter().map(|r| r.0).collect::<Vec<_>>()
        );
        return None;
    }
    let mut it = results.into_iter();
    Some((it.next().unwrap().1, it.next().unwrap().1))
}

/// A pipeline of `p` on `device`, or `None` where D3D12 refuses it (said: unsigned DXIL, no shader model 6.6).
fn pipeline(
    what: &str,
    host: Host,
    device: &ID3D12Device,
    p: &Program,
) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let rs = p.root.make(device, true);
    match compute_pso(device, &rs, p.code.on(host), &[]) {
        Ok(pso) => Some((rs, pso)),
        Err(e) if host == Host::D3d12 => {
            eprintln!(
                "{what}: skipped on D3D12: the pipeline was refused ({e}): {}",
                d3d12_common::pipelines::explain(device)
            );
            None
        }
        Err(e) => panic!("{what}: the Vulkan host refused the pipeline: {e}"),
    }
}

// ---- a1bf269d5b19f025: the sort ---------------------------------------------------------------------------------

/// The words the sort is given: `n` of them, no two with the same byte 3 or byte 2 (so that neither pass's order
/// depends on the order of the LDS adds, which no host fixes), each a normal float (no exponent of all zeros or all
/// ones), as the scatter moves them through a float format.
fn sort_words(n: usize) -> Vec<u32> {
    let bytes: Vec<u32> = (1u32..0x7f).chain(0x81..0xff).collect();
    (0..n)
        .map(|i| {
            let b3 = bytes[(i * 37) % bytes.len()];
            let b2 = ((i * 101 + 7) % 256) as u32;
            b3 << 24 | b2 << 16 | (i as u32 * 0x9E37) & 0xffff
        })
        .collect()
}

#[test]
fn the_sort_replacement_sorts_the_same_on_d3d12_and_on_the_vulkan_host() {
    const WHAT: &str = "a1bf269d5b19f025 on both hosts";
    const NAME: &str = "a1bf269d5b19f025.compute";
    const N: usize = 200;
    // As its translation has it: 8 dwords of user data (4 table 0, 5 table 1, 6 the first group), t252, t253.
    let interface = compute_interface(8, &[SLOT_TABLES, SLOT_SHIFTS]);
    let Some(p) = Program::new(WHAT, NAME, &interface) else {
        return;
    };
    let words = sort_words(N);
    let results = run(|host, device| {
        let (rs, pso) = pipeline(WHAT, host, device, &p)?;
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // Slots: 0 the counts (raw, written), 1 A and 2 B (typed, written), 3 the constants (raw), 4 the tables'
        // list (raw, the table of t252).
        let heap = view_heap(device, host, 8)?;
        let mut counts = vec![0u32; 8];
        counts[0] = N as u32;
        let (counts, _c) = written(device, &l, &counts);
        let elements = |w: &[u32]| {
            w.iter()
                .flat_map(|&x| [x, 0x3f80_0000, 0x4000_0000, 0x4040_0000])
                .collect::<Vec<u32>>()
        };
        let (a, _a) = written(device, &l, &elements(&vec![0x3f00_0000; N]));
        let (b, _b) = written(device, &l, &elements(&words));
        // c0, c1 at byte 0x970: the list's first element is c0 * g * c1, 0 in group 0 whatever they are.
        let mut constants = vec![0u32; 0x980 / 4];
        constants[0x970 / 4] = 3;
        constants[0x974 / 4] = 5;
        let constants = upload(device, &constants);
        // The tables: table 1 at byte 0 (its entries +0x0, +0x20, +0x40 at dwords 0, 1, 2), table 0 at 0x1000 (its
        // entry +0xca0 at dword (0x1000 + 0xca0) / 32).
        let mut lists = vec![0u32; 256];
        lists[0] = 0;
        lists[1] = 1;
        lists[2] = 2;
        lists[(0x1000 + 0xca0) / 32] = 3;
        let lists = upload(device, &lists);
        let shifts = upload(device, &[0u32; 16]);
        put(device, &heap, 0, View::Raw(&counts, 8, true));
        put(
            device,
            &heap,
            1,
            View::Typed(&a, DXGI_FORMAT_R32G32B32A32_FLOAT, N as u32, true),
        );
        put(
            device,
            &heap,
            2,
            View::Typed(&b, DXGI_FORMAT_R32G32B32A32_FLOAT, N as u32, true),
        );
        put(device, &heap, 3, View::Raw(&constants, 0x980 / 4, false));
        put(device, &heap, 4, View::Raw(&lists, 256, false));
        let mut user = [0u32; 8];
        user[4] = 0x1000;
        user[5] = 0;
        user[6] = 0;
        let (table, tabled) = p.root.view('t', SLOT_TABLES);
        let (shift, _) = p.root.view('t', SLOT_SHIFTS);
        assert!(tabled);
        let heaps = with_samplers(device, &heap);
        // SAFETY: live objects; the arguments are the root signature's.
        unsafe {
            l.SetDescriptorHeaps(&heaps);
            l.SetComputeRootSignature(&rs);
            l.SetPipelineState(&pso);
            l.SetComputeRoot32BitConstants(p.root.user.unwrap(), 8, user.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(table, gpu_handle(device, &heap, 4));
            l.SetComputeRootShaderResourceView(shift, address(&shifts));
            l.Dispatch(1, 1, 1);
        }
        let out = finish(device, &l, &[(&a, N * 4), (&b, N * 4)]);
        Some(out)
    });
    let Some((d3d12, vulkan)) = both(
        WHAT,
        results
            .into_iter()
            .filter_map(|(h, r)| r.map(|r| (h, r)))
            .collect(),
    ) else {
        return;
    };
    assert_eq!(d3d12, vulkan, "{WHAT}: the lists after the sort differ");
    // And the sort is a sort: B by the inverted byte 3, ascending, the y, z and w each element had kept.
    let mut expected = words.clone();
    expected.sort_by_key(|w| !w >> 24 & 0xff);
    let sorted: Vec<u32> = vulkan[1].chunks_exact(4).map(|e| e[0]).collect();
    assert_eq!(
        sorted, expected,
        "{WHAT}: B is not sorted by its inverted byte 3"
    );
    assert!(
        vulkan[1]
            .chunks_exact(4)
            .all(|e| e[1..] == [0x3f80_0000, 0x4000_0000, 0x4040_0000])
    );
}

// ---- 32ed072b9f845048: a ray query through a structure by root address ----------------------------------------------

/// The rays of the trace test: lane `i`'s origin, direction and maximum distance; the scene is one triangle in the
/// plane z = 4 facing the origin (its front face toward -z, the order D3D12 culls the back of), x and y in -2..2.
fn ray(i: u32) -> ([f32; 3], [f32; 3], f32) {
    let x = (i % 8) as f32 * 0.5 - 1.75;
    // Off the triangle's slanted edge x + y = 0 by 0.1 at least, where hosts may differ.
    let y = (i / 8) as f32 * 0.5 - 0.65;
    // Some rays end before the plane, some miss it to the side.
    let tmax = if i % 5 == 4 { 2.0 } else { 16.0 };
    let dir = if i % 7 == 6 {
        [1.0, 0.0, 0.25]
    } else {
        [0.0, 0.0, 1.0]
    };
    ([x, y, 0.0], dir, tmax)
}

/// Where the CPU says lane `i`'s ray hits the triangle, if it does.
fn expected_hit(i: u32) -> Option<f32> {
    let (o, d, tmax) = ray(i);
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let d = [d[0] / len, d[1] / len, d[2] / len];
    let t = (4.0 - o[2]) / d[2];
    let p = [o[0] + t * d[0], o[1] + t * d[1]];
    // The triangle (-2, -2), (2, -2), (-2, 2): inside where x + y < 0 and both are above -2.
    let inside = p[0] > -2.0 && p[1] > -2.0 && p[0] + p[1] < 0.0;
    (inside && t < tmax).then_some(t)
}

/// `f`'s bits as a half's, for the values here (zero and normal values a half holds exactly).
fn half(f: f32) -> u32 {
    let bits = f.to_bits();
    if f == 0.0 {
        return bits >> 16;
    }
    let exponent = (bits >> 23 & 0xff) as i32 - 127 + 15;
    assert!(
        (1..31).contains(&exponent) && bits & 0x1fff == 0,
        "{f} is no half"
    );
    (bits >> 16 & 0x8000) | (exponent as u32) << 10 | (bits >> 13 & 0x3ff)
}

#[test]
fn the_root_structure_trace_replacement_hits_the_same_on_d3d12_and_on_the_vulkan_host() {
    const WHAT: &str = "32ed072b9f845048 on both hosts";
    const NAME: &str = "32ed072b9f845048.compute";
    const LANES: u32 = 32;
    const MASK: u32 = 0x3fff_ffff & !(1 << 3 | 1 << 17);
    // As its translation has it: 12 dwords of user data, t252 and t253; its `.views` adds the structure t248.
    let interface = compute_interface(12, &[SLOT_TABLES, SLOT_SHIFTS]);
    let Some(p) = Program::new(WHAT, NAME, &interface) else {
        return;
    };
    let results = run(|host, device| {
        if !ray_queries(device) {
            eprintln!("{WHAT}: skipped on {host:?}: no ray queries");
            return None;
        }
        let (rs, pso) = pipeline(WHAT, host, device, &p)?;
        let top = Scene::build(device);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // Slots: 0 the lanes' mask (typed R32_FLOAT, read), 1 the rays (raw, read), 2 the output (raw, written),
        // 3 the tables' list.
        let heap = view_heap(device, host, 8)?;
        // Every lane but 3, 17, 30 and 31 traces: the mask is read as a float's bits through a float format, so it
        // is a normal float's (bit 30 clear: the exponent is not all ones).
        let mask = upload(device, &[MASK, 0, 0, 0]);
        let mut rays = vec![0u32; (LANES * 128) as usize];
        for i in 0..LANES {
            let (o, d, tmax) = ray(i);
            let at = (i * 128) as usize;
            rays[at] = o[0].to_bits();
            rays[at + 1] = o[1].to_bits();
            rays[at + 2] = o[2].to_bits();
            rays[at + 3] = half(tmax) << 16;
            rays[at + 5] = half(d[1]) << 16 | half(d[0]);
            rays[at + 6] = half(d[2]);
        }
        let rays = upload(device, &rays);
        let (out, _o) = written(device, &l, &vec![0xdead_beef; (LANES * 2) as usize]);
        // The user data's second row: x table A (its entry +160 at dword 5), y table B (its entries +0 and +64 at
        // dwords 32 and 34), z the first group.
        let mut lists = vec![0u32; 64];
        lists[5] = 1;
        lists[32] = 0;
        lists[34] = 2;
        let lists = upload(device, &lists);
        let shifts = upload(device, &[0u32; 16]);
        put(
            device,
            &heap,
            0,
            View::Typed(&mask, DXGI_FORMAT_R32_FLOAT, 4, false),
        );
        put(device, &heap, 1, View::Raw(&rays, LANES * 128, false));
        put(device, &heap, 2, View::Raw(&out, LANES * 2, true));
        put(device, &heap, 3, View::Raw(&lists, 64, false));
        let mut user = [0u32; 12];
        user[4] = 0;
        user[5] = 32 * 32;
        let (table, _) = p.root.view('t', SLOT_TABLES);
        let (shift, _) = p.root.view('t', SLOT_SHIFTS);
        let (structure, tabled) = p.root.view('t', SLOT_RTAS);
        assert!(!tabled);
        let heaps = with_samplers(device, &heap);
        // SAFETY: live objects; the arguments are the root signature's; the structure was built on this device and
        // its build has run.
        unsafe {
            l.SetDescriptorHeaps(&heaps);
            l.SetComputeRootSignature(&rs);
            l.SetPipelineState(&pso);
            l.SetComputeRoot32BitConstants(p.root.user.unwrap(), 12, user.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(table, gpu_handle(device, &heap, 3));
            l.SetComputeRootShaderResourceView(shift, address(&shifts));
            l.SetComputeRootShaderResourceView(structure, top.address());
            l.Dispatch(1, 1, 1);
        }
        let out = finish(device, &l, &[(&out, (LANES * 2) as usize)]).remove(0);
        drop(top);
        Some(out)
    });
    let Some((d3d12, vulkan)) = both(
        WHAT,
        results
            .into_iter()
            .filter_map(|(h, r)| r.map(|r| (h, r)))
            .collect(),
    ) else {
        return;
    };
    const MISS: u32 = 0x7f7f_ffff;
    for i in 0..LANES as usize {
        let (a, b) = (d3d12[2 * i], vulkan[2 * i]);
        let expected = (MASK >> i & 1 != 0)
            .then(|| expected_hit(i as u32))
            .flatten();
        match expected {
            None => assert_eq!((a, b), (MISS, MISS), "{WHAT}: lane {i}: a miss on both"),
            Some(t) => {
                assert!(
                    a != MISS && b != MISS,
                    "{WHAT}: lane {i}: a hit at {t} on both ({a:#x}, {b:#x})"
                );
                assert!(
                    a.abs_diff(b) <= 4,
                    "{WHAT}: lane {i}: {} on D3D12, {} on Vulkan",
                    f32::from_bits(a),
                    f32::from_bits(b)
                );
                let got = f32::from_bits(b) - 0.04;
                assert!(
                    (got - t).abs() < 1e-2,
                    "{WHAT}: lane {i}: a hit at {got}, the CPU's at {t}"
                );
            }
        }
    }
}

/// The trace test's scene, built on a device: one triangle in a bottom level, one instance of it in the top level.
struct Scene {
    /// The buffer of both levels, alive while the trace runs.
    _holder: ID3D12Resource,
    top: u64,
}

impl Scene {
    fn address(&self) -> u64 {
        self.top
    }

    fn build(device: &ID3D12Device) -> Self {
        let device5: ID3D12Device5 = device.cast().expect("ID3D12Device5");
        let vertices: [f32; 9] = [-2.0, -2.0, 4.0, -2.0, 2.0, 4.0, 2.0, -2.0, 4.0];
        let geometry_bytes: Vec<u8> = vertices.iter().flat_map(|v| v.to_le_bytes()).collect();
        let geometry = d3d12_common::committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            256,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        d3d12_common::write(&geometry, 0, &geometry_bytes);
        let triangles = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT_UNKNOWN,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: 0,
                    VertexCount: 3,
                    IndexBuffer: 0,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: address(&geometry),
                        StrideInBytes: 12,
                    },
                },
            },
        };
        let bottom_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: &triangles,
            },
        };
        let instances = d3d12_common::committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            64,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let top_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: address(&instances),
            },
        };
        let prebuild = |inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS| {
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: inputs whose descriptions live through the call.
            unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut info) };
            info
        };
        let (b, t) = (prebuild(&bottom_inputs), prebuild(&top_inputs));
        let bottom_size = b.ResultDataMaxSizeInBytes.next_multiple_of(256);
        let holder = buffer(
            device,
            bottom_size + t.ResultDataMaxSizeInBytes.next_multiple_of(256),
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        );
        let scratch = buffer(
            device,
            b.ScratchDataSizeInBytes
                .max(t.ScratchDataSizeInBytes)
                .max(256)
                * 2,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let bottom = address(&holder);
        let top = bottom + bottom_size;
        // The identity transform, mask 0xff, instance 0.
        let mut instance = vec![0u8; 64];
        for (k, v) in [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ]
        .iter()
        .enumerate()
        {
            instance[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        instance[48..52].copy_from_slice(&(0xffu32 << 24).to_le_bytes());
        instance[56..64].copy_from_slice(&bottom.to_le_bytes());
        d3d12_common::write(&instances, 0, &instance);
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let l4: ID3D12GraphicsCommandList4 = l.cast().expect("ID3D12GraphicsCommandList4");
        let half = b
            .ScratchDataSizeInBytes
            .max(t.ScratchDataSizeInBytes)
            .max(256);
        // SAFETY: an open list; inputs, scratch and destinations live until it has run (waited for below).
        unsafe {
            l4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: bottom,
                    Inputs: bottom_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: address(&scratch),
                },
                None,
            );
            let barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
                ..Default::default()
            };
            l4.ResourceBarrier(&[barrier]);
            l4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: top,
                    Inputs: top_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: address(&scratch) + half,
                },
                None,
            );
        }
        d3d12_common::draws::execute(device, &l);
        drop((geometry, instances, scratch));
        Scene {
            _holder: holder,
            top,
        }
    }
}

/// A buffer of `width` bytes in the card's memory, with unordered access, in `state`.
fn buffer(device: &ID3D12Device, width: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateCommittedResource(
            &d3d12_common::heap(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            &d3d12_common::buffer_desc(width, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            state,
            None,
            &mut made,
        )
    }
    .expect("a buffer");
    made.expect("a buffer")
}
