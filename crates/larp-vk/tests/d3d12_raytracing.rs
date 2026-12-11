//! Ray-tracing structures on real D3D12 and on ours: scenes of a few
//! triangles in bottom-level structures, instanced with transforms and
//! masks into a top level, traced by a compute shader with an inline ray
//! query, each ray's hit (distance, instance id and index, primitive,
//! geometry, barycentrics) compared with what the CPU computes of the
//! scene and between the two hosts.
//!
//! The shader is one HLSL source for D3D12 (DXIL through `dxc`, signed
//! where `dxil.dll` is found) and GLSL of the same computation for ours
//! (SPIR-V through `glslangValidator`), laid out as `larp-bind` says: the
//! structure as a root address the shader turns into a structure, or as a
//! view in the heap's set of structures. Where a compiler is missing the
//! host it serves is skipped, said on stderr.

mod d3d12_common;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use d3d12_common::pipelines::*;
use d3d12_common::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_core::Interface;

/// Rays: a 16 by 16 grid, one an invocation.
const RAYS: u32 = 256;
/// Dwords written a ray.
const PER_RAY: usize = 8;

// ---------------------------------------------------------------------
// The shaders.

const HLSL: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint> o : register(u0);
cbuffer C : register(b0) { uint mask; };
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    RayDesc r;
    r.Origin = float3(float(i % 16) * 0.75 - 5.9375, float(i / 16) * 0.5 - 2.03125, -10.0);
    r.Direction = float3(0.0, 0.0, 1.0);
    r.TMin = 0.0;
    r.TMax = 100.0;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, mask, r);
    while (q.Proceed()) {}
    uint b = i * 8;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float2 bc = q.CommittedTriangleBarycentrics();
        o[b] = 1;
        o[b + 1] = asuint(q.CommittedRayT());
        o[b + 2] = q.CommittedInstanceID();
        o[b + 3] = q.CommittedInstanceIndex();
        o[b + 4] = q.CommittedPrimitiveIndex();
        o[b + 5] = q.CommittedGeometryIndex();
        o[b + 6] = asuint(bc.x);
        o[b + 7] = asuint(bc.y);
    } else {
        for (uint k = 0; k < 8; k++) { o[b + k] = 0; }
    }
}
"#;

/// The GLSL of [`HLSL`]; `HEAD` declares where the structure comes from.
const GLSL: &str = r#"#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x = 64) in;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Out { uint v[]; };
HEAD
void main() {
    uint i = gl_GlobalInvocationID.x;
    vec3 origin = vec3(float(i % 16u) * 0.75 - 5.9375, float(i / 16u) * 0.5 - 2.03125, -10.0);
    rayQueryEXT q;
    rayQueryInitializeEXT(q, SCENE, gl_RayFlagsNoneEXT, p.mask & 0xffu, origin, 0.0, vec3(0.0, 0.0, 1.0), 100.0);
    while (rayQueryProceedEXT(q)) {}
    Out o = Out(p.out_);
    uint b = i * 8u;
    if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        vec2 bc = rayQueryGetIntersectionBarycentricsEXT(q, true);
        o.v[b] = 1u;
        o.v[b + 1u] = floatBitsToUint(rayQueryGetIntersectionTEXT(q, true));
        o.v[b + 2u] = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(q, true));
        o.v[b + 3u] = uint(rayQueryGetIntersectionInstanceIdEXT(q, true));
        o.v[b + 4u] = uint(rayQueryGetIntersectionPrimitiveIndexEXT(q, true));
        o.v[b + 5u] = uint(rayQueryGetIntersectionGeometryIndexEXT(q, true));
        o.v[b + 6u] = floatBitsToUint(bc.x);
        o.v[b + 7u] = floatBitsToUint(bc.y);
    } else {
        for (uint k = 0u; k < 8u; k++) { o.v[b + k] = 0u; }
    }
}
"#;

/// The structure by root address: the block is its address, the output's
/// address, the mask (`larp_bind::block` of address, address, one dword).
const ROOT_HEAD: &str =
    "layout(push_constant) uniform P { uint64_t scene; uint64_t out_; uint mask; } p;";
/// The structure in the heap: the block is the table's heap index, the
/// output's address, the mask; structures are the heap's set 6.
const HEAP_HEAD: &str = "layout(push_constant) uniform P { uint table; layout(offset = 8) uint64_t out_; uint mask; } p;
layout(set = 6, binding = 0) uniform accelerationStructureEXT heap[];";

/// Where the structure comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    Root,
    Heap,
}

/// The Vulkan SDK's `Bin`: `VULKAN_SDK`'s, else the newest under
/// `C:\VulkanSDK`.
fn sdk_bin() -> Option<PathBuf> {
    if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
        let bin = Path::new(&sdk).join("Bin");
        if bin.is_dir() {
            return Some(bin);
        }
    }
    let mut all: Vec<PathBuf> = std::fs::read_dir(r"C:\VulkanSDK")
        .ok()?
        .filter_map(|e| Some(e.ok()?.path().join("Bin")))
        .filter(|p| p.join("dxc.exe").is_file() || p.join("glslangValidator.exe").is_file())
        .collect();
    all.sort();
    all.pop()
}

/// The folder of a `dxil.dll` that signs DXIL: `LARP_DXIL`'s, else the
/// newest Windows SDK's (as `larp-shader`'s validator finds it).
fn dxil_dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("LARP_DXIL") {
        return Path::new(&p).parent().map(Path::to_path_buf);
    }
    let mut all: Vec<PathBuf> = std::fs::read_dir(r"C:\Program Files (x86)\Windows Kits\10\bin")
        .ok()?
        .filter_map(|e| Some(e.ok()?.path().join("x64")))
        .filter(|p| p.join("dxil.dll").is_file())
        .collect();
    all.sort();
    all.pop()
}

/// A file of its own in the temporary folder.
fn temp(name: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("larp-vk-rt-{}-{n}-{name}", std::process::id()))
}

/// DXIL of [`HLSL`] for real D3D12, signed where `dxil.dll` is found
/// (`dxc` signs with it on its path); `None`, said, without `dxc`.
fn dxil() -> Option<Vec<u8>> {
    static MADE: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    MADE.get_or_init(|| {
        let Some(dxc) = sdk_bin().map(|b| b.join("dxc.exe")).filter(|p| p.is_file()) else {
            eprintln!("d3d12 side skipped: no dxc.exe (the Vulkan SDK's)");
            return None;
        };
        let src = temp("rt.hlsl");
        let out = temp("rt.dxil");
        std::fs::write(&src, HLSL).ok()?;
        let mut cmd = std::process::Command::new(dxc);
        cmd.args(["-nologo", "-T", "cs_6_5", "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&src);
        match dxil_dir() {
            Some(dir) => {
                let path = std::env::var_os("PATH").unwrap_or_default();
                let mut paths = vec![dir];
                paths.extend(std::env::split_paths(&path));
                cmd.env("PATH", std::env::join_paths(paths).ok()?);
            }
            None => eprintln!("no dxil.dll: the DXIL is not signed, and D3D12 may refuse it"),
        }
        let done = cmd.output().ok()?;
        let _ = std::fs::remove_file(&src);
        if !done.status.success() {
            panic!("dxc: {}", String::from_utf8_lossy(&done.stderr));
        }
        let bytes = std::fs::read(&out).ok();
        let _ = std::fs::remove_file(&out);
        bytes
    })
    .clone()
}

/// SPIR-V of [`GLSL`] in `form` for ours; `None`, said, without
/// `glslangValidator`.
fn spirv_of(form: Form) -> Option<Vec<u8>> {
    static MADE: OnceLock<[Option<Vec<u8>>; 2]> = OnceLock::new();
    let made = MADE.get_or_init(|| {
        let Some(glslang) = sdk_bin()
            .map(|b| b.join("glslangValidator.exe"))
            .filter(|p| p.is_file())
        else {
            eprintln!("skipped: no glslangValidator.exe (the Vulkan SDK's)");
            return [None, None];
        };
        [Form::Root, Form::Heap].map(|form| {
            let (head, scene) = match form {
                Form::Root => (ROOT_HEAD, "accelerationStructureEXT(p.scene)"),
                Form::Heap => (HEAP_HEAD, "heap[p.table]"),
            };
            let src = temp("rt.comp");
            let out = temp("rt.spv");
            std::fs::write(&src, GLSL.replace("HEAD", head).replace("SCENE", scene)).ok()?;
            let done = std::process::Command::new(&glslang)
                .args(["-V", "--target-env", "vulkan1.3", "-S", "comp", "-o"])
                .arg(&out)
                .arg(&src)
                .output()
                .ok()?;
            let _ = std::fs::remove_file(&src);
            if !done.status.success() {
                panic!("glslang: {}", String::from_utf8_lossy(&done.stdout));
            }
            let bytes = std::fs::read(&out).ok()?;
            let _ = std::fs::remove_file(&out);
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Some(words_bytes(&with_notes(words, &["larp.block 24 0"])))
        })
    });
    made[form as usize].clone()
}

// ---------------------------------------------------------------------
// Scenes, and where their rays hit as the CPU computes it.

type Transform = [f32; 12];

const IDENTITY: Transform = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];

/// A transform scaling x and y by `s`, turning a quarter turn about z
/// `quarter` times, then moving by `t`.
fn place(s: f32, quarter: u32, t: [f32; 3]) -> Transform {
    let (c, n) = match quarter % 4 {
        0 => (1., 0.),
        1 => (0., 1.),
        2 => (-1., 0.),
        _ => (0., -1.),
    };
    [
        c * s,
        -n * s,
        0.,
        t[0],
        n * s,
        c * s,
        0.,
        t[1],
        0.,
        0.,
        1.,
        t[2],
    ]
}

fn apply(m: &Transform, p: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| {
        m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3]
    })
}

/// One triangle geometry: vertices, 16-bit indices or none, a transform
/// or none.
#[derive(Clone)]
struct Geometry {
    vertices: Vec<[f32; 3]>,
    indices: Option<Vec<u16>>,
    transform: Option<Transform>,
}

impl Geometry {
    fn triangles(&self) -> Vec<[[f32; 3]; 3]> {
        let at = |i: usize| {
            let v = self.vertices[i];
            self.transform.as_ref().map_or(v, |m| apply(m, v))
        };
        match &self.indices {
            Some(ix) => ix
                .chunks_exact(3)
                .map(|t| [at(t[0] as usize), at(t[1] as usize), at(t[2] as usize)])
                .collect(),
            None => (0..self.vertices.len() / 3)
                .map(|t| [at(3 * t), at(3 * t + 1), at(3 * t + 2)])
                .collect(),
        }
    }
}

#[derive(Clone)]
struct Instance {
    bottom: usize,
    transform: Transform,
    id: u32,
    mask: u8,
}

#[derive(Clone)]
struct Scene {
    bottoms: Vec<Vec<Geometry>>,
    instances: Vec<Instance>,
}

/// A square of two triangles in z = 0, indexed.
fn square() -> Geometry {
    Geometry {
        vertices: vec![[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]],
        indices: Some(vec![0, 1, 2, 0, 2, 3]),
        transform: None,
    }
}

/// A triangle in z = 0, not indexed, moved by `transform`.
fn triangle(transform: Option<Transform>) -> Geometry {
    Geometry {
        vertices: vec![[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]],
        indices: None,
        transform,
    }
}

/// Two bottom levels (a square; a triangle and a smaller one moved by
/// its geometry's transform), instanced five times: moved, scaled,
/// turned, and one with a mask the rays do not have.
fn scene() -> Scene {
    Scene {
        bottoms: vec![
            vec![square()],
            vec![
                triangle(None),
                triangle(Some(place(0.5, 0, [2., 0., 0.25]))),
            ],
        ],
        instances: vec![
            Instance {
                bottom: 0,
                transform: place(1., 0, [0., 0., 5.]),
                id: 10,
                mask: 0xff,
            },
            Instance {
                bottom: 0,
                transform: place(0.5, 0, [4., 0., 3.]),
                id: 11,
                mask: 0x01,
            },
            Instance {
                bottom: 1,
                transform: place(1., 0, [0., 3.5, 2.]),
                id: 12,
                mask: 0xff,
            },
            Instance {
                bottom: 1,
                transform: place(1.25, 1, [-4., 2.5, 6.]),
                id: 0x00ab_cdef,
                mask: 0x03,
            },
            Instance {
                bottom: 0,
                transform: place(1., 0, [-4., -1., 1.]),
                id: 14,
                mask: 0x02,
            },
        ],
    }
}

/// A ray's hit as the shader writes it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Hit {
    t: f32,
    id: u32,
    index: u32,
    primitive: u32,
    geometry: u32,
    u: f32,
    v: f32,
}

fn hits(out: &[u32]) -> Vec<Option<Hit>> {
    out.chunks_exact(PER_RAY)
        .map(|w| {
            (w[0] == 1).then(|| Hit {
                t: f32::from_bits(w[1]),
                id: w[2],
                index: w[3],
                primitive: w[4],
                geometry: w[5],
                u: f32::from_bits(w[6]),
                v: f32::from_bits(w[7]),
            })
        })
        .collect()
}

/// Ray `i`'s origin, as the shaders compute it (exact in floats).
fn origin(i: u32) -> [f32; 3] {
    [
        (i % 16) as f32 * 0.75 - 5.9375,
        (i / 16) as f32 * 0.5 - 2.03125,
        -10.,
    ]
}

/// What ray `i` hits with mask `mask`: `Some(None)` a miss, `None` where
/// it passes within a hair of an edge or two hits are as near (either
/// answer is right).
fn expect(scene: &Scene, i: u32, mask: u8) -> Option<Option<Hit>> {
    const HAIR: f32 = 1e-3;
    let [x, y, z0] = origin(i);
    let mut found: Vec<Hit> = Vec::new();
    for (index, inst) in scene.instances.iter().enumerate() {
        if inst.mask & mask == 0 {
            continue;
        }
        for (g, geometry) in scene.bottoms[inst.bottom].iter().enumerate() {
            for (p, tri) in geometry.triangles().iter().enumerate() {
                let w = tri.map(|v| apply(&inst.transform, v));
                // Every triangle lies in a plane of constant z.
                let (e1, e2) = (
                    [w[1][0] - w[0][0], w[1][1] - w[0][1]],
                    [w[2][0] - w[0][0], w[2][1] - w[0][1]],
                );
                let d = [x - w[0][0], y - w[0][1]];
                let det = e1[0] * e2[1] - e1[1] * e2[0];
                let u = (d[0] * e2[1] - d[1] * e2[0]) / det;
                let v = (e1[0] * d[1] - e1[1] * d[0]) / det;
                let inside = u >= 0. && v >= 0. && u + v <= 1.;
                let near = |a: f32| a.abs() < HAIR;
                if near(u) || near(v) || near(1. - u - v) {
                    return None;
                }
                if inside {
                    found.push(Hit {
                        t: w[0][2] - z0,
                        id: inst.id,
                        index: index as u32,
                        primitive: p as u32,
                        geometry: g as u32,
                        u,
                        v,
                    });
                }
            }
        }
    }
    found.sort_by(|a, b| a.t.total_cmp(&b.t));
    if found.len() > 1 && found[1].t - found[0].t < HAIR {
        return None;
    }
    Some(found.first().copied())
}

/// Whether two hits are the same within a float's error.
fn close(a: &Option<Hit>, b: &Option<Hit>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            let near = |x: f32, y: f32| (x - y).abs() < 1e-4;
            (a.id, a.index, a.primitive, a.geometry) == (b.id, b.index, b.primitive, b.geometry)
                && near(a.t, b.t)
                && near(a.u, b.u)
                && near(a.v, b.v)
        }
        _ => false,
    }
}

/// Asserts `out` hits what the CPU says of `scene` with `mask`, and that
/// enough rays were unambiguous and hit for that to mean something.
fn check_against_cpu(what: &str, scene: &Scene, mask: u8, out: &[u32]) {
    let got = hits(out);
    let mut checked = 0;
    let mut hit = 0;
    for i in 0..RAYS {
        let Some(want) = expect(scene, i, mask) else {
            continue;
        };
        checked += 1;
        hit += usize::from(want.is_some());
        assert!(
            close(&got[i as usize], &want),
            "{what}: ray {i} at {:?} hit {:?}, the CPU says {want:?}",
            origin(i),
            got[i as usize]
        );
    }
    eprintln!("{what}: {checked} rays as the CPU says, {hit} of them hits");
    assert!(checked > 200 && hit > 20, "{what}: too few rays checked");
}

/// Asserts every host's rays hit alike, and returns one host's output.
fn same_hits(what: &str, results: &[(Host, Vec<u32>)]) -> Option<Vec<u32>> {
    let (first_host, first) = results.first()?;
    let a = hits(first);
    for (host, out) in &results[1..] {
        let b = hits(out);
        for i in 0..RAYS as usize {
            assert!(
                close(&a[i], &b[i]),
                "{what}: ray {i}: {first_host:?} {:?}, {host:?} {:?}",
                a[i],
                b[i]
            );
        }
        eprintln!("{what}: {host:?} hits as {first_host:?} does");
    }
    Some(first.clone())
}

// ---------------------------------------------------------------------
// The hosts' side.

/// What a body works with: the device, its queue, a fence.
struct Gpu {
    host: Host,
    device: ID3D12Device,
    device5: ID3D12Device5,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: std::cell::Cell<u64>,
    /// Buffers the recordings use, kept until they have run.
    keep: std::cell::RefCell<Vec<ID3D12Resource>>,
}

/// The shader of `host` in `form`: `None` where it cannot be made there.
fn shader(host: Host, form: Form) -> Option<Vec<u8>> {
    match host {
        Host::D3d12 => dxil(),
        Host::Vulkan => spirv_of(form),
    }
}

/// A buffer of `width` bytes in a heap of `kind` in `state`, with unordered
/// access in the card's memory.
fn buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    width: u64,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let flags = if kind == D3D12_HEAP_TYPE_DEFAULT {
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    } else {
        D3D12_RESOURCE_FLAG_NONE
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation.
    unsafe {
        device.CreateCommittedResource(
            &heap(kind),
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(width, flags),
            state,
            None,
            &mut made,
        )
    }
    .expect("a buffer");
    made.expect("a buffer")
}

/// A buffer for structures, `width` bytes.
fn structures(device: &ID3D12Device, width: u64) -> ID3D12Resource {
    buffer(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        width,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
    )
}

/// An unordered-access barrier of `b`.
fn uav(list: &ID3D12GraphicsCommandList, b: &ID3D12Resource) {
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    barrier.Anonymous.UAV = std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
        pResource: std::mem::ManuallyDrop::new(Some(b.clone())),
    });
    // SAFETY: a live list and buffer.
    unsafe {
        list.ResourceBarrier(std::slice::from_ref(&barrier));
        std::mem::ManuallyDrop::drop(&mut (*barrier.Anonymous.UAV).pResource);
    }
}

fn bytes_of<T: Copy>(v: &[T]) -> Vec<u8> {
    // SAFETY: plain data, read as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
        .to_vec()
}

/// One bottom level's geometry descriptions, its inputs in `upload` at
/// `base`.
struct Bottom {
    geometries: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
}

impl Bottom {
    fn inputs(
        &self,
        flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    ) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: flags,
            NumDescs: self.geometries.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: self.geometries.as_ptr(),
            },
        }
    }
}

fn top_inputs(
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    count: u32,
    at: u64,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: flags,
        NumDescs: count,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: at },
    }
}

/// The instance descriptions of `scene`, bottom level `b` at `at[b]`.
fn instance_descs(scene: &Scene, at: &[u64]) -> Vec<D3D12_RAYTRACING_INSTANCE_DESC> {
    scene
        .instances
        .iter()
        .map(|i| D3D12_RAYTRACING_INSTANCE_DESC {
            Transform: i.transform,
            _bitfield1: (i.id & 0x00ff_ffff) | (u32::from(i.mask) << 24),
            _bitfield2: 0,
            AccelerationStructure: at[i.bottom],
        })
        .collect()
}

impl Gpu {
    /// The device, where it has ray tracing tier 1.1 (else `None`, said).
    fn new(host: Host, device: &ID3D12Device) -> Option<Self> {
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: a plain query into a struct of its size.
        let asked = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o5).cast(),
                size_of_val(&o5) as u32,
            )
        };
        if asked.is_err() || o5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
            eprintln!(
                "skipped on {host:?}: no ray tracing tier 1.1 ({:?})",
                o5.RaytracingTier
            );
            return None;
        }
        Some(Self {
            host,
            device: device.clone(),
            device5: device.cast().expect("ID3D12Device5"),
            queue: queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT),
            fence: fence(device, 0),
            value: std::cell::Cell::new(0),
            keep: Default::default(),
        })
    }

    /// Records `f` on a list, runs it and waits for it.
    fn run(&self, f: impl FnOnce(&ID3D12GraphicsCommandList4)) {
        let (_allocator, l) = list(&self.device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        f(&l.cast().expect("ID3D12GraphicsCommandList4"));
        let v = self.value.get() + 1;
        self.value.set(v);
        submit(&self.queue, &l, &self.fence, v);
        wait(&self.fence, v);
        self.keep.borrow_mut().clear();
    }

    fn prebuild(
        &self,
        inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    ) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: inputs whose descriptions live through the call.
        unsafe {
            self.device5
                .GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut info)
        };
        info
    }

    /// The geometry of `scene` in an upload buffer, kept: each bottom
    /// level's descriptions.
    fn upload(&self, scene: &Scene) -> (ID3D12Resource, Vec<Bottom>) {
        let mut bytes: Vec<u8> = Vec::new();
        let mut put = |b: &[u8]| {
            let at = bytes.len().next_multiple_of(16);
            bytes.resize(at, 0);
            bytes.extend_from_slice(b);
            at as u64
        };
        let mut places = Vec::new();
        for bottom in &scene.bottoms {
            let mut list = Vec::new();
            for g in bottom {
                let v = put(&bytes_of(&g.vertices));
                let i = g.indices.as_ref().map(|ix| put(&bytes_of(ix)));
                let t = g.transform.as_ref().map(|m| put(&bytes_of(m)));
                list.push((v, i, t));
            }
            places.push(list);
        }
        let upload = buffer(
            &self.device,
            D3D12_HEAP_TYPE_UPLOAD,
            bytes.len() as u64,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        write(&upload, 0, &bytes);
        let base = address(&upload);
        let bottoms = scene
            .bottoms
            .iter()
            .zip(places)
            .map(|(bottom, places)| Bottom {
                geometries: bottom
                    .iter()
                    .zip(places)
                    .map(|(g, (v, i, t))| D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                                Transform3x4: t.map_or(0, |t| base + t),
                                IndexFormat: if i.is_some() {
                                    DXGI_FORMAT_R16_UINT
                                } else {
                                    DXGI_FORMAT_UNKNOWN
                                },
                                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                                IndexCount: g.indices.as_ref().map_or(0, |ix| ix.len() as u32),
                                VertexCount: g.vertices.len() as u32,
                                IndexBuffer: i.map_or(0, |i| base + i),
                                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: base + v,
                                    StrideInBytes: 12,
                                },
                            },
                        },
                    })
                    .collect(),
            })
            .collect();
        (upload, bottoms)
    }

    /// An upload buffer of `scene`'s instances, bottom level `b` at
    /// `at[b]`.
    fn instances(&self, scene: &Scene, at: &[u64]) -> ID3D12Resource {
        let descs = instance_descs(scene, at);
        let b = buffer(
            &self.device,
            D3D12_HEAP_TYPE_UPLOAD,
            (descs.len() * 64) as u64,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        write(&b, 0, &bytes_of(&descs));
        b
    }

    /// A scratch buffer of `bytes`.
    fn scratch(&self, bytes: u64) -> ID3D12Resource {
        buffer(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            bytes.max(256),
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
    }

    /// Traces the rays through the top level at `top` (in `holder`), with
    /// `mask`, the structure as `form` gives it; the output's dwords, or
    /// `None` where the shader cannot be made here.
    fn trace(&self, form: Form, top: u64, mask: u8) -> Option<Vec<u32>> {
        let code = shader(self.host, form)?;
        let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0)];
        let params = [
            match form {
                Form::Root => root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 0),
                Form::Heap => table(&ranges),
            },
            root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0),
            constants(0, 0, 1),
        ];
        let rs = root_signature(&self.device, &params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE);
        let pso = match compute_pso(&self.device, &rs, &code, &[]) {
            Ok(p) => p,
            Err(e) if self.host == Host::D3d12 => {
                eprintln!(
                    "skipped on D3D12: the ray-query pipeline was refused ({e}): unsigned DXIL?"
                );
                return None;
            }
            Err(e) => panic!("a ray-query pipeline: {e}"),
        };
        let out = output(&self.device, RAYS as usize * PER_RAY);
        let heap = view_heap(&self.device, self.host, 4)?;
        if form == Form::Heap {
            // SAFETY: a live heap; a structure view names no resource.
            unsafe {
                let start = heap.GetCPUDescriptorHandleForHeapStart();
                let inc = self
                    .device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_UNKNOWN,
                    ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        RaytracingAccelerationStructure:
                            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: top },
                    },
                };
                self.device.CreateShaderResourceView(
                    None,
                    Some(&desc),
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: start.ptr + 3 * inc as usize,
                    },
                );
            }
        }
        let (_allocator, l) = list(&self.device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        // SAFETY: live objects; the structure was built and its build
        // finished on this queue before.
        unsafe {
            l.SetDescriptorHeaps(&heaps_of(&heap));
            l.SetComputeRootSignature(&rs);
            l.SetPipelineState(&pso);
            match form {
                Form::Root => l.SetComputeRootShaderResourceView(0, top),
                Form::Heap => {
                    l.SetComputeRootDescriptorTable(0, gpu_handle(&self.device, &heap, 3))
                }
            }
            l.SetComputeRootUnorderedAccessView(1, address(&out));
            l.SetComputeRoot32BitConstant(2, u32::from(mask), 0);
            l.Dispatch(RAYS / 64, 1, 1);
        }
        let mut done = finish(&self.device, &l, &[(&out, RAYS as usize * PER_RAY)]);
        Some(done.remove(0))
    }

    /// Records the builds of `bottoms` at `at` and of a top level of
    /// `scene` over them at `top`, with `flags`, each with its barrier;
    /// the buffers it needs are kept until the list has run.
    #[allow(clippy::too_many_arguments)]
    fn build_scene(
        &self,
        l: &ID3D12GraphicsCommandList4,
        scene: &Scene,
        bottoms: &[Bottom],
        at: &[u64],
        holder: &ID3D12Resource,
        top: u64,
        flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    ) {
        let mut scratch_bytes = 0u64;
        for b in bottoms {
            scratch_bytes =
                scratch_bytes.max(self.prebuild(&b.inputs(flags)).ScratchDataSizeInBytes);
        }
        let n = scene.instances.len() as u32;
        let instances = self.instances(scene, at);
        let tops = top_inputs(flags, n, address(&instances));
        scratch_bytes = scratch_bytes.max(self.prebuild(&tops).ScratchDataSizeInBytes);
        let scratch: Vec<ID3D12Resource> = (0..bottoms.len())
            .map(|_| self.scratch(scratch_bytes))
            .collect();
        let top_scratch = self.scratch(scratch_bytes);
        for ((b, &dest), s) in bottoms.iter().zip(at).zip(&scratch) {
            let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: dest,
                Inputs: b.inputs(flags),
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: address(s),
            };
            // SAFETY: an open list; inputs, scratch and destination live
            // until it has run.
            unsafe { l.BuildRaytracingAccelerationStructure(&desc, None) };
        }
        uav(&l.cast().unwrap(), holder);
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: top,
            Inputs: tops,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: address(&top_scratch),
        };
        // SAFETY: as above.
        unsafe { l.BuildRaytracingAccelerationStructure(&desc, None) };
        uav(&l.cast().unwrap(), holder);
        let mut keep = self.keep.borrow_mut();
        keep.extend(scratch);
        keep.push(top_scratch);
        keep.push(instances);
    }

    /// The sizes `scene`'s bottom levels and top level need with `flags`,
    /// each on 256 bytes: offsets of the bottom levels in one buffer, the
    /// top level's offset after them, and the buffer's size.
    fn layout(
        &self,
        scene: &Scene,
        bottoms: &[Bottom],
        flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    ) -> (Vec<u64>, u64, u64) {
        let mut at = 0u64;
        let mut offsets = Vec::new();
        for b in bottoms {
            offsets.push(at);
            at += self
                .prebuild(&b.inputs(flags))
                .ResultDataMaxSizeInBytes
                .next_multiple_of(256);
        }
        let top = at;
        let tops = top_inputs(flags, scene.instances.len() as u32, 0x1000);
        at += self
            .prebuild(&tops)
            .ResultDataMaxSizeInBytes
            .next_multiple_of(256);
        (offsets, top, at)
    }
}

/// Runs `body` on each host with ray tracing, and gives what each host
/// that ran it gave.
fn each<R>(body: impl Fn(&Gpu) -> Option<R>) -> Vec<(Host, R)> {
    if spirv_of(Form::Root).is_none() {
        return Vec::new();
    }
    run(|host, device| {
        let gpu = Gpu::new(host, device)?;
        body(&gpu)
    })
    .into_iter()
    .filter_map(|(h, r)| Some((h, r?)))
    .collect()
}

// ---------------------------------------------------------------------
// The tests.

#[test]
fn rays_through_two_bottom_levels_instanced_with_transforms_and_masks_hit_what_the_cpu_says() {
    let scene = scene();
    for form in [Form::Root, Form::Heap] {
        let results = each(|gpu| {
            let (_upload, bottoms) = gpu.upload(&scene);
            let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
            let (offsets, top_at, size) = gpu.layout(&scene, &bottoms, flags);
            let holder = structures(&gpu.device, size);
            let base = address(&holder);
            let at: Vec<u64> = offsets.iter().map(|o| base + o).collect();
            gpu.run(|l| gpu.build_scene(l, &scene, &bottoms, &at, &holder, base + top_at, flags));
            let all = gpu.trace(form, base + top_at, 0xff)?;
            let one = gpu.trace(form, base + top_at, 0x01)?;
            Some((all, one))
        });
        let all: Vec<_> = results.iter().map(|(h, r)| (*h, r.0.clone())).collect();
        let one: Vec<_> = results.iter().map(|(h, r)| (*h, r.1.clone())).collect();
        if let Some(out) = same_hits(&format!("{form:?}, mask ff"), &all) {
            check_against_cpu(&format!("{form:?}, mask ff"), &scene, 0xff, &out);
        }
        if let Some(out) = same_hits(&format!("{form:?}, mask 01"), &one) {
            check_against_cpu(&format!("{form:?}, mask 01"), &scene, 0x01, &out);
        }
    }
}

#[test]
fn updates_in_place_follow_moved_vertices_and_moved_instances() {
    let scene = scene();
    // The square's corner moved up and over, and every instance moved.
    let mut moved = scene.clone();
    moved.bottoms[0][0].vertices[2] = [1.5, 1.25, 0.];
    for inst in &mut moved.instances {
        inst.transform[3] += 0.5;
        inst.transform[11] += 1.0;
    }
    let results = each(|gpu| {
        let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        let (upload, bottoms) = gpu.upload(&scene);
        let (offsets, top_at, size) = gpu.layout(&scene, &bottoms, flags);
        let holder = structures(&gpu.device, size);
        let base = address(&holder);
        let at: Vec<u64> = offsets.iter().map(|o| base + o).collect();
        let top = base + top_at;
        gpu.run(|l| gpu.build_scene(l, &scene, &bottoms, &at, &holder, top, flags));
        let before = gpu.trace(Form::Root, top, 0xff)?;
        // The new vertices where the old ones were: the same descriptions.
        // SAFETY: the description's member is the triangles'.
        let v_at = unsafe {
            bottoms[0].geometries[0]
                .Anonymous
                .Triangles
                .VertexBuffer
                .StartAddress
        } - address(&upload);
        write(
            &upload,
            v_at as usize,
            &bytes_of(&moved.bottoms[0][0].vertices),
        );
        let update = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(
            flags.0 | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0,
        );
        let instances = gpu.instances(&moved, &at);
        let n = moved.instances.len() as u32;
        let scratch = gpu.scratch(
            gpu.prebuild(&bottoms[0].inputs(flags))
                .UpdateScratchDataSizeInBytes,
        );
        let scratch2 = gpu.scratch(
            gpu.prebuild(&top_inputs(flags, n, 0x1000))
                .UpdateScratchDataSizeInBytes,
        );
        gpu.run(|l| {
            // SAFETY: an open list; everything lives until it has run.
            unsafe {
                l.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: at[0],
                        Inputs: bottoms[0].inputs(update),
                        SourceAccelerationStructureData: at[0],
                        ScratchAccelerationStructureData: address(&scratch),
                    },
                    None,
                );
                uav(&l.cast().unwrap(), &holder);
                l.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: top,
                        Inputs: top_inputs(update, n, address(&instances)),
                        SourceAccelerationStructureData: top,
                        ScratchAccelerationStructureData: address(&scratch2),
                    },
                    None,
                );
                uav(&l.cast().unwrap(), &holder);
            }
        });
        let after = gpu.trace(Form::Root, top, 0xff)?;
        drop((instances, scratch, scratch2, upload));
        Some((before, after))
    });
    let before: Vec<_> = results.iter().map(|(h, r)| (*h, r.0.clone())).collect();
    let after: Vec<_> = results.iter().map(|(h, r)| (*h, r.1.clone())).collect();
    if let Some(out) = same_hits("before the update", &before) {
        check_against_cpu("before the update", &scene, 0xff, &out);
    }
    if let Some(out) = same_hits("after the update", &after) {
        check_against_cpu("after the update", &moved, 0xff, &out);
    }
}

#[test]
fn a_clone_and_a_compacted_copy_trace_as_the_original_with_the_size_post_build_information_gave() {
    let scene = scene();
    let results = each(|gpu| {
        let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
        let (_upload, bottoms) = gpu.upload(&scene);
        let (offsets, top_at, size) = gpu.layout(&scene, &bottoms, flags);
        let holder = structures(&gpu.device, size);
        let base = address(&holder);
        let at: Vec<u64> = offsets.iter().map(|o| base + o).collect();
        // The post-build information of each bottom level's build.
        let post = output(&gpu.device, 2 * bottoms.len());
        let scratch_bytes = bottoms
            .iter()
            .map(|b| gpu.prebuild(&b.inputs(flags)).ScratchDataSizeInBytes)
            .max()
            .unwrap();
        let scratch: Vec<_> = bottoms.iter().map(|_| gpu.scratch(scratch_bytes)).collect();
        let (_allocator, l) = list(&gpu.device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let l4: ID3D12GraphicsCommandList4 = l.cast().unwrap();
        for (k, (b, s)) in bottoms.iter().zip(&scratch).enumerate() {
            let info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: address(&post) + 8 * k as u64,
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            };
            // SAFETY: an open list; everything lives until it has run.
            unsafe {
                l4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: at[k],
                        Inputs: b.inputs(flags),
                        SourceAccelerationStructureData: 0,
                        ScratchAccelerationStructureData: address(s),
                    },
                    Some(&[info]),
                )
            };
        }
        let sizes: Vec<u64> = finish(&gpu.device, &l, &[(&post, 2 * bottoms.len())])
            .remove(0)
            .chunks_exact(2)
            .map(|w| u64::from(w[0]) | (u64::from(w[1]) << 32))
            .collect();
        for (k, b) in bottoms.iter().enumerate() {
            let max = gpu.prebuild(&b.inputs(flags)).ResultDataMaxSizeInBytes;
            eprintln!(
                "{:?}: bottom level {k}: {} bytes compacted of {max}",
                gpu.host, sizes[k]
            );
            assert!(
                sizes[k] > 0 && sizes[k] <= max,
                "a compacted size {} of {max}",
                sizes[k]
            );
        }
        // Each bottom level cloned into a buffer of its own, and compacted
        // into another of the size post-build information gave.
        let clones: Vec<_> = bottoms
            .iter()
            .map(|b| {
                structures(
                    &gpu.device,
                    gpu.prebuild(&b.inputs(flags)).ResultDataMaxSizeInBytes,
                )
            })
            .collect();
        let compacts: Vec<_> = sizes.iter().map(|&s| structures(&gpu.device, s)).collect();
        let tops = structures(&gpu.device, 2 * (size - top_at).next_multiple_of(256));
        let tops_at = address(&tops);
        let clone_at: Vec<u64> = clones.iter().map(address).collect();
        let compact_at: Vec<u64> = compacts.iter().map(address).collect();
        let half = (size - top_at).next_multiple_of(256);
        gpu.run(|l| {
            for k in 0..bottoms.len() {
                // SAFETY: an open list; the sources are built.
                unsafe {
                    l.CopyRaytracingAccelerationStructure(
                        clone_at[k],
                        at[k],
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE,
                    );
                    l.CopyRaytracingAccelerationStructure(
                        compact_at[k],
                        at[k],
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
                    );
                }
            }
            let gl: ID3D12GraphicsCommandList = l.cast().unwrap();
            for b in clones.iter().chain(&compacts) {
                uav(&gl, b);
            }
            let n = scene.instances.len() as u32;
            for (k, bottoms_at) in [&clone_at, &compact_at].into_iter().enumerate() {
                let instances = gpu.instances(&scene, bottoms_at);
                let scratch = gpu.scratch(
                    gpu.prebuild(&top_inputs(flags, n, 0x1000))
                        .ScratchDataSizeInBytes,
                );
                // SAFETY: as above.
                unsafe {
                    l.BuildRaytracingAccelerationStructure(
                        &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                            DestAccelerationStructureData: tops_at + k as u64 * half,
                            Inputs: top_inputs(flags, n, address(&instances)),
                            SourceAccelerationStructureData: 0,
                            ScratchAccelerationStructureData: address(&scratch),
                        },
                        None,
                    )
                };
                gpu.keep.borrow_mut().extend([instances, scratch]);
            }
            uav(&gl, &tops);
        });
        // The originals' buffer goes: the copies stand alone.
        drop(holder);
        let cloned = gpu.trace(Form::Root, tops_at, 0xff)?;
        let compacted = gpu.trace(Form::Heap, tops_at + half, 0xff)?;
        drop((clones, compacts, tops, scratch));
        Some((cloned, compacted))
    });
    for (k, what) in ["cloned", "compacted"].into_iter().enumerate() {
        let r: Vec<_> = results
            .iter()
            .map(|(h, r)| (*h, if k == 0 { r.0.clone() } else { r.1.clone() }))
            .collect();
        if let Some(out) = same_hits(what, &r) {
            check_against_cpu(what, &scene, 0xff, &out);
        }
    }
}

#[test]
fn a_rebuild_at_the_same_address_replaces_the_structure_there() {
    let first = scene();
    // The same top level over bottom levels of other shapes, built where
    // the first ones were: the second scene's bottom level 0 is the first's
    // 1 and the other way round.
    let mut second = first.clone();
    second.bottoms.swap(0, 1);
    second.bottoms[1].push(triangle(Some(place(0.25, 2, [-2., 0., -0.25]))));
    let results = each(|gpu| {
        let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
        let (_u1, b1) = gpu.upload(&first);
        let (_u2, b2) = gpu.upload(&second);
        // One slot a bottom level, large enough for either scene's, and the
        // top level after them.
        let (_, top1, size1) = gpu.layout(&first, &b1, flags);
        let (_, top2, size2) = gpu.layout(&second, &b2, flags);
        let slot = b1
            .iter()
            .chain(&b2)
            .map(|b| {
                gpu.prebuild(&b.inputs(flags))
                    .ResultDataMaxSizeInBytes
                    .next_multiple_of(256)
            })
            .max()
            .unwrap();
        let holder = structures(&gpu.device, 2 * slot + (size1 - top1).max(size2 - top2));
        let base = address(&holder);
        let at = [base, base + slot];
        let top = base + 2 * slot;
        gpu.run(|l| gpu.build_scene(l, &first, &b1, &at, &holder, top, flags));
        let a = gpu.trace(Form::Heap, top, 0xff)?;
        gpu.run(|l| gpu.build_scene(l, &second, &b2, &at, &holder, top, flags));
        let b = gpu.trace(Form::Heap, top, 0xff)?;
        Some((a, b))
    });
    for (k, (what, scene)) in [("first build", &first), ("rebuild", &second)]
        .into_iter()
        .enumerate()
    {
        let r: Vec<_> = results
            .iter()
            .map(|(h, r)| (*h, if k == 0 { r.0.clone() } else { r.1.clone() }))
            .collect();
        if let Some(out) = same_hits(what, &r) {
            check_against_cpu(what, scene, 0xff, &out);
        }
    }
}

#[test]
fn many_small_bottom_levels_in_one_buffer_at_different_offsets_are_each_found_by_address() {
    // 24 triangles, each a bottom level of its own, in a row of 6 by 4.
    let scene = Scene {
        bottoms: (0..24)
            .map(|k| {
                vec![triangle(Some(place(
                    0.8,
                    k % 4,
                    [
                        (k % 6) as f32 * 2. - 5.,
                        (k / 6) as f32 * 2. - 1.5,
                        k as f32 * 0.125,
                    ],
                )))]
            })
            .collect(),
        instances: (0..24)
            .map(|k| Instance {
                bottom: k,
                transform: IDENTITY,
                id: 100 + k as u32,
                mask: 0xff,
            })
            .collect(),
    };
    let results = each(|gpu| {
        let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
        let (_upload, bottoms) = gpu.upload(&scene);
        let (offsets, top_at, size) = gpu.layout(&scene, &bottoms, flags);
        let holder = structures(&gpu.device, size);
        let base = address(&holder);
        let at: Vec<u64> = offsets.iter().map(|o| base + o).collect();
        gpu.run(|l| gpu.build_scene(l, &scene, &bottoms, &at, &holder, base + top_at, flags));
        gpu.trace(Form::Root, base + top_at, 0xff)
    });
    if let Some(out) = same_hits("many bottom levels", &results) {
        check_against_cpu("many bottom levels", &scene, 0xff, &out);
    }
}

#[test]
fn a_structure_in_a_reserved_buffer_is_built_traced_and_rebuilt_after_its_tiles_move() {
    let scene = scene();
    let results = each(|gpu| {
        let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
        let (_upload, bottoms) = gpu.upload(&scene);
        let (offsets, top_at, size) = gpu.layout(&scene, &bottoms, flags);
        let tile = 64u64 << 10;
        let tiles = size.div_ceil(tile) as u32;
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        let r = unsafe {
            gpu.device.CreateReservedResource(
                &buffer_desc(
                    u64::from(tiles) * tile,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ),
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                None,
                &mut made,
            )
        };
        let Some(holder) = r.as_ref().ok().and(made) else {
            eprintln!(
                "skipped on {:?}: no reserved buffer for structures ({r:?})",
                gpu.host
            );
            return None;
        };
        let mut tile_heap: Option<ID3D12Heap> = None;
        // SAFETY: plain object creation.
        unsafe {
            gpu.device.CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: 2 * u64::from(tiles) * tile,
                    Properties: heap(D3D12_HEAP_TYPE_DEFAULT),
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                },
                &mut tile_heap,
            )
        }
        .expect("a heap");
        let tile_heap = tile_heap.expect("a heap");
        let map = |first_heap_tile: u32, null: bool| {
            let start = D3D12_TILED_RESOURCE_COORDINATE::default();
            let region = D3D12_TILE_REGION_SIZE {
                NumTiles: tiles,
                ..Default::default()
            };
            let flag = if null {
                D3D12_TILE_RANGE_FLAG_NULL
            } else {
                D3D12_TILE_RANGE_FLAG_NONE
            };
            // SAFETY: a live queue, reserved buffer and heap; the range
            // lies in both.
            unsafe {
                gpu.queue.UpdateTileMappings(
                    &holder,
                    1,
                    Some(&start),
                    Some(&region),
                    &tile_heap,
                    1,
                    Some(&flag),
                    Some(&first_heap_tile),
                    Some(&tiles),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                )
            };
        };
        map(0, false);
        let base = address(&holder);
        let at: Vec<u64> = offsets.iter().map(|o| base + o).collect();
        gpu.run(|l| gpu.build_scene(l, &scene, &bottoms, &at, &holder, base + top_at, flags));
        let first = gpu.trace(Form::Root, base + top_at, 0xff)?;
        // Mapping tiles in or out of a structure buffer loses what they
        // held (D3D12's ray-tracing specification): unmapped, mapped to
        // other tiles of the heap, built again.
        map(0, true);
        map(tiles, false);
        gpu.run(|l| gpu.build_scene(l, &scene, &bottoms, &at, &holder, base + top_at, flags));
        let second = gpu.trace(Form::Heap, base + top_at, 0xff)?;
        Some((first, second))
    });
    for (k, what) in ["reserved", "reserved, tiles moved"]
        .into_iter()
        .enumerate()
    {
        let r: Vec<_> = results
            .iter()
            .map(|(h, r)| (*h, if k == 0 { r.0.clone() } else { r.1.clone() }))
            .collect();
        if let Some(out) = same_hits(what, &r) {
            check_against_cpu(what, &scene, 0xff, &out);
        }
    }
}

#[test]
fn prebuild_sizes_are_given_for_every_vertex_and_index_format_the_layer_builds_from() {
    // The formats `larp-gpu` passes (its `component`), each with no
    // indices, 16-bit and 32-bit ones; a top level of an array and of an
    // array of pointers.
    let formats = [
        DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R16G16B16A16_SNORM,
        DXGI_FORMAT_R16G16_SNORM,
        DXGI_FORMAT_R16G16B16A16_UNORM,
        DXGI_FORMAT_R16G16_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R8G8B8A8_SNORM,
        DXGI_FORMAT_R8G8_UNORM,
        DXGI_FORMAT_R8G8_SNORM,
    ];
    let results = run(|host, device| {
        let gpu = Gpu::new(host, device)?;
        let mut sizes = Vec::new();
        for f in formats {
            let stride = if f == DXGI_FORMAT_R10G10B10A2_UNORM {
                4
            } else {
                16
            };
            for index in [
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_R16_UINT,
                DXGI_FORMAT_R32_UINT,
            ] {
                let g = [D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                    Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                        Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                            Transform3x4: 0x1000,
                            IndexFormat: index,
                            VertexFormat: f,
                            IndexCount: if index == DXGI_FORMAT_UNKNOWN { 0 } else { 300 },
                            VertexCount: 300,
                            IndexBuffer: if index == DXGI_FORMAT_UNKNOWN {
                                0
                            } else {
                                0x1000
                            },
                            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                StartAddress: 0x1000,
                                StrideInBytes: stride,
                            },
                        },
                    },
                }];
                let info = gpu.prebuild(
                    &Bottom {
                        geometries: g.to_vec(),
                    }
                    .inputs(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE),
                );
                assert!(
                    info.ResultDataMaxSizeInBytes > 0
                        && info.ScratchDataSizeInBytes > 0
                        && (host == Host::D3d12 || info.UpdateScratchDataSizeInBytes > 0),
                    "{host:?}: {f:?} {index:?}: {info:?}"
                );
                if host == Host::Vulkan {
                    assert!(
                        info.ResultDataMaxSizeInBytes.is_multiple_of(256)
                            && info.ScratchDataSizeInBytes.is_multiple_of(256),
                        "{info:?}"
                    );
                }
                sizes.push(info.ResultDataMaxSizeInBytes);
            }
        }
        for layout in [
            D3D12_ELEMENTS_LAYOUT_ARRAY,
            D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS,
        ] {
            let mut t = top_inputs(
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
                1000,
                0x1000,
            );
            t.DescsLayout = layout;
            let info = gpu.prebuild(&t);
            assert!(
                info.ResultDataMaxSizeInBytes > 0,
                "{host:?}: {layout:?}: {info:?}"
            );
            sizes.push(info.ResultDataMaxSizeInBytes);
        }
        Some(sizes)
    });
    for (host, sizes) in results {
        eprintln!("{host:?}: result sizes {sizes:?}");
    }
}

#[test]
fn a_buffer_let_go_while_a_trace_through_its_structures_runs_lives_until_the_trace_is_done() {
    // D3D12 wants a resource the GPU uses kept alive, so this is ours
    // alone: the deferred-destruction rule keeps the buffer and its
    // structures until the queues have run past the trace, and the
    // validation layer sees every structure destroyed with the device.
    let scene = scene();
    let Some(spirv) = spirv_of(Form::Root) else {
        return;
    };
    on_vulkan_alone(|device| {
        let Some(gpu) = Gpu::new(Host::Vulkan, &device) else {
            return;
        };
        let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
        let (upload, bottoms) = gpu.upload(&scene);
        let (offsets, top_at, size) = gpu.layout(&scene, &bottoms, flags);
        let holder = structures(&gpu.device, size);
        let base = address(&holder);
        let at: Vec<u64> = offsets.iter().map(|o| base + o).collect();
        let top = base + top_at;
        let (_a, l) = list(&gpu.device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let l4: ID3D12GraphicsCommandList4 = l.cast().unwrap();
        gpu.build_scene(&l4, &scene, &bottoms, &at, &holder, top, flags);
        let params = [
            root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 0),
            root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0),
            constants(0, 0, 1),
        ];
        let rs = root_signature(&gpu.device, &params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE);
        let pso = compute_pso(&gpu.device, &rs, &spirv, &[]).expect("a pipeline");
        let out = output(&gpu.device, RAYS as usize * PER_RAY);
        let back = committed(
            &gpu.device,
            D3D12_HEAP_TYPE_READBACK,
            (RAYS as usize * PER_RAY * 4) as u64,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        // SAFETY: live objects until the wait below; the structures' buffer
        // is let go before it, as the test means.
        unsafe {
            l.SetComputeRootSignature(&rs);
            l.SetPipelineState(&pso);
            l.SetComputeRootShaderResourceView(0, top);
            l.SetComputeRootUnorderedAccessView(1, address(&out));
            l.SetComputeRoot32BitConstant(2, 0xff, 0);
            // Many dispatches, so the work is still running when the
            // buffer is let go.
            for _ in 0..64 {
                l.Dispatch(RAYS / 64, 1, 1);
            }
            transition(
                &l,
                &out,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            l.CopyResource(&back, &out);
        }
        submit(&gpu.queue, &l, &gpu.fence, 1);
        drop(l4);
        drop(l);
        drop(holder);
        gpu.keep.borrow_mut().clear();
        wait(&gpu.fence, 1);
        let words: Vec<u32> = read(&back, 0, RAYS as usize * PER_RAY * 4)
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        check_against_cpu("buffer let go", &scene, 0xff, &words);
        drop(upload);
    });
}

#[test]
fn ray_tracing_is_tier_1_1_on_ours_where_the_device_has_ray_queries() {
    on_vulkan_alone(|device| {
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: a plain query into a struct of its size.
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o5).cast(),
                size_of_val(&o5) as u32,
            )
        }
        .expect("OPTIONS5");
        eprintln!("ours: {o5:?}");
        assert!(
            o5.RaytracingTier == D3D12_RAYTRACING_TIER_1_1
                || o5.RaytracingTier == D3D12_RAYTRACING_TIER_NOT_SUPPORTED
        );
    });
}

/// A top level of no instances (its instance array at address 0, as the
/// layer builds the empty one it binds to programs whose structure was
/// never built) traces as a miss for every ray, by root address and
/// through the heap, and keeps the device.
#[test]
fn rays_through_a_top_level_of_no_instances_miss_everything() {
    for form in [Form::Root, Form::Heap] {
        let results = each(|gpu| {
            let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
            let inputs = top_inputs(flags, 0, 0);
            let info = gpu.prebuild(&inputs);
            let holder = structures(&gpu.device, info.ResultDataMaxSizeInBytes.max(256));
            let scratch = gpu.scratch(info.ScratchDataSizeInBytes);
            let top = address(&holder);
            gpu.run(|l| {
                let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: top,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: address(&scratch),
                };
                // SAFETY: an open list; the buffers hold what the
                // prebuild information asks.
                unsafe { l.BuildRaytracingAccelerationStructure(&desc, None) };
            });
            gpu.trace(form, top, 0xff)
        });
        if let Some(out) = same_hits(&format!("{form:?}, no instances"), &results) {
            assert!(
                out.iter().all(|&d| d == 0),
                "{form:?}: a hit in an empty scene"
            );
        }
    }
}

/// A device-loss report says of a root address in a structure's buffer
/// which structure that is: its level and size, as built here
/// ([`larp_vk::d3d12::crumbs::structure_at`]). Ours alone.
#[test]
fn an_address_in_a_structure_s_buffer_is_said_to_be_in_it_with_its_level_and_size() {
    let first = scene();
    each(|gpu| {
        if gpu.host != Host::Vulkan {
            return None;
        }
        let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
        let (_u, b) = gpu.upload(&first);
        let (offsets, top_at, size) = gpu.layout(&first, &b, flags);
        let holder = structures(&gpu.device, size);
        let base = address(&holder);
        let at: Vec<u64> = offsets.iter().map(|o| base + o).collect();
        let top = base + top_at;
        let before = larp_vk::d3d12::crumbs::structure_at(&gpu.device, top);
        gpu.run(|l| gpu.build_scene(l, &first, &b, &at, &holder, top, flags));
        let t = larp_vk::d3d12::crumbs::structure_at(&gpu.device, top + 8).expect("the top level");
        assert_eq!((t.address, t.top, t.inside), (top, Some(true), true));
        assert!(t.size > 0 && t.size <= size - top_at);
        let bottom =
            larp_vk::d3d12::crumbs::structure_at(&gpu.device, at[0]).expect("a bottom level");
        assert_eq!(
            (bottom.address, bottom.top, bottom.inside),
            (at[0], Some(false), true)
        );
        // Nothing was built there before.
        assert_eq!(before, None);
        Some(())
    });
}

/// A walk that commits nothing, then the committed intersection's instance
/// and primitive read without asking whether there is one, as HLSL lets a
/// shader do (`q.CommittedInstanceIndex()` after a miss) and the layer's
/// replacement programs do after every trace. SPIR-V calls those reads
/// undefined behaviour; through a top level of no instances AMD's driver
/// reads the instance's node at address 0 and the device is lost.
const GLSL_UNASKED: &str = r#"#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 64) in;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Out { uint v[]; };
layout(push_constant) uniform P { uint64_t scene; uint64_t out_; uint mask; } p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    vec3 origin = vec3(float(i % 16u) * 0.75 - 5.9375, float(i / 16u) * 0.5 - 2.03125, -10.0);
    rayQueryEXT q;
    rayQueryInitializeEXT(q, accelerationStructureEXT(p.scene), gl_RayFlagsNoneEXT, p.mask & 0xffu, origin, 0.0, vec3(0.0, 0.0, 1.0), 100.0);
    while (rayQueryProceedEXT(q)) {}
    Out o = Out(p.out_);
    uint b = i * 8u;
    o.v[b] = uint(rayQueryGetIntersectionTypeEXT(q, true));
    o.v[b + 1u] = floatBitsToUint(rayQueryGetIntersectionTEXT(q, true));
    o.v[b + 2u] = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(q, true));
    o.v[b + 3u] = uint(rayQueryGetIntersectionInstanceIdEXT(q, true));
    o.v[b + 4u] = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(q, true);
    o.v[b + 5u] = uint(rayQueryGetIntersectionGeometryIndexEXT(q, true));
    o.v[b + 6u] = uint(rayQueryGetIntersectionPrimitiveIndexEXT(q, true));
    o.v[b + 7u] = rayQueryGetIntersectionFrontFaceEXT(q, true) ? 1u : 0u;
}
"#;

/// [`GLSL_UNASKED`] as SPIR-V for ours; `None` without `glslangValidator`.
fn unasked_spirv() -> Option<Vec<u32>> {
    let glslang = sdk_bin()
        .map(|b| b.join("glslangValidator.exe"))
        .filter(|p| p.is_file())?;
    let src = temp("unasked.comp");
    let out = temp("unasked.spv");
    std::fs::write(&src, GLSL_UNASKED).ok()?;
    let done = std::process::Command::new(&glslang)
        .args(["-V", "--target-env", "vulkan1.3", "-S", "comp", "-o"])
        .arg(&out)
        .arg(&src)
        .output()
        .ok()?;
    let _ = std::fs::remove_file(&src);
    assert!(
        done.status.success(),
        "glslang: {}",
        String::from_utf8_lossy(&done.stdout)
    );
    let bytes = std::fs::read(&out).ok()?;
    let _ = std::fs::remove_file(&out);
    Some(
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
    )
}

/// The opcodes of a module's instructions, in order.
fn opcodes(words: &[u32]) -> Vec<u32> {
    let mut at = 5;
    let mut out = Vec::new();
    while at < words.len() {
        out.push(words[at] & 0xffff);
        at += (words[at] >> 16) as usize;
    }
    out
}

/// The host makes every read of a committed intersection that needs one
/// ask for the committed type first ([`larp_vk::d3d12::rayquery`]): the
/// module it makes of [`GLSL_UNASKED`] reads each of the six through a
/// call, is valid SPIR-V (`spirv-val`, where the SDK has it), and a module
/// with no such read is left as it is.
#[test]
fn committed_reads_are_made_through_a_check_of_the_committed_type() {
    let Some(words) = unasked_spirv() else {
        return eprintln!("skipped: no glslangValidator.exe (the Vulkan SDK's)");
    };
    let guarded = larp_vk::d3d12::rayquery::guard_committed_reads(&words)
        .expect("the module reads committed intersections");
    let ops = opcodes(&guarded);
    // OpFunctionCall in place of each of the six reads.
    assert_eq!(ops.iter().filter(|&&o| o == 57).count(), 6, "{ops:?}");
    // The committed type and T are read where they were.
    let before = opcodes(&words);
    for kept in [4479, 6018] {
        assert!(before.contains(&kept) && ops.contains(&kept), "{kept}");
    }
    if let Some(val) = sdk_bin()
        .map(|b| b.join("spirv-val.exe"))
        .filter(|p| p.is_file())
    {
        let file = temp("guarded.spv");
        let bytes: Vec<u8> = guarded.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&file, bytes).unwrap();
        let done = std::process::Command::new(val)
            .args(["--target-env", "vulkan1.3"])
            .arg(&file)
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&file);
        assert!(
            done.status.success(),
            "spirv-val: {}{}",
            String::from_utf8_lossy(&done.stdout),
            String::from_utf8_lossy(&done.stderr)
        );
    }
    // The test's other shader asks before it reads: each read is still
    // made through a call, which asks again (harmless).
    let asked = spirv_of(Form::Root).expect("glslang ran above");
    let asked: Vec<u32> = asked
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert!(larp_vk::d3d12::rayquery::guard_committed_reads(&asked).is_some());
    // A module without ray queries is left alone.
    let plain = d3d12_common::pipelines::spirv(
        "OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main \"main\"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%main = OpFunction %void None %fn
%entry = OpLabel
OpReturn
OpFunctionEnd
",
    );
    let plain: Vec<u32> = plain
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert!(larp_vk::d3d12::rayquery::guard_committed_reads(&plain).is_none());
}

/// [`GLSL_UNASKED`] through a top level of no instances (as the layer's
/// empty one, which it binds before the title has built a structure) keeps
/// the device, and the committed reads give null values for every ray;
/// through a scene the same reads give each hit's instance and primitive.
/// Without the host's checks this loses the device on AMD's driver with a
/// page fault at address 0.
#[test]
fn committed_reads_after_a_walk_through_a_top_level_of_no_instances_keep_the_device() {
    let Some(words) = unasked_spirv() else {
        return eprintln!("skipped: no glslangValidator.exe (the Vulkan SDK's)");
    };
    let code = words_bytes(&with_notes(words, &["larp.block 24 0"]));
    let scene = scene();
    let _ = each(|gpu| {
        if gpu.host != Host::Vulkan {
            return None;
        }
        let params = [
            root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 0),
            root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0),
            constants(0, 0, 1),
        ];
        let rs = root_signature(&gpu.device, &params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE);
        let pso = compute_pso(&gpu.device, &rs, &code, &[]).expect("a ray-query pipeline");
        let trace = |top: u64| -> Vec<u32> {
            let out = output(&gpu.device, RAYS as usize * PER_RAY);
            let (_allocator, l) = list(&gpu.device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            // SAFETY: live objects; the structure was built on this queue
            // and that has finished.
            unsafe {
                l.SetComputeRootSignature(&rs);
                l.SetPipelineState(&pso);
                l.SetComputeRootShaderResourceView(0, top);
                l.SetComputeRootUnorderedAccessView(1, address(&out));
                l.SetComputeRoot32BitConstant(2, 0xff, 0);
                l.Dispatch(RAYS / 64, 1, 1);
            }
            let mut done = finish(&gpu.device, &l, &[(&out, RAYS as usize * PER_RAY)]);
            done.remove(0)
        };
        // A top level of no instances, as `larp-gpu` builds its empty one.
        let inputs = top_inputs(
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
            0,
            0,
        );
        let info = gpu.prebuild(&inputs);
        let holder = structures(&gpu.device, info.ResultDataMaxSizeInBytes.max(256));
        let scratch = gpu.scratch(info.ScratchDataSizeInBytes);
        let top = address(&holder);
        gpu.run(|l| {
            let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: top,
                Inputs: inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: address(&scratch),
            };
            // SAFETY: an open list; the buffers hold what the prebuild
            // information asks.
            unsafe { l.BuildRaytracingAccelerationStructure(&desc, None) };
        });
        let empty = trace(top);
        // This driver says a device is lost at a submission after the
        // fault: submit again and ask, for a while.
        for _ in 0..10 {
            gpu.run(|_| {});
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        // SAFETY: a plain query.
        let removed = unsafe { gpu.device.GetDeviceRemovedReason() };
        assert!(removed.is_ok(), "the device was lost: {removed:?}");
        for (i, ray) in empty.chunks_exact(PER_RAY).enumerate() {
            assert_eq!(ray[0], 0, "ray {i}: a committed hit in an empty top level");
            assert_eq!(
                &ray[2..],
                &[0; 6],
                "ray {i}: null values where nothing was committed"
            );
        }
        // Through a scene: each hit's instance ID, instance index and
        // primitive, as the CPU has them.
        let (_upload, bottoms) = gpu.upload(&scene);
        let flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        let (offsets, top_at, size) = gpu.layout(&scene, &bottoms, flags);
        let holder = structures(&gpu.device, size);
        let base = address(&holder);
        let at: Vec<u64> = offsets.iter().map(|o| base + o).collect();
        gpu.run(|l| gpu.build_scene(l, &scene, &bottoms, &at, &holder, base + top_at, flags));
        let hits = trace(base + top_at);
        let mut seen = 0;
        for (i, ray) in hits.chunks_exact(PER_RAY).enumerate() {
            let Some(want) = expect(&scene, i as u32, 0xff) else {
                continue;
            };
            match want {
                None => assert_eq!(ray[0], 0, "ray {i}: a hit where the CPU has none"),
                Some(h) => {
                    seen += 1;
                    assert_eq!(ray[0], 1, "ray {i}: no committed triangle");
                    assert_eq!(
                        (ray[2], ray[3], ray[6]),
                        (h.id, h.index, h.primitive),
                        "ray {i}"
                    );
                }
            }
        }
        assert!(seen > 0, "no ray hit the scene");
        Some(())
    });
}
