// larp_bindings.hlsli - a replacement's bindings, on either host (README "Both hosts").
//
// A replacement names what it binds once, as a list, and gives it to LARP_BINDINGS:
//
//   #define BINDINGS(X) \
//       X(SRV_TABLE, ByteAddressBuffer, table_lists, 252) \
//       X(SRV, ByteAddressBuffer, view_shifts, 253) \
//       X(USER_PACKED, _36_38, float4, _38_m0, 3) \
//       X(STRUCTURE, RaytracingAccelerationStructure, scene0, 248) \
//       X(SAMPLER, SamplerState, samp0, 0)
//   LARP_BINDINGS(BINDINGS)
//
// For D3D12 (DXIL, LARP_VULKAN undefined) each item is the declaration by register it stands for, in the list's
// order, and nothing else, so the DXIL is what the declarations alone make:
//
//   USER(cb, type, member, rows)         cbuffer cb : register(b0, space0) { type member[rows]; };
//   USER_PACKED(cb, type, member, rows)  the same with `: packoffset(c0)` on the member
//   SRV(type, name, n)                   type name : register(t<n>, space1);    a root SRV the host binds by address
//   SRV_TABLE(type, name, n)             type name : register(t<n>, space1);    a root SRV the host binds as a view
//   UAV(type, name, n)                   type name : register(u<n>, space1);    a root UAV the host binds by address
//   UAV_TABLE(type, name, n)             type name : register(u<n>, space1);    a root UAV the host binds as a view
//   STRUCTURE(type, name, n)             type name : register(t<n>, space1);    a host top level, t248..t251
//   SAMPLER(type, name, n)               type name : register(s<n>, space0);    an immediate sampler
//
// For the Vulkan host (SPIR-V: DXC -spirv with LARP_VULKAN=1, apps/larp/build.rs) the items are what larp-bind lays
// out (crates/larp-bind): the root arguments are members of the stage's one block of push constants, and the names
// the code reads are globals taken from it.
//
//   - The user data: a member `larp_user`, `type larp_user[rows]`, which the global `member` copies (an array of
//     16-byte rows, as the cbuffer's).
//   - A root view the host binds by address (larp-bind's Arg::Address): a member `larp_t<n>` / `larp_u<n>`, the
//     buffer's 64-bit device address; the global is a LarpBytes, whose Load, Load<T>, Load2-4, Store, Store2-4 and
//     InterlockedAdd / InterlockedMax / InterlockedOr are a raw buffer's, read and written through the address
//     (vk::RawBufferLoad/Store, an atomic through vk::BufferPointer). Neither side checks bounds: a root view has none.
//   - A root view the host binds as a table of one view (Arg::Table): a member `larp_t<n>` / `larp_u<n>`, the view's
//     index in the heap; the global is the heap's view there (ResourceDescriptorHeap[index]).
//   - A structure: a member `larp_t<n>`, its address; the global is the structure at that address
//     (OpConvertUToAccelerationStructureKHR, by the inline SPIR-V function larp_structure_at below).
//   - A sampler: binding n of the stage's set of immediate samplers (LARP_SAMPLER_SET).
//
// Which root views are tables is the host's rule (larp-shader's `emit::spirv::root_view_is_table`): the tables' lists
// t252 and every root UAV but the fault notes u253, the counters u252 and the positions' u248..u251 and u254 are
// tables; everything else, structures included, is an address. The loader (crates/larp-gpu/src/shader_replace.rs)
// refuses by name a member of the other form.
//
// The members are not placed here: a replacement binds a subset of its translation's interface, whose block
// (larp_bind::block of the translation's root arguments) the loader knows when the program is first used. It finds
// each member by its name, checks its type against its argument, and sets its offset in the module to the
// argument's, so the module reads its block where the root signature puts it. The view heap and the sampler heap
// (ResourceDescriptorHeap[], SamplerDescriptorHeap[]) are DXC's own, one array a type; the build moves each array to
// the set of its kind (larp_bind::HeapKind, binding larp_bind::HEAP_BINDING).
//
// Two more things differ between the hosts, each a macro the code uses in place:
//
//   LARP_LOCATION(n)            before a pixel or vertex stage's input or output: nothing on D3D12, where the signature
//                               places it; [[vk::location(n)]] on Vulkan, where larp-bind puts it at the location of its
//                               signature register n (DXC would number them in their order).
//   LARP_HEAP_R32UI(type, i)    the view at heap slot i of a texture an atomic reaches (RWTexture2D or RWTexture3D of
//                               uint): ResourceDescriptorHeap[i] on D3D12; on Vulkan element i of a storage image array
//                               of format R32ui in the heap's set, as Vulkan wants a format for an image an atomic
//                               reaches (VUID-StandaloneSpirv-OpImageTexelPointer-04658) and the host's view of it is
//                               R32_UINT (README "Descriptors").

#ifndef LARP_BINDINGS_INCLUDED
#define LARP_BINDINGS_INCLUDED

#ifndef LARP_VULKAN
#define LARP_VULKAN 0
#endif

#define LARP_ITEM_D3D12(kind, ...) LARP_D3D12_##kind(__VA_ARGS__)

#if !LARP_VULKAN

// ---- D3D12: registers ----------------------------------------------------------------------------------------------

#define LARP_D3D12_USER(cb, type, member, rows) cbuffer cb : register(b0, space0) { type member[rows]; };
#define LARP_D3D12_USER_PACKED(cb, type, member, rows) \
    cbuffer cb : register(b0, space0) { type member[rows] : packoffset(c0); };
#define LARP_D3D12_SRV(type, name, n) type name : register(t##n, space1);
#define LARP_D3D12_SRV_TABLE(type, name, n) type name : register(t##n, space1);
#define LARP_D3D12_UAV(type, name, n) type name : register(u##n, space1);
#define LARP_D3D12_UAV_TABLE(type, name, n) type name : register(u##n, space1);
#define LARP_D3D12_STRUCTURE(type, name, n) type name : register(t##n, space1);
#define LARP_D3D12_SAMPLER(type, name, n) type name : register(s##n, space0);

#define LARP_BINDINGS(LIST) LIST(LARP_ITEM_D3D12)

#define LARP_LOCATION(n)
#define LARP_HEAP_R32UI(type, i) ResourceDescriptorHeap[i]

#else

// ---- Vulkan: the larp-bind layout ----------------------------------------------------------------------------------

// The stage's set of immediate samplers: build.rs defines it from larp_bind::Stage::static_sampler_set.
#ifndef LARP_SAMPLER_SET
#error "LARP_SAMPLER_SET is defined by the build (larp_bind::Stage::static_sampler_set)"
#endif

#define LARP_LOCATION(n) [[vk::location(n)]]

// The heap's storage images an atomic reaches, R32ui (LARP_SET_STORAGE_IMAGE and LARP_HEAP_BINDING: larp-bind's, from
// the build). They share the set and binding of DXC's other storage image arrays: Vulkan lets variables alias one
// binding (the Vulkan specification, "Descriptor Set Interface").
[[vk::binding(LARP_HEAP_BINDING, LARP_SET_STORAGE_IMAGE)]] [[vk::image_format("r32ui")]]
RWTexture2D<uint> larp_heap_r32ui_RWTexture2D[];
[[vk::binding(LARP_HEAP_BINDING, LARP_SET_STORAGE_IMAGE)]] [[vk::image_format("r32ui")]]
RWTexture3D<uint> larp_heap_r32ui_RWTexture3D[];
#define LARP_HEAP_R32UI(type, i) larp_heap_r32ui_##type[i]

// The structure at a device address. DXC has no HLSL for OpConvertUToAccelerationStructureKHR (opcode 4447,
// SPV_KHR_ray_query); its inline SPIR-V does (DXC's SPIR-V documentation, "Inline SPIR-V (HLSL version of
// GL_EXT_spirv_intrinsics)": vk::ext_instruction on a function declaration). The capability and extension are the
// ray queries' own, which a module that traces declares already.
[[vk::ext_instruction(/* OpConvertUToAccelerationStructureKHR */ 4447)]]
RaytracingAccelerationStructure larp_structure_at(uint64_t address);

// A raw buffer by its device address. Loads and stores of 4-byte aligned values as a raw buffer's are
// (vk::RawBufferLoad/Store, DXC's SPIR-V documentation, "RawBufferLoad and RawBufferStore"); the atomics through a
// vk::BufferPointer, whose Get() is an lvalue in PhysicalStorageBuffer memory. The atomics are free functions of
// other names: inside LarpBytes, InterlockedAdd would name the member itself.
uint larp_atomic_add(uint64_t address, uint value)
{
    uint was;
    InterlockedAdd(vk::BufferPointer<uint, 4>(address).Get(), value, was);
    return was;
}
uint larp_atomic_max(uint64_t address, uint value)
{
    uint was;
    InterlockedMax(vk::BufferPointer<uint, 4>(address).Get(), value, was);
    return was;
}
uint larp_atomic_or(uint64_t address, uint value)
{
    uint was;
    InterlockedOr(vk::BufferPointer<uint, 4>(address).Get(), value, was);
    return was;
}

struct LarpBytes
{
    uint64_t address;
    uint Load(uint at) { return vk::RawBufferLoad<uint>(address + at, 4); }
    template <typename T> T Load(uint at) { return vk::RawBufferLoad<T>(address + at, 4); }
    uint2 Load2(uint at) { return vk::RawBufferLoad<uint2>(address + at, 4); }
    uint3 Load3(uint at) { return vk::RawBufferLoad<uint3>(address + at, 4); }
    uint4 Load4(uint at) { return vk::RawBufferLoad<uint4>(address + at, 4); }
    void Store(uint at, uint value) { vk::RawBufferStore<uint>(address + at, value, 4); }
    void Store2(uint at, uint2 value) { vk::RawBufferStore<uint2>(address + at, value, 4); }
    void Store3(uint at, uint3 value) { vk::RawBufferStore<uint3>(address + at, value, 4); }
    void Store4(uint at, uint4 value) { vk::RawBufferStore<uint4>(address + at, value, 4); }
    void InterlockedAdd(uint at, uint value) { larp_atomic_add(address + at, value); }
    void InterlockedAdd(uint at, uint value, out uint was) { was = larp_atomic_add(address + at, value); }
    void InterlockedMax(uint at, uint value) { larp_atomic_max(address + at, value); }
    void InterlockedMax(uint at, uint value, out uint was) { was = larp_atomic_max(address + at, value); }
    void InterlockedOr(uint at, uint value) { larp_atomic_or(address + at, value); }
    void InterlockedOr(uint at, uint value, out uint was) { was = larp_atomic_or(address + at, value); }
};

// The members of the block, in the list's order (their offsets are the loader's).
#define LARP_ITEM_MEMBER(kind, ...) LARP_MEMBER_##kind(__VA_ARGS__)
#define LARP_MEMBER_USER(cb, type, member, rows) type larp_user[rows];
#define LARP_MEMBER_USER_PACKED(cb, type, member, rows) type larp_user[rows];
#define LARP_MEMBER_SRV(type, name, n) uint64_t larp_t##n;
#define LARP_MEMBER_SRV_TABLE(type, name, n) uint larp_t##n;
#define LARP_MEMBER_UAV(type, name, n) uint64_t larp_u##n;
#define LARP_MEMBER_UAV_TABLE(type, name, n) uint larp_u##n;
#define LARP_MEMBER_STRUCTURE(type, name, n) uint64_t larp_t##n;
#define LARP_MEMBER_SAMPLER(type, name, n)

// The globals of the names the code reads.
#define LARP_ITEM_GLOBAL(kind, ...) LARP_GLOBAL_##kind(__VA_ARGS__)
#define LARP_GLOBAL_USER(cb, type, member, rows) static const type member[rows] = larp_root.larp_user;
#define LARP_GLOBAL_USER_PACKED(cb, type, member, rows) static const type member[rows] = larp_root.larp_user;
#define LARP_GLOBAL_SRV(type, name, n) static const LarpBytes name = { larp_root.larp_t##n };
#define LARP_GLOBAL_SRV_TABLE(type, name, n) static type name = ResourceDescriptorHeap[larp_root.larp_t##n];
#define LARP_GLOBAL_UAV(type, name, n) static const LarpBytes name = { larp_root.larp_u##n };
#define LARP_GLOBAL_UAV_TABLE(type, name, n) static type name = ResourceDescriptorHeap[larp_root.larp_u##n];
#define LARP_GLOBAL_STRUCTURE(type, name, n) \
    static RaytracingAccelerationStructure name = larp_structure_at(larp_root.larp_t##n);
#define LARP_GLOBAL_SAMPLER(type, name, n) [[vk::binding(n, LARP_SAMPLER_SET)]] type name;

#define LARP_BINDINGS(LIST)                                                                                 \
    struct LarpRoot                                                                                         \
    {                                                                                                       \
        LIST(LARP_ITEM_MEMBER)                                                                              \
    };                                                                                                      \
    [[vk::push_constant]] LarpRoot larp_root;                                                               \
    LIST(LARP_ITEM_GLOBAL)

#endif

#endif
