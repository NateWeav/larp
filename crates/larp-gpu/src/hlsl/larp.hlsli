// larp.hlsli - how the layer's own passes reach their resources, on either host (crate::shaders).
//
// Each pass is one HLSL source, put after this header. For the D3D12 host it is compiled at run time by D3DCompile
// (FXC, shader model 5.1) and binds by register, through the small root signature larp-gpu makes for it. For the
// Vulkan host it is compiled when larp-gpu is built, by DXC to SPIR-V with LARP_VULKAN defined (build.rs), and binds
// as crates/larp-bind lays a root signature out: root arguments in a block of push constants in the root signature's
// order (constants as they are, a root view as the buffer's 64-bit device address, a table as the heap index of its
// first descriptor), the view heap shown once per kind of descriptor in a set of its own, a stage's immediate
// samplers in that stage's set.
//
// A pass names its root signature once, as a list of its parameters in their order, and gives it to LARP_ROOT:
//
//   #define SPAN LARP_MEMBER(uint, first) LARP_MEMBER(uint, skew)                 constants' members, in order
//   #define VIEWS LARP_ONE(views, Texture2D<float4>, frameA, t0, 0, sampled_float4) \
//                 LARP_MANY(views, RWTexture2D<float4>, lvl, 7, u2, 8, storage_float4)
//   #define ROOT LARP_CONSTANTS(Span, b0, SPAN)        cbuffer Span : register(b0) { uint first; uint skew; };
//                LARP_VIEW(SRV_WORDS, now, t0)         StructuredBuffer<uint> now : register(t0);
//                LARP_TABLE(views, VIEWS)              Texture2D<float4> frameA : register(t0); ... lvl[7] ...
//                LARP_SAMPLER(linearClamp, s0, 0)      SamplerState linearClamp : register(s0);
//   LARP_ROOT(ROOT)
//
// A view is SRV_WORDS or UAV_WORDS (a structured buffer of uint) or SRV_BYTES or UAV_BYTES (a raw buffer). A range of
// a table (LARP_ONE, or LARP_MANY for an array) names its table, type, name, register (and length), its offset in the
// table, and the heap array it is read from on Vulkan, which the pass declares with LARP_HEAP. A sampler is an
// immediate one: its register, and its binding in the stage's set on Vulkan.
//
// The lists are object-like macros of fixed names because FXC's preprocessor does not take a function-like macro's
// name as an argument where an expansion makes the call (an X-macro's usual form fails with X1516), and DXC takes
// these too.
//
// On D3D12 the list expands to exactly the declarations the pass had before, so FXC's bytecode is the same, byte for
// byte. On Vulkan each item becomes an element of a preprocessor sequence, `(KIND, a, b)(KIND, a, b)...`, walked
// twice: once for the members of the block of push constants (at the stage's offset), once for globals of the names
// the pass reads, taken from the block (constants, root views) or from the heap arrays at the table's index (a range),
// and for the immediate samplers. Where a pass reaches a resource differently on the two hosts the access is a macro:
// LARP_AT for an element of a structured buffer of words in a root view (an lvalue on both: read, written, or given to
// an Interlocked function), LARP_INDEX for an element of an array of descriptors in a table. A raw buffer in a root
// view keeps its methods (Load, Load2-4, Store, Store2-4, InterlockedAdd) on both.
//
// On Vulkan, build.rs defines from larp-bind: LARP_PUSH_OFFSET (where the stage's block starts in the push constants),
// LARP_SAMPLER_SET (the stage's immediate samplers), LARP_HEAP_BINDING and LARP_SET_<KIND> (the heap's sets).

#ifndef LARP_VULKAN
#define LARP_VULKAN 0
#endif

#if !LARP_VULKAN

// ---- D3D12: registers ----------------------------------------------------------------------------------------------

#define LARP_D3D_SRV_WORDS StructuredBuffer<uint>
#define LARP_D3D_UAV_WORDS RWStructuredBuffer<uint>
#define LARP_D3D_SRV_BYTES ByteAddressBuffer
#define LARP_D3D_UAV_BYTES RWByteAddressBuffer

#define LARP_MEMBER(type, name) type name;
#define LARP_CONSTANTS(name, reg, MEMBERS) cbuffer name : register(reg) { MEMBERS };
#define LARP_VIEW(kind, name, reg) LARP_D3D_##kind name : register(reg);
#define LARP_ONE(table, type, name, reg, at, heap) type name : register(reg);
#define LARP_MANY(table, type, name, count, reg, at, heap) type name[count] : register(reg);
#define LARP_TABLE(name, RANGES) RANGES
#define LARP_SAMPLER(name, reg, slot) SamplerState name : register(reg);
#define LARP_ROOT(LIST) LIST

#define LARP_HEAP(type, heap, kind)
#define LARP_HEAP_FORMAT(type, heap, kind, format)
#define LARP_AT(name, i) name[i]
#define LARP_INDEX(name, i) name[i]
#define LARP_LOCATION(n)

#else

// ---- Vulkan: the larp-bind layout ----------------------------------------------------------------------------------

// A root view's bytes by its device address. Loads and stores of 4-byte aligned words as a raw buffer's are
// (vk::RawBufferLoad/Store, DXC's SPIR-V documentation, "RawBufferLoad and RawBufferStore"); the atomic through a
// vk::BufferPointer, whose Get() is an lvalue in PhysicalStorageBuffer memory (the Vulkan SDK's DXC 1.9 has it; a DXC
// without it builds no SPIR-V: build.rs). Neither checks bounds, as a root view does not on D3D12.
void larp_interlocked_add(uint64_t address, uint value, out uint was)
{
    InterlockedAdd(vk::BufferPointer<uint, 4>(address).Get(), value, was);
}

struct LarpBytes
{
    uint64_t address;
    uint Load(uint at) { return vk::RawBufferLoad<uint>(address + at, 4); }
    uint2 Load2(uint at) { return vk::RawBufferLoad<uint2>(address + at, 4); }
    uint3 Load3(uint at) { return vk::RawBufferLoad<uint3>(address + at, 4); }
    uint4 Load4(uint at) { return vk::RawBufferLoad<uint4>(address + at, 4); }
    void Store(uint at, uint value) { vk::RawBufferStore<uint>(address + at, value, 4); }
    void Store2(uint at, uint2 value) { vk::RawBufferStore<uint2>(address + at, value, 4); }
    void Store3(uint at, uint3 value) { vk::RawBufferStore<uint3>(address + at, value, 4); }
    void Store4(uint at, uint4 value) { vk::RawBufferStore<uint4>(address + at, value, 4); }
    void InterlockedAdd(uint at, uint value, out uint was) { larp_interlocked_add(address + at, value, was); }
};

// A structured buffer of words by its device address: its elements through LARP_AT.
struct LarpWords
{
    uint64_t address;
};

#define LARP_VK_SRV_WORDS LarpWords
#define LARP_VK_UAV_WORDS LarpWords
#define LARP_VK_SRV_BYTES LarpBytes
#define LARP_VK_UAV_BYTES LarpBytes

// The items as sequence elements.
#define LARP_MEMBER(type, name) (type, name)
#define LARP_CONSTANTS(name, reg, MEMBERS) (CONSTANTS, MEMBERS, ~)
#define LARP_VIEW(kind, name, reg) (VIEW, kind, name)
#define LARP_ONE(table, type, name, reg, at, heap) (ONE, table, type, name, at, heap)
#define LARP_MANY(table, type, name, count, reg, at, heap) (MANY, table, type, name, at, heap)
#define LARP_TABLE(name, RANGES) (TABLE, name, RANGES)
#define LARP_SAMPLER(name, reg, slot) (SAMPLER, name, slot)

// A sequence walked by two macros that call each other, each taking one element: the last leaves the name of the
// next, which the walk's _END turns into nothing (the usual form, as Boost.Preprocessor's sequences are walked).
#define LARP_CAT(a, b) LARP_CAT_I(a, b)
#define LARP_CAT_I(a, b) a##b

// The block's members, in the root signature's order: DXC lays a push constant block out as std430, in which each
// member here (32-bit scalars and two-vectors, a struct of one 64-bit address) lies where larp_bind::block puts it;
// build.rs checks every member's offset against larp-bind and against D3D12's packing of the constants.
#define LARP_FIELDS(LIST) LARP_CAT(LARP_FIELDS_A LIST, _END)
#define LARP_FIELDS_A(kind, a, b) LARP_FIELD_##kind(a, b) LARP_FIELDS_B
#define LARP_FIELDS_B(kind, a, b) LARP_FIELD_##kind(a, b) LARP_FIELDS_A
#define LARP_FIELDS_A_END
#define LARP_FIELDS_B_END
#define LARP_FIELD_CONSTANTS(members, unused) LARP_CAT(LARP_MEMBER_FIELDS_A members, _END)
#define LARP_MEMBER_FIELDS_A(type, name) type name; LARP_MEMBER_FIELDS_B
#define LARP_MEMBER_FIELDS_B(type, name) type name; LARP_MEMBER_FIELDS_A
#define LARP_MEMBER_FIELDS_A_END
#define LARP_MEMBER_FIELDS_B_END
#define LARP_FIELD_VIEW(kind, name) LARP_VK_##kind name;
#define LARP_FIELD_TABLE(name, ranges) uint name;
#define LARP_FIELD_SAMPLER(name, slot)

// Globals of the names the pass reads.
#define LARP_GLOBALS(LIST) LARP_CAT(LARP_GLOBALS_A LIST, _END)
#define LARP_GLOBALS_A(kind, a, b) LARP_GLOBAL_##kind(a, b) LARP_GLOBALS_B
#define LARP_GLOBALS_B(kind, a, b) LARP_GLOBAL_##kind(a, b) LARP_GLOBALS_A
#define LARP_GLOBALS_A_END
#define LARP_GLOBALS_B_END
#define LARP_GLOBAL_CONSTANTS(members, unused) LARP_CAT(LARP_MEMBER_GLOBALS_A members, _END)
#define LARP_MEMBER_GLOBALS_A(type, name) static type name = larp_root.args.name; LARP_MEMBER_GLOBALS_B
#define LARP_MEMBER_GLOBALS_B(type, name) static type name = larp_root.args.name; LARP_MEMBER_GLOBALS_A
#define LARP_MEMBER_GLOBALS_A_END
#define LARP_MEMBER_GLOBALS_B_END
#define LARP_GLOBAL_VIEW(kind, name) static LARP_VK_##kind name = larp_root.args.name;
#define LARP_GLOBAL_TABLE(name, ranges) LARP_CAT(LARP_RANGES_A ranges, _END)
#define LARP_RANGES_A(kind, table, type, name, at, heap) LARP_RANGE_##kind(table, type, name, at, heap) LARP_RANGES_B
#define LARP_RANGES_B(kind, table, type, name, at, heap) LARP_RANGE_##kind(table, type, name, at, heap) LARP_RANGES_A
#define LARP_RANGES_A_END
#define LARP_RANGES_B_END
#define LARP_RANGE_ONE(table, type, name, at, heap) static type name = larp_heap_##heap[larp_root.args.table + at];
#define LARP_RANGE_MANY(table, type, name, at, heap) \
    type larp_index_##name(uint i) { return larp_heap_##heap[larp_root.args.table + at + i]; }
#define LARP_GLOBAL_SAMPLER(name, slot) [[vk::binding(slot, LARP_SAMPLER_SET)]] SamplerState name;

#define LARP_ROOT(LIST)                                                                                     \
    struct LarpArgs                                                                                         \
    {                                                                                                       \
        LARP_FIELDS(LIST)                                                                                   \
    };                                                                                                      \
    struct LarpRoot                                                                                         \
    {                                                                                                       \
        [[vk::offset(LARP_PUSH_OFFSET)]] LarpArgs args;                                                     \
    };                                                                                                      \
    [[vk::push_constant]] LarpRoot larp_root;                                                               \
    LARP_GLOBALS(LIST)

// The view heap as descriptors of one type: an array without a size at the heap's binding in the set of its kind.
// Several such arrays (of other image types) may share a set and binding: Vulkan lets variables alias one binding
// ("Descriptor Set Interface": variables with the same DescriptorSet and Binding alias).
#define LARP_HEAP(type, heap, kind) [[vk::binding(LARP_HEAP_BINDING, LARP_SET_##kind)]] type larp_heap_##heap[];
// A storage image or texel buffer an atomic reaches needs a format (VUID-StandaloneSpirv-OpImageTexelPointer-04658);
// every other one is Unknown (-fspv-use-unknown-image-format), as views of several formats are read through it.
#define LARP_HEAP_FORMAT(type, heap, kind, format) \
    [[vk::binding(LARP_HEAP_BINDING, LARP_SET_##kind)]] [[vk::image_format(format)]] type larp_heap_##heap[];
#define LARP_AT(name, i) vk::BufferPointer<uint, 4>(name.address + 4ull * (uint64_t)(i)).Get()
#define LARP_INDEX(name, i) larp_index_##name(i)
#define LARP_LOCATION(n) [[vk::location(n)]]

#endif
