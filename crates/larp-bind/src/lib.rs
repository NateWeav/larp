//! How a translated shader's bindings lie on a Vulkan host.
//!
//! On D3D12 a shader names registers and the root signature says what is
//! bound to them, per stage. SPIR-V names descriptor sets, bindings and
//! byte offsets, and nothing remaps them when a pipeline is made: the
//! emitter (`larp-shader`) and the host (`larp-vk`) must agree beforehand.
//! This crate is that agreement and nothing else, so neither side keeps a
//! copy of it. A shader of one stage is laid out without knowing the
//! other stages of its pipeline, so a stage compiled once into a pipeline
//! library serves every pipeline it is in.
//!
//! * **The heaps** ([`HeapKind`], [`SAMPLER_SET`]). The host's view heap
//!   is one array of descriptors, read by index (`ResourceDescriptorHeap[]`
//!   on D3D12). A SPIR-V variable has one descriptor type, so the heap is
//!   shown once per type, each in a set of its own with the one binding
//!   [`HEAP_BINDING`], an array without a size: the same slots under every
//!   type, and a slot is read through the set of the type its view was
//!   made as. The sampler heap is one more such set. The slots have one
//!   index under every type but need not share their bytes: a driver
//!   that will not keep ray-tracing structures in the same descriptors
//!   as the other kinds has the host keep those in an array of their own
//!   behind [`HeapKind::AccelerationStructure`]'s set, slot for slot.
//! * **Immediate samplers** in a set of the stage's own
//!   ([`Stage::static_sampler_set`]), sampler `n` at binding `n`.
//! * **Root arguments** ([`Arg`], [`block`]) in push constants: each
//!   stage has a block at a fixed offset, holding the root parameters
//!   that stage sees, in the root signature's order. Root constants lie
//!   there as they are; a root descriptor (a buffer by address) is the
//!   buffer's 64-bit device address; a table is the index of its first
//!   descriptor in its heap (the views' or the samplers'), and the code
//!   reads the table's other descriptors at the indices after it. A
//!   block larger than the stage's share of the push
//!   constants lies in memory instead, and the push constants hold its
//!   address ([`Block::indirect`]).
//! * **Stage inputs and outputs** at the location of their signature
//!   register, component the first column.
//! * **Notes** ([`Notes`]): what the host must know of a module and cannot
//!   read from its code travels in the module, as `OpModuleProcessed`
//!   strings.

#![forbid(unsafe_code)]

/// What a slot of the view heap is read as. Each kind has a descriptor
/// set of its own ([`HeapKind::set`]); all show the same heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HeapKind {
    /// A texture view read or sampled.
    SampledImage,
    /// A texture view written (or read as written).
    StorageImage,
    /// A typed buffer view read.
    UniformTexelBuffer,
    /// A typed buffer view written.
    StorageTexelBuffer,
    /// A constant buffer view.
    UniformBuffer,
    /// A raw or structured buffer view, read or written.
    StorageBuffer,
    /// A ray-tracing structure.
    AccelerationStructure,
}

impl HeapKind {
    /// Every kind, in the order of their sets.
    pub const ALL: [HeapKind; 7] = [
        HeapKind::SampledImage,
        HeapKind::StorageImage,
        HeapKind::UniformTexelBuffer,
        HeapKind::StorageTexelBuffer,
        HeapKind::UniformBuffer,
        HeapKind::StorageBuffer,
        HeapKind::AccelerationStructure,
    ];

    /// The descriptor set that shows the view heap as this kind.
    pub const fn set(self) -> u32 {
        self as u32
    }
}

/// The descriptor set of the sampler heap.
pub const SAMPLER_SET: u32 = 7;
/// The binding of a heap in its set: an array without a size.
pub const HEAP_BINDING: u32 = 0;
/// The sets of a pipeline layout: the heaps, then one of immediate
/// samplers for each of the two stage places.
pub const SET_COUNT: u32 = 10;
/// The bytes of push constants a pipeline layout declares. Vulkan
/// promises 128 (`maxPushConstantsSize`); the host runs on devices with
/// this many and refuses the others by name.
pub const PUSH_BYTES: u32 = 256;

/// The stages a translated shader runs as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Vertex,
    Mesh,
    Pixel,
    Compute,
    /// The geometry stage of rectangle lists: it binds nothing.
    Geometry,
}

impl Stage {
    /// Where the stage's block of root arguments starts in the push
    /// constants, and the bytes it may take there. A graphics pipeline has
    /// one stage before the rasteriser that binds (vertex or mesh) and the
    /// pixel stage, half each; a compute pipeline's one stage has all.
    pub const fn push(self) -> (u32, u32) {
        match self {
            Stage::Vertex | Stage::Mesh => (0, PUSH_BYTES / 2),
            Stage::Pixel => (PUSH_BYTES / 2, PUSH_BYTES / 2),
            Stage::Compute => (0, PUSH_BYTES),
            Stage::Geometry => (0, 0),
        }
    }

    /// The descriptor set of the stage's immediate samplers.
    pub const fn static_sampler_set(self) -> u32 {
        match self {
            Stage::Pixel => 9,
            _ => 8,
        }
    }
}

/// One root argument a stage sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arg {
    /// Root constants of this many dwords, as they are.
    Constants(u32),
    /// A root descriptor: the 64-bit device address of the buffer's bytes
    /// the title's address names.
    Address,
    /// A table of descriptors, one or many, views or samplers: the index
    /// of its first descriptor in its heap, 32 bits. Those after it lie
    /// at the indices that follow.
    Table,
}

impl Arg {
    /// The argument's bytes and what its offset is a multiple of.
    pub const fn size_align(self) -> (u32, u32) {
        match self {
            Arg::Constants(dwords) => (dwords * 4, 4),
            Arg::Address => (8, 8),
            Arg::Table => (4, 4),
        }
    }
}

/// Where a stage's root arguments lie ([`block`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Block {
    /// The block's offset in the push constants.
    pub push_offset: u32,
    /// The bytes of push constants the stage reads from there: the block
    /// itself, or the 8 bytes of its address where it is indirect.
    pub push_bytes: u32,
    /// The block does not fit the stage's share and lies in memory: the
    /// push constants hold its 64-bit device address, and the offsets
    /// below are from that address.
    pub indirect: bool,
    /// The bytes of the block, a multiple of its alignment.
    pub size: u32,
    /// The offset of each argument from the block's start, in the order
    /// given.
    pub offsets: Vec<u32>,
}

/// Lays out the root arguments `args` a stage sees, in the root
/// signature's order: each at the next offset its alignment allows.
pub fn block(stage: Stage, args: &[Arg]) -> Block {
    let (push_offset, share) = stage.push();
    let mut offsets = Vec::with_capacity(args.len());
    let mut end = 0u32;
    let mut align = 4;
    for arg in args {
        let (size, a) = arg.size_align();
        let at = end.next_multiple_of(a);
        offsets.push(at);
        end = at + size;
        align = align.max(a);
    }
    let size = end.next_multiple_of(align);
    let indirect = size > share;
    let push_bytes = match (indirect, share) {
        (_, 0) => 0,
        (true, _) => 8,
        (false, _) => size,
    };
    Block {
        push_offset,
        push_bytes,
        indirect,
        size,
        offsets,
    }
}

/// What the host must know of a shader module beyond its code. Written
/// into the module as `OpModuleProcessed` strings ([`Notes::strings`])
/// and read back from it ([`Notes::read`]); a string the reader does not
/// know is skipped, so the notes can grow.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Notes {
    /// The size of the stage's block of root arguments as the module
    /// reads it, and whether it reads it through an address: checked
    /// against the root signature's when a pipeline is made.
    pub block: Option<(u32, bool)>,
    /// The subgroup size the code needs (32 or 64), where it depends on
    /// the lane layout.
    pub wave: Option<u32>,
    /// The immediate samplers the module declares.
    pub static_samplers: u32,
    /// A vertex stage's inputs: semantic name, semantic index, location.
    pub inputs: Vec<(String, u32, u32)>,
}

const NOTE_BLOCK: &str = "larp.block";
const NOTE_WAVE: &str = "larp.wave";
const NOTE_SAMPLERS: &str = "larp.samplers";
const NOTE_INPUT: &str = "larp.in";

impl Notes {
    /// The notes as the strings of `OpModuleProcessed` instructions.
    pub fn strings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some((size, indirect)) = self.block {
            out.push(format!("{NOTE_BLOCK} {size} {}", u32::from(indirect)));
        }
        if let Some(wave) = self.wave {
            out.push(format!("{NOTE_WAVE} {wave}"));
        }
        if self.static_samplers > 0 {
            out.push(format!("{NOTE_SAMPLERS} {}", self.static_samplers));
        }
        for (name, index, location) in &self.inputs {
            out.push(format!("{NOTE_INPUT} {location} {index} {name}"));
        }
        out
    }

    /// The notes of a SPIR-V module, `None` where `words` is not one.
    pub fn read(words: &[u32]) -> Option<Self> {
        let mut notes = Notes::default();
        for text in processed(words)? {
            let mut parts = text.split(' ');
            let number = |part: Option<&str>| part.and_then(|p| p.parse::<u32>().ok());
            match parts.next() {
                Some(NOTE_BLOCK) => {
                    if let (Some(size), Some(indirect)) =
                        (number(parts.next()), number(parts.next()))
                    {
                        notes.block = Some((size, indirect != 0));
                    }
                }
                Some(NOTE_WAVE) => notes.wave = number(parts.next()),
                Some(NOTE_SAMPLERS) => notes.static_samplers = number(parts.next()).unwrap_or(0),
                Some(NOTE_INPUT) => {
                    if let (Some(location), Some(index), Some(name)) =
                        (number(parts.next()), number(parts.next()), parts.next())
                    {
                        notes.inputs.push((name.to_owned(), index, location));
                    }
                }
                _ => {}
            }
        }
        Some(notes)
    }
}

/// The first word of a SPIR-V module.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_MODULE_PROCESSED: u32 = 330;
const OP_FUNCTION: u32 = 54;

/// The strings of a SPIR-V module's `OpModuleProcessed` instructions (all
/// of them lie before the first function), `None` where `words` is not a
/// module or an instruction runs past its end.
pub fn processed(words: &[u32]) -> Option<Vec<String>> {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return None;
    }
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        if count == 0 || at + count > words.len() {
            return None;
        }
        if op == OP_FUNCTION {
            break;
        }
        if op == OP_MODULE_PROCESSED {
            let bytes: Vec<u8> = words[at + 1..at + count]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .take_while(|&b| b != 0)
                .collect();
            out.push(String::from_utf8_lossy(&bytes).into_owned());
        }
        at += count;
    }
    Some(out)
}

/// The words of an `OpModuleProcessed` instruction holding `text`.
pub fn processed_instruction(text: &str) -> Vec<u32> {
    let mut bytes = text.as_bytes().to_vec();
    // A terminator always, and zeros up to a whole word.
    bytes.push(0);
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    let mut words = vec![((bytes.len() / 4 + 1) as u32) << 16 | OP_MODULE_PROCESSED];
    words.extend(
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
    );
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_heap_kind_and_the_samplers_have_a_set_of_their_own() {
        let mut sets: Vec<u32> = HeapKind::ALL.iter().map(|k| k.set()).collect();
        sets.push(SAMPLER_SET);
        sets.push(Stage::Vertex.static_sampler_set());
        sets.push(Stage::Pixel.static_sampler_set());
        let count = sets.len();
        sets.sort_unstable();
        sets.dedup();
        assert_eq!(sets.len(), count);
        assert_eq!(sets, (0..SET_COUNT).collect::<Vec<_>>());
        // A pipeline has one stage before the rasteriser that binds.
        assert_eq!(
            Stage::Mesh.static_sampler_set(),
            Stage::Vertex.static_sampler_set()
        );
        assert_eq!(
            Stage::Compute.static_sampler_set(),
            Stage::Vertex.static_sampler_set()
        );
    }

    #[test]
    fn the_two_stages_of_a_graphics_pipeline_share_the_push_constants_without_overlap() {
        let (first, first_share) = Stage::Vertex.push();
        let (pixel, pixel_share) = Stage::Pixel.push();
        assert_eq!(Stage::Mesh.push(), Stage::Vertex.push());
        assert_eq!(first + first_share, pixel);
        assert_eq!(pixel + pixel_share, PUSH_BYTES);
        assert_eq!(Stage::Compute.push(), (0, PUSH_BYTES));
    }

    #[test]
    fn arguments_lie_in_order_each_at_its_alignment() {
        let b = block(
            Stage::Pixel,
            &[Arg::Constants(3), Arg::Address, Arg::Table, Arg::Address],
        );
        assert_eq!(b.offsets, [0, 16, 24, 32]);
        assert_eq!(b.size, 40);
        assert!(!b.indirect);
        assert_eq!((b.push_offset, b.push_bytes), (128, 40));
        // Without an address nothing is aligned beyond a dword.
        let b = block(Stage::Vertex, &[Arg::Constants(3), Arg::Table]);
        assert_eq!((b.offsets, b.size), (vec![0, 12], 16));
    }

    #[test]
    fn a_block_beyond_the_stage_s_share_is_read_through_its_address() {
        let fits = block(Stage::Vertex, &[Arg::Constants(32)]);
        assert_eq!(
            (fits.size, fits.indirect, fits.push_bytes),
            (128, false, 128)
        );
        let over = block(Stage::Vertex, &[Arg::Constants(32), Arg::Table]);
        assert_eq!((over.size, over.indirect, over.push_bytes), (132, true, 8));
        assert_eq!(over.offsets, [0, 128]);
        // The same arguments fit a compute stage, which has all of it.
        assert!(!block(Stage::Compute, &[Arg::Constants(32), Arg::Table]).indirect);
        // The geometry stage binds nothing and reads nothing.
        assert_eq!(block(Stage::Geometry, &[]).push_bytes, 0);
        assert_eq!(block(Stage::Vertex, &[]).push_bytes, 0);
    }

    fn module(notes: &Notes) -> Vec<u32> {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        // OpMemoryModel Logical GLSL450, as a module has before its notes.
        words.extend([3 << 16 | 14, 0, 1]);
        for text in notes.strings() {
            words.extend(processed_instruction(&text));
        }
        words
    }

    #[test]
    fn notes_written_into_a_module_are_read_back() {
        let notes = Notes {
            block: Some((132, true)),
            wave: Some(64),
            static_samplers: 3,
            inputs: vec![("POSITION".to_owned(), 0, 0), ("TEXCOORD".to_owned(), 1, 4)],
        };
        assert_eq!(Notes::read(&module(&notes)), Some(notes));
        assert_eq!(
            Notes::read(&module(&Notes::default())),
            Some(Notes::default())
        );
    }

    #[test]
    fn strings_of_every_length_keep_their_terminator() {
        for text in ["", "a", "abc", "abcd", "abcde"] {
            let words = processed_instruction(text);
            assert_eq!(words[0] >> 16, words.len() as u32);
            let mut m = vec![SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
            m.extend(&words);
            assert_eq!(processed(&m).unwrap(), [text]);
        }
    }

    #[test]
    fn what_is_not_a_module_has_no_notes_and_unknown_notes_are_skipped() {
        assert_eq!(Notes::read(&[]), None);
        assert_eq!(Notes::read(&[0x4342_5844, 0, 0, 0, 0]), None);
        // An instruction that runs past the end.
        assert_eq!(
            Notes::read(&[SPIRV_MAGIC, 0x0001_0600, 0, 1, 0, 9 << 16 | 330, 0]),
            None
        );
        let mut m = vec![SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        m.extend(processed_instruction("larp.later 1 2 3"));
        m.extend(processed_instruction("larp.wave 32"));
        // Nothing after the first function is read.
        m.extend([5 << 16 | 54, 0, 0, 0, 0]);
        m.extend(processed_instruction("larp.wave 64"));
        assert_eq!(Notes::read(&m).unwrap().wave, Some(32));
    }
}
