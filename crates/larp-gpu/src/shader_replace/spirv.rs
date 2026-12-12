//! A replacement's SPIR-V module, read and laid out: what the build (`apps/larp/build.rs`, which includes this file
//! by its path) and the loader ([`super`]) both need, and nothing that needs more than `std` and `larp-bind`.
//!
//! A replacement compiled for the Vulkan host (`shaders/replace/larp_bindings.hlsli`) reads its root arguments as
//! named members of its one push constant block: `larp_user` the user data, `larp_b<n>`, `larp_t<n>`, `larp_u<n>` the
//! root view of that register (`space1`). The build leaves their offsets as DXC packs them; the loader puts each at
//! its argument's offset in the block `larp_bind::block` lays out for the program's translation ([`set_offsets`]),
//! as the root signature binds a DXIL replacement's registers. DXC puts every array of the view heap
//! (`ResourceDescriptorHeap[]`) at one set and binding it is told; the build moves each to the set of its kind
//! ([`place_heaps`]).

#![allow(dead_code)]

use std::collections::HashMap;

use larp_bind::{HeapKind, Notes, Stage};

/// The block member of the user data.
pub const USER: &str = "larp_user";

/// The words of a module, `None` where `bytes` is not one (its length, its first word).
pub fn words(bytes: &[u8]) -> Option<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (words.len() >= 5 && words[0] == larp_bind::SPIRV_MAGIC).then_some(words)
}

/// The bytes of `words`, little-endian.
pub fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Where each instruction after the header starts and its length in words.
fn instructions(words: &[u32]) -> Result<Vec<(usize, usize)>, String> {
    if words.len() < 5 || words[0] != larp_bind::SPIRV_MAGIC {
        return Err("not a SPIR-V module".to_owned());
    }
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            return Err(format!(
                "an instruction at word {at} runs past the module's end"
            ));
        }
        out.push((at, n));
        at += n;
    }
    Ok(out)
}

/// A literal string's text, from the words that hold it.
fn string(words: &[u32]) -> String {
    let bytes: Vec<u8> = words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .take_while(|&b| b != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

// The opcodes, storage classes and decorations read here (the SPIR-V specification, 3.x).
const OP_CAPABILITY: u32 = 17;
const CAP_FLOAT16: u32 = 9;
const CAP_RAY_QUERY: u32 = 4472;
const OP_ENTRY_POINT: u32 = 15;
const OP_MEMBER_NAME: u32 = 6;
const OP_NAME: u32 = 5;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_ACCELERATION_STRUCTURE: u32 = 5341;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COPY_OBJECT: u32 = 83;
const OP_CONVERT_U_TO_ACCELERATION_STRUCTURE: u32 = 4447;
const OP_MODULE_PROCESSED: u32 = 330;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_STORAGE_BUFFER: u32 = 12;

const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILT_IN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_COMPONENT: u32 = 31;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

/// What a descriptor variable is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A view the heap shows as this kind.
    Heap(HeapKind),
    /// A sampler.
    Sampler,
    /// Anything else, described.
    Other(String),
}

/// A variable bound by descriptor set and binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Descriptor {
    /// The variable's id, and its name where it has one.
    pub id: u32,
    pub name: String,
    pub set: u32,
    pub binding: u32,
    pub kind: Kind,
    /// An array (of any length, or without one).
    pub array: bool,
}

/// A member of the push constant block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    pub index: u32,
    pub name: String,
    /// Its bytes, where its type has a size.
    pub bytes: Option<u32>,
    /// An integer of this many bits (a scalar), or `None`.
    pub int_bits: Option<u32>,
    /// Its offset in the module.
    pub offset: u32,
    /// The module loads it.
    pub loaded: bool,
    /// The module takes a loaded value of it as a ray-tracing structure's address.
    pub structure: bool,
}

/// A stage input or output at a location.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Io {
    pub output: bool,
    pub location: u32,
    pub component: u32,
}

/// What the host needs to know of a replacement's module to lay it out and check it.
#[derive(Clone, Debug, Default)]
pub struct Module {
    /// The stage of its one entry point.
    pub stage: Option<Stage>,
    /// The entry points' names.
    pub entries: Vec<String>,
    /// The push constant block's type, and its members.
    pub block: Option<u32>,
    pub members: Vec<Member>,
    /// More than one push constant variable.
    pub blocks: usize,
    pub descriptors: Vec<Descriptor>,
    pub io: Vec<Io>,
    /// The HLSL type of each input and output at a location, where it is a 32-bit scalar or vector.
    pub io_types: Vec<(Io, String)>,
    /// It traces ray queries (`RayQueryKHR`).
    pub ray_queries: bool,
    pub float16: bool,
    pub notes: Notes,
}

/// Reads `words` ([`Module`]).
pub fn read(words: &[u32]) -> Result<Module, String> {
    let list = instructions(words)?;
    let mut m = Module {
        notes: Notes::read(words).unwrap_or_default(),
        ..Module::default()
    };
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut member_names: HashMap<(u32, u32), String> = HashMap::new();
    let mut decorations: HashMap<(u32, u32), u32> = HashMap::new();
    let mut flags: HashMap<(u32, u32), ()> = HashMap::new();
    let mut offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut types: HashMap<u32, &[u32]> = HashMap::new();
    let mut constants: HashMap<u32, u32> = HashMap::new();
    let mut variables: Vec<(u32, u32, u32)> = Vec::new();
    for &(at, n) in &list {
        let i = &words[at..at + n];
        match i[0] & 0xffff {
            OP_CAPABILITY if n >= 2 => {
                m.ray_queries |= i[1] == CAP_RAY_QUERY;
                m.float16 |= i[1] == CAP_FLOAT16;
            }
            OP_ENTRY_POINT if n >= 4 => {
                m.stage = match i[1] {
                    0 => Some(Stage::Vertex),
                    4 => Some(Stage::Pixel),
                    5 => Some(Stage::Compute),
                    5365 => Some(Stage::Mesh),
                    _ => None,
                };
                m.entries.push(string(&i[3..]));
            }
            OP_NAME if n >= 3 => {
                names.insert(i[1], string(&i[2..]));
            }
            OP_MEMBER_NAME if n >= 4 => {
                member_names.insert((i[1], i[2]), string(&i[3..]));
            }
            OP_DECORATE if n >= 3 => {
                if n >= 4 {
                    decorations.insert((i[1], i[2]), i[3]);
                }
                flags.insert((i[1], i[2]), ());
            }
            OP_MEMBER_DECORATE if n >= 5 && i[3] == DEC_OFFSET => {
                offsets.insert((i[1], i[2]), i[4]);
            }
            OP_TYPE_INT
            | OP_TYPE_FLOAT
            | OP_TYPE_VECTOR
            | OP_TYPE_IMAGE
            | OP_TYPE_SAMPLER
            | OP_TYPE_SAMPLED_IMAGE
            | OP_TYPE_ARRAY
            | OP_TYPE_RUNTIME_ARRAY
            | OP_TYPE_STRUCT
            | OP_TYPE_POINTER
            | OP_TYPE_ACCELERATION_STRUCTURE
                if n >= 2 =>
            {
                types.insert(i[1], i);
            }
            OP_CONSTANT if n >= 4 => {
                constants.insert(i[2], i[3]);
            }
            OP_VARIABLE if n >= 4 => variables.push((i[1], i[2], i[3])),
            _ => {}
        }
    }
    let pointee = |ty: u32| {
        types
            .get(&ty)
            .filter(|t| t[0] & 0xffff == OP_TYPE_POINTER)
            .map(|t| t[3])
    };
    let size = |ty: u32| -> Option<u32> {
        fn go(
            types: &HashMap<u32, &[u32]>,
            decorations: &HashMap<(u32, u32), u32>,
            c: &HashMap<u32, u32>,
            ty: u32,
        ) -> Option<u32> {
            let t = types.get(&ty)?;
            match t[0] & 0xffff {
                OP_TYPE_INT | OP_TYPE_FLOAT => Some(t[2] / 8),
                OP_TYPE_VECTOR => Some(go(types, decorations, c, t[2])? * t[3]),
                OP_TYPE_ARRAY => {
                    let len = *c.get(&t[3])?;
                    let elem = go(types, decorations, c, t[2])?;
                    let stride = decorations
                        .get(&(ty, DEC_ARRAY_STRIDE))
                        .copied()
                        .unwrap_or(elem);
                    Some(if len == 0 {
                        0
                    } else {
                        stride * (len - 1) + elem
                    })
                }
                _ => None,
            }
        }
        go(&types, &decorations, &constants, ty)
    };
    let mut push = None;
    for &(ptr, id, class) in &variables {
        let name = names.get(&id).cloned().unwrap_or_else(|| format!("%{id}"));
        match class {
            SC_PUSH_CONSTANT => {
                m.blocks += 1;
                push = Some(id);
                m.block = pointee(ptr);
            }
            SC_INPUT | SC_OUTPUT => {
                if flags.contains_key(&(id, DEC_BUILT_IN)) {
                    continue;
                }
                if let Some(&location) = decorations.get(&(id, DEC_LOCATION)) {
                    let component = decorations.get(&(id, DEC_COMPONENT)).copied().unwrap_or(0);
                    let io = Io {
                        output: class == SC_OUTPUT,
                        location,
                        component,
                    };
                    m.io.push(io);
                    let scalar = |t: u32| match types.get(&t) {
                        Some(t) if t[0] & 0xffff == OP_TYPE_FLOAT && t[2] == 32 => Some("float"),
                        Some(t) if t[0] & 0xffff == OP_TYPE_INT && t[2] == 32 => {
                            Some(if t[3] == 1 { "int" } else { "uint" })
                        }
                        _ => None,
                    };
                    let ty = pointee(ptr).and_then(|t| match types.get(&t) {
                        Some(v) if v[0] & 0xffff == OP_TYPE_VECTOR => {
                            scalar(v[2]).map(|s| format!("{s}{}", v[3]))
                        }
                        _ => scalar(t).map(str::to_owned),
                    });
                    if let Some(ty) = ty {
                        m.io_types.push((io, ty));
                    }
                }
            }
            SC_UNIFORM_CONSTANT | SC_UNIFORM | SC_STORAGE_BUFFER => {
                let (Some(&set), Some(&binding)) = (
                    decorations.get(&(id, DEC_DESCRIPTOR_SET)),
                    decorations.get(&(id, DEC_BINDING)),
                ) else {
                    continue;
                };
                let mut ty = pointee(ptr).unwrap_or(0);
                let mut array = false;
                if let Some(t) = types.get(&ty)
                    && matches!(t[0] & 0xffff, OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY)
                {
                    array = true;
                    ty = t[2];
                }
                let kind = match (class, types.get(&ty).map(|t| (t[0] & 0xffff, *t))) {
                    (SC_STORAGE_BUFFER, _) => Kind::Heap(HeapKind::StorageBuffer),
                    (SC_UNIFORM, _) => Kind::Heap(HeapKind::UniformBuffer),
                    (_, Some((OP_TYPE_IMAGE, t))) if t.len() >= 9 => {
                        // OpTypeImage %id %sampled-type Dim Depth Arrayed MS Sampled Format: Dim 5 is Buffer, Sampled 2
                        // is read and written without a sampler.
                        match (t[3] == 5, t[7]) {
                            (true, 1) => Kind::Heap(HeapKind::UniformTexelBuffer),
                            (true, 2) => Kind::Heap(HeapKind::StorageTexelBuffer),
                            (false, 1) => Kind::Heap(HeapKind::SampledImage),
                            (false, 2) => Kind::Heap(HeapKind::StorageImage),
                            _ => Kind::Other(
                                "an image whose use is not known at compile time".to_owned(),
                            ),
                        }
                    }
                    (_, Some((OP_TYPE_SAMPLER, _))) => Kind::Sampler,
                    (_, Some((OP_TYPE_ACCELERATION_STRUCTURE, _))) => {
                        Kind::Heap(HeapKind::AccelerationStructure)
                    }
                    (_, Some((OP_TYPE_SAMPLED_IMAGE, _))) => {
                        Kind::Other("a combined image and sampler".to_owned())
                    }
                    _ => Kind::Other("a descriptor of a type the host does not bind".to_owned()),
                };
                m.descriptors.push(Descriptor {
                    id,
                    name,
                    set,
                    binding,
                    kind,
                    array,
                });
            }
            _ => {}
        }
    }
    let Some(block) = m.block else {
        return Ok(m);
    };
    let Some(members) = types
        .get(&block)
        .filter(|t| t[0] & 0xffff == OP_TYPE_STRUCT)
        .map(|t| t[2..].to_vec())
    else {
        return Err("the push constant block is not a structure".to_owned());
    };
    for (index, &ty) in members.iter().enumerate() {
        let index = index as u32;
        let int_bits = types
            .get(&ty)
            .filter(|t| t[0] & 0xffff == OP_TYPE_INT)
            .map(|t| t[2]);
        m.members.push(Member {
            index,
            name: member_names
                .get(&(block, index))
                .cloned()
                .unwrap_or_default(),
            bytes: size(ty),
            int_bits,
            offset: offsets.get(&(block, index)).copied().unwrap_or(u32::MAX),
            loaded: false,
            structure: false,
        });
    }
    // Which members are loaded, and which loaded values become structures: through an access chain from the
    // block's variable (its first index the member), or a load of the whole block and an extract of the member.
    let Some(push) = push else { return Ok(m) };
    let mut chains: HashMap<u32, u32> = HashMap::new();
    let mut whole: Vec<u32> = Vec::new();
    let mut values: HashMap<u32, u32> = HashMap::new();
    for &(at, n) in &list {
        let i = &words[at..at + n];
        match i[0] & 0xffff {
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if n >= 5 && i[3] == push => {
                if let Some(&member) = constants.get(&i[4]) {
                    chains.insert(i[2], member);
                }
            }
            OP_LOAD if n >= 4 => {
                if let Some(&member) = chains.get(&i[3]) {
                    values.insert(i[2], member);
                } else if i[3] == push {
                    whole.push(i[2]);
                }
            }
            OP_COMPOSITE_EXTRACT if n >= 5 && whole.contains(&i[3]) => {
                values.insert(i[2], i[4]);
            }
            OP_COPY_OBJECT if n >= 4 => {
                if let Some(&member) = values.get(&i[3]) {
                    values.insert(i[2], member);
                }
            }
            OP_CONVERT_U_TO_ACCELERATION_STRUCTURE if n >= 4 => {
                if let Some(&member) = values.get(&i[3])
                    && let Some(mm) = m.members.get_mut(member as usize)
                {
                    mm.structure = true;
                }
            }
            _ => {}
        }
    }
    for &member in values.values() {
        if let Some(mm) = m.members.get_mut(member as usize) {
            mm.loaded = true;
        }
    }
    Ok(m)
}

/// `words` with each heap array DXC put at descriptor set `marker` moved to the set of its kind
/// (`larp_bind::HeapKind::set`), at `larp_bind::HEAP_BINDING`; an error naming one of no heap kind.
pub fn place_heaps(words: &[u32], marker: u32) -> Result<Vec<u32>, String> {
    let module = read(words)?;
    let mut sets: HashMap<u32, u32> = HashMap::new();
    for d in module.descriptors.iter().filter(|d| d.set == marker) {
        match &d.kind {
            Kind::Heap(kind) => {
                sets.insert(d.id, kind.set());
            }
            Kind::Sampler => return Err(format!("{}: a sampler in the view heap", d.name)),
            Kind::Other(what) => return Err(format!("{}: {what} in the view heap", d.name)),
        }
    }
    let mut out = words.to_vec();
    for (at, n) in instructions(words)? {
        let i = &words[at..at + n];
        if i[0] & 0xffff != OP_DECORATE || n < 4 {
            continue;
        }
        let Some(&set) = sets.get(&i[1]) else {
            continue;
        };
        match i[2] {
            DEC_DESCRIPTOR_SET => out[at + 3] = set,
            DEC_BINDING => out[at + 3] = larp_bind::HEAP_BINDING,
            _ => {}
        }
    }
    Ok(out)
}

/// `words` with member `index` of the block type `block` at `offset`, for each pair of `places`.
pub fn set_offsets(words: &[u32], block: u32, places: &[(u32, u32)]) -> Result<Vec<u32>, String> {
    let mut out = words.to_vec();
    let mut done = 0;
    for (at, n) in instructions(words)? {
        let i = &words[at..at + n];
        if i[0] & 0xffff == OP_MEMBER_DECORATE
            && n >= 5
            && i[1] == block
            && i[3] == DEC_OFFSET
            && let Some(&(_, offset)) = places.iter().find(|(member, _)| *member == i[2])
        {
            out[at + 4] = offset;
            done += 1;
        }
    }
    if done != places.len() {
        return Err(format!(
            "{} of the block's {} members have an offset to set",
            done,
            places.len()
        ));
    }
    Ok(out)
}

/// `words` with `notes` in place of the notes it has (`larp_bind::Notes`), where the logical layout has them: after
/// the debug names, before the first annotation (the SPIR-V specification, 2.4 "Logical Layout of a Module", 7).
pub fn with_notes(words: &[u32], notes: &Notes) -> Result<Vec<u32>, String> {
    let mut out = words[..5].to_vec();
    let mut inserted = false;
    for (at, n) in instructions(words)? {
        let i = &words[at..at + n];
        let op = i[0] & 0xffff;
        if op == OP_MODULE_PROCESSED && string(&i[1..]).starts_with("larp.") {
            continue;
        }
        // Capabilities, extensions, imports, the memory model, entry points, execution modes, debug strings and
        // names, and notes of others.
        if !inserted && !matches!(op, 2..=7 | 10 | 11 | 14..=17 | OP_MODULE_PROCESSED | 331) {
            for note in notes.strings() {
                out.extend(larp_bind::processed_instruction(&note));
            }
            inserted = true;
        }
        out.extend_from_slice(i);
    }
    if !inserted {
        return Err("a module without annotations or code".to_owned());
    }
    Ok(out)
}

/// The register a block member reads, by its name: `larp_user` the user data, `larp_<b|t|u><n>` root view `n` of
/// that class; `None` for another name.
pub fn member_register(name: &str) -> Option<Option<(char, u8)>> {
    if name == USER {
        return Some(None);
    }
    let rest = name.strip_prefix("larp_")?;
    let class = rest
        .chars()
        .next()
        .filter(|c| matches!(c, 'b' | 't' | 'u'))?;
    let n = rest[1..]
        .parse::<u8>()
        .ok()
        .filter(|_| rest[1..].bytes().all(|b| b.is_ascii_digit()))?;
    Some(Some((class, n)))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A module of a compute entry point `main` with one push constant block of `members` (name, bits of an integer
    /// scalar), one heap array of storage buffers at set `heap_set`, and one immediate sampler at (8, 0).
    pub(crate) fn module(members: &[(&str, u32)], heap_set: u32) -> Vec<u32> {
        let mut w = vec![larp_bind::SPIRV_MAGIC, 0x0001_0600, 0, 100, 0];
        let text = |op: u32, before: &[u32], s: &str| {
            let mut b = s.as_bytes().to_vec();
            b.push(0);
            b.resize(b.len().next_multiple_of(4), 0);
            let mut i = vec![0];
            i.extend(before);
            i.extend(
                b.chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            );
            i[0] = (i.len() as u32) << 16 | op;
            i
        };
        w.extend([2 << 16 | 17, 1]); // OpCapability Shader
        w.extend([3 << 16 | 14, 0, 1]); // OpMemoryModel Logical GLSL450
        w.extend(text(OP_ENTRY_POINT, &[5, 1], "main"));
        w.extend(text(OP_NAME, &[20], "heap"));
        w.extend(text(OP_NAME, &[21], "samp"));
        for (k, (name, _)) in members.iter().enumerate() {
            w.extend(text(OP_MEMBER_NAME, &[10, k as u32], name));
        }
        w.extend([4 << 16 | OP_DECORATE, 20, DEC_DESCRIPTOR_SET, heap_set]);
        w.extend([4 << 16 | OP_DECORATE, 20, DEC_BINDING, 0]);
        w.extend([4 << 16 | OP_DECORATE, 21, DEC_DESCRIPTOR_SET, 8]);
        w.extend([4 << 16 | OP_DECORATE, 21, DEC_BINDING, 0]);
        let mut at = 0;
        for (k, (_, bits)) in members.iter().enumerate() {
            w.extend([5 << 16 | OP_MEMBER_DECORATE, 10, k as u32, DEC_OFFSET, at]);
            at += bits / 8;
        }
        w.extend([4 << 16 | OP_TYPE_INT, 30, 32, 0]);
        w.extend([4 << 16 | OP_TYPE_INT, 31, 64, 0]);
        let mut st = vec![0, 10];
        st.extend(
            members
                .iter()
                .map(|(_, bits)| if *bits == 64 { 31 } else { 30 }),
        );
        st[0] = (st.len() as u32) << 16 | OP_TYPE_STRUCT;
        w.extend(st);
        w.extend([4 << 16 | OP_TYPE_POINTER, 11, SC_PUSH_CONSTANT, 10]);
        w.extend([3 << 16 | OP_TYPE_STRUCT, 32, 29]);
        w.extend([3 << 16 | OP_TYPE_RUNTIME_ARRAY, 29, 30]);
        w.extend([3 << 16 | OP_TYPE_RUNTIME_ARRAY, 33, 32]);
        w.extend([4 << 16 | OP_TYPE_POINTER, 34, SC_STORAGE_BUFFER, 33]);
        w.extend([2 << 16 | OP_TYPE_SAMPLER, 35]);
        w.extend([4 << 16 | OP_TYPE_POINTER, 36, SC_UNIFORM_CONSTANT, 35]);
        w.extend([4 << 16 | OP_VARIABLE, 11, 12, SC_PUSH_CONSTANT]);
        w.extend([4 << 16 | OP_VARIABLE, 34, 20, SC_STORAGE_BUFFER]);
        w.extend([4 << 16 | OP_VARIABLE, 36, 21, SC_UNIFORM_CONSTANT]);
        w
    }

    #[test]
    fn a_module_s_block_members_and_descriptors_are_read_by_name() {
        let m = read(&module(&[("larp_t252", 32), ("larp_t253", 64)], 30)).unwrap();
        assert_eq!(m.stage, Some(Stage::Compute));
        assert_eq!(m.blocks, 1);
        let names: Vec<_> = m
            .members
            .iter()
            .map(|m| (m.name.as_str(), m.int_bits, m.offset))
            .collect();
        assert_eq!(
            names,
            [("larp_t252", Some(32), 0), ("larp_t253", Some(64), 4)]
        );
        assert_eq!(m.descriptors.len(), 2);
        assert_eq!(m.descriptors[0].kind, Kind::Heap(HeapKind::StorageBuffer));
        assert!(m.descriptors[0].array);
        assert_eq!(m.descriptors[1].kind, Kind::Sampler);
    }

    #[test]
    fn heap_arrays_at_the_marker_move_to_their_kind_s_set_and_nothing_else_moves() {
        let words = module(&[("larp_user", 32)], 30);
        let placed = read(&place_heaps(&words, 30).unwrap()).unwrap();
        assert_eq!(
            (placed.descriptors[0].set, placed.descriptors[0].binding),
            (HeapKind::StorageBuffer.set(), 0)
        );
        assert_eq!(
            (placed.descriptors[1].set, placed.descriptors[1].binding),
            (8, 0)
        );
        // A module with nothing at the marker is unchanged.
        assert_eq!(place_heaps(&words, 31).unwrap(), words);
    }

    #[test]
    fn offsets_are_set_member_by_member_in_any_order_and_notes_replace_the_old() {
        let words = module(
            &[("larp_t252", 32), ("larp_user", 32), ("larp_t248", 64)],
            30,
        );
        let block = read(&words).unwrap().block.unwrap();
        let placed = set_offsets(&words, block, &[(0, 24), (1, 0), (2, 16)]).unwrap();
        let offsets: Vec<u32> = read(&placed)
            .unwrap()
            .members
            .iter()
            .map(|m| m.offset)
            .collect();
        assert_eq!(offsets, [24, 0, 16]);
        assert!(set_offsets(&words, block, &[(3, 0)]).is_err());
        let first = Notes {
            wave: Some(32),
            ..Notes::default()
        };
        let second = Notes {
            block: Some((32, false)),
            static_samplers: 1,
            ..Notes::default()
        };
        let noted = with_notes(&with_notes(&placed, &first).unwrap(), &second).unwrap();
        assert_eq!(Notes::read(&noted), Some(second));
        assert_eq!(read(&noted).unwrap().members.len(), 3);
    }

    #[test]
    fn member_names_give_their_registers() {
        assert_eq!(member_register("larp_user"), Some(None));
        assert_eq!(member_register("larp_t253"), Some(Some(('t', 253))));
        assert_eq!(member_register("larp_u4"), Some(Some(('u', 4))));
        assert_eq!(member_register("larp_s0"), None);
        assert_eq!(member_register("larp_t256"), None);
        assert_eq!(member_register("larp_t+1"), None);
        assert_eq!(member_register("view_shifts"), None);
    }
}
