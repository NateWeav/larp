//! A SPIR-V module under construction, and its binary form.
//!
//! The module is kept in the sections of SPIR-V's logical layout (2.4 of the
//! specification) and written in that order. Types and constants are made
//! once each: asking for one again gives the same id. SPIR-V forbids two
//! declarations of one scalar, vector or pointer type, and a duplicate would
//! make the validator refuse the module. Arrays and structures are keyed by
//! their layout too, so a type laid out explicitly (a buffer's) and the same
//! type without a layout (group memory's) are two declarations, as Vulkan
//! wants: explicit layout decorations are allowed only on types in the
//! storage classes that have a layout.

use std::collections::{BTreeSet, HashMap};

use spirv::{
    AddressingModel, BuiltIn, Capability, Decoration, Dim, ExecutionMode, ExecutionModel,
    ImageFormat, MemoryModel, Op, StorageClass,
};

/// A result id.
pub(crate) type Id = u32;

/// A type, as the module declares it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Type {
    Void,
    Bool,
    /// Width in bits, and whether signed. The translation keeps integers
    /// unsigned: SPIR-V's integer instructions say how they read their
    /// operands, whatever the type's signedness. Signed types serve where
    /// Vulkan reads the signedness (the sampled type of a signed image).
    Int(u32, bool),
    Float(u32),
    Vector(Id, u32),
    /// Element, length and, laid out, the stride.
    Array(Id, u32, Option<u32>),
    /// Element and, laid out, the stride.
    RuntimeArray(Id, Option<u32>),
    /// Members, and, laid out, their offsets and whether the structure is
    /// a `Block` (an interface block of a buffer or the push constants).
    Struct(Vec<Id>, Option<(Vec<u32>, bool)>),
    Pointer(StorageClass, Id),
    Function(Id, Vec<Id>),
    Image(Image),
    Sampler,
    SampledImage(Id),
    AccelerationStructure,
    RayQuery,
}

/// What an `OpTypeImage` declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Image {
    pub sampled_type: Id,
    pub dim: Dim,
    pub arrayed: bool,
    pub ms: bool,
    /// Read through a sampler (or fetched), not as storage.
    pub sampled: bool,
    pub format: ImageFormat,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Constant {
    Scalar(Id, Vec<u32>),
    Bool(bool),
    Composite(Id, Vec<Id>),
    Undef(Id),
}

/// The words of one instruction: its opcode and word count, then `operands`.
pub(crate) fn inst(out: &mut Vec<u32>, op: Op, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | op as u32);
    out.extend_from_slice(operands);
}

/// A literal string as SPIR-V words: UTF-8, a terminating zero always, and
/// zeros to a whole word.
pub(crate) fn string(text: &str) -> Vec<u32> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// A module under construction.
pub(crate) struct Builder {
    bound: u32,
    capabilities: BTreeSet<u32>,
    extensions: BTreeSet<&'static str>,
    glsl: Option<Id>,
    addressing: AddressingModel,
    entry: Option<(ExecutionModel, Id, Vec<Id>)>,
    modes: Vec<Vec<u32>>,
    names: Vec<u32>,
    processed: Vec<String>,
    annotations: Vec<u32>,
    globals: Vec<u32>,
    functions: Vec<u32>,
    types: HashMap<Type, Id>,
    declared: HashMap<Id, Type>,
    constants: HashMap<Constant, Id>,
    /// Every global variable, for the entry point's interface (SPIR-V 1.4
    /// on lists all of them, whatever their storage class).
    variables: Vec<Id>,
    /// The built-ins already declared, by storage class.
    builtins: HashMap<(StorageClass, BuiltIn), Id>,
    /// The decorations written, for [`Builder::decorate`].
    decorated: std::collections::HashSet<(Id, u32, Vec<u32>)>,
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl Builder {
    pub fn new() -> Self {
        let mut b = Builder {
            bound: 1,
            capabilities: BTreeSet::new(),
            extensions: BTreeSet::new(),
            glsl: None,
            addressing: AddressingModel::Logical,
            entry: None,
            modes: Vec::new(),
            names: Vec::new(),
            processed: Vec::new(),
            annotations: Vec::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            types: HashMap::new(),
            declared: HashMap::new(),
            constants: HashMap::new(),
            variables: Vec::new(),
            builtins: HashMap::new(),
            decorated: std::collections::HashSet::new(),
        };
        b.capability(Capability::Shader);
        b
    }

    /// A fresh id.
    pub fn id(&mut self) -> Id {
        let id = self.bound;
        self.bound += 1;
        id
    }

    pub fn capability(&mut self, c: Capability) {
        self.capabilities.insert(c as u32);
    }

    pub fn has_capability(&self, c: Capability) -> bool {
        self.capabilities.contains(&(c as u32))
    }

    pub fn extension(&mut self, name: &'static str) {
        self.extensions.insert(name);
    }

    /// The `GLSL.std.450` instruction set.
    pub fn glsl(&mut self) -> Id {
        match self.glsl {
            Some(id) => id,
            None => {
                let id = self.id();
                self.glsl = Some(id);
                id
            }
        }
    }

    /// Pointers to `PhysicalStorageBuffer` need the 64-bit addressing model.
    pub fn physical_addresses(&mut self) {
        if self.addressing != AddressingModel::PhysicalStorageBuffer64 {
            self.addressing = AddressingModel::PhysicalStorageBuffer64;
            self.capability(Capability::PhysicalStorageBufferAddresses);
        }
    }

    pub fn entry_point(&mut self, model: ExecutionModel, function: Id) {
        self.entry = Some((model, function, Vec::new()));
    }

    pub fn mode(&mut self, function: Id, mode: ExecutionMode, operands: &[u32]) {
        let mut words = Vec::with_capacity(3 + operands.len());
        inst(
            &mut words,
            Op::ExecutionMode,
            &[&[function, mode as u32][..], operands].concat(),
        );
        self.modes.push(words);
    }

    /// A debug name (the tests name blocks by their node).
    #[cfg(test)]
    pub fn name(&mut self, target: Id, name: &str) {
        inst(
            &mut self.names,
            Op::Name,
            &[&[target][..], &string(name)].concat(),
        );
    }

    /// An `OpModuleProcessed` string (the notes of `larp_bind::Notes`).
    pub fn processed(&mut self, text: String) {
        self.processed.push(text);
    }

    /// Decorates `target`, once: a decoration a target already has is not
    /// written again (SPIR-V refuses most decorations twice).
    pub fn decorate(&mut self, target: Id, d: Decoration, operands: &[u32]) {
        if self.decorated.insert((target, d as u32, operands.to_vec())) {
            inst(
                &mut self.annotations,
                Op::Decorate,
                &[&[target, d as u32][..], operands].concat(),
            );
        }
    }

    pub fn member_decorate(&mut self, target: Id, member: u32, d: Decoration, operands: &[u32]) {
        inst(
            &mut self.annotations,
            Op::MemberDecorate,
            &[&[target, member, d as u32][..], operands].concat(),
        );
    }

    /// The id of `t`, declared on first use.
    pub fn ty(&mut self, t: Type) -> Id {
        if let Some(&id) = self.types.get(&t) {
            return id;
        }
        let id = self.id();
        let g = &mut self.globals;
        match &t {
            Type::Void => inst(g, Op::TypeVoid, &[id]),
            Type::Bool => inst(g, Op::TypeBool, &[id]),
            Type::Int(width, signed) => inst(g, Op::TypeInt, &[id, *width, u32::from(*signed)]),
            Type::Float(width) => inst(g, Op::TypeFloat, &[id, *width]),
            Type::Vector(e, n) => inst(g, Op::TypeVector, &[id, *e, *n]),
            Type::Array(e, n, _) => {
                let u32t = self.ty(Type::Int(32, false));
                let len = self.constant_u32(u32t, *n);
                inst(&mut self.globals, Op::TypeArray, &[id, *e, len]);
            }
            Type::RuntimeArray(e, _) => inst(g, Op::TypeRuntimeArray, &[id, *e]),
            Type::Struct(members, _) => {
                inst(g, Op::TypeStruct, &[&[id][..], members].concat());
            }
            Type::Pointer(class, to) => inst(g, Op::TypePointer, &[id, *class as u32, *to]),
            Type::Function(ret, params) => {
                inst(g, Op::TypeFunction, &[&[id, *ret][..], params].concat());
            }
            Type::Image(i) => inst(
                g,
                Op::TypeImage,
                &[
                    id,
                    i.sampled_type,
                    i.dim as u32,
                    // Depth: not said (the sampler's comparison decides).
                    2,
                    u32::from(i.arrayed),
                    u32::from(i.ms),
                    if i.sampled { 1 } else { 2 },
                    i.format as u32,
                ],
            ),
            Type::Sampler => inst(g, Op::TypeSampler, &[id]),
            Type::SampledImage(image) => inst(g, Op::TypeSampledImage, &[id, *image]),
            Type::AccelerationStructure => inst(g, Op::TypeAccelerationStructureKHR, &[id]),
            Type::RayQuery => inst(g, Op::TypeRayQueryKHR, &[id]),
        }
        match &t {
            Type::Array(_, _, Some(stride)) | Type::RuntimeArray(_, Some(stride)) => {
                self.decorate(id, Decoration::ArrayStride, &[*stride]);
            }
            Type::Struct(_, Some((offsets, block))) => {
                for (m, &offset) in offsets.iter().enumerate() {
                    self.member_decorate(id, m as u32, Decoration::Offset, &[offset]);
                }
                if *block {
                    self.decorate(id, Decoration::Block, &[]);
                }
            }
            _ => {}
        }
        self.declared.insert(id, t.clone());
        self.types.insert(t, id);
        id
    }

    pub fn void(&mut self) -> Id {
        self.ty(Type::Void)
    }
    pub fn bool(&mut self) -> Id {
        self.ty(Type::Bool)
    }
    pub fn u32(&mut self) -> Id {
        self.ty(Type::Int(32, false))
    }
    pub fn i32(&mut self) -> Id {
        self.ty(Type::Int(32, true))
    }
    pub fn f32(&mut self) -> Id {
        self.ty(Type::Float(32))
    }
    pub fn vector(&mut self, of: Id, n: u32) -> Id {
        self.ty(Type::Vector(of, n))
    }
    pub fn pointer(&mut self, class: StorageClass, to: Id) -> Id {
        self.ty(Type::Pointer(class, to))
    }

    /// The type declared as `id`.
    pub fn declared(&self, id: Id) -> Option<&Type> {
        self.declared.get(&id)
    }

    fn constant(&mut self, c: Constant) -> Id {
        if let Some(&id) = self.constants.get(&c) {
            return id;
        }
        let id = self.id();
        let g = &mut self.globals;
        match &c {
            Constant::Scalar(ty, words) => {
                inst(g, Op::Constant, &[&[*ty, id][..], words].concat());
            }
            Constant::Bool(true) => {
                let b = self.bool();
                inst(&mut self.globals, Op::ConstantTrue, &[b, id]);
            }
            Constant::Bool(false) => {
                let b = self.bool();
                inst(&mut self.globals, Op::ConstantFalse, &[b, id]);
            }
            Constant::Composite(ty, parts) => {
                inst(g, Op::ConstantComposite, &[&[*ty, id][..], parts].concat());
            }
            Constant::Undef(ty) => inst(g, Op::Undef, &[*ty, id]),
        }
        self.constants.insert(c, id);
        id
    }

    /// A 32-bit (or narrower) scalar constant of type `ty`.
    pub fn constant_u32(&mut self, ty: Id, v: u32) -> Id {
        self.constant(Constant::Scalar(ty, vec![v]))
    }
    /// A 64-bit scalar constant of type `ty`, low word first.
    pub fn constant_u64(&mut self, ty: Id, v: u64) -> Id {
        self.constant(Constant::Scalar(ty, vec![v as u32, (v >> 32) as u32]))
    }
    pub fn constant_bool(&mut self, v: bool) -> Id {
        self.constant(Constant::Bool(v))
    }
    pub fn composite(&mut self, ty: Id, parts: Vec<Id>) -> Id {
        self.constant(Constant::Composite(ty, parts))
    }
    pub fn undef(&mut self, ty: Id) -> Id {
        self.constant(Constant::Undef(ty))
    }
    /// `v` as a 32-bit unsigned constant.
    pub fn uint(&mut self, v: u32) -> Id {
        let t = self.u32();
        self.constant_u32(t, v)
    }
    /// `v` as a 32-bit float constant (by its bits).
    pub fn float_bits(&mut self, bits: u32) -> Id {
        let t = self.f32();
        self.constant_u32(t, bits)
    }

    /// A global variable of `pointer` type (a pointer type of `class`),
    /// optionally initialised.
    pub fn variable(&mut self, pointer: Id, class: StorageClass, init: Option<Id>) -> Id {
        let id = self.id();
        let mut ops = vec![pointer, id, class as u32];
        ops.extend(init);
        inst(&mut self.globals, Op::Variable, &ops);
        self.variables.push(id);
        id
    }

    /// The built-in `b` as a variable of `ty` in `class` (`Input` or
    /// `Output`), declared once.
    pub fn builtin(&mut self, class: StorageClass, b: BuiltIn, ty: Id) -> Id {
        if let Some(&id) = self.builtins.get(&(class, b)) {
            return id;
        }
        let p = self.pointer(class, ty);
        let id = self.variable(p, class, None);
        self.decorate(id, Decoration::BuiltIn, &[b as u32]);
        self.builtins.insert((class, b), id);
        id
    }

    /// Appends a function's words (from `OpFunction` to `OpFunctionEnd`).
    pub fn function(&mut self, words: &[u32]) {
        self.functions.extend_from_slice(words);
    }

    /// The module's words.
    pub fn finish(mut self) -> Vec<u32> {
        let mut w = vec![
            spirv::MAGIC_NUMBER,
            0x0001_0600,
            // The generator: none registered.
            0,
            self.bound,
            0,
        ];
        for &c in &self.capabilities {
            inst(&mut w, Op::Capability, &[c]);
        }
        for e in &self.extensions {
            inst(&mut w, Op::Extension, &string(e));
        }
        if let Some(id) = self.glsl {
            inst(
                &mut w,
                Op::ExtInstImport,
                &[&[id][..], &string("GLSL.std.450")].concat(),
            );
        }
        inst(
            &mut w,
            Op::MemoryModel,
            &[self.addressing as u32, MemoryModel::GLSL450 as u32],
        );
        if let Some((model, f, _)) = self.entry.take() {
            let mut ops = vec![model as u32, f];
            ops.extend(string("main"));
            ops.extend(&self.variables);
            inst(&mut w, Op::EntryPoint, &ops);
        }
        for m in &self.modes {
            w.extend(m);
        }
        w.extend(&self.names);
        for text in &self.processed {
            inst(&mut w, Op::ModuleProcessed, &string(text));
        }
        w.extend(&self.annotations);
        w.extend(&self.globals);
        w.extend(&self.functions);
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_type_or_constant_asked_for_twice_is_declared_once() {
        let mut b = Builder::new();
        let u = b.u32();
        assert_eq!(b.u32(), u);
        let one = b.uint(1);
        assert_eq!(b.uint(1), one);
        assert_ne!(b.uint(2), one);
        // The same bits in another type are another constant.
        let f = b.float_bits(1);
        assert_ne!(f, one);
        // An array laid out and one without a layout are two declarations.
        let plain = b.ty(Type::Array(u, 4, None));
        let laid = b.ty(Type::Array(u, 4, Some(4)));
        assert_ne!(plain, laid);
        assert_eq!(b.ty(Type::Array(u, 4, Some(4))), laid);
    }

    #[test]
    fn strings_end_in_a_zero_and_fill_whole_words() {
        assert_eq!(string(""), [0]);
        assert_eq!(string("abc"), [u32::from_le_bytes(*b"abc\0")]);
        assert_eq!(string("abcd"), [u32::from_le_bytes(*b"abcd"), 0]);
    }

    #[test]
    fn the_notes_a_module_carries_are_read_back_by_larp_bind() {
        let mut b = Builder::new();
        let notes = larp_bind::Notes {
            block: Some((16, false)),
            wave: Some(32),
            static_samplers: 2,
            inputs: vec![("POSITION".into(), 0, 3)],
        };
        for s in notes.strings() {
            b.processed(s);
        }
        let words = b.finish();
        assert_eq!(larp_bind::Notes::read(&words), Some(notes));
    }
}
