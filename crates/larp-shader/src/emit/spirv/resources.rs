//! What a handle is on the Vulkan host, and the variables that show it.
//!
//! A handle of the module is `annotateHandle` of `createHandleFromBinding`
//! (the user data, a root view, an immediate sampler) or of
//! `createHandleFromHeap` (an index into the view or the sampler heap); the
//! annotation says what the code reads it as. On the Vulkan host:
//!
//! * the user data are the root constants that begin the stage's block of
//!   root arguments ([`larp_bind::block`]) in the push constants, or in
//!   memory at the address the push constants hold where the block does not
//!   fit the stage's share;
//! * a root view is the argument after them in the root signature's order:
//!   a 64-bit device address, read through a `PhysicalStorageBuffer`
//!   pointer, or the index of a view in the heap where the host binds it as
//!   a table of one view ([`super::root_view_is_table`]);
//! * a view of the heap is an element of the array of the set of its
//!   [`larp_bind::HeapKind`]; a raw buffer is a storage buffer of words, a
//!   typed buffer a texel buffer, a texture an image, a constant buffer a
//!   uniform buffer of 64 KiB;
//! * an immediate sampler is binding `n` of the stage's own set.
//!
//! Every variable of a set shows the same array of descriptors; a set may
//! have several variables (an image of floats and one of integers), which
//! Vulkan allows where each matches the descriptor type of the binding.

use std::collections::HashMap;

use spirv::{Capability, Decoration, Dim, ImageFormat, Op as SpvOp, StorageClass};

use super::super::{Const, Op, V};
use super::builder::{Id, Image, Type};
use super::function::{ANNOTATE_HANDLE, HANDLE_FROM_BINDING, HANDLE_FROM_HEAP, Writer};
use super::{RootView, refuse};
use crate::ShaderError;
use crate::emit::shader::{ROOT_CBV_SPACE, SAMPLER_SPACE, Shader, USER_DATA_SPACE};

type R<T> = Result<T, ShaderError>;

/// Where a handle's descriptor comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Bound {
    /// The user data (`b0` of space 0 on D3D12).
    UserData,
    /// A root view: its argument's position in the block.
    Root {
        arg: usize,
        kind: RootView,
        slot: u8,
    },
    /// An element of the view or the sampler heap.
    Heap {
        index: V,
        sampler: bool,
        nonuniform: bool,
    },
    /// Immediate sampler `n`.
    StaticSampler(u32),
}

/// A handle: where it comes from and its annotation's two words.
#[derive(Clone, Copy, Debug)]
pub(super) struct Handle {
    pub bound: Bound,
    pub props: (u32, u32),
}

impl Handle {
    /// The DXIL resource kind (shape).
    pub fn shape(&self) -> u32 {
        self.props.0 & 0xFF
    }
    pub fn uav(&self) -> bool {
        self.props.0 & 0x1000 != 0
    }
    /// The element's component type (DXIL `CompType`) of a typed view.
    pub fn component(&self) -> u32 {
        self.props.1 & 0xFF
    }
}

/// A pointer to a buffer's words: through a device address, or an element
/// of the heap's storage buffers.
#[derive(Clone, Copy, Debug)]
pub(super) enum Words {
    /// A `PhysicalStorageBuffer` pointer to the words.
    Address(Id),
    /// The heap's storage buffer at this index; `read_only` for a view
    /// the program cannot write (a shader resource view).
    Heap {
        index: Id,
        nonuniform: bool,
        read_only: bool,
    },
}

pub(super) struct Resources {
    /// The variables of the module's globals.
    pub globals: HashMap<u32, Id>,
    pub stage: larp_bind::Stage,
    /// The root views in the root signature's order, after the user data.
    views: Vec<(RootView, u8)>,
    user_data: bool,
    /// The stage's block of root arguments, if it has any.
    pub block: Option<larp_bind::Block>,
    args: Vec<larp_bind::Arg>,
    /// The push constant variable and the type of the block it holds (or
    /// of the block in memory, where indirect).
    push: Option<(Id, Id)>,
    vars: HashMap<(u32, Id, bool), Id>,
}

impl Resources {
    pub fn new(s: &Shader) -> R<Self> {
        let stage = super::stage_of(s);
        let user_dwords = s.user_data.next_multiple_of(4);
        let slots = |list: &[(u8, V)]| list.iter().map(|r| r.0).collect::<Vec<u8>>();
        let (cbvs, srvs, uavs) = (
            slots(&s.root_cbvs),
            slots(&s.root_srvs),
            slots(&s.root_uavs),
        );
        // Translated shaders read none of the ray-tracing positions' slots.
        let args = super::root_args(user_dwords, &cbvs, &srvs, &uavs, |_| false);
        let mut views = Vec::new();
        views.extend(cbvs.iter().map(|&s| (RootView::Cbv, s)));
        views.extend(srvs.iter().map(|&s| (RootView::Srv, s)));
        views.extend(uavs.iter().map(|&s| (RootView::Uav, s)));
        let block = (!args.is_empty()).then(|| larp_bind::block(stage, &args));
        if stage == larp_bind::Stage::Geometry && !args.is_empty() {
            return Err(refuse("a geometry stage with root arguments"));
        }
        Ok(Resources {
            globals: HashMap::new(),
            stage,
            views,
            user_data: user_dwords > 0,
            block,
            args,
            push: None,
            vars: HashMap::new(),
        })
    }
}

impl Writer<'_> {
    /// What handle `v` is.
    pub(super) fn handle(&self, v: V) -> R<Handle> {
        let m = self.m;
        let call = |v: V| -> R<(i64, Vec<V>)> {
            let V::Inst(i) = v else {
                return Err(refuse("a handle that is no call"));
            };
            match &m.insts[i as usize].op {
                Op::Call(_, args) => {
                    let code = self.opcode(i).ok_or(refuse("a handle of no intrinsic"))?;
                    Ok((code, args[1..].to_vec()))
                }
                _ => Err(refuse("a handle that is no call")),
            }
        };
        let (code, args) = call(v)?;
        if code != ANNOTATE_HANDLE {
            return Err(refuse("a handle without its annotation"));
        }
        let words = |c: V| -> R<Vec<i64>> {
            let V::Const(k) = c else {
                return Err(refuse("a handle's description that is no constant"));
            };
            match &m.consts[k as usize].1 {
                Const::Aggregate(parts) => parts
                    .iter()
                    .map(|&p| {
                        m.int_value(V::Const(p))
                            .ok_or(refuse("a handle's description"))
                    })
                    .collect(),
                _ => Err(refuse("a handle's description that is no aggregate")),
            }
        };
        let p = words(args[1])?;
        let props = (p[0] as u32, p[1] as u32);
        let (code, inner) = call(args[0])?;
        let bound = match code {
            HANDLE_FROM_HEAP => Bound::Heap {
                index: inner[0],
                sampler: m.int_value(inner[1]).is_some_and(|x| x != 0),
                nonuniform: m.int_value(inner[2]).is_none_or(|x| x != 0),
            },
            HANDLE_FROM_BINDING => {
                let b = words(inner[0])?;
                let (lo, space, class) = (b[0] as u32, b[2] as u32, b[3] as u8);
                match (space, class) {
                    (USER_DATA_SPACE, 2) if lo == 0 => Bound::UserData,
                    (SAMPLER_SPACE, 3) => Bound::StaticSampler(lo),
                    (ROOT_CBV_SPACE, 0..=2) => {
                        let kind = match class {
                            0 => RootView::Srv,
                            1 => RootView::Uav,
                            _ => RootView::Cbv,
                        };
                        let slot = lo as u8;
                        let at = self
                            .res
                            .views
                            .iter()
                            .position(|&x| x == (kind, slot))
                            .ok_or(refuse("a root view the shader does not list"))?;
                        Bound::Root {
                            arg: at + usize::from(self.res.user_data),
                            kind,
                            slot,
                        }
                    }
                    _ => return Err(refuse("a binding of no Vulkan form")),
                }
            }
            _ => return Err(refuse("a handle of no known kind")),
        };
        Ok(Handle { bound, props })
    }

    /// The type of the block of root arguments: one member per argument.
    fn root_struct(&mut self, at: u32) -> Id {
        let block = self.res.block.clone().expect("a block");
        let u32t = self.b.u32();
        let mut members = Vec::new();
        for arg in &self.res.args {
            members.push(match *arg {
                larp_bind::Arg::Constants(n) => self.b.ty(Type::Array(u32t, n.max(1), Some(4))),
                larp_bind::Arg::Address => {
                    self.b.capability(Capability::Int64);
                    self.b.ty(Type::Int(64, false))
                }
                larp_bind::Arg::Table => u32t,
            });
        }
        let offsets = block.offsets.iter().map(|o| o + at).collect();
        self.b.ty(Type::Struct(members, Some((offsets, true))))
    }

    /// The push constant variable and the type the root arguments are read
    /// through.
    fn push(&mut self) -> R<(Id, Id)> {
        if let Some(p) = self.res.push {
            return Ok(p);
        }
        let block = self
            .res
            .block
            .clone()
            .ok_or(refuse("root arguments of a stage without any"))?;
        let p = if block.indirect {
            self.b.physical_addresses();
            self.b.capability(Capability::Int64);
            let u64t = self.b.ty(Type::Int(64, false));
            let holder = self.b.ty(Type::Struct(
                vec![u64t],
                Some((vec![block.push_offset], true)),
            ));
            let pt = self.b.pointer(StorageClass::PushConstant, holder);
            let var = self.b.variable(pt, StorageClass::PushConstant, None);
            let root = self.root_struct(0);
            (var, root)
        } else {
            let root = self.root_struct(block.push_offset);
            let pt = self.b.pointer(StorageClass::PushConstant, root);
            let var = self.b.variable(pt, StorageClass::PushConstant, None);
            (var, root)
        };
        self.res.push = Some(p);
        Ok(p)
    }

    /// A pointer to member `member` (and element `element`) of the root
    /// arguments, of type `ty`; with the alignment a load through it needs
    /// (none in the push constants).
    fn root_member(&mut self, member: u32, element: Option<Id>, ty: Id) -> R<(Id, Option<u32>)> {
        let (var, root) = self.push()?;
        let indirect = self.res.block.as_ref().is_some_and(|b| b.indirect);
        let k = self.b.uint(member);
        let mut chain = vec![k];
        chain.extend(element);
        if indirect {
            let key = (self.cur, V::Global(u32::MAX), 1);
            let base = match self.memo.get(&key) {
                Some(&p) => p,
                None => {
                    let u64t = self.b.ty(Type::Int(64, false));
                    let pt = self.b.pointer(StorageClass::PushConstant, u64t);
                    let zero = self.b.uint(0);
                    let at = self.emit(SpvOp::AccessChain, pt, &[var, zero]);
                    let address = self.emit(SpvOp::Load, u64t, &[at]);
                    let rp = self.b.pointer(StorageClass::PhysicalStorageBuffer, root);
                    let p = self.emit(SpvOp::ConvertUToPtr, rp, &[address]);
                    self.memo.insert(key, p);
                    p
                }
            };
            let pt = self.b.pointer(StorageClass::PhysicalStorageBuffer, ty);
            let mut ops = vec![base];
            ops.extend(chain);
            let p = self.emit(SpvOp::AccessChain, pt, &ops);
            let align = if self.b.declared(ty) == Some(&Type::Int(64, false)) {
                8
            } else {
                4
            };
            Ok((p, Some(align)))
        } else {
            let pt = self.b.pointer(StorageClass::PushConstant, ty);
            let mut ops = vec![var];
            ops.extend(chain);
            Ok((self.emit(SpvOp::AccessChain, pt, &ops), None))
        }
    }

    fn load_maybe_aligned(&mut self, ty: Id, p: Id, align: Option<u32>) -> Id {
        match align {
            Some(a) => self.load_aligned(ty, p, a),
            None => self.emit(SpvOp::Load, ty, &[p]),
        }
    }

    /// User-data dword `index` (an id of a 32-bit integer).
    pub(super) fn user_dword(&mut self, index: Id) -> R<Id> {
        let u32t = self.b.u32();
        let (p, align) = self.root_member(0, Some(index), u32t)?;
        Ok(self.load_maybe_aligned(u32t, p, align))
    }

    /// Root argument `arg`'s address (a 64-bit integer).
    pub(super) fn arg_address(&mut self, arg: usize) -> R<Id> {
        let u64t = self.b.ty(Type::Int(64, false));
        let (p, align) = self.root_member(arg as u32, None, u64t)?;
        Ok(self.load_maybe_aligned(u64t, p, align))
    }

    /// Root argument `arg`'s heap index.
    pub(super) fn arg_table(&mut self, arg: usize) -> R<Id> {
        let u32t = self.b.u32();
        let (p, align) = self.root_member(arg as u32, None, u32t)?;
        Ok(self.load_maybe_aligned(u32t, p, align))
    }

    /// The type of a buffer of words: `struct { uint w[]; }`, a block.
    pub(super) fn words_struct(&mut self) -> Id {
        let u32t = self.b.u32();
        let arr = self.b.ty(Type::RuntimeArray(u32t, Some(4)));
        self.b.ty(Type::Struct(vec![arr], Some((vec![0], true))))
    }

    /// The type of a buffer of 64-bit words, for 64-bit atomics.
    fn words64_struct(&mut self) -> Id {
        self.b.capability(Capability::Int64);
        let u64t = self.b.ty(Type::Int(64, false));
        let arr = self.b.ty(Type::RuntimeArray(u64t, Some(8)));
        self.b.ty(Type::Struct(vec![arr], Some((vec![0], true))))
    }

    /// The variable of heap set `set` showing elements of type `elem` in
    /// `class`, declared once.
    pub(super) fn heap_var(&mut self, set: u32, elem: Id, class: StorageClass) -> Id {
        self.heap_var_of(set, elem, class, false)
    }

    /// [`Self::heap_var`]; with `read_only` a second variable of the same
    /// set and binding, `NonWritable`, through which the program only
    /// reads (its shader resource views, which D3D12 cannot write
    /// either): the driver may then read through the scalar cache where
    /// all lanes read one address, as it does for DXIL's read-only views.
    /// The two alias one binding, as Vulkan allows.
    pub(super) fn heap_var_of(&mut self, set: u32, elem: Id, class: StorageClass, read_only: bool) -> Id {
        if let Some(&v) = self.res.vars.get(&(set, elem, read_only)) {
            return v;
        }
        self.b.capability(Capability::RuntimeDescriptorArray);
        let arr = self.b.ty(Type::RuntimeArray(elem, None));
        let p = self.b.pointer(class, arr);
        let v = self.b.variable(p, class, None);
        self.b.decorate(v, Decoration::DescriptorSet, &[set]);
        self.b
            .decorate(v, Decoration::Binding, &[larp_bind::HEAP_BINDING]);
        if read_only {
            self.b.decorate(v, Decoration::NonWritable, &[]);
        }
        self.res.vars.insert((set, elem, read_only), v);
        v
    }

    /// The words of a raw buffer handle `h` (`Words`), made in the node
    /// being written.
    pub(super) fn words(&mut self, hv: V) -> R<Words> {
        let h = self.handle(hv)?;
        if !matches!(h.shape(), 11 | 12) {
            return Err(refuse("a raw access through a handle of another kind"));
        }
        match h.bound {
            Bound::Root { arg, kind, slot } => {
                if super::root_view_is_table(kind, slot, |_| false) {
                    let index = self.arg_table(arg)?;
                    Ok(Words::Heap {
                        index,
                        nonuniform: false,
                        read_only: !h.uav(),
                    })
                } else {
                    let key = (self.cur, hv, 2);
                    if let Some(&p) = self.memo.get(&key) {
                        return Ok(Words::Address(p));
                    }
                    let address = self.arg_address(arg)?;
                    self.b.physical_addresses();
                    let st = self.words_struct();
                    let pt = self.b.pointer(StorageClass::PhysicalStorageBuffer, st);
                    let p = self.emit(SpvOp::ConvertUToPtr, pt, &[address]);
                    self.memo.insert(key, p);
                    Ok(Words::Address(p))
                }
            }
            Bound::Heap {
                index,
                sampler: false,
                nonuniform,
            } => {
                let index = self.val(index)?;
                Ok(Words::Heap {
                    index,
                    nonuniform,
                    read_only: !h.uav(),
                })
            }
            _ => Err(refuse("a raw buffer of no Vulkan form")),
        }
    }

    /// A pointer to dword `dword` of `words`, 64-bit (`wide`) or not.
    pub(super) fn word_ptr(&mut self, words: Words, dword: Id, wide: bool) -> Id {
        let elem = if wide {
            self.b.ty(Type::Int(64, false))
        } else {
            self.b.u32()
        };
        let zero = self.b.uint(0);
        match words {
            Words::Address(p) => {
                let base = if wide {
                    let st = self.words64_struct();
                    let pt = self.b.pointer(StorageClass::PhysicalStorageBuffer, st);
                    self.emit(SpvOp::Bitcast, pt, &[p])
                } else {
                    p
                };
                let pt = self.b.pointer(StorageClass::PhysicalStorageBuffer, elem);
                self.emit(SpvOp::AccessChain, pt, &[base, zero, dword])
            }
            Words::Heap {
                index,
                nonuniform,
                read_only,
            } => {
                let st = if wide {
                    self.words64_struct()
                } else {
                    self.words_struct()
                };
                let var = self.heap_var_of(
                    larp_bind::HeapKind::StorageBuffer.set(),
                    st,
                    StorageClass::StorageBuffer,
                    read_only,
                );
                let pt = self.b.pointer(StorageClass::StorageBuffer, elem);
                let p = self.emit(SpvOp::AccessChain, pt, &[var, index, zero, dword]);
                if nonuniform {
                    self.nonuniform(p, Capability::StorageBufferArrayNonUniformIndexing);
                }
                p
            }
        }
    }

    /// Loads the dword at `p` (from [`Self::word_ptr`] of `words`).
    pub(super) fn load_word(&mut self, words: Words, p: Id, wide: bool) -> Id {
        let t = if wide {
            self.b.ty(Type::Int(64, false))
        } else {
            self.b.u32()
        };
        match words {
            Words::Address(_) => self.load_aligned(t, p, if wide { 8 } else { 4 }),
            Words::Heap { .. } => self.emit(SpvOp::Load, t, &[p]),
        }
    }

    /// Stores `v` at `p` (from [`Self::word_ptr`] of `words`).
    pub(super) fn store_word(&mut self, words: Words, p: Id, v: Id) {
        match words {
            Words::Address(_) => self.emit_void(
                SpvOp::Store,
                &[p, v, spirv::MemoryAccess::ALIGNED.bits(), 4],
            ),
            Words::Heap { .. } => self.emit_void(SpvOp::Store, &[p, v]),
        }
    }

    /// Decorates `id` as indexed by a value lanes may differ in.
    pub(super) fn nonuniform(&mut self, id: Id, cap: Capability) {
        self.b.capability(Capability::ShaderNonUniform);
        self.b.capability(cap);
        self.b.decorate(id, Decoration::NonUniform, &[]);
    }

    /// The four dwords of row `row` of constant buffer handle `hv`.
    pub(super) fn cbuffer_row(&mut self, hv: V, row: Id) -> R<[Id; 4]> {
        let h = self.handle(hv)?;
        let u32t = self.b.u32();
        let four = self.b.uint(4);
        let first = self.emit(SpvOp::IMul, u32t, &[row, four]);
        let dword = |w: &mut Self, k: u32| {
            let k = w.b.uint(k);
            w.emit(SpvOp::IAdd, u32t, &[first, k])
        };
        let mut out = [0; 4];
        match h.bound {
            Bound::UserData => {
                for k in 0..4 {
                    let d = dword(self, k);
                    out[k as usize] = self.user_dword(d)?;
                }
            }
            Bound::Root {
                arg,
                kind: RootView::Cbv,
                ..
            } => {
                let key = (self.cur, hv, 3);
                let p = match self.memo.get(&key) {
                    Some(&p) => p,
                    None => {
                        let address = self.arg_address(arg)?;
                        self.b.physical_addresses();
                        let st = self.words_struct();
                        let pt = self.b.pointer(StorageClass::PhysicalStorageBuffer, st);
                        let p = self.emit(SpvOp::ConvertUToPtr, pt, &[address]);
                        self.memo.insert(key, p);
                        p
                    }
                };
                for k in 0..4 {
                    let d = dword(self, k);
                    let q = self.word_ptr(Words::Address(p), d, false);
                    out[k as usize] = self.load_word(Words::Address(p), q, false);
                }
            }
            Bound::Heap {
                index,
                sampler: false,
                nonuniform,
            } if h.shape() == 13 => {
                let index = self.val(index)?;
                let v4 = self.b.vector(u32t, 4);
                let arr = self.b.ty(Type::Array(v4, 4096, Some(16)));
                let st = self.b.ty(Type::Struct(vec![arr], Some((vec![0], true))));
                let var = self.heap_var(
                    larp_bind::HeapKind::UniformBuffer.set(),
                    st,
                    StorageClass::Uniform,
                );
                let pt = self.b.pointer(StorageClass::Uniform, v4);
                let zero = self.b.uint(0);
                let p = self.emit(SpvOp::AccessChain, pt, &[var, index, zero, row]);
                if nonuniform {
                    self.nonuniform(p, Capability::UniformBufferArrayNonUniformIndexing);
                }
                let v = self.emit(SpvOp::Load, v4, &[p]);
                for k in 0..4 {
                    out[k as usize] = self.emit(SpvOp::CompositeExtract, u32t, &[v, k]);
                }
            }
            _ => return Err(refuse("a constant buffer of no Vulkan form")),
        }
        Ok(out)
    }

    /// The image type of handle `h` (a texture or a typed buffer), with a
    /// format of its own where atomics need one (`atomic`).
    pub(super) fn image_type(&mut self, h: &Handle, atomic: bool) -> R<(Id, Image)> {
        let (dim, arrayed, ms) = match h.shape() {
            1 => (Dim::Dim1D, false, false),
            2 => (Dim::Dim2D, false, false),
            3 => (Dim::Dim2D, false, true),
            4 => (Dim::Dim3D, false, false),
            5 => (Dim::DimCube, false, false),
            6 => (Dim::Dim1D, true, false),
            7 => (Dim::Dim2D, true, false),
            8 => (Dim::Dim2D, true, true),
            9 => (Dim::DimCube, true, false),
            10 => (Dim::DimBuffer, false, false),
            _ => return Err(refuse("an image of no Vulkan form")),
        };
        let (sampled_type, format) = match h.component() {
            9 => (self.b.f32(), ImageFormat::Unknown),
            5 => (
                self.b.u32(),
                if atomic {
                    ImageFormat::R32ui
                } else {
                    ImageFormat::Unknown
                },
            ),
            4 => (
                self.b.i32(),
                if atomic {
                    ImageFormat::R32i
                } else {
                    ImageFormat::Unknown
                },
            ),
            7 if atomic => {
                self.b.capability(Capability::Int64ImageEXT);
                self.b.extension("SPV_EXT_shader_image_int64");
                (self.b.ty(Type::Int(64, false)), ImageFormat::R64ui)
            }
            _ => return Err(refuse("an image element of no Vulkan form")),
        };
        if atomic && format == ImageFormat::Unknown {
            return Err(refuse("an image atomic on floats"));
        }
        let sampled = !h.uav();
        let image = Image {
            sampled_type,
            dim,
            arrayed,
            ms,
            sampled,
            format,
        };
        match (dim, sampled) {
            (Dim::Dim1D, true) => self.b.capability(Capability::Sampled1D),
            (Dim::Dim1D, false) => self.b.capability(Capability::Image1D),
            (Dim::DimBuffer, true) => self.b.capability(Capability::SampledBuffer),
            (Dim::DimBuffer, false) => self.b.capability(Capability::ImageBuffer),
            (Dim::DimCube, true) if arrayed => self.b.capability(Capability::SampledCubeArray),
            (Dim::DimCube, false) if arrayed => self.b.capability(Capability::ImageCubeArray),
            _ => {}
        }
        if !sampled && ms {
            self.b.capability(Capability::StorageImageMultisample);
            if arrayed {
                self.b.capability(Capability::ImageMSArray);
            }
        }
        Ok((self.b.ty(Type::Image(image)), image))
    }

    /// The image of handle `hv`, loaded in the node being written.
    pub(super) fn image(&mut self, hv: V, atomic: bool) -> R<(Id, Image, bool)> {
        let h = self.handle(hv)?;
        let (t, image) = self.image_type(&h, atomic)?;
        let Bound::Heap {
            index,
            sampler: false,
            nonuniform,
        } = h.bound
        else {
            return Err(refuse("an image that is no view of the heap"));
        };
        let key = (self.cur, hv, 4 + u32::from(atomic));
        if let Some(&id) = self.memo.get(&key) {
            return Ok((id, image, nonuniform));
        }
        let kind = match (image.dim, image.sampled) {
            (Dim::DimBuffer, true) => larp_bind::HeapKind::UniformTexelBuffer,
            (Dim::DimBuffer, false) => larp_bind::HeapKind::StorageTexelBuffer,
            (_, true) => larp_bind::HeapKind::SampledImage,
            (_, false) => larp_bind::HeapKind::StorageImage,
        };
        let var = self.heap_var(kind.set(), t, StorageClass::UniformConstant);
        let index = self.val(index)?;
        let pt = self.b.pointer(StorageClass::UniformConstant, t);
        let p = self.emit(SpvOp::AccessChain, pt, &[var, index]);
        let id = if atomic {
            // (the texel pointer is made from the variable's pointer)
            p
        } else {
            self.emit(SpvOp::Load, t, &[p])
        };
        if nonuniform {
            let cap = match kind {
                larp_bind::HeapKind::UniformTexelBuffer => {
                    Capability::UniformTexelBufferArrayNonUniformIndexing
                }
                larp_bind::HeapKind::StorageTexelBuffer => {
                    Capability::StorageTexelBufferArrayNonUniformIndexing
                }
                larp_bind::HeapKind::SampledImage => {
                    Capability::SampledImageArrayNonUniformIndexing
                }
                _ => Capability::StorageImageArrayNonUniformIndexing,
            };
            self.nonuniform(p, cap);
            if !atomic {
                self.nonuniform(id, cap);
            }
        }
        self.memo.insert(key, id);
        Ok((id, image, nonuniform))
    }

    /// The sampler of handle `hv`, loaded in the node being written.
    pub(super) fn sampler(&mut self, hv: V) -> R<(Id, bool)> {
        let h = self.handle(hv)?;
        let key = (self.cur, hv, 6);
        let st = self.b.ty(Type::Sampler);
        let nonuniform = matches!(
            h.bound,
            Bound::Heap {
                nonuniform: true,
                ..
            }
        );
        if let Some(&id) = self.memo.get(&key) {
            return Ok((id, nonuniform));
        }
        let id = match h.bound {
            Bound::Heap {
                index,
                sampler: true,
                nonuniform,
            } => {
                let var = self.heap_var(larp_bind::SAMPLER_SET, st, StorageClass::UniformConstant);
                let index = self.val(index)?;
                let pt = self.b.pointer(StorageClass::UniformConstant, st);
                let p = self.emit(SpvOp::AccessChain, pt, &[var, index]);
                let id = self.emit(SpvOp::Load, st, &[p]);
                if nonuniform {
                    self.nonuniform(p, Capability::SampledImageArrayNonUniformIndexing);
                    self.nonuniform(id, Capability::SampledImageArrayNonUniformIndexing);
                }
                id
            }
            Bound::StaticSampler(n) => {
                let set = self.res.stage.static_sampler_set();
                let var = match self.res.vars.get(&(set, n, false)) {
                    Some(&v) => v,
                    None => {
                        let pt = self.b.pointer(StorageClass::UniformConstant, st);
                        let v = self.b.variable(pt, StorageClass::UniformConstant, None);
                        self.b.decorate(v, Decoration::DescriptorSet, &[set]);
                        self.b.decorate(v, Decoration::Binding, &[n]);
                        self.res.vars.insert((set, n, false), v);
                        v
                    }
                };
                self.emit(SpvOp::Load, st, &[var])
            }
            _ => return Err(refuse("a sampler of no Vulkan form")),
        };
        self.memo.insert(key, id);
        Ok((id, nonuniform))
    }

    /// The ray-tracing structure of handle `hv`.
    pub(super) fn structure(&mut self, hv: V) -> R<Id> {
        let h = self.handle(hv)?;
        let t = self.b.ty(Type::AccelerationStructure);
        match h.bound {
            Bound::Root {
                arg,
                kind: RootView::Srv,
                ..
            } => {
                let address = self.arg_address(arg)?;
                Ok(self.emit(SpvOp::ConvertUToAccelerationStructureKHR, t, &[address]))
            }
            Bound::Heap {
                index,
                sampler: false,
                nonuniform: false,
            } => {
                let var = self.heap_var(
                    larp_bind::HeapKind::AccelerationStructure.set(),
                    t,
                    StorageClass::UniformConstant,
                );
                let index = self.val(index)?;
                let pt = self.b.pointer(StorageClass::UniformConstant, t);
                let p = self.emit(SpvOp::AccessChain, pt, &[var, index]);
                Ok(self.emit(SpvOp::Load, t, &[p]))
            }
            _ => Err(refuse("a ray-tracing structure of no Vulkan form")),
        }
    }
}
