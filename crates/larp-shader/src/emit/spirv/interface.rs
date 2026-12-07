//! The stage interface: signature elements as input and output variables,
//! system values as built-ins, and the execution modes.
//!
//! An element of a signature is a variable of its own at location = its
//! register and component = its first column, a vector of its columns, so
//! two stages link by their registers alone, as D3D12 links them. System
//! values keep D3D's meaning where Vulkan's built-in differs:
//!
//! * `SV_VertexID` and `SV_InstanceID` count from the draw's first vertex
//!   and instance; `VertexIndex` and `InstanceIndex` include them, so the
//!   base is taken off (`BaseVertex`, `BaseInstance`).
//! * A pixel's `SV_Position.w` is the position's w; `FragCoord.w` is its
//!   reciprocal. Both put the pixel's centre at `.5` with the origin at the
//!   top left. Y is the host's to flip, by a negative viewport height: the
//!   shader does not.
//! * Clip and cull distances are the elements of their kind in semantic
//!   order, laid end to end in one array.
//! * Depth outputs say how they change the depth (`DepthReplacing`, and
//!   `DepthGreater` or `DepthLess` for the conservative ones).
//! * Barycentrics are those of the interpolation the element names
//!   (`BaryCoordKHR` with perspective, `BaryCoordNoPerspKHR` without).
//!
//! An element `GetAttributeAtVertex` reads is an array of its three
//! vertices' values (`PerVertexKHR`), and every read of it takes the first
//! vertex's, which is what a constant input is on both hosts (the
//! provoking vertex, the first).

use std::collections::HashSet;

use spirv::{
    BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, Op as SpvOp, StorageClass,
};

use super::super::{Op, V};
use super::builder::{Builder, Id, Type};
use super::function::Writer;
use super::{SpirvOptions, refuse};
use crate::ShaderError;
use crate::emit::container::SigElement;
use crate::emit::shader::{Shader, flags};

type R<T> = Result<T, ShaderError>;

/// Which list of elements: the inputs, the outputs, a mesh stage's
/// per-primitive outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum List {
    In,
    Out,
    Prim,
}

pub(super) struct Interface {
    pub model: ExecutionModel,
    /// Input elements read at a vertex (`attributeAtVertex`).
    per_vertex: HashSet<usize>,
    /// The variables made, by list and element.
    vars: std::collections::HashMap<(List, usize), Id>,
    /// Depth and stencil modes the outputs need.
    pub depth: Option<ExecutionMode>,
    pub stencil: bool,
}

/// The execution model of shader `s`.
fn model(s: &Shader) -> ExecutionModel {
    if s.geometry.is_some() {
        ExecutionModel::Geometry
    } else if s.mesh.is_some() {
        ExecutionModel::MeshEXT
    } else if s.threads.is_some() {
        ExecutionModel::GLCompute
    } else if s.pixel {
        ExecutionModel::Fragment
    } else {
        ExecutionModel::Vertex
    }
}

impl Interface {
    pub fn new(s: &Shader, _options: &SpirvOptions) -> R<Self> {
        let mut per_vertex = HashSet::new();
        for ins in &s.m.insts {
            if let Op::Call(_, args) = &ins.op
                && s.m.int_value(args[0]) == Some(137)
                && let Some(id) = s.m.int_value(args[1])
            {
                per_vertex.insert(id as usize);
            }
        }
        Ok(Interface {
            model: model(s),
            per_vertex,
            vars: std::collections::HashMap::new(),
            depth: None,
            stencil: false,
        })
    }

    /// The vertex stage's inputs for the notes: semantic, index, location.
    pub fn vertex_inputs(&self, s: &Shader) -> Vec<(String, u32, u32)> {
        if self.model != ExecutionModel::Vertex {
            return Vec::new();
        }
        s.inputs
            .iter()
            .filter(|e| e.kind == 0)
            .filter_map(|e| e.row.map(|r| (e.name.clone(), e.index, r)))
            .collect()
    }

    /// The execution modes of the entry point.
    pub fn modes(&self, b: &mut Builder, s: &Shader, f: Id) -> R<()> {
        // Infinities, NaNs and signed zeros as IEEE has them, as D3D12 does.
        b.capability(Capability::SignedZeroInfNanPreserve);
        b.mode(f, ExecutionMode::SignedZeroInfNanPreserve, &[32]);
        if b.has_capability(Capability::Float64) {
            b.mode(f, ExecutionMode::SignedZeroInfNanPreserve, &[64]);
        }
        match self.model {
            ExecutionModel::Fragment => {
                b.mode(f, ExecutionMode::OriginUpperLeft, &[]);
                if s.flags & flags::EARLY_DEPTH != 0 {
                    b.mode(f, ExecutionMode::EarlyFragmentTests, &[]);
                }
                if let Some(depth) = self.depth {
                    b.mode(f, ExecutionMode::DepthReplacing, &[]);
                    if depth != ExecutionMode::DepthReplacing {
                        b.mode(f, depth, &[]);
                    }
                }
                if self.stencil {
                    b.mode(f, ExecutionMode::StencilRefReplacingEXT, &[]);
                }
            }
            ExecutionModel::GLCompute => {
                let t = s
                    .host_threads()
                    .ok_or(refuse("a compute stage without a group"))?;
                b.mode(f, ExecutionMode::LocalSize, &t);
            }
            ExecutionModel::MeshEXT => {
                let t = s
                    .host_threads()
                    .ok_or(refuse("a mesh stage without a group"))?;
                let mesh = s.mesh.ok_or(refuse("a mesh stage without its outputs"))?;
                if mesh.topology != 2 {
                    return Err(refuse("a mesh stage of other primitives than triangles"));
                }
                b.mode(f, ExecutionMode::LocalSize, &t);
                b.mode(f, ExecutionMode::OutputVertices, &[mesh.max_vertices]);
                b.mode(
                    f,
                    ExecutionMode::OutputPrimitivesEXT,
                    &[mesh.max_primitives],
                );
                b.mode(f, ExecutionMode::OutputTrianglesEXT, &[]);
            }
            ExecutionModel::Geometry => {
                let g = s
                    .geometry
                    .ok_or(refuse("a geometry stage without its state"))?;
                b.mode(f, ExecutionMode::Triangles, &[]);
                b.mode(f, ExecutionMode::Invocations, &[1]);
                b.mode(f, ExecutionMode::OutputTriangleStrip, &[]);
                b.mode(f, ExecutionMode::OutputVertices, &[g.max_vertices]);
            }
            _ => {}
        }
        Ok(())
    }
}

/// The scalar type of an element's component type.
fn scalar(b: &mut Builder, comp: u8) -> R<Id> {
    Ok(match comp {
        9 => b.f32(),
        5 => b.u32(),
        4 => b.i32(),
        1 => b.bool(),
        _ => return Err(refuse("a signature element of no Vulkan type")),
    })
}

impl Writer<'_> {
    fn elements(&self, list: List) -> &[SigElement] {
        match list {
            List::In => &self.s.inputs,
            List::Out => &self.s.outputs,
            List::Prim => &self.s.prims,
        }
    }

    /// The array length the variables of `list` have in this stage: a
    /// geometry stage's inputs, a mesh stage's outputs.
    fn arrayed(&self, list: List) -> Option<u32> {
        let mesh = self.s.mesh;
        match (self.io.model, list) {
            (ExecutionModel::Geometry, List::In) => Some(3),
            (ExecutionModel::MeshEXT, List::Out) => mesh.map(|m| m.max_vertices),
            (ExecutionModel::MeshEXT, List::Prim) => mesh.map(|m| m.max_primitives),
            _ => None,
        }
    }

    /// The variable of a user element (one with a register).
    fn user_var(&mut self, list: List, id: usize) -> R<(Id, StorageClass, u32)> {
        let e = self.elements(list)[id].clone();
        let class = if list == List::In {
            StorageClass::Input
        } else {
            StorageClass::Output
        };
        if let Some(&v) = self.io.vars.get(&(list, id)) {
            return Ok((v, class, u32::from(e.cols)));
        }
        let row = e.row.ok_or(refuse("an element without a register"))?;
        let s = scalar(&mut self.b, e.comp)?;
        if e.comp == 1 {
            return Err(refuse("a boolean element with a register"));
        }
        let mut t = if e.cols > 1 {
            self.b.vector(s, u32::from(e.cols))
        } else {
            s
        };
        let per_vertex = list == List::In && self.io.per_vertex.contains(&id);
        if per_vertex {
            t = self.b.ty(Type::Array(t, 3, None));
        } else if let Some(n) = self.arrayed(list) {
            t = self.b.ty(Type::Array(t, n, None));
        }
        let p = self.b.pointer(class, t);
        let v = self.b.variable(p, class, None);
        self.b.decorate(v, Decoration::Location, &[row]);
        if e.col != 0 {
            self.b
                .decorate(v, Decoration::Component, &[u32::from(e.col)]);
        }
        let fragment_in = self.io.model == ExecutionModel::Fragment && list == List::In;
        if per_vertex {
            self.b.capability(Capability::FragmentBarycentricKHR);
            self.b.extension("SPV_KHR_fragment_shader_barycentric");
            self.b.decorate(v, Decoration::PerVertexKHR, &[]);
        } else if fragment_in {
            if self.options.per_primitive_rows.contains(&row) {
                self.mesh_extension();
                self.b.decorate(v, Decoration::PerPrimitiveEXT, &[]);
            } else if e.comp != 9 || e.interp == 1 {
                self.b.decorate(v, Decoration::Flat, &[]);
            } else {
                self.interpolation(v, e.interp)?;
            }
        }
        if list == List::Prim {
            self.mesh_extension();
            self.b.decorate(v, Decoration::PerPrimitiveEXT, &[]);
        }
        self.io.vars.insert((list, id), v);
        Ok((v, class, u32::from(e.cols)))
    }

    fn mesh_extension(&mut self) {
        self.b.capability(Capability::MeshShadingEXT);
        self.b.extension("SPV_EXT_mesh_shader");
    }

    /// The decorations of DXIL interpolation mode `interp` (a float input
    /// of the pixel stage).
    fn interpolation(&mut self, v: Id, interp: u8) -> R<()> {
        let (noperspective, centroid, sample) = match interp {
            0 | 2 => (false, false, false),
            3 => (false, true, false),
            4 => (true, false, false),
            5 => (true, true, false),
            6 => (false, false, true),
            7 => (true, false, true),
            _ => return Err(refuse("an interpolation mode of no Vulkan form")),
        };
        if noperspective {
            self.b.decorate(v, Decoration::NoPerspective, &[]);
        }
        if centroid {
            self.b.decorate(v, Decoration::Centroid, &[]);
        }
        if sample {
            self.b.capability(Capability::SampleRateShading);
            self.b.decorate(v, Decoration::Sample, &[]);
        }
        Ok(())
    }

    /// A built-in input of type `ty`.
    fn builtin_in(&mut self, b: BuiltIn, ty: Id) -> Id {
        self.b.builtin(StorageClass::Input, b, ty)
    }

    /// Loads built-in `b`, an unsigned 32-bit integer.
    fn load_builtin_u32(&mut self, b: BuiltIn) -> Id {
        let u = self.b.u32();
        let v = self.builtin_in(b, u);
        self.emit(SpvOp::Load, u, &[v])
    }

    /// Component `k` of the built-in `b`, a vector of `n` unsigned integers.
    pub(super) fn builtin_component(&mut self, b: BuiltIn, n: u32, k: Id) -> Id {
        let u = self.b.u32();
        let t = self.b.vector(u, n);
        let v = self.builtin_in(b, t);
        let p = self.b.pointer(StorageClass::Input, u);
        let p = self.emit(SpvOp::AccessChain, p, &[v, k]);
        self.emit(SpvOp::Load, u, &[p])
    }

    /// `loadInput` (and a geometry stage's, at `vertex`): column `col` of
    /// input element `id`, of the module type `ty`.
    pub(super) fn load_input(&mut self, id: usize, col: u32, vertex: Option<V>, ty: Id) -> R<Id> {
        let e = self
            .s
            .inputs
            .get(id)
            .cloned()
            .ok_or(refuse("an input the signature lacks"))?;
        let u = self.b.u32();
        let f = self.b.f32();
        let model = self.io.model;
        let r = match e.kind {
            0 => {
                let (v, class, cols) = self.user_var(List::In, id)?;
                let s = scalar(&mut self.b, e.comp)?;
                let mut chain = vec![v];
                if model == ExecutionModel::Geometry {
                    let x = vertex.ok_or(refuse("a geometry input without its vertex"))?;
                    chain.push(self.val(x)?);
                } else if self.io.per_vertex.contains(&id) {
                    // (a plain read of it: the first vertex's, the provoking one;
                    // `attributeAtVertex` names the vertex by an `i8` constant)
                    let x = match vertex {
                        Some(x) => match self.m.int_value(x) {
                            Some(k) => self.b.uint(k as u32),
                            None => self.val(x)?,
                        },
                        None => self.b.uint(0),
                    };
                    chain.push(x);
                } else if vertex.is_some() {
                    return Err(refuse("an input read at a vertex"));
                }
                if cols > 1 {
                    chain.push(self.b.uint(col));
                }
                let p = self.b.pointer(class, s);
                let p = if chain.len() > 1 {
                    self.emit(SpvOp::AccessChain, p, &chain)
                } else {
                    v
                };
                let x = self.emit(SpvOp::Load, s, &[p]);
                if s == ty {
                    x
                } else {
                    self.emit(SpvOp::Bitcast, ty, &[x])
                }
            }
            1 | 2 => {
                if model != ExecutionModel::Vertex {
                    return Err(refuse("a vertex or instance id outside the vertex stage"));
                }
                self.b.capability(Capability::DrawParameters);
                let (index, base) = if e.kind == 1 {
                    (BuiltIn::VertexIndex, BuiltIn::BaseVertex)
                } else {
                    (BuiltIn::InstanceIndex, BuiltIn::BaseInstance)
                };
                let i = self.load_builtin_u32(index);
                let b = self.load_builtin_u32(base);
                self.emit(SpvOp::ISub, u, &[i, b])
            }
            3 if model == ExecutionModel::Fragment => {
                if matches!(e.interp, 6 | 7) {
                    return Err(refuse("a pixel position at sample frequency"));
                }
                let v4 = self.b.vector(f, 4);
                let v = self.builtin_in(BuiltIn::FragCoord, v4);
                let p = self.b.pointer(StorageClass::Input, f);
                let k = self.b.uint(col);
                let p = self.emit(SpvOp::AccessChain, p, &[v, k]);
                let x = self.emit(SpvOp::Load, f, &[p]);
                let x = if col == 3 {
                    let one = self.b.float_bits(1.0f32.to_bits());
                    let w = self.emit(SpvOp::FDiv, f, &[one, x]);
                    self.b.decorate(w, Decoration::NoContraction, &[]);
                    w
                } else {
                    x
                };
                if ty == f {
                    x
                } else {
                    self.emit(SpvOp::Bitcast, ty, &[x])
                }
            }
            3 if model == ExecutionModel::Geometry => {
                let v4 = self.b.vector(f, 4);
                let arr = self.b.ty(Type::Array(v4, 3, None));
                let v = self.builtin_in(BuiltIn::Position, arr);
                let vertex = vertex.ok_or(refuse("a geometry input without its vertex"))?;
                let vx = self.val(vertex)?;
                let k = self.b.uint(col);
                let p = self.b.pointer(StorageClass::Input, f);
                let p = self.emit(SpvOp::AccessChain, p, &[v, vx, k]);
                let x = self.emit(SpvOp::Load, f, &[p]);
                if ty == f {
                    x
                } else {
                    self.emit(SpvOp::Bitcast, ty, &[x])
                }
            }
            13 => {
                let bool_t = self.b.bool();
                let v = self.builtin_in(BuiltIn::FrontFacing, bool_t);
                let x = self.emit(SpvOp::Load, bool_t, &[v]);
                if ty == bool_t {
                    x
                } else {
                    let (one, zero) = (self.b.uint(u32::MAX), self.b.uint(0));
                    let x = self.emit(SpvOp::Select, u, &[x, one, zero]);
                    if ty == u {
                        x
                    } else {
                        self.emit(SpvOp::Bitcast, ty, &[x])
                    }
                }
            }
            10 => {
                if model == ExecutionModel::Fragment || model == ExecutionModel::Geometry {
                    self.b.capability(Capability::Geometry);
                }
                let x = self.load_builtin_u32(BuiltIn::PrimitiveId);
                if model == ExecutionModel::Fragment {
                    let v = self.builtin_in(BuiltIn::PrimitiveId, u);
                    self.b.decorate(v, Decoration::Flat, &[]);
                }
                if ty == u {
                    x
                } else {
                    self.emit(SpvOp::Bitcast, ty, &[x])
                }
            }
            12 => {
                self.b.capability(Capability::SampleRateShading);
                let x = self.load_builtin_u32(BuiltIn::SampleId);
                let v = self.builtin_in(BuiltIn::SampleId, u);
                self.b.decorate(v, Decoration::Flat, &[]);
                if ty == u {
                    x
                } else {
                    self.emit(SpvOp::Bitcast, ty, &[x])
                }
            }
            14 => {
                let arr = self.b.ty(Type::Array(u, 1, None));
                let v = self.builtin_in(BuiltIn::SampleMask, arr);
                self.b.decorate(v, Decoration::Flat, &[]);
                let zero = self.b.uint(0);
                let p = self.b.pointer(StorageClass::Input, u);
                let p = self.emit(SpvOp::AccessChain, p, &[v, zero]);
                let x = self.emit(SpvOp::Load, u, &[p]);
                if ty == u {
                    x
                } else {
                    self.emit(SpvOp::Bitcast, ty, &[x])
                }
            }
            28 => {
                self.b.capability(Capability::FragmentBarycentricKHR);
                self.b.extension("SPV_KHR_fragment_shader_barycentric");
                let noperspective = matches!(e.interp, 4 | 5 | 7);
                let which = if noperspective {
                    BuiltIn::BaryCoordNoPerspKHR
                } else {
                    BuiltIn::BaryCoordKHR
                };
                let v3 = self.b.vector(f, 3);
                let v = self.builtin_in(which, v3);
                if matches!(e.interp, 3 | 5) {
                    self.b.decorate(v, Decoration::Centroid, &[]);
                } else if matches!(e.interp, 6 | 7) {
                    self.b.capability(Capability::SampleRateShading);
                    self.b.decorate(v, Decoration::Sample, &[]);
                }
                let k = self.b.uint(col);
                let p = self.b.pointer(StorageClass::Input, f);
                let p = self.emit(SpvOp::AccessChain, p, &[v, k]);
                let x = self.emit(SpvOp::Load, f, &[p]);
                if ty == f {
                    x
                } else {
                    self.emit(SpvOp::Bitcast, ty, &[x])
                }
            }
            6 | 7 if model == ExecutionModel::Fragment => {
                let (v, at) = self.distance_var(List::In, id)?;
                let k = self.b.uint(at + col);
                let p = self.b.pointer(StorageClass::Input, f);
                let p = self.emit(SpvOp::AccessChain, p, &[v, k]);
                let x = self.emit(SpvOp::Load, f, &[p]);
                if ty == f {
                    x
                } else {
                    self.emit(SpvOp::Bitcast, ty, &[x])
                }
            }
            _ => return Err(refuse("an input system value of no Vulkan form")),
        };
        Ok(r)
    }

    /// The clip or cull distance array of `list` that element `id` is in,
    /// and the element's first index in it: the elements of its kind in
    /// semantic order, end to end.
    fn distance_var(&mut self, list: List, id: usize) -> R<(Id, u32)> {
        let els = self.elements(list).to_vec();
        let kind = els[id].kind;
        let mut same: Vec<usize> = (0..els.len()).filter(|&i| els[i].kind == kind).collect();
        same.sort_by_key(|&i| els[i].index);
        let total: u32 = same.iter().map(|&i| u32::from(els[i].cols)).sum();
        let at: u32 = same
            .iter()
            .take_while(|&&i| i != id)
            .map(|&i| u32::from(els[i].cols))
            .sum();
        let (which, cap) = if kind == 6 {
            (BuiltIn::ClipDistance, Capability::ClipDistance)
        } else {
            (BuiltIn::CullDistance, Capability::CullDistance)
        };
        self.b.capability(cap);
        let f = self.b.f32();
        let mut arr = self.b.ty(Type::Array(f, total, None));
        // (a mesh stage's: one array per vertex)
        if let Some(n) = self.arrayed(list) {
            arr = self.b.ty(Type::Array(arr, n, None));
        }
        let class = if list == List::In {
            StorageClass::Input
        } else {
            StorageClass::Output
        };
        Ok((self.b.builtin(class, which, arr), at))
    }

    /// `storeOutput`, `storeVertexOutput`, `storePrimitiveOutput`: `value`
    /// into column `col` of element `id` of `list` (at element `index` of a
    /// mesh stage's arrays).
    pub(super) fn store_output(
        &mut self,
        list: List,
        id: usize,
        col: u32,
        value: Id,
        value_ty: Id,
        index: Option<Id>,
    ) -> R<()> {
        let e = self
            .elements(list)
            .get(id)
            .cloned()
            .ok_or(refuse("an output the signature lacks"))?;
        let f = self.b.f32();
        let model = self.io.model;
        let arrayed = |w: &mut Self| -> R<Option<Id>> {
            Ok(match (w.arrayed(list), index) {
                (Some(_), Some(i)) => Some(i),
                (Some(_), None) => return Err(refuse("an arrayed output without its index")),
                (None, _) => None,
            })
        };
        match e.kind {
            0 | 16 if e.row.is_some() => {
                let (v, _, cols) = self.user_var(list, id)?;
                let s = scalar(&mut self.b, e.comp)?;
                let mut chain = vec![v];
                chain.extend(arrayed(self)?);
                if cols > 1 {
                    chain.push(self.b.uint(col));
                }
                let x = if s == value_ty {
                    value
                } else {
                    self.emit(SpvOp::Bitcast, s, &[value])
                };
                let p = self.b.pointer(StorageClass::Output, s);
                let p = if chain.len() > 1 {
                    self.emit(SpvOp::AccessChain, p, &chain)
                } else {
                    v
                };
                self.emit_void(SpvOp::Store, &[p, x]);
            }
            3 if model != ExecutionModel::Fragment => {
                let v4 = self.b.vector(f, 4);
                let t = match self.arrayed(list) {
                    Some(n) => self.b.ty(Type::Array(v4, n, None)),
                    None => v4,
                };
                let v = self.b.builtin(StorageClass::Output, BuiltIn::Position, t);
                let mut chain = vec![v];
                chain.extend(arrayed(self)?);
                chain.push(self.b.uint(col));
                let x = if f == value_ty {
                    value
                } else {
                    self.emit(SpvOp::Bitcast, f, &[value])
                };
                let p = self.b.pointer(StorageClass::Output, f);
                let p = self.emit(SpvOp::AccessChain, p, &chain);
                self.emit_void(SpvOp::Store, &[p, x]);
            }
            6 | 7
                if list == List::Out
                    && matches!(model, ExecutionModel::Vertex | ExecutionModel::MeshEXT) =>
            {
                let (v, at) = self.distance_var(List::Out, id)?;
                let x = if f == value_ty {
                    value
                } else {
                    self.emit(SpvOp::Bitcast, f, &[value])
                };
                let k = self.b.uint(at + col);
                // (a mesh stage's: at its vertex)
                let mut chain = vec![v];
                chain.extend(arrayed(self)?);
                chain.push(k);
                let p = self.b.pointer(StorageClass::Output, f);
                let p = self.emit(SpvOp::AccessChain, p, &chain);
                self.emit_void(SpvOp::Store, &[p, x]);
            }
            10 if model == ExecutionModel::Geometry => {
                self.b.capability(Capability::Geometry);
                let u = self.b.u32();
                let v = self
                    .b
                    .builtin(StorageClass::Output, BuiltIn::PrimitiveId, u);
                let x = if u == value_ty {
                    value
                } else {
                    self.emit(SpvOp::Bitcast, u, &[value])
                };
                self.emit_void(SpvOp::Store, &[v, x]);
            }
            17..=19 if model == ExecutionModel::Fragment => {
                self.io.depth = Some(match e.kind {
                    17 => ExecutionMode::DepthReplacing,
                    18 => ExecutionMode::DepthGreater,
                    _ => ExecutionMode::DepthLess,
                });
                let v = self.b.builtin(StorageClass::Output, BuiltIn::FragDepth, f);
                let x = if f == value_ty {
                    value
                } else {
                    self.emit(SpvOp::Bitcast, f, &[value])
                };
                self.emit_void(SpvOp::Store, &[v, x]);
            }
            20 if model == ExecutionModel::Fragment => {
                self.io.stencil = true;
                self.b.capability(Capability::StencilExportEXT);
                self.b.extension("SPV_EXT_shader_stencil_export");
                let i = self.b.i32();
                let v = self
                    .b
                    .builtin(StorageClass::Output, BuiltIn::FragStencilRefEXT, i);
                let x = if i == value_ty {
                    value
                } else {
                    self.emit(SpvOp::Bitcast, i, &[value])
                };
                self.emit_void(SpvOp::Store, &[v, x]);
            }
            14 if model == ExecutionModel::Fragment => {
                let u = self.b.u32();
                let arr = self.b.ty(Type::Array(u, 1, None));
                let v = self
                    .b
                    .builtin(StorageClass::Output, BuiltIn::SampleMask, arr);
                let zero = self.b.uint(0);
                let p = self.b.pointer(StorageClass::Output, u);
                let p = self.emit(SpvOp::AccessChain, p, &[v, zero]);
                let x = if u == value_ty {
                    value
                } else {
                    self.emit(SpvOp::Bitcast, u, &[value])
                };
                self.emit_void(SpvOp::Store, &[p, x]);
            }
            _ => return Err(refuse("an output system value of no Vulkan form")),
        }
        Ok(())
    }

    /// A mesh stage's `emitIndices`: the corners of primitive `prim`.
    pub(super) fn emit_indices(&mut self, prim: Id, corners: [Id; 3]) -> R<()> {
        let mesh = self
            .s
            .mesh
            .ok_or(refuse("primitive indices outside a mesh stage"))?;
        self.mesh_extension();
        let u = self.b.u32();
        let v3 = self.b.vector(u, 3);
        let arr = self.b.ty(Type::Array(v3, mesh.max_primitives, None));
        let v = self.b.builtin(
            StorageClass::Output,
            BuiltIn::PrimitiveTriangleIndicesEXT,
            arr,
        );
        let x = self.emit(SpvOp::CompositeConstruct, v3, &corners);
        let p = self.b.pointer(StorageClass::Output, v3);
        let p = self.emit(SpvOp::AccessChain, p, &[v, prim]);
        self.emit_void(SpvOp::Store, &[p, x]);
        Ok(())
    }
}
