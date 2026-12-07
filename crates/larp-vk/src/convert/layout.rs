//! A root signature laid out as `larp-bind` says.
//!
//! On D3D12 a root signature lists parameters, each seen by one stage or
//! all; on this host each stage has a block of root arguments in the push
//! constants ([`larp_bind::block`]), holding the parameters it sees in the
//! root signature's order, and immediate samplers in a set of its own,
//! sampler `n` at binding `n`. [`layout`] makes those blocks for a
//! pipeline's stages and the table from root parameter to where its value
//! goes in each ([`Slot`]), so that `SetGraphicsRoot32BitConstants`,
//! `SetGraphicsRootShaderResourceView` and `SetGraphicsRootDescriptorTable`
//! become writes at known offsets.
//!
//! The translated shaders (`larp-shader`'s `emit/shader.rs`) read their
//! user data as root constants at `b0` in space 0, their root views at
//! `b`/`t`/`u<slot>` in space 1, and their immediate samplers at `s<n>` in
//! space 0; they index the view heap themselves, so a table's argument is
//! the heap index of its first descriptor ([`larp_bind::Arg::Table`]),
//! whatever the table's length.

use anyhow::{Result, ensure};
use larp_bind::{Arg, Block, Stage};

use super::root::{
    FLAG_DENY_MESH, FLAG_DENY_PIXEL, FLAG_DENY_VERTEX, Kind, RootSignature, Visibility,
};
use super::state::{Sampler, sampler};

/// Whether `stage` sees a parameter or sampler of `visibility` in a root
/// signature with `flags`. A compute pipeline's one stage sees every
/// parameter: D3D12's compute "always uses `D3D12_SHADER_VISIBILITY_ALL`
/// because it has only one active stage" (the documentation of
/// `D3D12_SHADER_VISIBILITY`). The geometry stage of rectangle lists binds
/// nothing (`larp_bind::Stage::Geometry`). A `DENY_*_SHADER_ROOT_ACCESS`
/// flag hides every parameter from its stage.
pub fn sees(stage: Stage, visibility: Visibility, flags: u32) -> bool {
    let (own, deny) = match stage {
        Stage::Compute => return true,
        Stage::Geometry => return false,
        Stage::Vertex => (Visibility::Vertex, FLAG_DENY_VERTEX),
        Stage::Mesh => (Visibility::Mesh, FLAG_DENY_MESH),
        Stage::Pixel => (Visibility::Pixel, FLAG_DENY_PIXEL),
    };
    flags & deny == 0 && (visibility == Visibility::All || visibility == own)
}

/// Where a root parameter's value goes for one stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Slot {
    pub stage: Stage,
    /// What is written: root constants as they are, a root descriptor's
    /// 64-bit device address, a table's 32-bit heap index of its first
    /// descriptor.
    pub arg: Arg,
    /// From the stage's block's start. Where the block is in the push
    /// constants ([`Block::indirect`] false) the value goes at
    /// `block.push_offset + offset` of them; otherwise at `offset` from
    /// the block's address in memory.
    pub offset: u32,
}

/// One stage's part of a pipeline layout.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StageLayout {
    pub stage: Stage,
    /// The root parameters the stage sees, in the root signature's order.
    pub parameters: Vec<u32>,
    /// Their arguments, in that order.
    pub args: Vec<Arg>,
    /// Where they lie.
    pub block: Block,
    /// The stage's immediate samplers, by register: register `n` is
    /// binding `n` of [`Stage::static_sampler_set`].
    pub static_samplers: Vec<(u32, Sampler)>,
}

impl StageLayout {
    /// Whether a shader module's notes agree with this layout: the block
    /// it reads is the one laid out here, and it declares no more
    /// immediate samplers than the stage has.
    pub fn agrees(&self, notes: &larp_bind::Notes) -> bool {
        let block = notes.block.is_none_or(|(size, indirect)| {
            size == self.block.size && indirect == self.block.indirect
        });
        let declared = notes.static_samplers as usize;
        block
            && self
                .static_samplers
                .iter()
                .filter(|(r, _)| (*r as usize) < declared)
                .count()
                == declared
    }
}

/// A root signature laid out for a pipeline's stages.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Layout {
    pub stages: Vec<StageLayout>,
    /// By root parameter index, where its value goes: one slot for each
    /// stage that sees it, none for a parameter no stage of the pipeline
    /// sees (D3D12 lets a list set it; the write goes nowhere).
    pub slots: Vec<Vec<Slot>>,
    /// `ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT`.
    pub input_assembler: bool,
    /// `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and
    /// `SAMPLER_HEAP_DIRECTLY_INDEXED`: the heaps' sets are bound for
    /// shaders that index them. The translated shaders always do.
    pub heap_directly_indexed: bool,
    pub sampler_heap_directly_indexed: bool,
    /// Root parameters that are tables of more than one descriptor (or
    /// of an unbounded range). [`Arg::Table`] is documented as one view;
    /// the heap index of the first descriptor serves any length when the
    /// shader indexes the heap at that index plus its offset in the
    /// table, which the translated shaders do. Listed so a caller with
    /// shaders that bind tables by register knows they are past the
    /// contract.
    pub wide_tables: Vec<u32>,
}

/// The register space of immediate samplers (`larp-shader`'s
/// `SAMPLER_SPACE`).
pub const SAMPLER_SPACE: u32 = 0;

/// `rs` laid out for a pipeline of `stages` (the vertex or mesh stage and
/// the pixel stage of a graphics pipeline, the compute stage of a compute
/// one; the geometry stage of rectangle lists may be among them and binds
/// nothing).
///
/// An error where the layout has no place for something: an immediate
/// sampler outside [`SAMPLER_SPACE`], or two of one stage at one register
/// (D3D12 refuses the latter too). What `larp-bind` leaves out is not
/// checked here: root constants and views are placed by order, whatever
/// their registers, and it is the shader's notes ([`StageLayout::agrees`])
/// that say whether the shader reads them where they are.
pub fn layout(rs: &RootSignature, stages: &[Stage]) -> Result<Layout> {
    let mut slots = vec![Vec::new(); rs.parameters.len()];
    let mut out = Vec::with_capacity(stages.len());
    for &stage in stages {
        let mut parameters = Vec::new();
        let mut args = Vec::new();
        for (i, p) in rs.parameters.iter().enumerate() {
            if !sees(stage, p.visibility, rs.flags) {
                continue;
            }
            parameters.push(i as u32);
            args.push(match p.kind {
                Kind::Constants { dwords, .. } => Arg::Constants(dwords),
                Kind::Cbv(_) | Kind::Srv(_) | Kind::Uav(_) => Arg::Address,
                Kind::Table(_) => Arg::Table,
            });
        }
        let block = larp_bind::block(stage, &args);
        for ((&p, &arg), &offset) in parameters.iter().zip(&args).zip(&block.offsets) {
            slots[p as usize].push(Slot { stage, arg, offset });
        }
        let mut static_samplers: Vec<(u32, Sampler)> = Vec::new();
        for s in &rs.static_samplers {
            if !sees(stage, s.visibility, rs.flags) {
                continue;
            }
            ensure!(
                s.space == SAMPLER_SPACE,
                "immediate sampler s{} in space {}: the layout binds space {SAMPLER_SPACE} only",
                s.register,
                s.space
            );
            ensure!(
                static_samplers.iter().all(|(r, _)| *r != s.register),
                "two immediate samplers at s{} for one stage",
                s.register
            );
            static_samplers.push((s.register, sampler(&s.desc)));
        }
        static_samplers.sort_by_key(|(r, _)| *r);
        out.push(StageLayout {
            stage,
            parameters,
            args,
            block,
            static_samplers,
        });
    }
    let wide_tables = rs
        .parameters
        .iter()
        .enumerate()
        .filter(|(_, p)| match &p.kind {
            Kind::Table(ranges) => ranges.iter().map(|r| u64::from(r.count)).sum::<u64>() > 1,
            _ => false,
        })
        .map(|(i, _)| i as u32)
        .collect();
    Ok(Layout {
        stages: out,
        slots,
        input_assembler: rs.input_assembler(),
        heap_directly_indexed: rs.heap_directly_indexed(),
        sampler_heap_directly_indexed: rs.sampler_heap_directly_indexed(),
        wide_tables,
    })
}

impl Layout {
    /// The stage's part, where the pipeline has the stage.
    pub fn stage(&self, stage: Stage) -> Option<&StageLayout> {
        self.stages.iter().find(|s| s.stage == stage)
    }

    /// Where `SetGraphicsRoot32BitConstants(parameter, count, _, first)`
    /// (or its compute form) writes, for each stage: the byte offset of
    /// the first value from the stage's block's start, and the block. An
    /// error where the parameter is no constants or the values run past
    /// them, which D3D12 does not allow either.
    pub fn constants(&self, parameter: u32, first: u32, count: u32) -> Result<Vec<(Slot, u32)>> {
        let slots = self
            .slots
            .get(parameter as usize)
            .ok_or_else(|| anyhow::anyhow!("root parameter {parameter} of {}", self.slots.len()))?;
        slots
            .iter()
            .map(|s| {
                let Arg::Constants(dwords) = s.arg else {
                    anyhow::bail!("root parameter {parameter} is not root constants");
                };
                ensure!(
                    first.checked_add(count).is_some_and(|end| end <= dwords),
                    "constants {first}..+{count} of root parameter {parameter}, which has {dwords}"
                );
                Ok((*s, s.offset + 4 * first))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::root::tests::{host_compute, host_graphics, mvfg, planes, root_views};
    use crate::convert::root::{FLAG_DENY_PIXEL, Parameter};

    #[test]
    fn each_stage_sees_its_own_parameters_and_those_of_all_in_order() {
        let rs = host_graphics();
        let l = layout(&rs, &[Stage::Vertex, Stage::Pixel]).unwrap();
        let vs = l.stage(Stage::Vertex).unwrap();
        let ps = l.stage(Stage::Pixel).unwrap();
        assert_eq!(vs.parameters, [0, 1, 2, 3]);
        assert_eq!(ps.parameters, [4, 5, 6, 7]);
        assert_eq!(
            vs.args,
            [Arg::Constants(12), Arg::Address, Arg::Address, Arg::Table]
        );
        // 12 dwords, then two addresses at 8-byte boundaries, then a table.
        assert_eq!(vs.block.offsets, [0, 48, 56, 64]);
        assert_eq!((vs.block.push_offset, ps.block.push_offset), (0, 128));
        assert!(!vs.block.indirect && !ps.block.indirect);
        // Parameter 5 (the pixel stage's root constant view) goes to the
        // pixel block alone.
        assert_eq!(
            l.slots[5],
            [Slot {
                stage: Stage::Pixel,
                arg: Arg::Address,
                offset: 80
            }]
        );
        assert_eq!(vs.static_samplers.len(), 1);
        assert_eq!(
            ps.static_samplers
                .iter()
                .map(|(r, _)| *r)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        assert!(ps.static_samplers[1].1.compare.is_some());
        assert!(l.input_assembler && l.heap_directly_indexed && l.sampler_heap_directly_indexed);
        assert!(l.wide_tables.is_empty());
    }

    #[test]
    fn a_compute_stage_sees_everything_and_a_large_block_goes_to_memory() {
        let rs = host_compute();
        let l = layout(&rs, &[Stage::Compute]).unwrap();
        let cs = &l.stages[0];
        assert_eq!(cs.parameters, [0, 1, 2, 3]);
        // 64 dwords of user data take 256 bytes: with the rest, past the
        // push constants.
        assert!(cs.block.indirect);
        assert_eq!(cs.block.push_bytes, 8);
        assert_eq!(cs.block.offsets, [0, 256, 264, 272]);
        // A visibility is no matter to compute.
        let mut pixel_only = rs.clone();
        for p in &mut pixel_only.parameters {
            p.visibility = Visibility::Pixel;
        }
        assert_eq!(
            layout(&pixel_only, &[Stage::Compute]).unwrap().stages[0].parameters,
            [0, 1, 2, 3]
        );
    }

    #[test]
    fn denied_stages_and_the_geometry_stage_see_nothing() {
        let mut rs = host_graphics();
        rs.flags |= FLAG_DENY_PIXEL;
        let l = layout(&rs, &[Stage::Vertex, Stage::Geometry, Stage::Pixel]).unwrap();
        assert!(l.stage(Stage::Pixel).unwrap().parameters.is_empty());
        assert!(l.stage(Stage::Pixel).unwrap().static_samplers.is_empty());
        assert!(l.stage(Stage::Geometry).unwrap().parameters.is_empty());
        assert_eq!(l.stage(Stage::Geometry).unwrap().block.push_bytes, 0);
        assert!(l.slots[5].is_empty());
        assert!(!l.stage(Stage::Vertex).unwrap().parameters.is_empty());
    }

    #[test]
    fn a_parameter_seen_by_two_stages_goes_to_both() {
        let rs = planes();
        let mut all = rs.clone();
        all.parameters[1].visibility = Visibility::All;
        let l = layout(&all, &[Stage::Vertex, Stage::Pixel]).unwrap();
        assert_eq!(l.slots[1].len(), 2);
        assert_eq!(l.slots[0].len(), 1);
        let writes = l.constants(1, 1, 2).unwrap();
        assert_eq!(writes.len(), 2);
        // The vertex stage sees the constants alone; the pixel stage the
        // table first.
        assert_eq!(writes[0].1, 4);
        assert_eq!(writes[1].1, 8);
        assert!(l.constants(1, 2, 2).is_err());
        assert!(l.constants(0, 0, 1).is_err());
        assert!(l.constants(9, 0, 1).is_err());
    }

    #[test]
    fn the_layer_s_own_passes_have_tables_past_one_view() {
        let l = layout(&mvfg(), &[Stage::Compute]).unwrap();
        assert_eq!(l.wide_tables, [1]);
        assert_eq!(l.stages[0].args, [Arg::Constants(16), Arg::Table]);
        assert!(!l.heap_directly_indexed);
        let l = layout(&root_views(), &[Stage::Compute]).unwrap();
        assert_eq!(
            l.stages[0].args,
            [Arg::Constants(16), Arg::Address, Arg::Address, Arg::Address]
        );
        assert!(l.wide_tables.is_empty());
    }

    #[test]
    fn immediate_samplers_outside_their_space_or_twice_at_a_register_are_errors() {
        let mut rs = planes();
        rs.static_samplers[0].space = 3;
        assert!(layout(&rs, &[Stage::Pixel]).is_err());
        // Seen by a stage that is not in the pipeline: no matter.
        assert!(layout(&rs, &[Stage::Vertex]).is_ok());
        let mut rs = planes();
        rs.static_samplers.push(rs.static_samplers[0]);
        assert!(layout(&rs, &[Stage::Pixel]).is_err());
    }

    #[test]
    fn notes_agree_with_the_block_they_were_written_for() {
        let l = layout(&host_graphics(), &[Stage::Vertex, Stage::Pixel]).unwrap();
        let ps = l.stage(Stage::Pixel).unwrap();
        let notes = larp_bind::Notes {
            block: Some((ps.block.size, ps.block.indirect)),
            static_samplers: 2,
            ..Default::default()
        };
        assert!(ps.agrees(&notes));
        assert!(!ps.agrees(&larp_bind::Notes {
            static_samplers: 3,
            ..notes.clone()
        }));
        assert!(!ps.agrees(&larp_bind::Notes {
            block: Some((ps.block.size + 4, false)),
            ..notes
        }));
        let empty = RootSignature {
            parameters: vec![Parameter {
                visibility: Visibility::All,
                kind: Kind::Table(vec![]),
            }],
            ..host_graphics()
        };
        let l = layout(&empty, &[Stage::Pixel]).unwrap();
        assert_eq!(l.stages[0].args, [Arg::Table]);
    }
}
