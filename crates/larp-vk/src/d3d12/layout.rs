//! Image layouts: D3D12 has none, Vulkan wants the exact layout of every
//! subresource at every use. How this host keeps them.
//!
//! **The rule.** Every texture subresource (each mip, slice and, where
//! the device moves depth and stencil apart, plane) is in exactly one
//! Vulkan layout at every point of the GPU's timeline, and:
//!
//! 1. *A D3D12 state has one layout* on each texture ([`Image::of_state`],
//!    [`Image::of_layout`]): a barrier moves the subresource from the
//!    layout it is in to the layout of the state after. Every state a
//!    shader may read the texture in without a barrier (`COMMON`,
//!    `GENERIC_READ`, `SHADER_RESOURCE`, a depth read) has *one* layout
//!    ([`Image::read`]), so a sampled view's descriptor, which names a
//!    layout, is right whenever a shader reads it: D3D12's implicit
//!    promotion of a common texture to a shader read is invisible to the
//!    host (shaders index heaps) and needs no move.
//! 2. *A list knows the layouts it moved*: each list keeps, for each
//!    subresource it touched, the layout it found it in when it first
//!    touched it (its *entry*) and the layout it is in now ([`Tracker`]).
//!    A barrier on a subresource the list has not touched takes the layout
//!    of the state the barrier says it is in as the entry (none for
//!    `UNDEFINED` or a discard: the old contents are not kept).
//! 3. *A command takes what it needs*: a copy, clear, resolve or render
//!    pass asks the list for a layout its use allows ([`Use`]). Where the
//!    subresource is in one, nothing moves. Where it is in another, it is
//!    moved there for the command and back after it: the title believes it
//!    is still in its state (D3D12 promotes and decays it implicitly). A
//!    subresource the list has not touched enters in the home layout
//!    (`COMMON`'s) where the use allows that (a use D3D12 promotes
//!    `COMMON` to: copies, shader reads), else in the use's own layout,
//!    and is moved home after uses D3D12 promotes to.
//! 4. *Submissions join the lists*: the order lists run in is known only
//!    at `ExecuteCommandLists`. Each texture keeps the layouts the
//!    submissions so far leave it in ([`Image::global`], `UNDEFINED` when
//!    made, its home once the new texture is started). A submission
//!    compares each list's entries with them, records the moves that
//!    differ into a command buffer of its own run just before the list
//!    ([`Preambles`]), and sets them to the list's exit layouts. Moves there are from all earlier work and writes to all
//!    later work.
//!
//! The result is that every Vulkan command and barrier names the layout
//! its subresources are really in, whatever order lists are recorded in,
//! on whichever threads, and executed in, and however legacy and enhanced
//! barriers are mixed on one texture (both name states; the tracking uses
//! its own record of the layout, not the barrier's word for it, except
//! for the first touch).
//!
//! **What it does not cover.**
//! * Submission order on the CPU stands for execution order: a list
//!   submitted on one queue after a list on another, but run before it on
//!   the GPU (a queue waiting on a fence the other signals later), is
//!   joined in the wrong order. D3D12 wants such a texture in `COMMON`
//!   when it crosses queues; a title that waits before it signals and
//!   moves a texture across the two is not followed.
//! * A new texture starts in its home layout, cleared to zeros where
//!   D3D12 would give zeros ([`crate::d3d12::core::Core::init_image`]).
//!   One placed on heap memory another resource used, which work already
//!   submitted may still be using, is moved home (not cleared: D3D12
//!   leaves an aliased texture's contents undefined) by the next
//!   submission's start that can wait for all the work before it
//!   ([`crate::d3d12::core::Core::init_aliased_image`]). While a
//!   submission waits for a fence value no one has signalled, that wait
//!   could last for ever, so the texture stays in `UNDEFINED` until a
//!   later start or the first list that touches it, and a shader read
//!   before either reads it in `UNDEFINED`.
//! * Lists executed concurrently on two queues that touch one texture
//!   (D3D12 allows that only for textures of simultaneous access, whose
//!   layout is always `GENERAL` and never moves).
//! * Split barriers are recorded whole at their end; between the two
//!   halves the subresource is in the old layout, which D3D12 forbids
//!   using anyway.

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;

use crate::d3d12::texture::{Image, Layout};

/// A use of a subresource by a command, and the layouts it allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    CopySource,
    CopyDest,
    ResolveSource,
    ResolveDest,
    /// A colour attachment of a render pass (or a clear).
    ColorAttachment,
    /// A depth-stencil attachment, each aspect written or only read
    /// (D3D12 reads one plane in shaders while it writes the other).
    DepthStencil {
        depth: bool,
        stencil: bool,
    },
    /// Read by shaders as a sampled image.
    Sampled,
    /// Read or written by shaders as a storage image.
    Storage,
    /// Handed to the presentation engine.
    Present,
}

impl Use {
    /// Whether the use allows `l`.
    pub fn accepts(self, l: Layout) -> bool {
        use vk::ImageLayout as L;
        match self {
            Use::CopySource | Use::ResolveSource => {
                matches!(l, L::TRANSFER_SRC_OPTIMAL | L::GENERAL)
            }
            Use::CopyDest | Use::ResolveDest => {
                matches!(l, L::TRANSFER_DST_OPTIMAL | L::GENERAL)
            }
            Use::ColorAttachment => {
                matches!(
                    l,
                    L::COLOR_ATTACHMENT_OPTIMAL | L::ATTACHMENT_OPTIMAL | L::GENERAL
                )
            }
            Use::DepthStencil { depth, stencil } => match writable(l) {
                Some((d, s)) => (d || !depth) && (s || !stencil),
                None => false,
            },
            Use::Sampled => matches!(
                l,
                L::SHADER_READ_ONLY_OPTIMAL
                    | L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    | L::DEPTH_READ_ONLY_OPTIMAL
                    | L::STENCIL_READ_ONLY_OPTIMAL
                    | L::READ_ONLY_OPTIMAL
                    | L::GENERAL
            ),
            Use::Storage => l == L::GENERAL,
            Use::Present => l == L::PRESENT_SRC_KHR,
        }
    }

    /// The layout the use moves a subresource of `image`'s tracked plane
    /// `plane` to where it is in none it allows.
    pub fn layout(self, image: &Image, plane: u32) -> Layout {
        use vk::ImageLayout as L;
        let l = match self {
            Use::CopySource | Use::ResolveSource => L::TRANSFER_SRC_OPTIMAL,
            Use::CopyDest | Use::ResolveDest => L::TRANSFER_DST_OPTIMAL,
            Use::ColorAttachment => L::COLOR_ATTACHMENT_OPTIMAL,
            Use::DepthStencil { depth, stencil } => {
                if image.tracked_planes > 1 {
                    // Each plane its own layout: the plane's write alone.
                    let w = if image.tracked_aspect(plane) == vk::ImageAspectFlags::STENCIL {
                        stencil
                    } else {
                        depth
                    };
                    if w {
                        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                    } else {
                        L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    }
                } else if !image.aspects().contains(vk::ImageAspectFlags::STENCIL) {
                    if depth {
                        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                    } else {
                        L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    }
                } else {
                    match (depth, stencil) {
                        (true, true) => L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        (false, false) => L::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                        (false, true) => L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
                        (true, false) => L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
                    }
                }
            }
            Use::Sampled => return image.read(plane),
            Use::Storage => L::GENERAL,
            Use::Present => return L::PRESENT_SRC_KHR,
        };
        let fitted = image.fit(plane, l);
        if self.accepts(fitted) {
            fitted
        } else {
            L::GENERAL
        }
    }

    /// Whether D3D12 promotes a common texture to this use without a
    /// barrier (and decays it back): copies and shader reads.
    pub fn promoted(self) -> bool {
        matches!(self, Use::CopySource | Use::CopyDest | Use::Sampled)
    }
}

/// Which aspects a depth-stencil attachment in layout `l` may write
/// (depth, stencil); `None` for a layout no depth-stencil attachment is
/// in. A layout of one aspect (a plane tracked apart) allows any use of
/// the other, which is not in it.
fn writable(l: Layout) -> Option<(bool, bool)> {
    use vk::ImageLayout as L;
    Some(match l {
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        | L::DEPTH_ATTACHMENT_OPTIMAL
        | L::STENCIL_ATTACHMENT_OPTIMAL
        | L::ATTACHMENT_OPTIMAL
        | L::GENERAL => (true, true),
        L::DEPTH_READ_ONLY_OPTIMAL => (false, true),
        L::STENCIL_READ_ONLY_OPTIMAL => (true, false),
        L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL => (false, true),
        L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL => (true, false),
        L::DEPTH_STENCIL_READ_ONLY_OPTIMAL | L::READ_ONLY_OPTIMAL => (false, false),
        _ => return None,
    })
}

/// What a list found a subresource in when it first touched it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Entry {
    Untouched,
    /// Any layout: the list's first move of it discarded its contents.
    Any,
    Layout(Layout),
}

#[derive(Clone, Copy)]
struct Unit {
    entry: Entry,
    now: Layout,
}

struct Touched {
    image: Arc<Image>,
    units: Vec<Unit>,
}

/// One move of one tracked subresource.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Move {
    pub unit: u32,
    pub old: Layout,
    pub new: Layout,
}

impl std::fmt::Debug for Entry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Entry::Untouched => write!(f, "Untouched"),
            Entry::Any => write!(f, "Any"),
            Entry::Layout(l) => write!(f, "Layout({})", l.as_raw()),
        }
    }
}

impl std::fmt::Debug for Move {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Move({}: {} -> {})",
            self.unit,
            self.old.as_raw(),
            self.new.as_raw()
        )
    }
}

/// What a list leaves of the layouts when it closes: per texture it
/// touched, each tracked subresource it touched with its entry and the
/// layout it ends in.
pub type Summary = Vec<(Arc<Image>, Vec<(u32, Entry, Layout)>)>;

/// The layouts one list has moved, while it records ([`Tracker`] is in
/// the list's state).
///
/// It also keeps the subresources the list's own commands (copies,
/// clears, resolves) wrote since a barrier covered them: D3D12 runs two
/// copies to one texture in order without a barrier between them, Vulkan
/// does not, so a command on such a subresource is ordered after the
/// write first ([`Tracker::ensure`], [`Tracker::wrote`]).
#[derive(Default)]
pub struct Tracker {
    images: HashMap<usize, Touched, Quick>,
    written: std::collections::HashSet<(usize, u32), Quick>,
    /// Of them, those whose pending write is the store of a rendering
    /// scope ([`Tracker::drew`]): ordered for the next scope on them by a
    /// barrier between attachment stages alone.
    drawn: std::collections::HashSet<(usize, u32), Quick>,
}

/// The tracker's hashing: its keys are texture addresses and subresource
/// numbers, hashed for every subresource a barrier or a command names,
/// where SipHash cost a texture barrier more than the driver's call.
type Quick = std::hash::BuildHasherDefault<QuickHasher>;

/// A multiply-and-rotate hash of whole words (as FxHash), its high half
/// folded into the low one so aligned addresses spread over the buckets.
#[derive(Default)]
pub struct QuickHasher(u64);

impl std::hash::Hasher for QuickHasher {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.add(u64::from(b));
        }
    }
    fn write_u32(&mut self, n: u32) {
        self.add(u64::from(n));
    }
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }
}

impl QuickHasher {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x51_7cc1_b727_220a_95);
    }
}

fn key(image: &Arc<Image>) -> usize {
    Arc::as_ptr(image) as usize
}

impl Tracker {
    fn touched(&mut self, image: &Arc<Image>) -> &mut Touched {
        self.images.entry(key(image)).or_insert_with(|| Touched {
            image: image.clone(),
            units: vec![
                Unit {
                    entry: Entry::Untouched,
                    now: Layout::UNDEFINED,
                };
                image.units() as usize
            ],
        })
    }

    /// The layout tracked subresource `unit` of `image` is in at this
    /// point of the list, `None` where the list has not touched it (it is
    /// in whatever the lists before it leave it in).
    pub fn current(&self, image: &Arc<Image>, unit: u32) -> Option<Layout> {
        let t = self.images.get(&key(image))?;
        let u = t.units.get(unit as usize)?;
        (u.entry != Entry::Untouched).then_some(u.now)
    }

    /// A barrier on `units`: from the layout each is in (for one not
    /// touched yet, `before(unit)`, `UNDEFINED` taking any entry) or from
    /// `UNDEFINED` where `discard`, to `after(unit)`. An `after` of
    /// `UNDEFINED` (D3D12 says the contents are not needed) leaves the
    /// layout and marks the contents gone. Every unit gives a move, also
    /// one that keeps its layout: the barrier orders work on it.
    pub fn barrier(
        &mut self,
        image: &Arc<Image>,
        units: impl IntoIterator<Item = u32>,
        before: impl Fn(u32) -> Layout,
        after: impl Fn(u32) -> Layout,
        discard: bool,
    ) -> Vec<Move> {
        let k = key(image);
        let t = self.images.entry(k).or_insert_with(|| Touched {
            image: image.clone(),
            units: vec![
                Unit {
                    entry: Entry::Untouched,
                    now: Layout::UNDEFINED,
                };
                image.units() as usize
            ],
        });
        let mut out = Vec::new();
        // `drawn` is a part of `written` (put in only where `written` has
        // it, taken out wherever it is): with none written, neither has
        // anything to take out.
        let pending = !self.written.is_empty();
        for unit in units {
            if pending {
                self.written.remove(&(k, unit));
                self.drawn.remove(&(k, unit));
            }
            let Some(u) = t.units.get_mut(unit as usize) else {
                continue;
            };
            let old = if u.entry == Entry::Untouched {
                let b = before(unit);
                if discard || b == Layout::UNDEFINED {
                    u.entry = Entry::Any;
                    Layout::UNDEFINED
                } else {
                    u.entry = Entry::Layout(b);
                    b
                }
            } else if discard {
                Layout::UNDEFINED
            } else {
                u.now
            };
            let mut new = after(unit);
            if new == Layout::UNDEFINED {
                // Nothing is moved; the contents are not kept.
                u.now = if old == Layout::UNDEFINED {
                    Layout::UNDEFINED
                } else {
                    old
                };
                new = u.now;
            } else {
                u.now = new;
            }
            out.push(Move { unit, old, new });
        }
        out
    }

    /// Readies `units` for `use_`: the layout the command is to name, the
    /// moves to record before it and those to record after it ([`Use`],
    /// rule 3 of the module).
    pub fn ensure(
        &mut self,
        image: &Arc<Image>,
        units: &[u32],
        use_: Use,
    ) -> (Layout, Vec<Move>, Vec<Move>) {
        let t = self.touched(image);
        let mut before = Vec::new();
        let mut after = Vec::new();
        // First: take the untouched in.
        for &unit in units {
            let (_, _, plane) = t.image.unit_split(unit);
            let home = t.image.home(plane);
            let own = use_.layout(&t.image, plane);
            let u = &mut t.units[unit as usize];
            if u.entry != Entry::Untouched {
                continue;
            }
            if use_.promoted() && use_.accepts(home) {
                u.entry = Entry::Layout(home);
                u.now = home;
            } else {
                u.entry = Entry::Layout(own);
                u.now = own;
                if use_.promoted() && own != home {
                    after.push(Move {
                        unit,
                        old: own,
                        new: home,
                    });
                }
            }
        }
        // Then one layout for all: the one they share where the use
        // allows it, else the use's own.
        let first = units.first().map(|&u| t.units[u as usize].now);
        let shared = first
            .filter(|&l| use_.accepts(l) && units.iter().all(|&u| t.units[u as usize].now == l));
        let layout = match shared {
            Some(l) => l,
            None => {
                let (_, _, plane) = units
                    .first()
                    .map(|&u| t.image.unit_split(u))
                    .unwrap_or_default();
                let own = use_.layout(&t.image, plane);
                for &unit in units {
                    let u = &mut t.units[unit as usize];
                    if u.now != own {
                        before.push(Move {
                            unit,
                            old: u.now,
                            new: own,
                        });
                        // Back after, unless a move after is there already
                        // (it goes home from `own`).
                        if !after.iter().any(|m| m.unit == unit) {
                            after.push(Move {
                                unit,
                                old: own,
                                new: u.now,
                            });
                        }
                    }
                }
                own
            }
        };
        for m in &after {
            t.units[m.unit as usize].now = m.new;
        }
        // Writes of the list's own commands not yet ordered: a barrier
        // that keeps the layout.
        let k = key(image);
        for &unit in units {
            self.drawn.remove(&(k, unit));
            if self.written.remove(&(k, unit)) && !before.iter().any(|m| m.unit == unit) {
                before.push(Move {
                    unit,
                    old: layout,
                    new: layout,
                });
            }
        }
        (layout, before, after)
    }

    /// Whether a command of the list wrote `unit` of `image` and no
    /// barrier ordered it since.
    pub fn is_written(&self, image: &Arc<Image>, unit: u32) -> bool {
        self.written.contains(&(key(image), unit))
    }

    /// Notes that a command wrote `units` of `image`; `after` the moves
    /// recorded after it, which order it already.
    pub fn wrote(&mut self, image: &Arc<Image>, units: &[u32], after: &[Move]) {
        let k = key(image);
        for &unit in units {
            self.drawn.remove(&(k, unit));
            if !after.iter().any(|m| m.unit == unit) {
                self.written.insert((k, unit));
            }
        }
    }

    /// [`Tracker::wrote`] for the store of a rendering scope's attachment.
    pub fn drew(&mut self, image: &Arc<Image>, units: &[u32], after: &[Move]) {
        self.wrote(image, units, after);
        let k = key(image);
        for &unit in units {
            if self.written.contains(&(k, unit)) {
                self.drawn.insert((k, unit));
            }
        }
    }

    /// Whether every write pending on `units` of `image` is a rendering
    /// scope's store ([`Tracker::drew`]); true where none is pending.
    pub fn only_drawn(&self, image: &Arc<Image>, units: &[u32]) -> bool {
        let k = key(image);
        units
            .iter()
            .all(|&u| !self.written.contains(&(k, u)) || self.drawn.contains(&(k, u)))
    }

    /// Tells the list that commands recorded by someone else moved `units`
    /// to `layout` (a render pass's final layouts, a vendor library). For
    /// a unit the list has not touched, its entry is taken as any layout:
    /// call [`Tracker::ensure`] first where its contents matter.
    pub fn moved(&mut self, image: &Arc<Image>, units: &[u32], layout: Layout) {
        let t = self.touched(image);
        for &unit in units {
            if let Some(u) = t.units.get_mut(unit as usize) {
                if u.entry == Entry::Untouched {
                    u.entry = Entry::Any;
                }
                u.now = layout;
            }
        }
    }

    /// The list's summary, and the tracking emptied for its next
    /// recording.
    pub fn finish(&mut self) -> Summary {
        self.written.clear();
        self.drawn.clear();
        self.images
            .drain()
            .map(|(_, t)| {
                let units = t
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| u.entry != Entry::Untouched)
                    .map(|(i, u)| (i as u32, u.entry, u.now))
                    .collect();
                (t.image, units)
            })
            .collect()
    }

    /// Forgets everything (the list is reset).
    pub fn clear(&mut self) {
        self.images.clear();
        self.written.clear();
        self.drawn.clear();
    }
}

/// The stages and accesses of one side of a barrier.
#[derive(Clone, Copy)]
pub struct Scope {
    pub stages: vk::PipelineStageFlags2,
    pub access: vk::AccessFlags2,
}

impl Scope {
    /// All work and its writes, before; all work and every access, after.
    pub const ALL_BEFORE: Scope = Scope {
        stages: vk::PipelineStageFlags2::ALL_COMMANDS,
        access: vk::AccessFlags2::MEMORY_WRITE,
    };
    pub const ALL_AFTER: Scope = Scope {
        stages: vk::PipelineStageFlags2::ALL_COMMANDS,
        access: vk::AccessFlags2::from_raw(
            vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
        ),
    };
}

/// The image barriers that make `moves` on `image`: one per run of
/// subresources that move alike, mips joined first, then array slices.
pub fn barriers(
    image: &Image,
    moves: &[Move],
    src: Scope,
    dst: Scope,
) -> Vec<vk::ImageMemoryBarrier2<'static>> {
    let mut sorted: Vec<Move> = moves.to_vec();
    sorted.sort_by_key(|m| m.unit);
    sorted.dedup_by_key(|m| m.unit);
    // Runs of mips: (plane, layer, first mip, count, old, new).
    let mut runs: Vec<(u32, u32, u32, u32, Layout, Layout)> = Vec::new();
    for m in &sorted {
        let (mip, layer, plane) = image.unit_split(m.unit);
        if let Some(r) = runs.last_mut()
            && r.0 == plane
            && r.1 == layer
            && r.2 + r.3 == mip
            && r.4 == m.old
            && r.5 == m.new
        {
            r.3 += 1;
            continue;
        }
        runs.push((plane, layer, mip, 1, m.old, m.new));
    }
    // Join the slices: (plane, first mip, mips, old, new) -> first slice, count.
    let mut ranges: Vec<(u32, u32, u32, Layout, Layout, u32, u32)> = Vec::new();
    for (plane, layer, mip, mips, old, new) in runs {
        if let Some(r) = ranges
            .iter_mut()
            .rev()
            .find(|r| r.0 == plane && r.1 == mip && r.2 == mips && r.3 == old && r.4 == new)
            && r.5 + r.6 == layer
        {
            r.6 += 1;
            continue;
        }
        ranges.push((plane, mip, mips, old, new, layer, 1));
    }
    ranges
        .into_iter()
        .map(|(plane, mip, mips, old, new, layer, layers)| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src.stages)
                .src_access_mask(src.access)
                .dst_stage_mask(dst.stages)
                .dst_access_mask(dst.access)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image.raw)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: image.tracked_aspect(plane),
                    base_mip_level: mip,
                    level_count: mips,
                    base_array_layer: layer,
                    // A 3D image's one layer is all its depth slices, which
                    // only `VK_REMAINING_ARRAY_LAYERS` says alike with and
                    // without maintenance9 (with it, a count of 1 on a
                    // `2D_ARRAY_COMPATIBLE` image is one slice: the
                    // validation layer warns of the difference).
                    layer_count: if image.ty == vk::ImageType::TYPE_3D {
                        vk::REMAINING_ARRAY_LAYERS
                    } else {
                        layers
                    },
                })
        })
        .collect()
}

/// Records `moves` of `image` as one barrier, all work before to all work
/// after (the moves a command needs and those back after it).
pub fn record_moves(
    device: &ash::Device,
    command: vk::CommandBuffer,
    image: &Image,
    moves: &[Move],
) {
    if moves.is_empty() {
        return;
    }
    let b = barriers(image, moves, Scope::ALL_BEFORE, Scope::ALL_AFTER);
    // SAFETY: a command buffer recording; the image is live (the title's
    // promise until the list has run).
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().image_memory_barriers(&b),
        )
    };
}

/// Joins a closed list's `summary` with the layouts the submissions so far
/// leave its textures in (rule 4): the moves to record before the list,
/// as barriers, and the textures' layouts set to the list's exit layouts.
pub fn join(summary: &Summary) -> Vec<vk::ImageMemoryBarrier2<'static>> {
    let mut out = Vec::new();
    for (image, units) in summary {
        let mut global = image.global.lock().unwrap_or_else(|e| e.into_inner());
        let mut moves = Vec::new();
        for &(unit, entry, exit) in units {
            let Some(g) = global.get_mut(unit as usize) else {
                continue;
            };
            if let Entry::Layout(e) = entry
                && *g != e
            {
                moves.push(Move {
                    unit,
                    old: *g,
                    new: e,
                });
            }
            *g = exit;
        }
        drop(global);
        out.extend(barriers(image, &moves, Scope::ALL_BEFORE, Scope::ALL_AFTER));
    }
    out
}

/// Command buffers of moves recorded at submissions ([`join`]) for one
/// queue, reused once the queue has run them.
pub struct Preambles {
    core: Arc<crate::d3d12::core::Core>,
    slot: usize,
    state: std::sync::Mutex<PreambleState>,
}

struct PreambleState {
    pool: vk::CommandPool,
    free: Vec<vk::CommandBuffer>,
    /// Submitted, with the slot's value that says they have run.
    pending: Vec<(u64, vk::CommandBuffer)>,
    /// Recorded for the submission being made.
    made: Vec<vk::CommandBuffer>,
}

impl Preambles {
    pub fn new(core: &Arc<crate::d3d12::core::Core>, slot: usize) -> windows_core::Result<Self> {
        let family = core.slots[slot].family;
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: a live device; the family exists.
        let pool = unsafe { core.vk.raw().create_command_pool(&info, None) }
            .map_err(|r| windows_core::Error::from(core.failed(r)))?;
        Ok(Self {
            core: core.clone(),
            slot,
            state: std::sync::Mutex::new(PreambleState {
                pool,
                free: Vec::new(),
                pending: Vec::new(),
                made: Vec::new(),
            }),
        })
    }

    /// The command buffers to submit for `lists` (command buffer, summary
    /// of each closed list, the time stamps it writes inside rendering
    /// scopes): each list preceded by a command buffer of the moves it
    /// needs and the resets of those time stamps, where it needs any.
    /// Holds the state's lock across; [`Preambles::submitted`] says the
    /// value they were submitted at.
    pub fn interleave(
        &self,
        lists: &[(
            vk::CommandBuffer,
            Option<Arc<Summary>>,
            Arc<[crate::d3d12::query::QueryReset]>,
        )],
    ) -> Result<Vec<vk::CommandBuffer>, windows_core::HRESULT> {
        let device = self.core.vk.raw();
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reclaim(&mut s);
        let mut out = Vec::with_capacity(lists.len() * 2);
        for (command, summary, resets) in lists {
            let barriers = summary.as_deref().map(join).unwrap_or_default();
            if !barriers.is_empty() || !resets.is_empty() {
                let pre = match s.free.pop() {
                    Some(c) => c,
                    None => {
                        let info = vk::CommandBufferAllocateInfo::default()
                            .command_pool(s.pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1);
                        // SAFETY: the pool is held under the lock.
                        unsafe { device.allocate_command_buffers(&info) }
                            .map_err(|r| self.core.failed(r))?[0]
                    }
                };
                // SAFETY: the pool is held; the buffer is not pending (new or
                // reclaimed after its submission ran).
                unsafe {
                    device
                        .begin_command_buffer(
                            pre,
                            &vk::CommandBufferBeginInfo::default()
                                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                        )
                        .map_err(|r| self.core.failed(r))?;
                    crate::d3d12::query::record_resets(device, pre, resets);
                    if !barriers.is_empty() {
                        device.cmd_pipeline_barrier2(
                            pre,
                            &vk::DependencyInfo::default().image_memory_barriers(&barriers),
                        );
                    }
                    device
                        .end_command_buffer(pre)
                        .map_err(|r| self.core.failed(r))?;
                }
                s.made.push(pre);
                out.push(pre);
            }
            out.push(*command);
        }
        Ok(out)
    }

    /// The command buffers [`Preambles::interleave`] made were submitted at
    /// `value` of the slot's timeline (or not at all, for `None`: they are
    /// reused at once).
    pub fn submitted(&self, value: Option<u64>) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let made = std::mem::take(&mut s.made);
        match value {
            Some(v) => s.pending.extend(made.into_iter().map(|c| (v, c))),
            None => s.free.extend(made),
        }
    }

    fn reclaim(&self, s: &mut PreambleState) {
        if s.pending.is_empty() {
            return;
        }
        let timeline = self.core.slots[self.slot].timeline;
        // SAFETY: a live semaphore.
        let Ok(done) = (unsafe { self.core.vk.raw().get_semaphore_counter_value(timeline) }) else {
            return;
        };
        let (ran, waiting): (Vec<_>, Vec<_>) = s.pending.drain(..).partition(|(v, _)| *v <= done);
        s.pending = waiting;
        s.free.extend(ran.into_iter().map(|(_, c)| c));
    }
}

impl Drop for Preambles {
    fn drop(&mut self) {
        let pool = self.state.get_mut().unwrap_or_else(|e| e.into_inner()).pool;
        self.core.retire(move |device| {
            // SAFETY: none of its command buffers runs any more.
            unsafe { device.destroy_command_pool(pool, None) };
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_depth_stencil_use_takes_a_layout_writing_exactly_the_aspects_it_writes() {
        use vk::ImageLayout as L;
        let ds = |depth, stencil| Use::DepthStencil { depth, stencil };
        // Read-only depth, stencil written: the depth plane may stay in its
        // read layout, where a shader samples it.
        assert!(ds(false, true).accepts(L::DEPTH_READ_ONLY_OPTIMAL));
        assert!(ds(false, true).accepts(L::STENCIL_ATTACHMENT_OPTIMAL));
        assert!(ds(false, true).accepts(L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL));
        assert!(!ds(false, true).accepts(L::STENCIL_READ_ONLY_OPTIMAL));
        assert!(!ds(false, true).accepts(L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL));
        assert!(!ds(false, true).accepts(L::DEPTH_STENCIL_READ_ONLY_OPTIMAL));
        // And the reverse.
        assert!(ds(true, false).accepts(L::STENCIL_READ_ONLY_OPTIMAL));
        assert!(ds(true, false).accepts(L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL));
        assert!(!ds(true, false).accepts(L::DEPTH_READ_ONLY_OPTIMAL));
        assert!(!ds(true, false).accepts(L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL));
        // Neither written: any depth-stencil layout; both: only those
        // writing both.
        assert!(ds(false, false).accepts(L::DEPTH_STENCIL_READ_ONLY_OPTIMAL));
        assert!(ds(false, false).accepts(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
        assert!(!ds(true, true).accepts(L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL));
        assert!(ds(true, true).accepts(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
        assert!(!ds(false, false).accepts(L::SHADER_READ_ONLY_OPTIMAL));
    }
}
