//! Breadcrumbs: what the GPU was doing when the device was lost.
//!
//! D3D12 has device-removed extended data: the runtime numbers each
//! list's commands and the driver writes, as they run, how far each list
//! got; `larp-gpu` reads that back with the faulting address. Vulkan's
//! `VK_EXT_device_fault` gives the address and what was bound there, not
//! where the lists were. So the host keeps its own.
//!
//! **On the GPU.** One small buffer in memory the CPU sees holds two
//! numbers per *slot*: how far a list got (`started`) and how far it got
//! with everything before done (`done`). Every recording takes a slot at
//! `Reset` and numbers the commands it records that can fault (draws,
//! dispatches, copies, clears, resolves, query copies, ray-tracing work,
//! a vendor library's commands); before command `n` it records
//! `vkCmdWriteBufferMarkerAMD` of `started = n` at the top of the pipe
//! (written when the command processor reaches the command). At each
//! barrier and at `Close` it records `done` = the commands numbered so
//! far, at the bottom of the pipe (written once all work before it is
//! finished). Commands between two barriers run together anyway, so the
//! report loses nothing a per-command `done` would say that the hardware
//! honours, at half the markers and without one at the end of every
//! draw. A list whose `started` is past `done` had the commands between
//! in flight when the GPU stopped (those started since the last barrier
//! it passed); one whose `done` is its count had finished. Barriers,
//! setters and markers are not numbered: they read no memory a shader
//! names.
//!
//! **On the CPU.** Each numbered command is noted as the list records it
//! ([`Mark`]): what it is, the pipeline state bound (named by the layer:
//! the title's shader hashes), the last marker or event text the layer
//! set before it, and, at [`Level::Arguments`], the root arguments and
//! the view heap it ran with. At `Close` the notes become the slot's
//! [`Trail`], with the names of the recording's pipeline states (each
//! read once and shared, [`crate::d3d12::pso::PipelineState::label`]; a
//! trail holding the states would hold the device). When the device
//! is lost, [`Crumbs::report`] reads the slots and names, for every list
//! that started and did not finish, the commands in flight.
//!
//! **Cost.** One marker command per numbered command and one per barrier
//! (a few dwords each in the command buffer; the GPU does not wait for
//! them) and a 32-byte note; a root-argument snapshot only where they
//! changed since the last numbered command, and only at
//! [`Level::Arguments`].
//!
//! The slots are a ring ([`SLOTS`]): a slot comes round again only after
//! that many recordings since, by which time the list that had it is long
//! done. The commands the host records in command buffers of its own
//! (texture layout moves ahead of lists, zeroing memory, the swap chain's
//! copy) are not numbered.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use crate::d3d12::bind::Value;
use crate::d3d12::core::Core;
use crate::d3d12::memory::{Kind, Memory};
use ash::vk;

/// Recordings with a slot of their own before a slot is taken again.
pub const SLOTS: u32 = 4096;

/// How much the breadcrumbs keep ([`crate::d3d12::Options::breadcrumbs`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Level {
    /// None: no markers, no notes.
    Off,
    /// Markers, and each command's kind, pipeline state and the last
    /// marker text before it.
    #[default]
    Commands,
    /// As `Commands`, with the root arguments and the view heap of each
    /// draw and dispatch.
    Arguments,
    /// As `Arguments`, and every numbered command outside a rendering
    /// scope waits for all work before it (a barrier from all commands to
    /// all commands ahead of it): one command at a time in flight, so a
    /// report names the one that faulted, at the cost of the overlap of
    /// dispatches. For finding a fault, not for play.
    Serial,
}

impl Level {
    /// Whether root arguments are kept.
    pub fn arguments(self) -> bool {
        matches!(self, Level::Arguments | Level::Serial)
    }
}

impl Level {
    /// `LARP_VK_BREADCRUMBS`'s words: `0`/`off`, `1`/`on`, `args`.
    /// `None` for anything else.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => Some(Level::Off),
            "1" | "on" | "true" | "yes" | "" => Some(Level::Commands),
            "2" | "args" | "arguments" => Some(Level::Arguments),
            "3" | "serial" => Some(Level::Serial),
            _ => None,
        }
    }
}

/// One numbered command, as recorded.
#[derive(Clone, Copy)]
pub struct Mark {
    /// The D3D12 call (or, for what ended a rendering scope, its cause).
    pub what: &'static str,
    /// The pipeline state set, by its index in the recording's held
    /// states; `u32::MAX` for none.
    pub pipeline: u32,
    /// Where the root arguments of the command's bind point start in
    /// [`Recorder::args`]; `u32::MAX` for none kept.
    pub args: u32,
    /// The last marker or event text set before it, by its index in
    /// [`Recorder::texts`]; `u32::MAX` for none.
    pub text: u32,
}

/// What a list notes while it records, for the slot it took.
pub(crate) struct Recorder {
    pub slot: u32,
    pub level: Level,
    pub marks: Vec<Mark>,
    pub texts: Vec<String>,
    /// Root argument snapshots, encoded ([`encode`]).
    pub args: Vec<u32>,
    /// Per bind point (compute, graphics): the snapshot of the arguments
    /// as last kept, and the binder's version of them then.
    pub last: [(u32, u32); 2],
    /// The commands numbered in the recording before: room for as many
    /// is made at the next.
    pub hint: usize,
    /// The count `done` was last recorded at ([`Recorder::passed`]).
    pub passed: u32,
}

/// A closed recording's notes, kept with its slot.
pub struct Trail {
    /// The list's name, where the layer gave it one.
    pub list: Option<String>,
    pub marks: Vec<Mark>,
    pub texts: Vec<String>,
    pub args: Vec<u32>,
    /// The names of the recording's pipeline states, by the index the
    /// marks use (`None`: not named).
    pub pipelines: Vec<Option<Arc<str>>>,
}

/// The device's breadcrumbs: the slots' buffer and the trails.
pub struct Crumbs {
    pub level: Level,
    pub buffer: vk::Buffer,
    memory: Memory,
    next: AtomicU32,
    trails: Box<[Mutex<Option<Arc<Trail>>>]>,
}

// SAFETY: the mapped pointer in `memory` is read and written only as
// `u32`s the GPU writes too; the rest is plain data and locks.
unsafe impl Send for Crumbs {}
// SAFETY: as above.
unsafe impl Sync for Crumbs {}

impl Crumbs {
    /// The slots' buffer, where the device has `VK_AMD_buffer_marker` and
    /// `level` is not off; `None` otherwise (said once at `Off`'s choice
    /// by the caller).
    pub fn new(core: &Core, level: Level) -> Option<Self> {
        if level == Level::Off || core.vk.buffer_marker().is_none() {
            return None;
        }
        let size = u64::from(SLOTS) * 8;
        let made = (|| -> Result<Self, windows_core::HRESULT> {
            let mut families = Vec::new();
            let info = core.buffer_info(size, false, &mut families);
            let device = core.vk.raw();
            // SAFETY: a live device and a valid description.
            let buffer =
                unsafe { device.create_buffer(&info, None) }.map_err(|r| core.failed(r))?;
            // SAFETY: a live buffer.
            let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
            let memory = match core.allocate(
                needs.size.max(size),
                Kind::Readback,
                needs.memory_type_bits,
                true,
            ) {
                Ok(m) => m,
                Err(e) => {
                    // SAFETY: just made, unused.
                    unsafe { device.destroy_buffer(buffer, None) };
                    return Err(e);
                }
            };
            // SAFETY: fresh memory of a type the buffer takes.
            if let Err(r) = unsafe { device.bind_buffer_memory(buffer, memory.raw, 0) } {
                // SAFETY: as above.
                unsafe {
                    device.destroy_buffer(buffer, None);
                    device.free_memory(memory.raw, None);
                }
                return Err(core.failed(r));
            }
            Ok(Self {
                level,
                buffer,
                memory,
                next: AtomicU32::new(0),
                trails: (0..SLOTS).map(|_| Mutex::new(None)).collect(),
            })
        })();
        match made {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = ?e, "d3d12 on vulkan: no breadcrumbs: their buffer was not made");
                None
            }
        }
    }

    /// Lets the buffer and its memory go (the device is idle).
    ///
    /// # Safety
    /// Nothing submitted may still write to it.
    pub unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: the caller's word; freeing unmaps.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory.raw, None);
        }
    }

    fn word(&self, slot: u32, which: u32) -> *mut u32 {
        // SAFETY: inside the mapping: `SLOTS` slots of two words.
        unsafe {
            self.memory
                .ptr
                .cast::<u32>()
                .add((slot * 2 + which) as usize)
        }
    }

    /// A slot for a recording about to begin, its numbers zeroed and its
    /// old trail let go.
    pub(crate) fn recorder(&self, hint: usize) -> Recorder {
        let slot = self.next.fetch_add(1, Ordering::Relaxed) % SLOTS;
        // The trail of the recording that had the slot goes (its states
        // with it) before the slot is used again.
        drop(
            self.trails[slot as usize]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take(),
        );
        for which in 0..2 {
            // SAFETY: the slot's words; the GPU wrote them last for a
            // recording long done (the ring's notes).
            unsafe { self.word(slot, which).write_volatile(0) };
        }
        Recorder {
            slot,
            level: self.level,
            marks: Vec::with_capacity(hint),
            texts: Vec::new(),
            args: Vec::new(),
            last: [(u32::MAX, u32::MAX); 2],
            hint,
            passed: 0,
        }
    }

    /// The closed recording's notes, kept with its slot.
    pub(crate) fn keep(&self, slot: u32, trail: Trail) {
        *self.trails[slot as usize]
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(trail));
    }

    /// What a report reads of `slot`: `started`, `done`.
    pub fn numbers(&self, slot: u32) -> (u32, u32) {
        // SAFETY: the slot's words, written by the GPU (coherent memory).
        unsafe {
            (
                self.word(slot, 0).read_volatile(),
                self.word(slot, 1).read_volatile(),
            )
        }
    }

    /// The lists that started and did not finish, each with the commands
    /// it had in flight (and the two before them, done), for a log line.
    /// `root` lets a report say what a root address is (a live buffer or
    /// none: [`crate::d3d12::query::addresses`]).
    pub fn report(&self, root: &dyn Fn(u64) -> String) -> String {
        let mut out = String::new();
        let mut unfinished = 0;
        for slot in 0..SLOTS {
            let Some(trail) = self.trails[slot as usize]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
            else {
                continue;
            };
            let (started, done) = self.numbers(slot);
            let count = trail.marks.len() as u32;
            if started == 0 || done >= count {
                continue;
            }
            unfinished += 1;
            if unfinished > 8 {
                continue;
            }
            out.push_str(&format!(
                "\n  list {} (slot {slot}): {count} commands, started up to #{started}, done up to #{done}",
                trail.list.as_deref().unwrap_or("unnamed"),
            ));
            let first = done.saturating_sub(2).max(1);
            let last = started.max(done + 1).min(count);
            for n in first..=last {
                let state = if n <= done {
                    "done"
                } else if n <= started {
                    "IN FLIGHT"
                } else {
                    "not begun"
                };
                out.push_str(&format!(
                    "\n    #{n} {state}: {}",
                    trail.describe(n - 1, root)
                ));
            }
        }
        if unfinished == 0 {
            out.push_str(
                "no list of ours was in flight (every one numbered had finished or not begun)",
            );
        } else if unfinished > 8 {
            out.push_str(&format!("\n  and {} more lists in flight", unfinished - 8));
        }
        out
    }
}

impl Recorder {
    /// Notes a command about to be recorded and records its markers;
    /// `args` gives the bind point's arguments (`(point, version,
    /// values, views heap start)`) where they are kept.
    pub(crate) fn mark(
        &mut self,
        crumbs: &Crumbs,
        marker: &ash::amd::buffer_marker::Device,
        command: vk::CommandBuffer,
        what: &'static str,
        pipeline: Option<u32>,
        args: Option<(usize, u32, &[Value], u64)>,
        outside: Option<&ash::Device>,
    ) {
        let n = self.marks.len() as u32 + 1;
        if self.level == Level::Serial
            && let Some(device) = outside
        {
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            // SAFETY: recording, outside a rendering instance (the
            // caller's word).
            unsafe {
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().memory_barriers(&barrier),
                )
            };
            self.passed(crumbs, marker, command);
        }
        let args = match args {
            Some((point, version, values, heap)) if self.level.arguments() => {
                let (at, seen) = self.last[point];
                if seen == version && at != u32::MAX {
                    at
                } else {
                    let at = self.args.len() as u32;
                    encode(&mut self.args, values, heap);
                    self.last[point] = (at, version);
                    at
                }
            }
            _ => u32::MAX,
        };
        self.marks.push(Mark {
            what,
            pipeline: pipeline.unwrap_or(u32::MAX),
            args,
            text: (self.texts.len() as u32).wrapping_sub(1),
        });
        let at = u64::from(self.slot) * 8;
        // SAFETY: recording; the buffer is the device's, the offset is
        // the slot's first 4-aligned word. Allowed inside and outside a
        // rendering instance.
        unsafe {
            marker.cmd_write_buffer_marker(
                command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                crumbs.buffer,
                at,
                n,
            )
        };
    }

    /// A barrier, or the end of the recording: `done` is the commands
    /// numbered so far once all work before is finished. Nothing where
    /// no command was numbered since the last.
    pub(crate) fn passed(
        &mut self,
        crumbs: &Crumbs,
        marker: &ash::amd::buffer_marker::Device,
        command: vk::CommandBuffer,
    ) {
        let n = self.marks.len() as u32;
        if n == self.passed {
            return;
        }
        self.passed = n;
        let at = u64::from(self.slot) * 8 + 4;
        // SAFETY: as in `mark`.
        unsafe {
            marker.cmd_write_buffer_marker(
                command,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                crumbs.buffer,
                at,
                n,
            )
        };
    }

    /// A marker or event text the layer set.
    pub(crate) fn text(&mut self, text: String) {
        self.texts.push(text);
    }
}

/// What `address` (a root view's) is: null, inside a live buffer of
/// ours (where, by its range), or inside none (a buffer let go, or never
/// an address of ours).
pub fn where_is(vk: &crate::Device, address: u64) -> String {
    if address == 0 {
        return "NULL".to_owned();
    }
    let holding = crate::d3d12::query::addresses::holding(vk, address);
    match holding.first() {
        Some(&(_, start, stop)) => format!("in a live buffer {start:#x}..{stop:#x}"),
        None => "IN NO LIVE BUFFER".to_owned(),
    }
}

/// What the host knows of a lost device: the fault report
/// (`VK_EXT_device_fault`) and the breadcrumbs, for `larp-gpu`'s report
/// of the removal. `None` for a device not of this crate.
pub fn loss_report(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> Option<String> {
    use windows_core::Interface;
    let ours = device
        .cast::<windows::Win32::Graphics::Direct3D12::ID3D12Device14>()
        .ok()?;
    let ours = ours
        .cast_object_ref::<crate::d3d12::device::Device>()
        .ok()?;
    let core = &ours.core;
    let crumbs = core.crumbs.as_ref().map_or_else(
        || "breadcrumbs off".to_owned(),
        |c| format!("breadcrumbs: {}", c.report(&|a| where_is(&core.vk, a))),
    );
    Some(format!("{}; {crumbs}", core.vk.fault_report()))
}

/// Root arguments as a snapshot: the view heap's start (two words), the
/// count of values, then each value: a tag (0 unset, 1 constants, 2 an
/// address, 3 a heap index) and its words (constants: their count, then
/// them).
pub fn encode(out: &mut Vec<u32>, values: &[Value], heap: u64) {
    out.extend([heap as u32, (heap >> 32) as u32, values.len() as u32]);
    for v in values {
        match v {
            Value::Unset => out.push(0),
            Value::Constants(c) => {
                out.extend([1, c.len() as u32]);
                out.extend_from_slice(c);
            }
            Value::Address(a) => out.extend([2, *a as u32, (*a >> 32) as u32]),
            Value::Index(i) => out.extend([3, *i]),
        }
    }
}

/// A snapshot of [`encode`] read back: the heap's start and the values.
pub fn decode(words: &[u32]) -> Option<(u64, Vec<Value>)> {
    let mut it = words.iter().copied();
    let heap = u64::from(it.next()?) | (u64::from(it.next()?) << 32);
    let n = it.next()?;
    let mut values = Vec::with_capacity(n as usize);
    for _ in 0..n {
        values.push(match it.next()? {
            0 => Value::Unset,
            1 => {
                let len = it.next()? as usize;
                Value::Constants(it.by_ref().take(len).collect())
            }
            2 => Value::Address(u64::from(it.next()?) | (u64::from(it.next()?) << 32)),
            3 => Value::Index(it.next()?),
            _ => return None,
        });
    }
    Some((heap, values))
}

impl Trail {
    /// The command at `i` (from 0) in words.
    pub fn describe(&self, i: u32, root: &dyn Fn(u64) -> String) -> String {
        let Some(m) = self.marks.get(i as usize) else {
            return "unknown".to_owned();
        };
        let mut s = m.what.to_owned();
        match self.pipelines.get(m.pipeline as usize) {
            Some(Some(name)) => s.push_str(&format!(", pipeline {name}")),
            Some(None) => s.push_str(", an unnamed pipeline"),
            None => s.push_str(", no pipeline set"),
        }
        if let Some(t) = self.texts.get(m.text as usize) {
            s.push_str(&format!(", after marker \"{t}\""));
        }
        if let Some((heap, values)) = self.args.get(m.args as usize..).and_then(decode) {
            s.push_str(&format!(", view heap at {heap:#x}, root arguments ["));
            for (k, v) in values.iter().enumerate() {
                if k > 0 {
                    s.push_str(", ");
                }
                match v {
                    Value::Unset => s.push_str(&format!("{k}: never set")),
                    Value::Constants(c) => s.push_str(&format!("{k}: constants {c:x?}")),
                    Value::Address(a) => s.push_str(&format!("{k}: address {a:#x} ({})", root(*a))),
                    Value::Index(x) => s.push_str(&format!("{k}: table at heap index {x}")),
                }
            }
            s.push(']');
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_arguments_read_back_as_they_were_kept() {
        let values = vec![
            Value::Unset,
            Value::Constants(vec![1, 2, 3]),
            Value::Address(0x1234_5678_9abc),
            Value::Index(77),
            Value::Address(0),
        ];
        let mut words = vec![9, 9];
        encode(&mut words, &values, 0xdead_0000_1000);
        assert_eq!(decode(&words[2..]), Some((0xdead_0000_1000, values)));
    }

    #[test]
    fn the_switch_reads_its_words() {
        assert_eq!(Level::parse("0"), Some(Level::Off));
        assert_eq!(Level::parse(" OFF "), Some(Level::Off));
        assert_eq!(Level::parse("1"), Some(Level::Commands));
        assert_eq!(Level::parse("args"), Some(Level::Arguments));
        assert_eq!(Level::parse("serial"), Some(Level::Serial));
        assert_eq!(Level::parse("sometimes"), None);
    }
}
