//! Memory a list writes while it records and the GPU reads when it runs:
//! the blocks of root arguments too large for the push constants
//! ([`larp_bind::Block::indirect`]).
//!
//! It belongs to the allocator, not the list, for the reason the command
//! buffer does ([`crate::d3d12::list`]): a list may be reset onto another
//! allocator while what it recorded has not run, or not even been
//! submitted, and D3D12 keeps a recording's commands until its allocator
//! is reset. So each allocator's pool has a [`Transient`] of chunks it
//! carves blocks from; `ID3D12CommandAllocator::Reset` (the title's word
//! that nothing recorded on it runs any more) starts them over, and the
//! chunks are given back when the pool is ([`crate::d3d12::core`]'s
//! deferred-destruction rule).
//!
//! A chunk is a buffer by address in memory the CPU writes and the card
//! reads: the card's own memory where the CPU maps all of it, else host
//! memory, which the card reads over the bus (a block is read once per
//! invocation that loads it, and is small).

use ash::vk;
use windows_core::HRESULT;

use crate::d3d12::core::Core;
use crate::d3d12::memory::{Kind, Memory};

/// The bytes of a chunk; a larger request gets a chunk of its own size.
const CHUNK: u64 = 64 << 10;

/// What a block's address is aligned to: more than any load of a block
/// asks (its `Aligned` operands are at most 16), so the emitter may read
/// it in any width.
pub const ALIGN: u64 = 64;

struct Chunk {
    buffer: vk::Buffer,
    memory: Memory,
    address: u64,
}

/// An allocator's chunks: the one being carved and those filled since the
/// last reset.
#[derive(Default)]
pub struct Transient {
    chunks: Vec<Chunk>,
    /// The chunk being carved and the next free byte in it.
    current: usize,
    used: u64,
}

impl Transient {
    /// `bytes` of the allocator's memory, aligned to [`ALIGN`]: where the
    /// CPU writes them, and the card's address of them. Valid until the
    /// allocator is reset.
    pub fn take(&mut self, core: &Core, bytes: u64) -> Result<(*mut u8, u64), HRESULT> {
        self.take_in(core, bytes)
            .map(|(ptr, address, ..)| (ptr, address))
    }

    /// [`Transient::take`], with the buffer the bytes lie in and their
    /// offset there, for commands that take a buffer rather than an address.
    pub fn take_in(
        &mut self,
        core: &Core,
        bytes: u64,
    ) -> Result<(*mut u8, u64, vk::Buffer, u64), HRESULT> {
        let bytes = bytes.max(1);
        loop {
            if let Some(c) = self.chunks.get(self.current) {
                let at = self.used.next_multiple_of(ALIGN);
                if at + bytes <= c.memory.size {
                    self.used = at + bytes;
                    // SAFETY: `at + bytes` lies within the mapped chunk.
                    let ptr = unsafe { c.memory.ptr.add(at as usize) };
                    return Ok((ptr, c.address + at, c.buffer, at));
                }
                if self.current + 1 < self.chunks.len() {
                    self.current += 1;
                    self.used = 0;
                    continue;
                }
            }
            let chunk = Self::chunk(core, bytes.max(CHUNK))?;
            self.chunks.push(chunk);
            self.current = self.chunks.len() - 1;
            self.used = 0;
        }
    }

    /// Starts the chunks over: what was carved from them has run.
    pub fn reset(&mut self) {
        // The chunks are kept: a list recorded once is usually recorded
        // again with as many blocks.
        self.current = 0;
        self.used = 0;
    }

    fn chunk(core: &Core, size: u64) -> Result<Chunk, HRESULT> {
        let device = core.vk.raw();
        let mut families = Vec::new();
        let info = core.buffer_info(size, false, &mut families);
        // SAFETY: a live device and a valid description.
        let buffer = unsafe { device.create_buffer(&info, None) }.map_err(|r| core.failed(r))?;
        // SAFETY: the buffer was just made.
        let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let kind = if core
            .memory
            .choose(Kind::CardMapped, needs.memory_type_bits)
            .is_some()
        {
            Kind::CardMapped
        } else {
            Kind::Upload
        };
        let memory = match core.allocate(needs.size, kind, needs.memory_type_bits, false) {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: made above, bound to nothing, used by nothing.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        // SAFETY: the memory is of a type the buffer takes, large enough,
        // and bound to nothing else.
        let bound = unsafe { device.bind_buffer_memory(buffer, memory.raw, 0) };
        if let Err(r) = bound {
            // SAFETY: as above.
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory.raw, None);
            }
            return Err(core.failed(r));
        }
        let address = {
            let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            // SAFETY: a buffer made for addresses, bound to memory
            // allocated with `DEVICE_ADDRESS` (`Core::allocate`).
            unsafe { device.get_buffer_device_address(&info) }
        };
        Ok(Chunk {
            buffer,
            memory: Memory { size, ..memory },
            address,
        })
    }

    /// Gives the chunks back once nothing submitted may read them.
    pub fn release(&mut self, core: &Core) {
        for c in self.chunks.drain(..) {
            let buffer = c.buffer;
            core.retire(move |device| {
                // SAFETY: no submitted work reads it any more.
                unsafe { device.destroy_buffer(buffer, None) };
            });
            core.free(c.memory, ());
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn blocks_are_aligned_for_any_load() {
        assert!(super::ALIGN.is_power_of_two() && super::ALIGN >= 16);
        assert_eq!(super::CHUNK % super::ALIGN, 0);
    }
}
