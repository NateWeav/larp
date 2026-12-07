//! A cell for a command list's recording state: entered by the thread
//! that owns it without any locked instruction, by any other thread
//! after it takes the ownership over.
//!
//! **Why not a mutex.** D3D12 says a command list is used by one thread at
//! a time ("command lists are not free-threaded": *Design philosophy of
//! command queues and command lists*), so a list's lock is never
//! contended by a well-behaved title; yet a mutex costs a draw far more
//! than its few nanoseconds alone. A lock is a locked read-modify-write,
//! a full fence on x86, and it follows the driver's last command, which
//! wrote packets into write-combined command memory: the fence drains the
//! write-combining buffers. Measured on the draw path (release, one
//! `vkCmdDraw` between two locks), one uncontended lock and unlock cost
//! about 95 ns where the same pair alone costs 4 ns, and the driver's
//! draw itself about 30. So the owner's way in here is a plain load and
//! two plain stores.
//!
//! **What it relies on.** Each thread has a token, the address of a
//! thread-local, distinct among live threads. The cell keeps the token of
//! its owner and a `busy` flag that whoever is inside sets. The owner
//! enters by setting `busy` and then reading the owner again: still
//! itself, it is in. Another thread takes the ownership over under the
//! [`Exclusive::slow`] mutex: it stores its token, makes every processor
//! drain its store buffer (`FlushProcessWriteBuffers`, an asymmetric
//! fence), and then reads `busy`, waiting while it is set. The fence
//! orders the old owner's store of `busy` and its load of the owner as if
//! it had a full fence between them: either its `busy` is seen by the
//! newcomer, which waits for it to leave, or it sees the newcomer's token
//! and backs off to the slow way. Leaving stores `busy` false with
//! release, and every way in reads it with acquire, so what one thread
//! wrote is seen by the next. A token reused by a thread made after the
//! owner ended is harmless: the dead owner is in no call.
//!
//! **A caller that breaks D3D12's rule** (two threads calling one list at
//! once) is serialised, not raced: the second waits until the first
//! leaves, then owns the list; every change of owner costs a fence on all
//! processors (microseconds), and one taken while the owner was inside is
//! warned of once per list. Entering again from inside (a call from code
//! the cell runs) is a bug of this crate and panics rather than hand out
//! two mutable references.

use std::cell::UnsafeCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering, compiler_fence};

/// The calling thread's token: the address of a thread-local, distinct
/// among live threads and never 0.
fn token() -> usize {
    thread_local!(static TOKEN: u8 = const { 0 });
    TOKEN.with(|t| std::ptr::from_ref(t) as usize)
}

/// A value one thread at a time uses, cheap for a thread using it again.
pub struct Exclusive<T> {
    owner: AtomicUsize,
    busy: AtomicBool,
    /// Serialises changes of owner.
    slow: Mutex<()>,
    /// A change of owner found the owner inside: said once.
    warned: AtomicBool,
    value: UnsafeCell<T>,
}

// SAFETY: the value is reached only through a `Guard`, and at most one
// guard exists at a time (the module's argument), so the cell hands out
// `&mut T` to one thread at a time, as a mutex does: `T: Send` suffices.
unsafe impl<T: Send> Sync for Exclusive<T> {}

impl<T> Exclusive<T> {
    pub fn new(value: T) -> Self {
        Self {
            owner: AtomicUsize::new(0),
            busy: AtomicBool::new(false),
            slow: Mutex::new(()),
            warned: AtomicBool::new(false),
            value: UnsafeCell::new(value),
        }
    }

    /// The value, alone: the owner's way in is free of locked
    /// instructions; another thread takes the ownership over first.
    ///
    /// # Panics
    /// Where the calling thread is inside already.
    #[inline]
    pub fn lock(&self) -> Guard<'_, T> {
        let me = token();
        if self.owner.load(Ordering::Relaxed) == me {
            // Acquire: a thread that ended while owning had a token equal
            // to ours; its last release of `busy` is seen with what it
            // wrote.
            assert!(
                !self.busy.load(Ordering::Acquire),
                "a command list's state entered from inside itself"
            );
            self.busy.store(true, Ordering::Relaxed);
            // The store before the load, in the compiled code; the
            // processor's reordering of the two is what the newcomer's
            // fence covers.
            compiler_fence(Ordering::SeqCst);
            if self.owner.load(Ordering::Relaxed) == me {
                return Guard { cell: self };
            }
            self.busy.store(false, Ordering::Release);
        }
        self.lock_slow(me)
    }

    #[cold]
    fn lock_slow(&self, me: usize) -> Guard<'_, T> {
        let _serial = self.slow.lock().unwrap_or_else(|e| e.into_inner());
        self.owner.swap(me, Ordering::SeqCst);
        // SAFETY: a plain call with no arguments.
        unsafe { windows::Win32::System::Threading::FlushProcessWriteBuffers() };
        let mut waited = false;
        while self.busy.load(Ordering::Acquire) {
            waited = true;
            std::thread::yield_now();
        }
        if waited && !self.warned.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "d3d12 on vulkan: a command list was called from two threads at once; \
                 the calls are serialised (D3D12 allows one thread at a time)"
            );
        }
        self.busy.store(true, Ordering::Relaxed);
        Guard { cell: self }
    }

    /// The value, through the cell's unique borrow.
    pub fn get_mut(&mut self) -> &mut T {
        self.value.get_mut()
    }
}

/// The value while one thread uses it.
pub struct Guard<'a, T> {
    cell: &'a Exclusive<T>,
}

impl<T> std::ops::Deref for Guard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: this guard is the only one ([`Exclusive`]'s argument):
        // no `&mut T` exists but through it.
        unsafe { &*self.cell.value.get() }
    }
}

impl<T> std::ops::DerefMut for Guard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: as above, and borrowed mutably through the guard.
        unsafe { &mut *self.cell.value.get() }
    }
}

impl<T> Drop for Guard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.cell.busy.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn threads_that_break_the_one_thread_rule_are_serialised_not_raced() {
        let cell = Arc::new(Exclusive::new((0u64, 0u64)));
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let cell = cell.clone();
                std::thread::spawn(move || {
                    for _ in 0..20_000 {
                        let mut g = cell.lock();
                        // Two fields moved apart and back: a racing
                        // thread would see them differ.
                        g.0 += 1;
                        let seen = g.0;
                        std::hint::black_box(&mut *g);
                        assert_eq!(seen, g.0);
                        g.1 += 1;
                        assert_eq!(g.0, g.1);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let g = cell.lock();
        assert_eq!(*g, (80_000, 80_000));
    }

    #[test]
    fn a_list_handed_from_thread_to_thread_keeps_what_each_wrote() {
        let cell = Arc::new(Exclusive::new(Vec::new()));
        for i in 0..8 {
            let cell = cell.clone();
            std::thread::spawn(move || cell.lock().push(i))
                .join()
                .unwrap();
        }
        assert_eq!(*cell.lock(), (0..8).collect::<Vec<_>>());
    }

    #[test]
    #[should_panic(expected = "from inside itself")]
    fn entering_from_inside_panics_rather_than_alias() {
        let cell = Exclusive::new(0);
        let _a = cell.lock();
        let _b = cell.lock();
    }
}
