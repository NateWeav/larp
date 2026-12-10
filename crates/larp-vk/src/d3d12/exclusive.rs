//! A cell for a command list's recording state: entered by the thread
//! that owns it without any locked instruction, by any other thread
//! under a mutex after it takes the ownership away.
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
//! draw itself about 30. So the owner's way in here is plain loads and
//! stores.
//!
//! **What it relies on.** Each thread has a slot of its own, an atomic
//! word written by that thread alone and never freed (leaked, one per
//! thread that ever enters a cell: a slot outlives its thread, so reading
//! it is always sound). The cell names its owner by the owner's slot.
//! The owner enters by writing the cell's address into its own slot and
//! then reading the owner again: still itself, it is in; it leaves by
//! writing 0, with release. Any other thread enters under
//! [`Exclusive::slow`], held for its whole call: it takes the ownership
//! away (the owner word to null), makes every processor drain its store
//! buffer (`FlushProcessWriteBuffers`, an asymmetric fence), and waits
//! while the old owner's slot names this cell, reading it with acquire.
//! The fence orders the owner's store to its slot and its load of the
//! owner as if it had a full fence between them: either its store is seen
//! by the newcomer, which waits for it to leave, or it sees the owner
//! gone and backs off to the slow way (writing 0 to its own slot, which
//! no one else writes). Leaving the slow way, a thread makes itself the
//! owner, so its next call is the fast way; what it wrote is seen by the
//! next thread through the mutex.
//!
//! **Giving up.** A thread done with the value for now ([`Guard::give_up`]:
//! a list closed) leaves it owned by no one, and the next thread in, of
//! whichever, takes it the slow way with no fence: titles reset a list on
//! whichever worker records next, and a fence on every processor at each
//! of those cost microseconds a `Reset` and interrupted every core.
//!
//! **A caller that breaks D3D12's rule** (two threads calling one list at
//! once) is serialised, not raced: the second waits until the first
//! leaves; every change of owner costs a fence on all processors
//! (microseconds), and one taken while the owner was inside is warned of
//! once per cell. Entering again from inside (a call from code the cell
//! runs) is a bug of this crate and panics rather than hand out two
//! mutable references.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering, compiler_fence};
use std::sync::{Mutex, MutexGuard};

/// The calling thread's slot: the address of the cell it is inside the
/// fast way, else 0. Written by its thread alone; leaked, so it outlives
/// the thread.
fn slot() -> &'static AtomicUsize {
    thread_local!(static SLOT: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0))));
    SLOT.with(|s| *s)
}

/// A value one thread at a time uses, cheap for a thread using it again.
pub struct Exclusive<T> {
    /// The owner's slot; null for none.
    owner: AtomicPtr<AtomicUsize>,
    /// Held by a thread inside the slow way, for its whole call.
    slow: Mutex<()>,
    /// The slot of the thread inside the slow way, to catch it entering
    /// again (the mutex would deadlock); 0 for none.
    slow_holder: AtomicUsize,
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
            owner: AtomicPtr::new(std::ptr::null_mut()),
            slow: Mutex::new(()),
            slow_holder: AtomicUsize::new(0),
            warned: AtomicBool::new(false),
            value: UnsafeCell::new(value),
        }
    }

    fn id(&self) -> usize {
        std::ptr::from_ref(self) as usize
    }

    /// The value, alone: the owner's way in is free of locked
    /// instructions; another thread takes the ownership away first.
    ///
    /// # Panics
    /// Where the calling thread is inside already.
    #[inline]
    pub fn lock(&self) -> Guard<'_, T> {
        let me = slot();
        let mine = std::ptr::from_ref(me).cast_mut();
        let id = self.id();
        let inside = me.load(Ordering::Relaxed);
        assert!(
            inside != id,
            "a command list's state entered from inside itself"
        );
        if inside == 0 && self.owner.load(Ordering::Relaxed) == mine {
            me.store(id, Ordering::Relaxed);
            // The store before the load, in the compiled code; the
            // processor's reordering of the two is what the newcomer's
            // fence covers.
            compiler_fence(Ordering::SeqCst);
            if self.owner.load(Ordering::Relaxed) == mine {
                return Guard {
                    cell: self,
                    fast: Some(me),
                    _serial: None,
                };
            }
            me.store(0, Ordering::Release);
        }
        self.lock_slow(me)
    }

    #[cold]
    fn lock_slow(&self, me: &'static AtomicUsize) -> Guard<'_, T> {
        let mine = std::ptr::from_ref(me) as usize;
        assert!(
            self.slow_holder.load(Ordering::Relaxed) != mine,
            "a command list's state entered from inside itself"
        );
        let serial = self.slow.lock().unwrap_or_else(|e| e.into_inner());
        self.slow_holder.store(mine, Ordering::Relaxed);
        let old = self.owner.swap(std::ptr::null_mut(), Ordering::SeqCst);
        if !old.is_null() && old.cast_const() != std::ptr::from_ref(me) {
            // SAFETY: a plain call with no arguments.
            unsafe { windows::Win32::System::Threading::FlushProcessWriteBuffers() };
            #[cfg(test)]
            {
                tests::TAKEN.fetch_add(1, Ordering::Relaxed);
                tests::TAKEN_BY.with(|t| t.set(t.get().map(|n| n + 1)));
            }
            // SAFETY: every owner is a slot of `slot`, leaked: alive for
            // the rest of the process.
            let old = unsafe { &*old };
            let id = self.id();
            let mut waited = false;
            while old.load(Ordering::Acquire) == id {
                waited = true;
                std::thread::yield_now();
            }
            if waited && !self.warned.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "d3d12 on vulkan: a command list was called from two threads at once; \
                     the calls are serialised (D3D12 allows one thread at a time)"
                );
            }
        }
        Guard {
            cell: self,
            fast: None,
            _serial: Some(serial),
        }
    }

    /// The value, through the cell's unique borrow.
    pub fn get_mut(&mut self) -> &mut T {
        self.value.get_mut()
    }
}

/// The value while one thread uses it.
pub struct Guard<'a, T> {
    cell: &'a Exclusive<T>,
    /// The fast way: the slot to clear on leaving.
    fast: Option<&'static AtomicUsize>,
    /// The slow way: the mutex held.
    _serial: Option<MutexGuard<'a, ()>>,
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

impl<'a, T> Guard<'a, T> {
    /// Leaves the cell owned by no thread: the next thread to enter, this
    /// one or another, takes the slow way without the fence. For a value
    /// done with on this thread for now (a list closed: D3D12 titles reset
    /// a list on whichever thread records next).
    ///
    /// Sound without the fence: the owner word is nulled after this
    /// thread's slot is cleared (release), so a newcomer that reads null
    /// (acquire) sees everything this thread did inside and this thread
    /// gone; and no thread can come in the fast way afterwards, as that
    /// needs the owner word to name it, and only the slow way sets it.
    pub fn give_up(self) {
        let this = std::mem::ManuallyDrop::new(self);
        let me = slot();
        match this.fast {
            Some(me) => {
                me.store(0, Ordering::Release);
                let mine = std::ptr::from_ref(me).cast_mut();
                // Only this thread's own word is replaced: no one else can
                // have set another (they would have taken the slow way,
                // which waits for the mutex no one holds here, and set
                // it only on leaving, after taking it away from this one
                // with the fence).
                let _ = this.cell.owner.compare_exchange(
                    mine,
                    std::ptr::null_mut(),
                    Ordering::Release,
                    Ordering::Relaxed,
                );
            }
            None => {
                // The slow way took the ownership away on entering (the
                // word is null): it stays so; the mutex is released.
                let _ = me;
                this.cell.slow_holder.store(0, Ordering::Release);
            }
        }
        // SAFETY: `this` is not dropped; its mutex guard (if any) is
        // dropped here once, releasing the mutex after the stores above.
        drop(unsafe { std::ptr::read(&this._serial) });
    }
}

impl<T> Drop for Guard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        match self.fast {
            Some(me) => me.store(0, Ordering::Release),
            None => {
                // The slow way: this thread owns the cell from now on
                // (where it is not inside another the fast way, whose
                // slot it would need), the mutex released after.
                let me = slot();
                self.cell.slow_holder.store(0, Ordering::Relaxed);
                if me.load(Ordering::Relaxed) == 0 {
                    self.cell
                        .owner
                        .store(std::ptr::from_ref(me).cast_mut(), Ordering::Release);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// Ownerships taken from another thread, by every cell.
    pub(super) static TAKEN: AtomicUsize = AtomicUsize::new(0);

    thread_local! {
        /// Ownerships the thread took from another, where a test counts
        /// them on it (`Some`).
        pub(super) static TAKEN_BY: std::cell::Cell<Option<usize>> =
            const { std::cell::Cell::new(None) };
    }

    #[test]
    fn threads_that_break_the_one_thread_rule_are_serialised_not_raced() {
        const THREADS: usize = 4;
        const ROUNDS: usize = 200;
        const CALLS: u64 = 500;
        let cell = Arc::new(Exclusive::new((0u64, 0u64)));
        let start = Arc::new(std::sync::Barrier::new(THREADS));
        let threads: Vec<_> = (0..THREADS)
            .map(|_| {
                let (cell, start) = (cell.clone(), start.clone());
                std::thread::spawn(move || {
                    for _ in 0..ROUNDS {
                        // Every thread at once, each round.
                        start.wait();
                        for _ in 0..CALLS {
                            let mut g = cell.lock();
                            // Two fields moved apart and back: a racing
                            // thread would see them differ.
                            g.0 += 1;
                            std::hint::black_box(&mut *g);
                            let seen = g.0;
                            std::hint::spin_loop();
                            assert_eq!(seen, g.0);
                            g.1 += 1;
                            assert_eq!(g.0, g.1);
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let n = (THREADS * ROUNDS) as u64 * CALLS;
        assert_eq!(*cell.lock(), (n, n));
        let taken = TAKEN.load(Ordering::Relaxed);
        eprintln!("ownership taken over {taken} times");
        assert!(taken >= ROUNDS, "the threads met: {taken}");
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

    /// A list closed on one thread (given up) and reset on another: the
    /// other takes it with no fence on every processor, sees what the
    /// first wrote, and owns it from then on (the fast way). Taken
    /// without giving up, the fence is made.
    #[test]
    fn a_cell_given_up_is_taken_by_another_thread_without_the_fence() {
        let taken = || {
            TAKEN_BY
                .with(|t| t.get())
                .expect("counted on this test's threads")
        };
        let cell = Arc::new(Exclusive::new(Vec::new()));
        for i in 0..8 {
            let cell = cell.clone();
            let fenced = std::thread::spawn(move || {
                TAKEN_BY.with(|t| t.set(Some(0)));
                // As a recording: reset (enter), commands (the fast way
                // once owned), close (given up).
                cell.lock().push(i);
                let fast = cell.lock().fast.is_some();
                let mut g = cell.lock();
                g.push(i);
                g.give_up();
                (taken(), fast)
            })
            .join()
            .unwrap();
            assert_eq!(fenced, (0, true), "thread {i}: fences, fast way after");
        }
        let want: Vec<i32> = (0..8).flat_map(|i| [i, i]).collect();
        assert_eq!(*cell.lock(), want);
        // Not given up: the next thread takes it with the fence.
        let c = cell.clone();
        let fenced = std::thread::spawn(move || {
            TAKEN_BY.with(|t| t.set(Some(0)));
            c.lock().push(8);
            taken()
        })
        .join()
        .unwrap();
        assert_eq!(fenced, 1);
    }

    #[test]
    fn a_thread_inside_one_cell_enters_another() {
        let (a, b) = (Exclusive::new(1), Exclusive::new(2));
        for _ in 0..3 {
            let ga = a.lock();
            let gb = b.lock();
            assert_eq!(*ga + *gb, 3);
        }
    }

    #[test]
    #[should_panic(expected = "from inside itself")]
    fn entering_from_inside_panics_rather_than_alias() {
        let cell = Exclusive::new(0);
        // Once the slow way: the owner from then on, the fast way.
        drop(cell.lock());
        let _a = cell.lock();
        assert!(_a.fast.is_some());
        let _b = cell.lock();
    }

    #[test]
    #[should_panic(expected = "from inside itself")]
    fn entering_from_inside_the_slow_way_panics_too() {
        let cell = Exclusive::new(0);
        // The first call is the slow way (no owner yet).
        let _a = cell.lock();
        let _b = cell.lock();
    }
}
