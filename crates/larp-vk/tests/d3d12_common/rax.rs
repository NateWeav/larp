//! Methods that return a structure, called as C++ calls them: through
//! the object's table with the structure's address as a hidden argument
//! after `this`, the structure then read through the address the call
//! returns in RAX (`larp_vk::d3d12::abi`).

// Not every suite that includes the harness calls through RAX.
#![allow(unused_macros, unused_imports)]

/// Calls `$interface::$method` (returning `$ret`, of arguments `$arg` of
/// types `$ty` after the hidden one) on `$object` through the table of
/// each interface of `$through` it answers `QueryInterface` for, as C++
/// compiled by MSVC or clang-cl calls it, and reads the structure through
/// the address the call returns. Panics where that address is not the
/// one passed, or the structure read there is not what the `windows`
/// crate's wrapper `$wrapper` (`$o` the object) gives. Returns the names
/// of the interfaces it was called through.
macro_rules! through_rax {
    (
        $object:expr, $interface:ident :: $method:ident -> $ret:ty,
        ($($arg:expr => $ty:ty),* $(,)?), [$($through:ident),+ $(,)?],
        |$o:ident| $wrapper:expr
    ) => {{
        use windows_core::Interface as _;
        let object: &$interface = &$object;
        let $o = object;
        // SAFETY: a live object; the arguments are the test's, valid.
        let want = format!("{:?}", unsafe { $wrapper });
        type Slot = unsafe extern "system" fn(
            *mut core::ffi::c_void,
            *mut $ret
            $(, $ty)*
        ) -> *mut $ret;
        // The method called through the table `raw` points to, its
        // structure read through the address it returns.
        #[allow(unused_mut)]
        let mut call = |raw: *mut core::ffi::c_void, name: &str| -> $ret {
            // SAFETY: a COM interface pointer points to its table, of
            // which `$interface`'s is the start (the interface called
            // through is `$interface` or derives from it); the slot's
            // function is called with its own arguments, as a C++ caller
            // calls it.
            unsafe {
                let table = &**(raw as *const *const <$interface as windows_core::Interface>::Vtable);
                let slot: Slot = std::mem::transmute(table.$method);
                let mut out = std::mem::MaybeUninit::<$ret>::uninit();
                std::ptr::write_bytes(out.as_mut_ptr(), 0xCD, 1);
                let at = out.as_mut_ptr();
                let back = slot(raw, at $(, $arg)*);
                assert_eq!(
                    back,
                    at,
                    "{}::{} through {name} returns {back:p}, not the address of its result {at:p}",
                    stringify!($interface),
                    stringify!($method),
                );
                std::ptr::read(back)
            }
        };
        let mut through: Vec<&'static str> = Vec::new();
        $(
            if let Ok(i) = object.cast::<$through>() {
                let back = call(i.as_raw(), stringify!($through));
                assert_eq!(
                    format!("{back:?}"),
                    want,
                    "{}::{} through {}: what it wrote is not what the wrapper gives",
                    stringify!($interface),
                    stringify!($method),
                    stringify!($through),
                );
                through.push(stringify!($through));
            }
        )+
        through
    }};
}

pub(crate) use through_rax;
