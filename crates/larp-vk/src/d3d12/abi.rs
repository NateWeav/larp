//! The methods that return a structure, as C++ calls them.
//!
//! On x64 Windows a C++ method that returns a structure (`GetDesc`,
//! `GetResourceAllocationInfo`) takes the address to write it to as a
//! hidden argument after `this`, and returns that address in RAX (MSVC's
//! ABI, which clang-cl follows). D3D12's methods do, and C++ that calls
//! them may read the structure through the address returned rather than
//! through the one it passed.
//!
//! The `windows` crate's tables for an `#[implement]` object have these
//! methods as `fn(this, result, ..)` returning nothing: the structure is
//! written and RAX is whatever was last in it. Every object here with
//! one of them is made by [`object!`] instead of `ComObject::new`: the
//! same object, with a table of its own in which each such method is
//! the `windows` crate's behind a trampoline that returns `result`.
//! [`METHODS`] is every such method of every interface an object here
//! implements; a test reads the `windows` crate's tables and fails on one
//! missing, and calls each through each interface every object answers
//! for, on this crate's device and on D3D12's.
//!
//! **The trampoline.** For each method, two functions, generic as the
//! `windows` crate's own are over the object and its interface's place
//! in it: `trampoline`, of the slot's own type (returning nothing), is a
//! naked function that is one `jmp` to `returning`, of the same
//! arguments returning `*mut T`, which calls the `windows` crate's
//! method (a constant: a direct call, which the compiler may inline) and
//! returns `result`. The `jmp` leaves the stack as the caller made it:
//! arguments on the stack, the shadow space, the alignment, and the
//! return address are `returning`'s as they would have been the
//! method's, and the trampoline is never on the stack, so it needs no
//! unwind information (at its one instruction the return address is at
//! RSP, which is how a function without any is unwound). Rust callers
//! call a function of the slot's type, which leaves RAX as the ABI lets
//! it; C++ callers get the address in RAX. The cost is one direct jump.
//! (`returning` put in the slot as it is would be called from Rust
//! through a function pointer of another return type, which Rust's rules
//! for calls through function pointers do not allow; the trampoline is
//! exactly the slot's type.)
//!
//! An unoptimised build of the `windows` crate's methods tends to leave
//! `result` in RAX by chance (its copy of the structure ends there); an
//! optimised one leaves the structure's last value or anything else.
//!
//! **The table.** `#[implement]`'s object is a `repr(C)` struct of an
//! identity table pointer, one table pointer per interface chain, the
//! object and its count, and `ComObject::new` boxes it with pointers to
//! the crate's constant tables. [`object!`] does the same with its own
//! `static` table: built at compile time, never written, one per type of
//! object, shared by every object of the type made on any thread. Every
//! interface of a chain (`ID3D12Device` .. `ID3D12Device14`) answers with
//! the one pointer to the table of its newest, so one table covers all of
//! them.
//!
//! **`QueryInterface`.** Every object here is made by [`object!`], which
//! also gives the object's identity a table of its own. D3D12's and
//! DXGI's objects answer none of `IInspectable`, `IAgileObject` and
//! `IMarshal`; an `#[implement]` object answers all three unless told
//! otherwise. `Agile = false` on each `#[implement]` takes the last two
//! away, and [`query_interface`], in the slot of every table of the
//! object, refuses `IInspectable`, which the `windows` crate answers with
//! the identity whatever it is told.

use core::ffi::c_void;

use windows::Win32::Foundation::{E_NOINTERFACE, LUID};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::Win32::Graphics::Dxgi::{
    IDXGISwapChain_Impl, IDXGISwapChain_Vtbl, IDXGISwapChain1_Impl, IDXGISwapChain1_Vtbl,
};

/// The trampolines of the methods named, a `patch` per interface that
/// puts them in its table, and [`METHODS`].
macro_rules! methods {
    ($(
        $module:ident: $interface:ident, $vtbl:ident, $impl:ident {
            $($method:ident($ret:ty $(, $arg:ident: $ty:ty)*);)+
        }
    )+) => {
        /// Every method of an interface an object here implements that
        /// returns a structure, as (interface, method): each returns the
        /// structure's address, on every object that has it.
        pub const METHODS: &[(&str, &str)] = &[
            $($((stringify!($interface), stringify!($method)),)+)+
        ];

        $(
            #[doc = concat!("`", stringify!($interface), "`'s methods that return a structure.")]
            pub(crate) mod $module {
                use super::*;

                $(
                    #[allow(non_snake_case)]
                    pub(crate) mod $method {
                        use super::*;

                        /// The method, returning `result`: reached only
                        /// by [`trampoline`]'s jump, with its caller's
                        /// arguments and return address.
                        unsafe extern "system" fn returning<Identity: $impl, const OFFSET: isize>(
                            this: *mut c_void,
                            result: *mut $ret,
                            $($arg: $ty,)*
                        ) -> *mut $ret {
                            let method = const { $vtbl::new::<Identity, OFFSET>().$method };
                            // SAFETY: the arguments the caller passed the
                            // method, passed on.
                            unsafe { method(this, result, $($arg,)*) };
                            result
                        }

                        /// The slot: [`returning`], with the slot's type.
                        #[unsafe(naked)]
                        pub(crate) unsafe extern "system" fn trampoline<Identity: $impl, const OFFSET: isize>(
                            _this: *mut c_void,
                            _result: *mut $ret,
                            $($arg: $ty,)*
                        ) {
                            core::arch::naked_asm!("jmp {}", sym returning::<Identity, OFFSET>)
                        }
                    }
                )+

                #[doc = concat!("Puts the trampolines in a `", stringify!($interface), "` table of `Identity` at `OFFSET`.")]
                pub(crate) const fn patch<Identity: $impl, const OFFSET: isize>(table: &mut $vtbl) {
                    $(table.$method = $method::trampoline::<Identity, OFFSET>;)+
                }
            }
        )+
    };
}

methods! {
    device: ID3D12Device, ID3D12Device_Vtbl, ID3D12Device_Impl {
        GetResourceAllocationInfo(
            D3D12_RESOURCE_ALLOCATION_INFO,
            visible: u32,
            count: u32,
            descs: *const D3D12_RESOURCE_DESC
        );
        GetCustomHeapProperties(D3D12_HEAP_PROPERTIES, node: u32, kind: D3D12_HEAP_TYPE);
        GetAdapterLuid(LUID);
    }
    device4: ID3D12Device4, ID3D12Device4_Vtbl, ID3D12Device4_Impl {
        GetResourceAllocationInfo1(
            D3D12_RESOURCE_ALLOCATION_INFO,
            visible: u32,
            count: u32,
            descs: *const D3D12_RESOURCE_DESC,
            infos: *mut D3D12_RESOURCE_ALLOCATION_INFO1
        );
    }
    device8: ID3D12Device8, ID3D12Device8_Vtbl, ID3D12Device8_Impl {
        GetResourceAllocationInfo2(
            D3D12_RESOURCE_ALLOCATION_INFO,
            visible: u32,
            count: u32,
            descs: *const D3D12_RESOURCE_DESC1,
            infos: *mut D3D12_RESOURCE_ALLOCATION_INFO1
        );
    }
    device12: ID3D12Device12, ID3D12Device12_Vtbl, ID3D12Device12_Impl {
        GetResourceAllocationInfo3(
            D3D12_RESOURCE_ALLOCATION_INFO,
            visible: u32,
            count: u32,
            descs: *const D3D12_RESOURCE_DESC1,
            castable_counts: *const u32,
            castable: *const *const DXGI_FORMAT,
            infos: *mut D3D12_RESOURCE_ALLOCATION_INFO1
        );
    }
    queue: ID3D12CommandQueue, ID3D12CommandQueue_Vtbl, ID3D12CommandQueue_Impl {
        GetDesc(D3D12_COMMAND_QUEUE_DESC);
    }
    heap: ID3D12Heap, ID3D12Heap_Vtbl, ID3D12Heap_Impl {
        GetDesc(D3D12_HEAP_DESC);
    }
    resource: ID3D12Resource, ID3D12Resource_Vtbl, ID3D12Resource_Impl {
        GetDesc(D3D12_RESOURCE_DESC);
    }
    resource2: ID3D12Resource2, ID3D12Resource2_Vtbl, ID3D12Resource2_Impl {
        GetDesc1(D3D12_RESOURCE_DESC1);
    }
    descriptor_heap: ID3D12DescriptorHeap, ID3D12DescriptorHeap_Vtbl, ID3D12DescriptorHeap_Impl {
        GetDesc(D3D12_DESCRIPTOR_HEAP_DESC);
        GetCPUDescriptorHandleForHeapStart(D3D12_CPU_DESCRIPTOR_HANDLE);
        GetGPUDescriptorHandleForHeapStart(D3D12_GPU_DESCRIPTOR_HANDLE);
    }
}

/// The slots of the methods whose one argument after `this` is an
/// out-pointer to an interface, which the `windows` crate's method writes
/// only where it succeeds: each nulls the out-pointer first, then is the
/// `windows` crate's, so a failure leaves it null as D3D12's and DXGI's
/// do (the `out_pointers` and `swapchain` tests). A `patch` per interface
/// puts them in its table, as [`methods!`]'s do.
macro_rules! nulled {
    ($(
        $module:ident: $vtbl:ident, $impl:ident { $($method:ident),+ $(,)? }
    )+) => {
        $(
            #[doc = concat!("`", stringify!($vtbl), "`'s methods that null their out-pointer first.")]
            pub(crate) mod $module {
                use super::*;

                $(
                    #[allow(non_snake_case)]
                    unsafe extern "system" fn $method<Identity: $impl, const OFFSET: isize>(
                        this: *mut c_void,
                        out: *mut *mut c_void,
                    ) -> windows_core::HRESULT {
                        let method = const { $vtbl::new::<Identity, OFFSET>().$method };
                        crate::d3d12::object::clear(out);
                        // SAFETY: the caller's call, passed on.
                        unsafe { method(this, out) }
                    }
                )+

                #[doc = concat!("Puts the methods in a `", stringify!($vtbl), "` of `Identity` at `OFFSET`.")]
                pub(crate) const fn patch<Identity: $impl, const OFFSET: isize>(table: &mut $vtbl) {
                    $(table.$method = $method::<Identity, OFFSET>;)+
                }
            }
        )+
    };
}

nulled! {
    pso_out: ID3D12PipelineState_Vtbl, ID3D12PipelineState_Impl { GetCachedBlob }
    swapchain_out: IDXGISwapChain_Vtbl, IDXGISwapChain_Impl { GetContainingOutput }
}

/// `IDXGISwapChain1::GetRestrictToOutput`'s slot. The `windows` crate's
/// method cannot hand out a null output with `S_OK`, which is DXGI's
/// answer for a swap chain restricted to none (the `swapchain` test), so
/// the method answers `DXGI_ERROR_NOT_FOUND` for none and the slot gives
/// that as DXGI does; any other answer is the method's, the out-pointer
/// nulled first.
pub(crate) mod swapchain1_out {
    use super::*;

    unsafe extern "system" fn restrict_to_output<
        Identity: IDXGISwapChain1_Impl,
        const OFFSET: isize,
    >(
        this: *mut c_void,
        out: *mut *mut c_void,
    ) -> windows_core::HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_INVALIDARG;
        }
        let method = const { IDXGISwapChain1_Vtbl::new::<Identity, OFFSET>().GetRestrictToOutput };
        // SAFETY: not null, and takes a pointer as the caller passed it;
        // the caller's call, passed on.
        let hr = unsafe {
            *out = core::ptr::null_mut();
            method(this, out)
        };
        if hr == windows::Win32::Graphics::Dxgi::DXGI_ERROR_NOT_FOUND {
            return windows_core::HRESULT(0);
        }
        hr
    }

    /// Puts the slot in an `IDXGISwapChain1_Vtbl` of `Identity` at `OFFSET`.
    pub(crate) const fn patch<Identity: IDXGISwapChain1_Impl, const OFFSET: isize>(
        table: &mut IDXGISwapChain1_Vtbl,
    ) {
        table.GetRestrictToOutput = restrict_to_output::<Identity, OFFSET>;
    }
}

/// `QueryInterface` as D3D12 answers it, in the slot of each table of an
/// object [`object!`] makes (`OFFSET`, the table's place in the object, as
/// the `windows` crate's own): `IInspectable` refused, the rest asked of
/// the object as the `windows` crate's slot asks it.
pub(crate) unsafe extern "system" fn query_interface<
    Identity: windows_core::IUnknownImpl,
    const OFFSET: isize,
>(
    this: *mut c_void,
    iid: *const windows_core::GUID,
    out: *mut *mut c_void,
) -> windows_core::HRESULT {
    use windows_core::Interface;
    // SAFETY: `this` is the table pointer at `OFFSET` of a live object of
    // `Identity`'s, as the `windows` crate's slot takes it; `iid` and
    // `out` are read and written only where not null.
    unsafe {
        if !iid.is_null() && *iid == windows_core::IInspectable::IID {
            if !out.is_null() {
                *out = core::ptr::null_mut();
            }
            return E_NOINTERFACE;
        }
        let this = (this as *mut *mut c_void).offset(OFFSET) as *mut Identity;
        (*this).QueryInterface(iid, out)
    }
}

/// The `IUnknown` table at the start of an interface's table, which every
/// `windows` crate table is (`repr(C)`, its base first, down to
/// `IUnknown_Vtbl`).
pub(crate) const fn unknown<Vtbl>(table: &mut Vtbl) -> &mut windows_core::IUnknown_Vtbl {
    // SAFETY: as said: an interface table begins with its base's table,
    // and the first of all is `IUnknown`'s.
    unsafe { &mut *(table as *mut Vtbl).cast::<windows_core::IUnknown_Vtbl>() }
}

/// Makes `$ty` (an `#[implement(.., Agile = false)]` struct of the module
/// invoking this, whose one chain is the field `$field` of `$vtbl`) into
/// a COM object by `into_com`, as `ComObject::new` does but with `static`
/// tables: the `windows` crate's, with [`query_interface`] in the slot of
/// each and the trampolines of each interface named (a module of
/// [`self`]) put in the chain's, the `base__` path given from the
/// newest's. Invoked in the module of `$ty`, to which the items
/// `#[implement]` makes are private.
macro_rules! object {
    (
        $ty:ident, $impl:ident, $field:ident: $vtbl:ident {
            $($module:ident $(. $base:ident)*),* $(,)?
        }
    ) => {
        impl $ty {
            /// This object as a COM object that answers `QueryInterface`
            /// as D3D12 does and whose methods that return a structure
            /// return its address ([`crate::d3d12::abi`]).
            pub(crate) fn into_com(self) -> windows_core::ComObject<Self> {
                static IDENTITY: windows_core::IInspectable_Vtbl = {
                    let mut table = $impl::VTABLE_IDENTITY;
                    table.base.QueryInterface = $crate::d3d12::abi::query_interface::<$impl, 0>;
                    table
                };
                // The offset `#[implement]` gives its first chain, which
                // its `QueryInterface` answers with.
                static TABLE: $vtbl = {
                    let mut table = $vtbl::new::<$impl, -1>();
                    $($crate::d3d12::abi::$module::patch::<$impl, -1>(&mut table $(.$base)*);)*
                    $crate::d3d12::abi::unknown(&mut table).QueryInterface =
                        $crate::d3d12::abi::query_interface::<$impl, -1>;
                    table
                };
                let mut outer = self.into_outer();
                outer.identity = &IDENTITY;
                outer.$field = &TABLE;
                let raw = Box::into_raw(Box::new(outer));
                // SAFETY: what `ComObjectInner::into_object` makes: the
                // outer object boxed, its count the one reference given.
                unsafe { windows_core::ComObject::from_raw(std::ptr::NonNull::new_unchecked(raw)) }
            }
        }
    };
}

pub(crate) use object;
