//! What every object here shares: `ID3D12Object` (a name and private
//! data), `ID3D12DeviceChild`, the answer of a method not written yet, and
//! Vulkan's results as `HRESULT`s.

// These take D3D12's arguments as D3D12 passes them: raw pointers the COM
// caller vouches for, as the `windows` crate's `*_Impl` methods, whose
// bodies they are, take them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;

use ash::vk;
use windows::Win32::Foundation::{
    E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, S_FALSE,
};
use windows::Win32::Graphics::Direct3D::WKPDID_D3DDebugObjectNameW;
use windows::Win32::Graphics::Dxgi::{
    DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_MORE_DATA, DXGI_ERROR_NOT_FOUND, DXGI_ERROR_UNSUPPORTED,
};
use windows_core::{GUID, HRESULT, IUnknown, Interface, PCWSTR, Ref};

/// One entry of an object's private data.
enum Private {
    Data(Vec<u8>),
    /// Held (one reference) until it is replaced, removed or the object is
    /// destroyed.
    Interface(IUnknown),
}

/// `ID3D12Object`'s state: the private data, the name among it (`SetName`
/// is `SetPrivateData` of `WKPDID_D3DDebugObjectNameW`, as on D3D12).
///
/// An interface kept as private data is released when the object is
/// destroyed, which for an object with Vulkan objects of its own is after
/// they are ([`crate::d3d12::core`], the deferred-destruction rule): the
/// object's `Drop` takes it out with [`Base::take`] and lets it go last.
/// `larp-gpu` attaches an object whose release says the resource is gone,
/// and counts on the memory being given back by then.
#[derive(Default)]
pub struct Base {
    private: Mutex<Vec<(GUID, Private)>>,
    /// The Vulkan objects that are this object (as `VkObjectType` and
    /// handle), which its name is given to ([`Base::show_as`]).
    vulkan: Mutex<Vec<(vk::ObjectType, u64)>>,
    /// A texture's image, whose views take the name too
    /// ([`crate::d3d12::texture::Image::rename`]).
    image: std::sync::OnceLock<std::sync::Arc<crate::d3d12::texture::Image>>,
}

/// What [`Base::take`] gives: the private data, released on drop.
pub struct Taken(#[allow(dead_code)] Vec<(GUID, Private)>);

// SAFETY: D3D12 objects are free-threaded, and the private data of one is
// released on whichever thread destroys it; an interface given as private
// data is the giver's to make safe to release there (`larp-gpu`'s are
// plain reference counts).
unsafe impl Send for Taken {}

impl Base {
    /// The object's private data, to be released where its owner says.
    pub fn take(&self) -> Taken {
        Taken(std::mem::take(&mut *self.lock()))
    }

    /// The object's name, where it has one.
    pub fn name(&self) -> Option<String> {
        let private = self.lock();
        private.iter().find_map(|(key, entry)| match entry {
            Private::Data(bytes) if *key == WKPDID_D3DDebugObjectNameW => {
                let wide: Vec<u16> = bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .take_while(|&c| c != 0)
                    .collect();
                Some(String::from_utf16_lossy(&wide))
            }
            _ => None,
        })
    }

    /// Notes that `handle` (of `kind`) is this object on Vulkan: its name
    /// goes to it, now and at each `SetName`
    /// ([`crate::Device::set_name`]).
    pub fn show_as(&self, device: &crate::Device, kind: vk::ObjectType, handle: u64) {
        self.vulkan
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((kind, handle));
        if let Some(name) = self.name() {
            device.set_name(kind, handle, &name);
        }
    }

    /// Notes that the object is a texture of `image`: its views are named
    /// with it.
    pub fn show_views_of(
        &self,
        device: &crate::Device,
        image: &std::sync::Arc<crate::d3d12::texture::Image>,
    ) {
        if self.image.set(image.clone()).is_ok()
            && let Some(name) = self.name()
        {
            image.rename(device, &name);
        }
    }

    /// Gives the object's name to the Vulkan objects it is (and a
    /// texture's to its views).
    pub fn name_vulkan(&self, device: &crate::Device) {
        let name = self.name().unwrap_or_default();
        for &(kind, handle) in self.vulkan.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            device.set_name(kind, handle, &name);
        }
        if let Some(image) = self.image.get() {
            image.rename(device, &name);
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<(GUID, Private)>> {
        self.private.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Puts `entry` under `key`, or removes what is there for `None`; what
    /// it replaces is released after the lock is let go (a release may
    /// call back into the object).
    fn put(&self, key: GUID, entry: Option<Private>) {
        let old = {
            let mut private = self.lock();
            let at = private.iter().position(|(k, _)| *k == key);
            match (at, entry) {
                (Some(i), Some(entry)) => Some(std::mem::replace(&mut private[i].1, entry)),
                (Some(i), None) => Some(private.remove(i).1),
                (None, Some(entry)) => {
                    private.push((key, entry));
                    None
                }
                (None, None) => None,
            }
        };
        drop(old);
    }

    /// `ID3D12Object::GetPrivateData`: the size alone where `data` is null,
    /// `DXGI_ERROR_MORE_DATA` (and the size) where `size` is too small, an
    /// interface as its pointer with a reference of the caller's.
    pub fn get_private_data(
        &self,
        guid: *const GUID,
        size: *mut u32,
        data: *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        if guid.is_null() || size.is_null() {
            return Err(E_INVALIDARG.into());
        }
        // SAFETY: the caller passes a key and a place for the size.
        let (key, room) = unsafe { (*guid, *size) };
        let private = self.lock();
        let Some((_, entry)) = private.iter().find(|(k, _)| *k == key) else {
            // SAFETY: as above.
            unsafe { *size = 0 };
            return Err(DXGI_ERROR_NOT_FOUND.into());
        };
        let bytes: &[u8] = match entry {
            Private::Data(bytes) => bytes,
            Private::Interface(_) => &[0; size_of::<usize>()],
        };
        let need = bytes.len() as u32;
        // SAFETY: as above.
        unsafe { *size = need };
        if data.is_null() {
            return Ok(());
        }
        if room < need {
            return Err(DXGI_ERROR_MORE_DATA.into());
        }
        match entry {
            // SAFETY: the caller's buffer holds `room >= need` bytes.
            Private::Data(bytes) => unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast(), bytes.len())
            },
            // SAFETY: as above; the pointer given out holds a reference.
            Private::Interface(unknown) => unsafe {
                *data.cast::<*mut core::ffi::c_void>() = unknown.clone().into_raw()
            },
        }
        Ok(())
    }

    /// `ID3D12Object::SetPrivateData`: a null `data` or a size of 0 removes
    /// the entry.
    pub fn set_private_data(
        &self,
        guid: *const GUID,
        size: u32,
        data: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        if guid.is_null() {
            return Err(E_INVALIDARG.into());
        }
        // SAFETY: the caller passes a key, and `size` bytes where `data` is
        // not null.
        let key = unsafe { *guid };
        let entry = (!data.is_null() && size != 0).then(|| {
            // SAFETY: as above.
            Private::Data(unsafe { std::slice::from_raw_parts(data.cast(), size as usize) }.into())
        });
        self.put(key, entry);
        Ok(())
    }

    /// `ID3D12Object::SetPrivateDataInterface`: a null interface removes
    /// the entry.
    pub fn set_private_data_interface(
        &self,
        guid: *const GUID,
        data: Ref<IUnknown>,
    ) -> windows_core::Result<()> {
        if guid.is_null() {
            return Err(E_INVALIDARG.into());
        }
        // SAFETY: the caller passes a key.
        let key = unsafe { *guid };
        self.put(key, data.cloned().map(Private::Interface));
        Ok(())
    }

    /// `ID3D12Object::SetName`: the name with its terminating null, as
    /// `WKPDID_D3DDebugObjectNameW` private data.
    pub fn set_name(&self, name: &PCWSTR) -> windows_core::Result<()> {
        if name.is_null() {
            self.put(WKPDID_D3DDebugObjectNameW, None);
            return Ok(());
        }
        // SAFETY: the caller passes a null-terminated string.
        let wide = unsafe { name.as_wide() };
        let bytes = wide
            .iter()
            .chain(&[0])
            .flat_map(|c| c.to_le_bytes())
            .collect();
        self.put(WKPDID_D3DDebugObjectNameW, Some(Private::Data(bytes)));
        Ok(())
    }
}

/// Implements `ID3D12Object` and `ID3D12DeviceChild` on the outer type
/// `#[implement]` made (`Fence_Impl` of `Fence`), whose struct has
/// `base: Base` and `device: ComObject<Device>`. `GetDevice` hands out the
/// device the object was made by, which the object holds.
macro_rules! device_child {
    ($outer:ty) => {
        impl windows::Win32::Graphics::Direct3D12::ID3D12Object_Impl for $outer {
            fn GetPrivateData(
                &self,
                guid: *const windows_core::GUID,
                size: *mut u32,
                data: *mut core::ffi::c_void,
            ) -> windows_core::Result<()> {
                self.base.get_private_data(guid, size, data)
            }
            fn SetPrivateData(
                &self,
                guid: *const windows_core::GUID,
                size: u32,
                data: *const core::ffi::c_void,
            ) -> windows_core::Result<()> {
                self.base.set_private_data(guid, size, data)
            }
            fn SetPrivateDataInterface(
                &self,
                guid: *const windows_core::GUID,
                data: windows_core::Ref<windows_core::IUnknown>,
            ) -> windows_core::Result<()> {
                self.base.set_private_data_interface(guid, data)
            }
            fn SetName(&self, name: &windows_core::PCWSTR) -> windows_core::Result<()> {
                self.base.set_name(name)?;
                self.base.name_vulkan(&self.device.core.vk);
                Ok(())
            }
        }
        impl windows::Win32::Graphics::Direct3D12::ID3D12DeviceChild_Impl for $outer {
            fn GetDevice(
                &self,
                riid: *const windows_core::GUID,
                out: *mut *mut core::ffi::c_void,
            ) -> windows_core::Result<()> {
                let device: windows::Win32::Graphics::Direct3D12::ID3D12Device14 =
                    self.device.to_interface();
                $crate::d3d12::object::hand_out(&device, riid, out)
            }
        }
    };
}

pub(crate) use device_child;

/// What a method that is not written yet answers ([`stub!`]): `E_NOTIMPL`
/// where it returns a result, nothing where it returns nothing, and the
/// zero value where it returns a value.
pub trait Stub {
    fn stub() -> Self;
}

impl<T> Stub for windows_core::Result<T> {
    fn stub() -> Self {
        Err(E_NOTIMPL.into())
    }
}

/// [`Stub`] as the zero value, for the types methods return by value.
macro_rules! stub_default {
    ($($ty:ty),* $(,)?) => {
        $(impl Stub for $ty {
            fn stub() -> Self {
                Default::default()
            }
        })*
    };
}

use windows::Win32::Graphics::Direct3D12 as d3d12;
stub_default!(
    (),
    u32,
    u64,
    d3d12::D3D12_RESOURCE_ALLOCATION_INFO,
    d3d12::D3D12_HEAP_PROPERTIES,
    d3d12::D3D12_DRIVER_MATCHING_IDENTIFIER_STATUS,
    d3d12::D3D12_COMMAND_LIST_TYPE,
    d3d12::D3D12_FENCE_FLAGS,
    d3d12::D3D12_HEAP_DESC,
    d3d12::D3D12_RESOURCE_DESC,
    d3d12::D3D12_RESOURCE_DESC1,
    d3d12::D3D12_COMMAND_QUEUE_DESC,
    windows::Win32::Foundation::LUID,
);

/// The body of a method not written yet: says so once, by name, at
/// warning level, and answers as [`Stub`] does. A later part replaces the
/// call with the method.
macro_rules! stub {
    ($name:literal) => {{
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(method = $name, "d3d12 on vulkan: not implemented yet"));
        $crate::d3d12::object::Stub::stub()
    }};
}

pub(crate) use stub;

/// A Vulkan result as D3D12 says it: memory exhausted (host or device) is
/// `E_OUTOFMEMORY`, as D3D12 says of either; a lost device is
/// `DXGI_ERROR_DEVICE_REMOVED`; what the driver does not offer is
/// `DXGI_ERROR_UNSUPPORTED`; the rest `E_FAIL`. Successes other than
/// `VK_SUCCESS` (a wait that timed out) are `S_FALSE`.
pub fn hresult(r: vk::Result) -> HRESULT {
    match r {
        vk::Result::SUCCESS => windows::Win32::Foundation::S_OK,
        vk::Result::ERROR_OUT_OF_HOST_MEMORY
        | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
        | vk::Result::ERROR_OUT_OF_POOL_MEMORY
        | vk::Result::ERROR_TOO_MANY_OBJECTS => E_OUTOFMEMORY,
        vk::Result::ERROR_DEVICE_LOST => DXGI_ERROR_DEVICE_REMOVED,
        vk::Result::ERROR_FEATURE_NOT_PRESENT
        | vk::Result::ERROR_EXTENSION_NOT_PRESENT
        | vk::Result::ERROR_LAYER_NOT_PRESENT
        | vk::Result::ERROR_FORMAT_NOT_SUPPORTED => DXGI_ERROR_UNSUPPORTED,
        vk::Result::ERROR_INVALID_EXTERNAL_HANDLE => E_INVALIDARG,
        r if r.as_raw() > 0 => S_FALSE,
        _ => E_FAIL,
    }
}

/// [`hresult`] as an error.
pub fn vk_error(r: vk::Result) -> windows_core::Error {
    hresult(r).into()
}

/// Hands `object` out as the interface `riid` names into `out`, as every
/// `Create*` method does: `S_FALSE` (and nothing made) for a null `out`,
/// as D3D12 answers a call that only checks its arguments;
/// `E_NOINTERFACE` where the object is no such interface.
pub fn hand_out<I: Interface>(
    object: &I,
    riid: *const GUID,
    out: *mut *mut core::ffi::c_void,
) -> windows_core::Result<()> {
    if riid.is_null() {
        return Err(E_POINTER.into());
    }
    if out.is_null() {
        return Err(S_FALSE.into());
    }
    // SAFETY: `riid` names an interface and `out` takes a pointer, as the
    // caller of the `Create*` method passed them.
    unsafe {
        *out = std::ptr::null_mut();
        object.query(riid, out).ok()
    }
}

/// `riid` and `out` checked as [`hand_out`] would, before anything is made:
/// `Err(S_FALSE)` for a null `out`.
pub fn check_out(riid: *const GUID, out: *mut *mut core::ffi::c_void) -> windows_core::Result<()> {
    if riid.is_null() {
        return Err(E_POINTER.into());
    }
    if out.is_null() {
        return Err(S_FALSE.into());
    }
    Ok(())
}

/// [`check_out`], then `out` nulled: what D3D12 does at the start of most
/// of its `Create*` methods, which leave it null when they fail (the
/// `out_pointers` test). Those that leave it as it was
/// (`CreateCommandQueue`, `CreateCommandAllocator`, `CreateCommandList1`,
/// `CreateFence`, `CreateQueryHeap`, `CreateCommandSignature`) call
/// [`check_out`].
pub fn out_nulled(riid: *const GUID, out: *mut *mut core::ffi::c_void) -> windows_core::Result<()> {
    check_out(riid, out)?;
    // SAFETY: `out` is not null ([`check_out`]) and takes a pointer.
    unsafe { *out = std::ptr::null_mut() };
    Ok(())
}

/// `out` nulled where it is not null: what a method of D3D12's or DXGI's
/// that fails leaves in it (the `out_pointers` test). `out` is null or
/// takes a pointer, as the caller of the COM method passed it (the
/// contract of [`hand_out`]'s `out`).
pub fn clear<T>(out: *mut *mut T) {
    if !out.is_null() {
        // SAFETY: not null, and takes a pointer, as said.
        unsafe { *out = std::ptr::null_mut() };
    }
}

/// The value behind `p`, `E_INVALIDARG` where it is null.
///
/// # Safety
/// `p` is null or points to a live `T`.
pub unsafe fn arg<'a, T>(p: *const T) -> windows_core::Result<&'a T> {
    // SAFETY: as the caller promises.
    unsafe { p.as_ref() }.ok_or_else(|| E_INVALIDARG.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vulkan_result_says_what_d3d12_would() {
        assert_eq!(hresult(vk::Result::SUCCESS).0, 0);
        assert_eq!(
            hresult(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            E_OUTOFMEMORY
        );
        assert_eq!(hresult(vk::Result::ERROR_OUT_OF_HOST_MEMORY), E_OUTOFMEMORY);
        assert_eq!(
            hresult(vk::Result::ERROR_DEVICE_LOST),
            DXGI_ERROR_DEVICE_REMOVED
        );
        assert_eq!(
            hresult(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
            DXGI_ERROR_UNSUPPORTED
        );
        assert_eq!(hresult(vk::Result::TIMEOUT), S_FALSE);
        assert_eq!(hresult(vk::Result::ERROR_UNKNOWN), E_FAIL);
    }

    #[test]
    fn a_stub_answers_not_implemented_or_nothing() {
        let r: windows_core::Result<u64> = stub!("test::Result");
        assert_eq!(r.unwrap_err().code(), E_NOTIMPL);
        let n: u32 = stub!("test::Value");
        assert_eq!(n, 0);
        let () = stub!("test::Void");
    }

    #[test]
    fn private_data_is_replaced_removed_and_read_with_its_size() {
        let base = Base::default();
        let key = GUID::from_u128(0x1234);
        let bytes = [1u8, 2, 3, 4, 5];
        base.set_private_data(&key, 5, bytes.as_ptr().cast())
            .unwrap();
        let mut size = 0u32;
        base.get_private_data(&key, &mut size, std::ptr::null_mut())
            .unwrap();
        assert_eq!(size, 5);
        let mut small = [0u8; 2];
        size = 2;
        let e = base
            .get_private_data(&key, &mut size, small.as_mut_ptr().cast())
            .unwrap_err();
        assert_eq!((e.code(), size), (DXGI_ERROR_MORE_DATA, 5));
        let mut out = [0u8; 8];
        size = 8;
        base.get_private_data(&key, &mut size, out.as_mut_ptr().cast())
            .unwrap();
        assert_eq!(&out[..5], &bytes);
        base.set_private_data(&key, 0, std::ptr::null()).unwrap();
        let e = base
            .get_private_data(&key, &mut size, out.as_mut_ptr().cast())
            .unwrap_err();
        assert_eq!((e.code(), size), (DXGI_ERROR_NOT_FOUND, 0));
    }

    #[test]
    fn the_name_is_kept_as_its_private_data() {
        let base = Base::default();
        let wide: Vec<u16> = "list 7".encode_utf16().chain([0]).collect();
        base.set_name(&PCWSTR(wide.as_ptr())).unwrap();
        assert_eq!(base.name().as_deref(), Some("list 7"));
        let mut size = 0;
        base.get_private_data(&WKPDID_D3DDebugObjectNameW, &mut size, std::ptr::null_mut())
            .unwrap();
        assert_eq!(size as usize, wide.len() * 2);
    }
}
