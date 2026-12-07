//! D3D12's descriptions read into Vulkan's: formats, fixed-function
//! state, root signatures, footprints. Functions of their arguments
//! alone, tested without a card.
//!
//! The outputs are owned plain values, independent of the COM objects
//! ([`crate::d3d12`]) and the pipeline engine ([`crate::pipeline`]) that
//! call them, and hashable where they go into a pipeline's key. Where D3D12
//! says something a table cannot carry into Vulkan, the function's doc
//! comment says what is left to the caller.
//!
//! * [`format`](mod@format): every `DXGI_FORMAT`, its Vulkan format, block, family,
//!   aspects and how a shader reads it.
//! * [`state`]: blend, rasterizer, depth-stencil, topology, input layout,
//!   samplers, viewports and barriers.
//! * [`root`]: the serialized root signature parsed.
//! * [`layout`]: a root signature laid out as `larp-bind` says.
//! * [`footprint`]: `GetCopyableFootprints` and
//!   `GetResourceAllocationInfo` as arithmetic.

pub mod footprint;
pub mod format;
pub mod layout;
pub mod root;
pub mod state;

/// An `f32` compared and hashed by its bits, so a description holding
/// floats can be a key. `-0.0` and `0.0` are two keys, as are two NaNs of
/// different bits: a key that splits what could be one costs a pipeline,
/// one that merges two different states would be wrong.
#[derive(Clone, Copy, Debug, Default)]
pub struct F32(pub f32);

impl PartialEq for F32 {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for F32 {}

impl std::hash::Hash for F32 {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl From<f32> for F32 {
    fn from(value: f32) -> Self {
        F32(value)
    }
}

/// A value shown by `Debug` as its raw number: `ash` is built without its
/// `debug` feature here, so its enums and flags have no `Debug` of their
/// own. Implemented for the `vk` types the outputs hold and for arrays,
/// vectors and options of them.
pub trait Raw {
    type Shown: std::fmt::Debug;
    fn raw(&self) -> Self::Shown;
}

macro_rules! raw_enums {
    ($($t:ty),* $(,)?) => {$(
        impl Raw for $t {
            type Shown = i32;
            fn raw(&self) -> i32 {
                self.as_raw()
            }
        }
    )*};
}
macro_rules! raw_flags {
    ($($t:ty),* $(,)?) => {$(
        impl Raw for $t {
            type Shown = RawFlags;
            fn raw(&self) -> RawFlags {
                RawFlags(u64::from(self.as_raw()))
            }
        }
    )*};
}
raw_enums!(
    ash::vk::Format,
    ash::vk::ComponentSwizzle,
    ash::vk::IndexType,
    ash::vk::CompareOp,
    ash::vk::StencilOp,
    ash::vk::BlendFactor,
    ash::vk::BlendOp,
    ash::vk::LogicOp,
    ash::vk::PolygonMode,
    ash::vk::FrontFace,
    ash::vk::PrimitiveTopology,
    ash::vk::VertexInputRate,
    ash::vk::Filter,
    ash::vk::SamplerMipmapMode,
    ash::vk::SamplerAddressMode,
    ash::vk::SamplerReductionMode,
    ash::vk::BorderColor,
    ash::vk::ImageLayout,
    ash::vk::ConservativeRasterizationModeEXT,
    ash::vk::LineRasterizationModeKHR,
);
raw_flags!(
    ash::vk::ImageAspectFlags,
    ash::vk::ImageCreateFlags,
    ash::vk::ColorComponentFlags,
    ash::vk::CullModeFlags,
    ash::vk::PipelineStageFlags2,
    ash::vk::AccessFlags2,
);

/// Flags shown in hexadecimal.
pub struct RawFlags(pub u64);

impl std::fmt::Debug for RawFlags {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#x}", self.0)
    }
}

impl<T: Raw, const N: usize> Raw for [T; N] {
    type Shown = Vec<T::Shown>;
    fn raw(&self) -> Self::Shown {
        self.iter().map(Raw::raw).collect()
    }
}

impl<T: Raw> Raw for Vec<T> {
    type Shown = Vec<T::Shown>;
    fn raw(&self) -> Self::Shown {
        self.iter().map(Raw::raw).collect()
    }
}

impl<A: Raw, B: Raw> Raw for (A, B) {
    type Shown = (A::Shown, B::Shown);
    fn raw(&self) -> Self::Shown {
        (self.0.raw(), self.1.raw())
    }
}

impl<T: Raw> Raw for Option<T> {
    type Shown = Option<T::Shown>;
    fn raw(&self) -> Self::Shown {
        self.as_ref().map(Raw::raw)
    }
}

/// `Debug` for a struct, its `vk` fields (after `;`) shown by [`Raw`].
macro_rules! debug_struct {
    ($ty:ident { $($field:ident),* ; $($vk:ident),* $(,)? }) => {
        impl std::fmt::Debug for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                #[allow(unused_imports)]
                use $crate::convert::Raw as _;
                f.debug_struct(stringify!($ty))
                    $(.field(stringify!($field), &self.$field))*
                    $(.field(stringify!($vk), &self.$vk.raw()))*
                    .finish()
            }
        }
    };
}
pub(crate) use debug_struct;
