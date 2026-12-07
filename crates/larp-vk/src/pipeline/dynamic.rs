//! Setting every dynamic state a pipeline declares.
//!
//! A draw with a pipeline that declares a state dynamic and a command
//! buffer that never set it is undefined behaviour. The states come from
//! two places: what D3D12 sets on the command list (viewports, blend
//! factor, stencil reference, topology, vertex buffers: [`DrawValues`]),
//! and what D3D12 has in the pipeline and Vulkan lets be dynamic here
//! (cull mode, depth test, blending: read from the pipeline's own
//! description). [`record`] sets each state the pipeline declares from the
//! one place it comes from, and nothing else.

use ash::vk;

use super::desc::{Geometry, GraphicsDesc, LineMode};

/// A vertex buffer bound at a slot: D3D12's `D3D12_VERTEX_BUFFER_VIEW`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexBuffer {
    pub buffer: vk::Buffer,
    pub offset: u64,
    /// The bytes bound (D3D12's `SizeInBytes`), or `vk::WHOLE_SIZE`
    /// (VUID-vkCmdBindVertexBuffers2-pSizes-03358 bounds the other sizes
    /// only). A null `buffer` is D3D12's null vertex buffer, which reads
    /// zeros: bound as null with `nullDescriptor`
    /// (VUID-vkCmdBindVertexBuffers2-pBuffers-04111, -04112), and left
    /// unbound without it.
    pub size: u64,
    pub stride: u64,
}

/// What a command list sets, read at the draw.
#[derive(Clone, Copy)]
pub struct DrawValues<'a> {
    pub viewports: &'a [vk::Viewport],
    pub scissors: &'a [vk::Rect2D],
    pub blend_constants: [f32; 4],
    /// Front and back.
    pub stencil_reference: [u32; 2],
    pub depth_bounds: [f32; 2],
    /// The draw's topology, of the pipeline's primitive class.
    pub topology: vk::PrimitiveTopology,
    /// A strip cut at the index of all ones (D3D12's `IBStripCutValue`
    /// with a strip topology).
    pub primitive_restart: bool,
    /// Bound from binding 0 on. Each one's stride is the stride the input
    /// layout reads it with.
    pub vertex_buffers: &'a [VertexBuffer],
}

impl Default for DrawValues<'_> {
    fn default() -> Self {
        Self {
            viewports: &[],
            scissors: &[],
            blend_constants: [0.0; 4],
            stencil_reference: [0; 2],
            depth_bounds: [0.0, 1.0],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            primitive_restart: false,
            vertex_buffers: &[],
        }
    }
}

/// The device functions [`record`] calls beyond Vulkan 1.3's.
pub struct Functions<'a> {
    pub device: &'a ash::Device,
    pub eds3: Option<&'a ash::ext::extended_dynamic_state3::Device>,
    pub vertex_input: Option<&'a ash::ext::vertex_input_dynamic_state::Device>,
    /// Whether the device is made with `depthBounds`: without it a depth
    /// bounds test is set off.
    pub depth_bounds: bool,
    /// `wideLines`: D3D12's multisampled lines are 1.4 pixels wide
    /// (VUID-vkCmdSetLineWidth-lineWidth-00788 keeps them at 1 without).
    pub wide_lines: bool,
    /// The viewports and scissors a draw may set: the device's most with
    /// `multiViewport`, else 1 (VUID-vkCmdSetViewportWithCount-viewportCount-03395).
    pub viewports: u32,
    /// `nullDescriptor`: null vertex buffers are bound as null.
    pub null_descriptor: bool,
}

/// Sets on `cmd` every state in `states` (a pipeline's, of `desc`), from
/// `desc` or `draw`; binds the vertex buffers where the pipeline reads
/// any. After the pipeline is bound and before a draw.
///
/// # Safety
/// `cmd` is recording on the device of `f`, and every extension function
/// a state in `states` needs is in `f` (the engine's are).
pub unsafe fn record(
    f: &Functions<'_>,
    cmd: vk::CommandBuffer,
    desc: &GraphicsDesc,
    states: &[vk::DynamicState],
    draw: &DrawValues<'_>,
) {
    use vk::DynamicState as S;
    let d = f.device;
    let r = &desc.raster;
    let ds = &desc.depth_stencil;
    let colors = desc.targets.colors.len();
    for &state in states {
        // SAFETY: the caller's word for `cmd` and the functions; every
        // slice lives across its call.
        unsafe {
            match state {
                S::VIEWPORT_WITH_COUNT => {
                    d.cmd_set_viewport_with_count(cmd, first(draw.viewports, f.viewports))
                }
                S::SCISSOR_WITH_COUNT => {
                    d.cmd_set_scissor_with_count(cmd, first(draw.scissors, f.viewports))
                }
                S::LINE_WIDTH => d.cmd_set_line_width(
                    cmd,
                    match r.line {
                        Some(LineMode::Quadrilateral { wide: true }) if f.wide_lines => 1.4,
                        _ => 1.0,
                    },
                ),
                S::DEPTH_BIAS => d.cmd_set_depth_bias(
                    cmd,
                    r.depth_bias.constant,
                    r.depth_bias.clamp,
                    r.depth_bias.slope,
                ),
                S::DEPTH_BIAS_ENABLE => d.cmd_set_depth_bias_enable(cmd, r.depth_bias.enabled()),
                S::CULL_MODE => d.cmd_set_cull_mode(cmd, r.cull),
                S::FRONT_FACE => d.cmd_set_front_face(cmd, r.front_face),
                S::RASTERIZER_DISCARD_ENABLE => d.cmd_set_rasterizer_discard_enable(cmd, false),
                S::DEPTH_CLAMP_ENABLE_EXT => {
                    if let Some(e) = f.eds3 {
                        e.cmd_set_depth_clamp_enable(cmd, !r.depth_clip);
                    }
                }
                S::CONSERVATIVE_RASTERIZATION_MODE_EXT => {
                    if let Some(e) = f.eds3 {
                        e.cmd_set_conservative_rasterization_mode(
                            cmd,
                            if r.conservative {
                                vk::ConservativeRasterizationModeEXT::OVERESTIMATE
                            } else {
                                vk::ConservativeRasterizationModeEXT::DISABLED
                            },
                        );
                    }
                }
                S::DEPTH_TEST_ENABLE => d.cmd_set_depth_test_enable(cmd, ds.depth_test),
                S::DEPTH_WRITE_ENABLE => d.cmd_set_depth_write_enable(cmd, ds.depth_write),
                S::DEPTH_COMPARE_OP => d.cmd_set_depth_compare_op(cmd, ds.depth_compare),
                S::DEPTH_BOUNDS_TEST_ENABLE => {
                    d.cmd_set_depth_bounds_test_enable(cmd, ds.depth_bounds_test && f.depth_bounds)
                }
                S::DEPTH_BOUNDS => {
                    d.cmd_set_depth_bounds(cmd, draw.depth_bounds[0], draw.depth_bounds[1])
                }
                S::STENCIL_TEST_ENABLE => d.cmd_set_stencil_test_enable(cmd, ds.stencil_test),
                S::STENCIL_OP => {
                    for (face, s) in [
                        (vk::StencilFaceFlags::FRONT, ds.front),
                        (vk::StencilFaceFlags::BACK, ds.back),
                    ] {
                        d.cmd_set_stencil_op(cmd, face, s.fail, s.pass, s.depth_fail, s.compare);
                    }
                }
                S::STENCIL_COMPARE_MASK => {
                    d.cmd_set_stencil_compare_mask(
                        cmd,
                        vk::StencilFaceFlags::FRONT,
                        ds.front.read_mask,
                    );
                    d.cmd_set_stencil_compare_mask(
                        cmd,
                        vk::StencilFaceFlags::BACK,
                        ds.back.read_mask,
                    );
                }
                S::STENCIL_WRITE_MASK => {
                    d.cmd_set_stencil_write_mask(
                        cmd,
                        vk::StencilFaceFlags::FRONT,
                        ds.front.write_mask,
                    );
                    d.cmd_set_stencil_write_mask(
                        cmd,
                        vk::StencilFaceFlags::BACK,
                        ds.back.write_mask,
                    );
                }
                S::STENCIL_REFERENCE => {
                    d.cmd_set_stencil_reference(
                        cmd,
                        vk::StencilFaceFlags::FRONT,
                        draw.stencil_reference[0],
                    );
                    d.cmd_set_stencil_reference(
                        cmd,
                        vk::StencilFaceFlags::BACK,
                        draw.stencil_reference[1],
                    );
                }
                S::BLEND_CONSTANTS => d.cmd_set_blend_constants(cmd, &draw.blend_constants),
                S::RASTERIZATION_SAMPLES_EXT => {
                    if let Some(e) = f.eds3 {
                        e.cmd_set_rasterization_samples(cmd, desc.multisample.samples);
                    }
                }
                S::SAMPLE_MASK_EXT => {
                    if let Some(e) = f.eds3 {
                        // One word covers up to 32 samples.
                        let mask = [desc.multisample.sample_mask];
                        e.cmd_set_sample_mask(cmd, desc.multisample.samples, &mask);
                    }
                }
                S::ALPHA_TO_COVERAGE_ENABLE_EXT => {
                    if let Some(e) = f.eds3 {
                        e.cmd_set_alpha_to_coverage_enable(cmd, desc.blend.alpha_to_coverage);
                    }
                }
                S::COLOR_BLEND_ENABLE_EXT => {
                    if let Some(e) = f.eds3 {
                        let on: Vec<vk::Bool32> = (0..colors)
                            .map(|i| desc.blend.attachment(i).enable.into())
                            .collect();
                        e.cmd_set_color_blend_enable(cmd, 0, &on);
                    }
                }
                S::COLOR_BLEND_EQUATION_EXT => {
                    if let Some(e) = f.eds3 {
                        let eq: Vec<vk::ColorBlendEquationEXT> = (0..colors)
                            .map(|i| {
                                let a = desc.blend.attachment(i);
                                vk::ColorBlendEquationEXT {
                                    src_color_blend_factor: a.src_color,
                                    dst_color_blend_factor: a.dst_color,
                                    color_blend_op: a.color_op,
                                    src_alpha_blend_factor: a.src_alpha,
                                    dst_alpha_blend_factor: a.dst_alpha,
                                    alpha_blend_op: a.alpha_op,
                                }
                            })
                            .collect();
                        e.cmd_set_color_blend_equation(cmd, 0, &eq);
                    }
                }
                S::COLOR_WRITE_MASK_EXT => {
                    if let Some(e) = f.eds3 {
                        let masks: Vec<vk::ColorComponentFlags> = (0..colors)
                            .map(|i| desc.blend.attachment(i).write_mask)
                            .collect();
                        e.cmd_set_color_write_mask(cmd, 0, &masks);
                    }
                }
                S::PRIMITIVE_TOPOLOGY => d.cmd_set_primitive_topology(cmd, draw.topology),
                S::PRIMITIVE_RESTART_ENABLE => {
                    d.cmd_set_primitive_restart_enable(cmd, draw.primitive_restart)
                }
                S::VERTEX_INPUT_EXT => {
                    if let (Some(v), Geometry::Vertex { input, .. }) =
                        (f.vertex_input, &desc.geometry)
                    {
                        let bindings: Vec<vk::VertexInputBindingDescription2EXT> = input
                            .bindings
                            .iter()
                            .map(|b| {
                                let stride = draw
                                    .vertex_buffers
                                    .get(b.binding as usize)
                                    .map_or(0, |vb| vb.stride as u32);
                                vk::VertexInputBindingDescription2EXT::default()
                                    .binding(b.binding)
                                    .stride(stride)
                                    .input_rate(b.rate)
                                    .divisor(b.divisor)
                            })
                            .collect();
                        let attributes: Vec<vk::VertexInputAttributeDescription2EXT> = input
                            .attributes
                            .iter()
                            .map(|a| {
                                vk::VertexInputAttributeDescription2EXT::default()
                                    .location(a.location)
                                    .binding(a.binding)
                                    .format(a.format)
                                    .offset(a.offset)
                            })
                            .collect();
                        v.cmd_set_vertex_input(cmd, &bindings, &attributes);
                    }
                }
                // Set with the buffers below.
                S::VERTEX_INPUT_BINDING_STRIDE => {}
                _ => {}
            }
        }
    }
    if !draw.vertex_buffers.is_empty() && matches!(desc.geometry, Geometry::Vertex { .. }) {
        // With `VERTEX_INPUT_BINDING_STRIDE` the strides are set here;
        // with `VERTEX_INPUT_EXT` they were set above and none is given.
        let with_strides = states.contains(&S::VERTEX_INPUT_BINDING_STRIDE);
        for (first, run) in vertex_buffer_runs(draw.vertex_buffers, f.null_descriptor) {
            let buffers: Vec<vk::Buffer> = run.iter().map(|b| b.buffer).collect();
            let offsets: Vec<u64> = run.iter().map(|b| b.offset).collect();
            let sizes: Vec<u64> = run.iter().map(|b| b.size).collect();
            let strides: Vec<u64> = run.iter().map(|b| b.stride).collect();
            // SAFETY: the caller's word; the slices live across the call.
            unsafe {
                d.cmd_bind_vertex_buffers2(
                    cmd,
                    first,
                    &buffers,
                    &offsets,
                    Some(sizes.as_slice()),
                    with_strides.then_some(strides.as_slice()),
                )
            };
        }
    }
}

/// The first `n` of `list`: all a device without `multiViewport` sets.
fn first<T>(list: &[T], n: u32) -> &[T] {
    &list[..list.len().min(n as usize)]
}

/// The vertex buffers as runs to bind, each from its first slot: a null
/// buffer bound as null (offset 0, `VK_WHOLE_SIZE`) with `null_descriptor`, and
/// left out without it (the slot keeps what was bound; D3D12's zeros
/// need `nullDescriptor`).
pub fn vertex_buffer_runs(
    buffers: &[VertexBuffer],
    null_descriptor: bool,
) -> Vec<(u32, Vec<VertexBuffer>)> {
    let mut runs: Vec<(u32, Vec<VertexBuffer>)> = Vec::new();
    let mut next = None;
    for (slot, b) in buffers.iter().enumerate() {
        let slot = slot as u32;
        let b = if b.buffer == vk::Buffer::null() {
            if !null_descriptor {
                next = None;
                continue;
            }
            VertexBuffer {
                offset: 0,
                size: vk::WHOLE_SIZE,
                ..*b
            }
        } else {
            *b
        };
        match runs.last_mut() {
            Some((_, run)) if next == Some(slot) => run.push(b),
            _ => runs.push((slot, vec![b])),
        }
        next = Some(slot + 1);
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vb(buffer: u64, offset: u64) -> VertexBuffer {
        VertexBuffer {
            buffer: vk::Handle::from_raw(buffer),
            offset,
            size: 64,
            stride: 8,
        }
    }

    #[test]
    fn null_vertex_buffers_are_bound_as_null_with_null_descriptors_and_skipped_without() {
        let list = [vb(1, 16), vb(0, 32), vb(2, 0)];
        let with = vertex_buffer_runs(&list, true);
        assert_eq!(with.len(), 1);
        assert_eq!(with[0].0, 0);
        let null = with[0].1[1];
        assert_eq!(null.buffer, vk::Buffer::null());
        assert_eq!((null.offset, null.size), (0, vk::WHOLE_SIZE));
        let without = vertex_buffer_runs(&list, false);
        assert_eq!(
            without.iter().map(|r| (r.0, r.1.len())).collect::<Vec<_>>(),
            [(0, 1), (2, 1)]
        );
        assert_eq!(without[1].1[0].buffer, vk::Handle::from_raw(2));
    }

    #[test]
    fn a_device_without_multi_viewport_sets_the_first_viewport_only() {
        let v = [vk::Viewport::default(); 3];
        assert_eq!(first(&v, 1).len(), 1);
        assert_eq!(first(&v, 16).len(), 3);
        assert!(first::<vk::Viewport>(&[], 1).is_empty());
    }
}
