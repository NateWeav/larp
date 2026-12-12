//! Synthetic guest accesses executed through the translated D3D12 compute pipeline.

use std::mem::ManuallyDrop;
use std::time::{Duration, Instant};

use larp_shader::emit::host::Host;
use larp_shader::emit::{HostShader, SLOT_FAULTS, SLOT_MEMORY, USER_MEMORY_BASE};
use larp_shader::native::RootType;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

#[path = "page_boundary_input.rs"]
mod page_boundary_input;
use page_boundary_input::{Case, OUTPUT_ADDRESS, PAGE_BYTES, PAGE_WORDS, VIEW_WORDS};
pub(crate) use page_boundary_input::{Operation, boundary_shader};

fn assert_words(case: Case, actual: &[Vec<u32>; 4], expected: &[Vec<u32>; 4]) {
    for (name, (actual, expected)) in ["load output", "page A", "page B", "fault records"]
        .into_iter()
        .zip([2, 0, 1, 3].map(|i| (&actual[i], &expected[i])))
    {
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                a,
                e,
                "{case:?} at {:#x}: {name} word {i} (actual {a:#010x}, expected {e:#010x})",
                case.address()
            );
        }
    }
}

struct Stand<'a> {
    host: &'a Host,
    queue: ID3D12CommandQueue,
}

impl<'a> Stand<'a> {
    fn new(host: &'a Host) -> Self {
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        // SAFETY: the queue description is initialized and lives through the call.
        let queue = unsafe { host.device.CreateCommandQueue(&desc) }.unwrap();
        Self { host, queue }
    }

    fn buffer(
        &self,
        words: usize,
        heap: D3D12_HEAP_TYPE,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: heap,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: (4 * words) as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if heap.Type == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut result = None;
        // SAFETY: descriptors are initialized and the output pointer is valid.
        unsafe {
            self.host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut result,
            )
        }
        .unwrap();
        result.unwrap()
    }

    fn dispatch(&self, shader: &HostShader, case: Case, initial: &[Vec<u32>; 4]) -> [Vec<u32>; 4] {
        let d = &self.host.device;
        let (root, pso) = self.host.compute_pipeline(shader).unwrap();
        let pages = [
            case.boundary / PAGE_BYTES - 1,
            case.boundary / PAGE_BYTES,
            OUTPUT_ADDRESS / PAGE_BYTES,
        ];
        let sizes = initial.each_ref().map(Vec::len);
        let offsets = [
            0,
            sizes[0],
            sizes[0] + sizes[1],
            sizes[0] + sizes[1] + sizes[2],
        ];
        let words = sizes.iter().sum();
        let upload = self.buffer(
            words,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let readback = self.buffer(
            words,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let directory = self.buffer(
            (pages[1] as usize + 1) * 2,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let buffers = sizes.map(|size| {
            self.buffer(
                size,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )
        });
        let mut entries = vec![0; (pages[1] as usize + 1) * 2];
        for (i, page) in pages.into_iter().enumerate() {
            if i != 1 || case.resident {
                entries[2 * page as usize] = i as u32 + 1;
            }
        }
        write_buffer(&directory, entries.into_iter());
        write_buffer(&upload, initial.iter().flatten().copied());
        let mut values = vec![0; shader.user_data_dwords() as usize];
        let args = [
            case.address() as u32,
            (case.address() >> 32) as u32,
            OUTPUT_ADDRESS as u32,
            0,
        ];
        for data in &shader.user_data {
            values[data.index as usize] = match data.root {
                RootType::Constants if data.slot == 0 => args[data.dword as usize],
                RootType::Other(USER_MEMORY_BASE) => 0,
                RootType::Other(larp_shader::emit::USER_ZERO) => 0,
                _ => panic!("unexpected user data {data:?}"),
            };
        }
        assert!(shader.root_cbvs.is_empty());
        assert_eq!(shader.root_srvs, [SLOT_MEMORY]);
        assert_eq!(shader.root_uavs, [SLOT_FAULTS]);
        // SAFETY: resources, views, and pipeline all stay live through the fence.
        unsafe {
            let heap: ID3D12DescriptorHeap = d
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 4,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap();
            let step =
                d.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            for i in 0..4 {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            NumElements: if i == 0 { VIEW_WORDS } else { sizes[i - 1] } as u32,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                let resource = i.checked_sub(1).map(|i| &buffers[i]);
                d.CreateUnorderedAccessView(
                    resource,
                    None,
                    Some(&desc),
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: start + i * step,
                    },
                );
            }
            let allocator: ID3D12CommandAllocator = d
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = d
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pso)
                .unwrap();
            for (i, buffer) in buffers.iter().enumerate() {
                list.CopyBufferRegion(
                    buffer,
                    0,
                    &upload,
                    (4 * offsets[i]) as u64,
                    (4 * sizes[i]) as u64,
                );
                transition(
                    &list,
                    buffer,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
            }
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetComputeRoot32BitConstants(0, values.len() as u32, values.as_ptr().cast(), 0);
            list.SetComputeRootUnorderedAccessView(1, buffers[3].GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(2, directory.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            for (i, buffer) in buffers.iter().enumerate() {
                transition(
                    &list,
                    buffer,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
                list.CopyBufferRegion(
                    &readback,
                    (4 * offsets[i]) as u64,
                    buffer,
                    0,
                    (4 * sizes[i]) as u64,
                );
            }
            list.Close().unwrap();
            let fence: ID3D12Fence = d.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            self.queue
                .ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            self.queue.Signal(&fence, 1).unwrap();
            let limit = Instant::now() + Duration::from_secs(30);
            while fence.GetCompletedValue() == 0 {
                assert!(
                    Instant::now() < limit,
                    "D3D12 Dispatch timed out for {case:?}"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            d.GetDeviceRemovedReason().unwrap();
            let mut mapped = std::ptr::null_mut();
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4 * words,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            let data = std::slice::from_raw_parts(mapped.cast::<u32>(), words);
            let result = std::array::from_fn(|i| data[offsets[i]..offsets[i] + sizes[i]].to_vec());
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            result
        }
    }

    fn check(&self, shader: &HostShader, case: Case) -> [Vec<u32>; 4] {
        let initial = case.initial();
        let expected = case.expected(initial.clone());
        let actual = self.dispatch(shader, case, &initial);
        assert_words(case, &actual, &expected);
        actual
    }
}

fn write_buffer(resource: &ID3D12Resource, words: impl Iterator<Item = u32>) {
    // SAFETY: these are upload buffers, and no caller submits them before
    // initialization. The count was used when allocating both buffers.
    unsafe {
        let mut mapped = std::ptr::null_mut();
        resource
            .Map(
                0,
                Some(&D3D12_RANGE { Begin: 0, End: 0 }),
                Some(&mut mapped),
            )
            .unwrap();
        for (i, word) in words.enumerate() {
            mapped.cast::<u32>().add(i).write(word);
        }
        resource.Unmap(0, None);
    }
}

fn transition(
    list: &ID3D12GraphicsCommandList,
    buffer: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // The raw barrier borrows the resource; the fixture owns it.
                pResource: ManuallyDrop::new(unsafe { std::mem::transmute_copy(buffer) }),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
        ..Default::default()
    };
    // SAFETY: the resource stays live and is in the recorded state.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

pub(crate) fn resident_boundary_load(host: &Host, translate: impl FnOnce(&[u8]) -> HostShader) {
    let case = Case::resident_load();
    let shader = translate(&boundary_shader(case.op, case.width, case.active));
    let actual = Stand::new(host).check(&shader, case);
    eprintln!("D3D12 x2 at 0xFFFFFFFC: {:#010x?}", &actual[2][..2]);
}

fn adapter_name(host: &Host) -> String {
    // SAFETY: the LUID is the selected D3D12 device's own adapter ID.
    let desc = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter1 = factory
            .EnumAdapterByLuid(host.device.GetAdapterLuid())
            .unwrap();
        adapter.GetDesc1().unwrap()
    };
    String::from_utf16_lossy(&desc.Description)
        .trim_end_matches('\0')
        .to_owned()
}

#[test]
#[ignore = "requires a D3D12 device with Shader Model 6.6"]
fn shader_page_boundaries_dispatch() {
    let host = Host::new().unwrap();
    eprintln!("D3D12 adapter: {}", adapter_name(&host));
    let translate = |input: &[u8]| larp_shader::emit::translate(input).unwrap();
    resident_boundary_load(&host, translate);
    let stand = Stand::new(&host);
    let mut count = 0;
    for (op, widths) in [
        (Operation::GlobalLoad, &[2, 3, 4][..]),
        (Operation::GlobalStore, &[2, 3, 4][..]),
        (Operation::ScalarLoad, &[2, 4, 8, 16][..]),
    ] {
        for &width in widths {
            let shader = translate(&boundary_shader(op, width, true));
            for boundary in [0x40_0000, 1 << 32] {
                for before_boundary in [1, 2, 3, 4, 5, 9, 13, 16, 32] {
                    stand.check(
                        &shader,
                        Case {
                            op,
                            width,
                            before_boundary,
                            boundary,
                            resident: true,
                            active: true,
                        },
                    );
                    count += 1;
                }
            }
        }
    }
    for op in [
        Operation::GlobalLoad,
        Operation::GlobalStore,
        Operation::ScalarLoad,
    ] {
        for active in [true, false] {
            if !active && op == Operation::ScalarLoad {
                continue;
            }
            let shader = translate(&boundary_shader(op, 2, active));
            let case = Case {
                op,
                active,
                resident: false,
                ..Case::resident_load()
            };
            let actual = stand.check(&shader, case);
            let faults: Vec<_> = actual[3]
                .iter()
                .copied()
                .filter(|&word| word != 0)
                .collect();
            eprintln!(
                "{case:?}: A[last]={:#010x}, load output={:#010x?}, faults={faults:?}",
                actual[0][PAGE_WORDS - 1],
                &actual[2][..2]
            );
            count += 1;
            if !active {
                stand.check(
                    &shader,
                    Case {
                        resident: true,
                        ..case
                    },
                );
                count += 1;
            }
        }
    }
    for width in [3, 4] {
        let op = Operation::GlobalStore;
        let shader = translate(&boundary_shader(op, width, false));
        for resident in [true, false] {
            stand.check(
                &shader,
                Case {
                    op,
                    width,
                    resident,
                    active: false,
                    ..Case::resident_load()
                },
            );
            count += 1;
        }
    }
    eprintln!(
        "Checked {} translated Dispatches against CPU data",
        count + 1
    );
}
