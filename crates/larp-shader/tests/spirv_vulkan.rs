//! The page-directory programs (`page_boundaries`) translated to SPIR-V and
//! run on the host's Vulkan driver, their memory compared word for word
//! with the CPU model the D3D12 test checks against. On Vulkan the title
//! memory's directory and its fault notes are root views by address (a
//! `PhysicalStorageBuffer` pointer in the push constants), the copies of
//! title memory raw views in the heap's storage buffers, and the user data
//! root constants in the same push constants.
//!
//! Passes without running (a line on stderr) where the machine has no
//! Vulkan 1.3 device.

#[path = "page_boundaries/page_boundary_input.rs"]
#[allow(dead_code)]
mod page_boundary_input;
#[path = "../src/emit/spirv/vulkan.rs"]
mod vulkan;

use larp_shader::emit::{
    HostShader, SLOT_FAULTS, SLOT_MEMORY, SpirvOptions, Target, USER_MEMORY_BASE, translate_for,
};
use larp_shader::native::RootType;
use page_boundary_input::{
    Case, OUTPUT_ADDRESS, Operation, PAGE_BYTES, VIEW_WORDS, boundary_shader,
};
use vulkan::{Bindings, Gpu, Value, push_constants};

fn spirv(container: &[u8]) -> HostShader {
    let target = Target::Spirv(SpirvOptions {
        max_subgroup: 64,
        ..Default::default()
    });
    translate_for(container, &target).expect("translated to SPIR-V")
}

/// Runs `shader` (a translation of `case`'s program) over `initial` (page
/// A, page B, the output page, the fault notes); what they hold after.
fn dispatch(gpu: &Gpu, shader: &HostShader, case: Case, initial: &[Vec<u32>; 4]) -> [Vec<u32>; 4] {
    let words = shader.spirv().expect("a SPIR-V module");
    let pages = [
        case.boundary / PAGE_BYTES - 1,
        case.boundary / PAGE_BYTES,
        OUTPUT_ADDRESS / PAGE_BYTES,
    ];
    // The directory: per page of title memory, the copy holding it (copy
    // `n` is heap slot `n`; 0 none) and the page's byte offset there.
    let mut entries = vec![0; (pages[1] as usize + 1) * 2];
    for (i, page) in pages.into_iter().enumerate() {
        if i != 1 || case.resident {
            entries[2 * page as usize] = i as u32 + 1;
        }
    }
    let directory = gpu.buffer(&entries);
    // Slot 0 reads zeros (and takes the writes no copy takes).
    let zeros = gpu.buffer(&vec![0; VIEW_WORDS]);
    let buffers: Vec<vulkan::Buffer> = initial.iter().map(|w| gpu.buffer(w)).collect();
    assert!(shader.root_cbvs.is_empty());
    assert_eq!(shader.root_srvs, [SLOT_MEMORY]);
    assert_eq!(shader.root_uavs, [SLOT_FAULTS]);
    let args = shader.root_args(|_| false);
    let args_given = [
        case.address() as u32,
        (case.address() >> 32) as u32,
        OUTPUT_ADDRESS as u32,
        0,
    ];
    let mut user = vec![0; shader.user_data_dwords() as usize];
    for data in &shader.user_data {
        user[data.index as usize] = match data.root {
            RootType::Constants if data.slot == 0 => args_given[data.dword as usize],
            RootType::Other(USER_MEMORY_BASE) => 0,
            _ => panic!("unexpected user data {data:?}"),
        };
    }
    let values = [
        Value::Dwords(user),
        Value::Address(directory.address),
        Value::Address(buffers[3].address),
    ];
    let push = push_constants(larp_bind::Stage::Compute, &args, &values);
    let bind = Bindings {
        push,
        storage: vec![&zeros, &buffers[0], &buffers[1], &buffers[2]],
    };
    let notes = shader.notes().expect("notes");
    gpu.run(&words, 1, notes.wave, [1, 1, 1], &bind)
        .expect("the run");
    let out = std::array::from_fn(|i| gpu.read(&buffers[i]));
    for b in buffers {
        gpu.free(b);
    }
    gpu.free(zeros);
    gpu.free(directory);
    out
}

fn check(gpu: &Gpu, shader: &HostShader, case: Case) {
    let initial = case.initial();
    let expected = case.expected(initial.clone());
    let actual = dispatch(gpu, shader, case, &initial);
    for (name, i) in [
        ("load output", 2),
        ("page A", 0),
        ("page B", 1),
        ("fault records", 3),
    ] {
        for (w, (&a, &e)) in actual[i].iter().zip(&expected[i]).enumerate() {
            assert_eq!(
                a,
                e,
                "{case:?} at {:#x}: {name} word {w} (actual {a:#010x}, expected {e:#010x})",
                case.address()
            );
        }
    }
}

#[test]
fn page_directory_programs_run_on_vulkan_as_the_cpu_model_says() {
    let Some(gpu) = Gpu::get() else { return };
    let gpu = gpu.lock().unwrap_or_else(|e| e.into_inner());
    let mut count = 0;
    for (op, widths) in [
        (Operation::GlobalLoad, &[2, 3, 4][..]),
        (Operation::GlobalStore, &[2, 3, 4][..]),
        (Operation::ScalarLoad, &[2, 4, 8, 16][..]),
    ] {
        for &width in widths {
            let shader = spirv(&boundary_shader(op, width, true));
            for boundary in [0x40_0000, 1 << 32] {
                for before_boundary in [1, 2, 3, 4, 5, 9, 13, 16, 32] {
                    let case = Case {
                        op,
                        width,
                        before_boundary,
                        boundary,
                        resident: true,
                        active: true,
                    };
                    check(&gpu, &shader, case);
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
            let shader = spirv(&boundary_shader(op, 2, active));
            for resident in [false, true] {
                let case = Case {
                    op,
                    active,
                    resident,
                    ..Case::resident_load()
                };
                check(&gpu, &shader, case);
                count += 1;
            }
        }
    }
    for width in [3, 4] {
        let op = Operation::GlobalStore;
        let shader = spirv(&boundary_shader(op, width, false));
        for resident in [true, false] {
            let case = Case {
                op,
                width,
                resident,
                active: false,
                ..Case::resident_load()
            };
            check(&gpu, &shader, case);
            count += 1;
        }
    }
    eprintln!(
        "{count} translated dispatches on {} matched the CPU model",
        gpu.name
    );
}
