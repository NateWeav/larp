//! The layer's own passes against D3D12: each body runs on a real D3D12 device and on larp-vk's (the same adapter,
//! D3D12's debug layer and Vulkan's validation layer on), with the pass's real root signature and its real code, the
//! DXBC `D3DCompile` makes of its source on the one and the SPIR-V built in from the same source on the other, and
//! what the two compute must match.
//!
//! The harness is larp-vk's own (`larp-vk/tests/d3d12_common`), compiled here from where it is rather than copied.
//! A body is skipped, said on stderr, where this build has no SPIR-V (no DXC), where Vulkan's validation layer is
//! not installed, and where either device cannot be made (the harness says which).
//!
//! The compute passes that read only buffers run on both hosts now. Those that read textures (the frame generator,
//! NIS) and the graphics passes are made on both, and their bodies that dispatch or draw are written and ignored until
//! the Vulkan host has textures, views of them, descriptor heaps and draws.

#![allow(clippy::too_many_arguments)]

#[path = "../../../larp-vk/tests/d3d12_common/mod.rs"]
pub(crate) mod d3d12_common;

use d3d12_common::pipelines::{address, explain, finish, output, upload, words_bytes};
use d3d12_common::{Host, list, run, same};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{BUILT, Built, MODULES};

// ---------------------------------------------------------------------------------------------------------------------
// What every body needs.

/// Whether the passes can be compared here; says why not on stderr. A build whose DXC failed is no skip: its SPIR-V
/// is wanted and missing.
fn ready(what: &str) -> bool {
    match BUILT {
        Built::Yes(_) => {}
        Built::NoCompiler(why) => {
            eprintln!("{what}: skipped: this build has no SPIR-V passes ({why})");
            return false;
        }
        Built::Failed(why) => panic!("{what}: this build's SPIR-V passes failed to build: {why}"),
    }
    if let Err(e) = larp_vk::Instance::new(true) {
        eprintln!("{what}: skipped: no Vulkan validation layer ({e:#})");
        return false;
    }
    true
}

/// The results of both hosts, or `None` (said on stderr) where one did not run.
fn both<R: PartialEq + std::fmt::Debug + Clone>(
    what: &str,
    results: Vec<(Host, R)>,
) -> Option<(R, R)> {
    if results.len() < 2 {
        eprintln!(
            "{what}: skipped: it ran on {:?} alone",
            results.iter().map(|r| r.0).collect::<Vec<_>>()
        );
        return None;
    }
    let mut it = results.into_iter();
    Some((it.next().unwrap().1, it.next().unwrap().1))
}

/// A root view a dispatch sets: a buffer read (SRV) or written (UAV), from a byte offset.
enum View<'a> {
    Srv(&'a ID3D12Resource),
    Uav(&'a ID3D12Resource),
}

/// Records a dispatch of `groups` groups with `pso` on `root`: `constants` as root parameter 0, `views` as the root
/// views after it, then a barrier for the views' writes.
fn dispatch(
    l: &ID3D12GraphicsCommandList,
    root: &ID3D12RootSignature,
    pso: &ID3D12PipelineState,
    constants: &[u32],
    views: &[View],
    groups: u32,
) {
    // SAFETY: live objects; the arguments are those the root signature declares, in its order.
    unsafe {
        l.SetComputeRootSignature(root);
        l.SetPipelineState(pso);
        l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
        for (i, view) in views.iter().enumerate() {
            match view {
                View::Srv(b) => l.SetComputeRootShaderResourceView(1 + i as u32, address(b)),
                View::Uav(b) => l.SetComputeRootUnorderedAccessView(1 + i as u32, address(b)),
            }
        }
        l.Dispatch(groups, 1, 1);
    }
    uav_barrier(l);
}

/// A barrier between unordered accesses of every resource.
fn uav_barrier(l: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { l.ResourceBarrier(&[barrier]) };
}

/// A buffer shaders write, in the card's memory, holding `data` when `l` runs (copied from an upload buffer the
/// caller keeps until then), in the unordered access state.
fn written(
    device: &ID3D12Device,
    l: &ID3D12GraphicsCommandList,
    data: &[u32],
) -> (ID3D12Resource, ID3D12Resource) {
    let from = upload(device, data);
    let to = output(device, data.len());
    // SAFETY: live buffers of one size; the copy promotes `to` from the common state.
    unsafe { l.CopyBufferRegion(&to, 0, &from, 0, (data.len() * 4) as u64) };
    d3d12_common::pipelines::transition(
        l,
        &to,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    (to, from)
}

/// `n` words that differ from their neighbours, seeded by `seed`.
fn words(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32)
        .map(|i| {
            i.wrapping_mul(2_654_435_761).rotate_left(seed % 32) ^ seed.wrapping_mul(0x9E37_79B9)
        })
        .collect()
}

/// Bytes as little-endian words, zero-padded to a whole word.
fn as_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks(4)
        .map(|c| {
            let mut w = [0u8; 4];
            w[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(w)
        })
        .collect()
}

/// Asserts `a` and `b`, read as `f32`s, are no more than `ulps` units in the last place apart, word by word.
fn close(what: &str, a: &[u32], b: &[u32], ulps: u32) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
        let apart = if x == y || (fx == 0.0 && fy == 0.0) {
            0
        } else if (x ^ y) >> 31 != 0 {
            u32::MAX
        } else {
            x.abs_diff(y)
        };
        assert!(
            apart <= ulps,
            "{what}: word {i}: {fx:e} ({x:#010x}) on D3D12, {fy:e} ({y:#010x}) on Vulkan"
        );
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The build.

#[test]
fn every_pass_has_spirv_where_the_build_found_dxc_and_none_is_found_by_another_name() {
    let names = [
        "card_compare",
        "card_fetch",
        "clamp",
        "rt_decode",
        "rt_positions",
        "rt_instances",
        "rt_triangles",
        "rt_copy",
        "mvfg_pass0",
        "mvfg_pass1",
        "mvfg_pass2",
        "mvfg_pass3",
        "mvfg_pass4",
        "mvfg_pass5",
        "mvfg_pass6",
        "mvfg_pass7",
        "nis_sdr",
        "nis_hdr",
        "depth_plane_vs",
        "depth_plane_steps_ps",
        "depth_plane_floats_ps",
        "planes_vs",
        "planes_ps",
        "overlay_vs",
        "overlay_ps",
    ];
    let detail = super::spirv_detail("no_such_pass").unwrap_err();
    assert!(detail.contains("no_such_pass"), "{detail}");
    let error = super::spirv("no_such_pass").unwrap_err();
    assert_eq!(error.code(), windows::Win32::Foundation::E_NOTIMPL);
    if !crate::host::on_wine() {
        assert_eq!(error.message(), detail);
    }
    match BUILT {
        Built::Yes(_) => {
            assert_eq!(MODULES.len(), names.len());
            for name in names {
                let module =
                    super::spirv(name).unwrap_or_else(|e| panic!("{name}: {}", e.message()));
                let words = as_words(module);
                // A module whose one entry point is `main`, with the notes the host checks it by.
                assert_eq!(words[0], larp_bind::SPIRV_MAGIC, "{name}");
                let notes = larp_bind::Notes::read(&words).unwrap();
                assert!(notes.block.is_some(), "{name}: no block note");
            }
        }
        Built::NoCompiler(why) | Built::Failed(why) => {
            assert!(MODULES.is_empty());
            // Asked for one, the build says by name that it has none, and why.
            let detail = super::spirv_detail("clamp").unwrap_err();
            assert!(detail.contains("clamp") && detail.contains(why), "{detail}");
            let error = super::code(true, "clamp", || Ok(vec![1])).unwrap_err();
            assert_eq!(error.code(), windows::Win32::Foundation::E_NOTIMPL);
            if !crate::host::on_wine() {
                assert_eq!(error.message(), detail);
            }
        }
    }
    // The D3D12 host is given what its compiler gives, whatever the build has.
    assert_eq!(
        &*super::code(false, "clamp", || Ok(vec![1, 2])).unwrap(),
        &[1, 2]
    );
}

// ---------------------------------------------------------------------------------------------------------------------
// The card copies' compare and fetch (crate::host).

#[test]
fn the_card_compare_hashes_flags_and_stores_pieces_alike_on_both_hosts() {
    const WHAT: &str = "card compare";
    if !ready(WHAT) {
        return;
    }
    const PIECE_WORDS: usize = 65536 / 4;
    let before = words(4 * PIECE_WORDS, 7);
    // The same bytes but for a word in piece 1 and one in piece 3.
    let mut after = before.clone();
    after[PIECE_WORDS + 123] ^= 1;
    after[3 * PIECE_WORDS + PIECE_WORDS - 1] ^= 0x8000_0000;
    let results = run(|host, device| {
        let (root, pso) = crate::host::card_compare_pipeline(device, host == Host::Vulkan)
            .unwrap_or_else(|e| panic!("{WHAT} on {host:?}: {e}\n{}", explain(device)));
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let now_before = upload(device, &before);
        let now_after = upload(device, &after);
        let (hashes, _a) = written(device, &l, &[0; 4 * 4]);
        let (skewed, _b) = written(device, &l, &[0; 4 * 4]);
        let (differs, _c) = written(device, &l, &[0xdead; 16]);
        let size = (4 * 65536) as u32;
        // Hashed and stored (5 groups for 4 pieces: the last does nothing).
        dispatch(
            &l,
            &root,
            &pso,
            &[0, 0, size, 4, 0, 0],
            &[
                View::Srv(&now_before),
                View::Uav(&hashes),
                View::Uav(&differs),
            ],
            5,
        );
        // Compared and stored: pieces 1 and 3 differ.
        dispatch(
            &l,
            &root,
            &pso,
            &[0, 0, size, 4, 16, 2],
            &[
                View::Srv(&now_after),
                View::Uav(&hashes),
                View::Uav(&differs),
            ],
            4,
        );
        // Compared again, not stored: nothing differs.
        dispatch(
            &l,
            &root,
            &pso,
            &[0, 0, size, 4, 32, 1],
            &[
                View::Srv(&now_after),
                View::Uav(&hashes),
                View::Uav(&differs),
            ],
            4,
        );
        // A copy that starts 20 bytes into its piece and ends inside one, from piece 1.
        dispatch(
            &l,
            &root,
            &pso,
            &[1, 20, size - 100, 2, 0, 0],
            &[
                View::Srv(&now_before),
                View::Uav(&skewed),
                View::Uav(&differs),
            ],
            2,
        );
        finish(device, &l, &[(&hashes, 16), (&skewed, 16), (&differs, 16)])
    });
    if let Some(out) = same(WHAT, &results) {
        let differs = &out[2];
        assert_eq!(
            &differs[4..8],
            [0, 1, 0, 1],
            "the pieces changed are flagged"
        );
        assert_eq!(&differs[8..12], [0, 0, 0, 0], "stored hashes match");
        assert!(out[1][..4].iter().all(|&w| w == 0) && out[1][4..12].iter().any(|&w| w != 0));
    }
}

#[test]
fn the_card_fetch_copies_flagged_pieces_into_their_slots_alike_on_both_hosts() {
    const WHAT: &str = "card fetch";
    if !ready(WHAT) {
        return;
    }
    const SLOT_WORDS: usize = (65536 + 16) / 4;
    const PIECE_WORDS: usize = 65536 / 4;
    let now = words(6 * PIECE_WORDS + 64, 11);
    let size = (6 * 65536) as u32;
    // Results at byte 8: pieces 0, 2, 3 and 5 flagged.
    let differs = [9, 9, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0];
    let results = run(|host, device| {
        let (root, pso) = crate::host::card_fetch_pipeline(device, host == Host::Vulkan)
            .unwrap_or_else(|e| panic!("{WHAT} on {host:?}: {e}\n{}", explain(device)));
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let now = upload(device, &now);
        let (flags, _a) = written(device, &l, &differs);
        // One group, in turn: tickets from 5, two slots past the landed mark 5, so tickets 5 and 6 get one and 7 and
        // 8 do not.
        let mut table = vec![0u32; 1 + 16];
        table[0] = 5;
        let (table_one, _b) = written(device, &l, &table);
        let (fetched_one, _c) = written(device, &l, &vec![0; 2 * SLOT_WORDS]);
        dispatch(
            &l,
            &root,
            &pso,
            &[0, 36, size, 6, 8, 5, 2, 1],
            &[
                View::Srv(&now),
                View::Uav(&flags),
                View::Uav(&table_one),
                View::Uav(&fetched_one),
            ],
            1,
        );
        // Three groups taking the pieces in turn (results at byte 32: pieces 0, 2, 3 and 4), eight slots: every
        // flagged piece gets one, in an order the groups race for.
        let (table_many, _d) = written(device, &l, &[0u32; 1 + 16]);
        let (fetched_many, _e) = written(device, &l, &vec![0; 8 * SLOT_WORDS]);
        dispatch(
            &l,
            &root,
            &pso,
            &[1, 0, size, 5, 32, 0, 8, 3],
            &[
                View::Srv(&now),
                View::Uav(&flags),
                View::Uav(&table_many),
                View::Uav(&fetched_many),
            ],
            3,
        );
        let out = finish(
            device,
            &l,
            &[
                (&table_one, 17),
                (&fetched_one, 2 * SLOT_WORDS),
                (&table_many, 17),
                (&fetched_many, 8 * SLOT_WORDS),
            ],
        );
        // The racing groups' tickets: each flagged piece's slot, as the piece it holds.
        let tickets = &out[2];
        let pieces: Vec<Option<Vec<u32>>> = (0..5)
            .map(|i| {
                let k = tickets[1 + 8 + i];
                (k != u32::MAX)
                    .then(|| out[3][(k as usize % 8) * SLOT_WORDS..][..SLOT_WORDS].to_vec())
            })
            .collect();
        (out[0].clone(), out[1].clone(), tickets[0], pieces)
    });
    if let Some(((table, fetched, count, pieces), _)) = both(WHAT, results.clone()) {
        same(WHAT, &results);
        assert_eq!(&table[..1], [9], "four tickets taken");
        assert_eq!(&table[3..9], [5, u32::MAX, 6, 7, u32::MAX, 8]);
        // Ticket 5 in slot 1, ticket 6 in slot 0: piece 0 from byte 0 (widened down from 0 - 36), piece 2 from
        // 2 * 65536 - 36 widened to 16 bytes.
        assert_eq!(&fetched[SLOT_WORDS..][..16], &now[..16]);
        let from = (2 * 65536 - 36) / 16 * 4;
        assert_eq!(&fetched[..16], &now[from..from + 16]);
        assert_eq!(count, 4);
        assert_eq!(pieces.iter().filter(|p| p.is_some()).count(), 4);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The indirect-argument clamp (crate::indirect).

#[test]
fn the_argument_clamp_bounds_records_and_charges_the_budget_alike_on_both_hosts() {
    const WHAT: &str = "argument clamp";
    if !ready(WHAT) {
        return;
    }
    // Draws (kind 0, 4 words a record): 100 records, two groups that charge the budget in either order, so all
    // must fit it; every seventh asks 2^23 vertices or more, which runs empty, and one instances past what 2^26
    // vertex instances allow.
    let draws: Vec<u32> = (0..100u32)
        .flat_map(|i| {
            let count = if i % 7 == 3 { (1 << 23) + i } else { 3 + i * 5 };
            let instances = if i == 1 { 1 << 30 } else { 1 + i % 4 };
            [count, instances, i, 0x1000 + i]
        })
        .collect();
    // Indexed draws (kind 1, 5 words) behind a count of 25 at word 3 of the count buffer.
    let indexed: Vec<u32> = (0..40u32).flat_map(|i| [6 + i, 2, i, i * 3, 77]).collect();
    // Dispatches (kind 2, 3 words): past 65,535 in a dimension and past 2^20 groups, and one record split in four.
    let dispatches: Vec<u32> = vec![
        10, 20, 30, 70_000, 1, 1, 1024, 1024, 2, 65_535, 1, 1, 0, 9, 9, 3, 100_000, 1,
    ];
    let split: Vec<u32> = vec![230_000, 1, 1];
    // Mesh dispatches (kind 10, 3 words): past 65,535 runs empty; y and z cut to 1.
    let meshes: Vec<u32> = (0..20u32)
        .flat_map(|i| [if i % 6 == 0 { 70_000 } else { i * 100 }, 3, 2])
        .collect();
    // A budget run out inside one group: 2^24 vertex instances a record, 64 records, so the ninth record and those
    // after it run empty.
    let heavy: Vec<u32> = (0..64u32).flat_map(|_| [1 << 22, 4, 0, 0]).collect();
    let counts = [0u32, 0, 0, 25, 0];
    let results = run(|host, device| {
        let clamp = crate::indirect::make_with(device, host == Host::Vulkan)
            .unwrap_or_else(|e| panic!("{WHAT} on {host:?}: {e}\n{}", explain(device)));
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let count = upload(device, &counts);
        let mut outs = Vec::new();
        let mut keep = Vec::new();
        let cases: [(&[u32], u32, u32, u32, u32, u32); 7] = [
            // (records, kind, stride in bytes, has_count, count_offset, records)
            (&draws, 0, 16, 0, 0, 100),
            (&indexed, 1, 20, 1, 12, 40),
            (&dispatches, 2, 12, 0, 0, 6),
            (&split, 2, 12, 4, 0, 1),
            (&meshes, 10, 12, 0, 0, 20),
            (&heavy, 0, 16, 0, 0, 64),
            // The check of one dispatch record (diagnostics): the program's tag 0x51 where it asks too much.
            (&dispatches[3..6], 2, 12, 8, 0x51, 1),
        ];
        for (records, kind, stride, has_count, count_offset, n) in cases {
            let src = upload(
                device,
                &[&[0xabcd_ef01u32, 0x2345_6789][..], records].concat(),
            );
            let (dst, a) = written(device, &l, &vec![0xffff_ffff; records.len() * 2 + 6]);
            let (budget, b) = written(device, &l, &[0; 16]);
            let constants = [kind, stride, n, 8, has_count, count_offset];
            dispatch(
                &l,
                &clamp.root,
                &clamp.pso,
                &constants,
                &[
                    View::Srv(&src),
                    View::Srv(&count),
                    View::Uav(&dst),
                    View::Uav(&budget),
                ],
                n.div_ceil(64),
            );
            outs.push((dst, records.len() * 2 + 6));
            outs.push((budget, 16));
            keep.extend([src, a, b]);
        }
        let refs: Vec<(&ID3D12Resource, usize)> = outs.iter().map(|(b, n)| (b, *n)).collect();
        finish(device, &l, &refs)
    });
    if let Some(out) = same(WHAT, &results) {
        // The draw of 2^23 + 3 vertices (record 3) ran empty; record 0 is as written.
        assert_eq!(&out[0][..2], [3, 1]);
        assert_eq!(&out[0][12..14], [0, 0]);
        // 25 of 40 indexed draws: the 26th is not written.
        assert_eq!(out[2][25 * 5], 0xffff_ffff);
        // The dispatch split in four parts of at most 65,535 groups in x.
        assert_eq!(
            &out[6][..12],
            [65_535, 1, 1, 65_535, 1, 1, 65_535, 1, 1, 230_000 - 3 * 65_535, 1, 1]
        );
        // The heavy draws: eight fit 2^27, the rest ran empty, and the budget is spent.
        assert_eq!(out[10][7 * 4..7 * 4 + 2], [1 << 22, 4]);
        assert_eq!(out[10][8 * 4..8 * 4 + 2], [0, 0]);
        assert_eq!(out[11][0], 1 << 27);
        // The check: one record over 65,535, its x, its tag.
        assert_eq!(&out[13][7..10], [1, 70_000, 0x51]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Host ray tracing's passes (crate::rt).

/// One of `crate::rt`'s passes on `device` for `host`.
pub(crate) fn rt_pass(
    device: &ID3D12Device,
    host: Host,
    name: &str,
    source: &str,
    shape: &crate::rt::RootShape,
) -> crate::rt::Pass {
    crate::rt::pass(device, host == Host::Vulkan, name, name, source, shape)
        .unwrap_or_else(|| panic!("{name} on {host:?}: no pass\n{}", explain(device)))
}

/// Little-endian bytes of words.
fn bytes_of(words: &[u32]) -> Vec<u8> {
    words_bytes(words)
}

#[test]
fn the_packed_index_decode_writes_the_same_indices_on_both_hosts() {
    const WHAT: &str = "packed indices";
    if !ready(WHAT) {
        return;
    }
    // At bias 8: a header of two blocks and five triangle dwords, two block records (bases 3 and 65,536 + 2), the
    // triangles (corners and block), then 16-bit indices; seven triangles asked, so the last two are past the
    // triangle dwords and the last pair has a second triangle of 0 0 0.
    let mut ib = vec![0xffff_ffffu32, 0xffff_ffff, 2 | 0xabc0_0000, 5, 0];
    ib.extend([0, 3, 0, 0]);
    ib.extend([1 << 14, 2, 0, 0]);
    let tri = |c: [u32; 3], block: u32| c[0] | c[1] << 7 | c[2] << 14 | block << 21;
    ib.extend([
        tri([0, 1, 2], 0),
        tri([3, 4, 5], 1),
        tri([6, 0, 7], 0),
        tri([2, 2, 2], 1),
        tri([9, 8, 1], 0),
    ]);
    let indices: Vec<u32> = (0..40u32)
        .map(|i| (1000 + i * 7) | (2000 + i * 11) << 16)
        .collect();
    ib.extend(&indices);
    // Block 1's indices, 65,538 in (dword 18 + 65,538 / 2), inside the buffer: a read past the end of a root view's
    // buffer is undefined on D3D12, and on the Vulkan host, where a root view is an address, it can fault the card,
    // which then reports every timeline at its greatest value.
    ib.resize(18 + 65_538 / 2, 0);
    ib.extend((0..64u32).map(|i| (3000 + i * 13) | (4000 + i * 17) << 16));
    let ib_bytes = ib.len() as u32 * 4 - 8;
    let results = run(|host, device| {
        let pass = rt_pass(
            device,
            host,
            "rt_decode",
            crate::rt::DECODE,
            &crate::rt::DECODE_ROOT,
        );
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let src = upload(device, &ib);
        let (plain, _a) = written(device, &l, &[0; 16]);
        let (swapped, _b) = written(device, &l, &[0; 16]);
        dispatch(
            &l,
            &pass.root,
            &pass.pso,
            &[7, 0, 8, 65_536, ib_bytes],
            &[View::Srv(&src), View::Uav(&plain)],
            1,
        );
        dispatch(
            &l,
            &pass.root,
            &pass.pso,
            &[7, 1, 8, 65_536, ib_bytes],
            &[View::Srv(&src), View::Uav(&swapped)],
            1,
        );
        finish(device, &l, &[(&plain, 16), (&swapped, 16)])
    });
    if let Some(out) = same(WHAT, &results) {
        assert_ne!(out[0], out[1]);
        // Triangle 1 (corners 3 4 5 of block 1) reads the indices at block 1's base.
        assert_eq!(out[0][2], 3026 | 4034 << 16);
        // Triangles 5 and 6 are past the triangle dwords.
        assert_eq!(&out[0][9..12], [0, 0, 0]);
    }
}

#[test]
fn the_quantised_positions_decode_alike_on_both_hosts_to_within_a_unit_in_the_last_place() {
    const WHAT: &str = "quantised positions";
    if !ready(WHAT) {
        return;
    }
    // At bias 4: the offset and a mode word, the scale at +16, then 70 vertices of two dwords at a stride of 12.
    let header = |mode: u32| {
        let mut h = vec![0u32];
        h.extend([1.5f32, -2.25, 1000.125].map(f32::to_bits));
        h.push(mode);
        h.extend([0.001f32, 0.5, -0.0371].map(f32::to_bits));
        h.push(0);
        h.extend(words(70 * 3, 5));
        h
    };
    let results = run(|host, device| {
        let pass = rt_pass(
            device,
            host,
            "rt_positions",
            crate::rt::POSITIONS,
            &crate::rt::POSITIONS_ROOT,
        );
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let mut outs = Vec::new();
        let mut keep = Vec::new();
        for mode in [0, 1, 2] {
            let src = upload(device, &header(mode));
            let (out, a) = written(device, &l, &[0; 70 * 3]);
            dispatch(
                &l,
                &pass.root,
                &pass.pso,
                &[70, 12, 4, 0],
                &[View::Srv(&src), View::Uav(&out)],
                2,
            );
            outs.push(out);
            keep.extend([src, a]);
        }
        let refs: Vec<(&ID3D12Resource, usize)> = outs.iter().map(|b| (b, 70 * 3)).collect();
        finish(device, &l, &refs)
    });
    // `q * scale + offset` may be one fused multiply-add on one host and two roundings on the other (D3D12's `mad`
    // and SPIR-V's separate multiply and add both allow either): within one unit in the last place.
    if let Some((d3d, vk)) = both(WHAT, results) {
        for (mode, (a, b)) in d3d.iter().zip(&vk).enumerate() {
            close(&format!("{WHAT}, mode {mode}"), a, b, 1);
        }
    }
}

#[test]
fn the_instances_get_their_host_structures_and_misses_are_counted_alike_on_both_hosts() {
    const WHAT: &str = "instances with their copies";
    if !ready(WHAT) {
        return;
    }
    // Four (title, host) pairs sorted by title address (high word first), and each one's copy.
    let pairs: [([u32; 2], [u32; 2]); 4] = [
        ([0x1000, 0x1], [0xaaa0, 0x77]),
        ([0x2000, 0x1], [0xbbb0, 0x77]),
        ([0x0500, 0x2], [0xccc0, 0x77]),
        ([0x9000, 0x2], [0xddd0, 0x77]),
    ];
    let mut table = vec![0u32];
    for (title, host) in pairs {
        table.extend(title);
        table.extend(host);
    }
    let copies = [0u32, 40, 80, 120];
    // Seven instances at bias 4: found, not found, none, found (the last pair), found, flags byte 0xC0, not found.
    let blas = [
        [0x2000u32, 1],
        [0x3000, 1],
        [0, 0],
        [0x9000, 2],
        [0x1000, 1],
        [0x0500, 2],
        [0x0500, 3],
    ];
    let mut src = vec![0u32];
    for (i, b) in blas.iter().enumerate() {
        let mut d: Vec<u32> = words(16, 20 + i as u32);
        d[13] = 0xC000_0000 | i as u32;
        d[14] = b[0];
        d[15] = b[1];
        src.extend(d);
    }
    let results = run(|host, device| {
        let pass = rt_pass(
            device,
            host,
            "rt_instances",
            crate::rt::INSTANCES,
            &crate::rt::INSTANCES_ROOT,
        );
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let s = upload(device, &src);
        let t = upload(device, &table[1..]);
        let c = upload(device, &copies);
        let (out, _a) = written(device, &l, &[0; 7 * 16]);
        let (misses, _b) = written(device, &l, &[0; 1]);
        let (array, _c) = written(device, &l, &[0; 7]);
        dispatch(
            &l,
            &pass.root,
            &pass.pso,
            &[7, 4, 4, 0],
            &[
                View::Srv(&s),
                View::Srv(&t),
                View::Srv(&c),
                View::Uav(&out),
                View::Uav(&misses),
                View::Uav(&array),
            ],
            1,
        );
        finish(device, &l, &[(&out, 7 * 16), (&misses, 1), (&array, 7)])
    });
    if let Some(out) = same(WHAT, &results) {
        assert_eq!(out[1], [2]);
        assert_eq!(out[2], [40, u32::MAX, u32::MAX, 120, 0, 80, u32::MAX]);
        assert_eq!(&out[0][14..16], [0xbbb0, 0x77]);
        assert_eq!(
            out[0][13] >> 24,
            0,
            "the flags byte is cut to D3D12's four instance flags"
        );
    }
}

/// A vertex buffer in DXGI format `format` of `n` vertices at `stride`, from `seed`.
fn vertices(format: u32, n: usize, stride: usize, seed: u32) -> Vec<u8> {
    let raw = bytes_of(&words(n * stride / 4 + 4, seed));
    let mut out = raw.clone();
    if format == 6 {
        // Floats: finite ones.
        for v in 0..n {
            for c in 0..3 {
                let f = (v * 3 + c) as f32 * 0.375 - 7.0;
                out[v * stride + c * 4..][..4].copy_from_slice(&f.to_le_bytes());
            }
        }
    }
    if format == 10 || format == 34 {
        // Halves: finite ones (an exponent below 31).
        for h in out.chunks_exact_mut(2) {
            h[1] &= 0x7b;
        }
    }
    out
}

#[test]
fn the_triangle_positions_of_every_vertex_format_match_on_both_hosts_to_within_a_unit_in_the_last_place()
 {
    const WHAT: &str = "triangle positions";
    if !ready(WHAT) {
        return;
    }
    // One geometry a format the builds take (and one they do not, written as zeros), three triangles each: the first
    // by 16-bit indices, the second by 32-bit ones, the rest by vertices in threes; every third placed by a
    // transform.
    let formats = [6u32, 10, 34, 13, 37, 11, 35, 24, 28, 31, 49, 51, 2];
    let geometries = formats.len() as u32;
    let stride = 12;
    let indices16: Vec<u32> = as_words(
        &[2u16, 0, 1, 5, 4, 3, 8, 7, 6]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let indices32: Vec<u32> = vec![7, 7, 7, 0, 8, 4, 20, 1, 2];
    let transform: Vec<u32> = [
        0.5f32, 0.25, 0.0, 10.0, 0.0, 2.0, 0.125, -3.0, 1.0, 0.0, -1.0, 0.75,
    ]
    .map(f32::to_bits)
    .to_vec();
    let area = 4 * (geometries + 2);
    let results = run(|host, device| {
        let pass = rt_pass(
            device,
            host,
            "rt_triangles",
            crate::rt::TRIANGLES,
            &crate::rt::TRIANGLES_ROOT,
        );
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let words_out = (area / 4) as usize + 9 * 3 * formats.len();
        let (out, _a) = written(device, &l, &vec![0; words_out]);
        let ib16 = upload(device, &[&[0u32][..], &indices16].concat());
        let ib32 = upload(device, &[&[0u32, 0][..], &indices32].concat());
        let tf = upload(device, &[&[0u32; 3][..], &transform].concat());
        let mut keep = Vec::new();
        for (g, &format) in formats.iter().enumerate() {
            let g = g as u32;
            let vb = upload(
                device,
                &as_words(&[&[0u8; 8][..], &vertices(format, 9, stride, g)].concat()),
            );
            let (index_size, ib, ibias) = match g {
                0 => (2, &ib16, 4),
                1 => (4, &ib32, 8),
                _ => (0, &ib16, 0),
            };
            let transform = u32::from(g % 3 == 2);
            let constants = [
                3,
                3 * g,
                g,
                geometries,
                format,
                stride as u32,
                9,
                8,
                index_size,
                ibias,
                transform,
                12,
                64,
                0,
                0,
                0,
            ];
            dispatch(
                &l,
                &pass.root,
                &pass.pso,
                &constants,
                &[
                    View::Srv(&vb),
                    View::Srv(ib),
                    View::Srv(&tf),
                    View::Uav(&out),
                ],
                1,
            );
            keep.push(vb);
        }
        finish(device, &l, &[(&out, words_out)]).remove(0)
    });
    // Integers to floats by division by 2^n - 1 and the transform's dot products may round differently where one
    // host fuses a multiply and an add and the other does not: within one unit in the last place.
    if let Some((d3d, vk)) = both(WHAT, results) {
        let header = (area / 4) as usize;
        assert_eq!(d3d[..header], vk[..header], "{WHAT}: the header");
        close(WHAT, &d3d[header..], &vk[header..], 1);
        assert_eq!(d3d[0], geometries);
        assert!(
            d3d[header + 9 * 3 * 12..].iter().all(|&w| w == 0),
            "an unknown format is written as zeros"
        );
    }
}

#[test]
fn the_pool_copy_moves_the_same_bytes_on_both_hosts() {
    const WHAT: &str = "copies of positions";
    if !ready(WHAT) {
        return;
    }
    let pool = words(1024, 3);
    let results = run(|host, device| {
        let pass = rt_pass(
            device,
            host,
            "rt_copy",
            crate::rt::COPY,
            &crate::rt::COPY_ROOT,
        );
        let (_allocator, l) = list(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let (buffer, _a) = written(device, &l, &pool);
        // 100 quads from byte 16 to byte 2048, 64 threads stepping.
        dispatch(
            &l,
            &pass.root,
            &pass.pso,
            &[16, 2048, 100, 64],
            &[View::Uav(&buffer)],
            1,
        );
        finish(device, &l, &[(&buffer, 1024)]).remove(0)
    });
    if let Some(out) = same(WHAT, &results) {
        assert_eq!(out[512..512 + 400], pool[4..404]);
        assert_eq!(out[..512], pool[..512]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The passes that read textures or draw: made on both hosts now; their dispatches and draws wait for the Vulkan
// host's textures, views, heaps and draws.

#[test]
fn the_frame_generation_and_sharpening_pipelines_are_made_on_both_hosts() {
    const WHAT: &str = "texture passes' pipelines";
    if !ready(WHAT) {
        return;
    }
    let results = run(|host, device| {
        let vulkan = host == Host::Vulkan;
        let root = crate::mvfg::root_signature(device).unwrap();
        let mvfg = crate::mvfg::pipelines(device, &root, vulkan)
            .unwrap_or_else(|e| panic!("{e}\n{}", explain(device)));
        let root = crate::sharpen::root_signature(device).unwrap();
        for hdr in [false, true] {
            crate::sharpen::pipeline(device, &root, vulkan, hdr)
                .unwrap_or_else(|e| panic!("NIS: {e}\n{}", explain(device)));
        }
        mvfg.len()
    });
    same(WHAT, &results);
}

#[test]
fn the_graphics_passes_pipelines_are_made_on_both_hosts() {
    const WHAT: &str = "graphics passes' pipelines";
    if !ready(WHAT) {
        return;
    }
    let results = run(|host, device| {
        let vulkan = host == Host::Vulkan;
        for (steps, format) in [
            (true, DXGI_FORMAT_D32_FLOAT),
            (false, DXGI_FORMAT_D32_FLOAT),
            (true, DXGI_FORMAT_D16_UNORM),
        ] {
            crate::host::plane_pipeline(device, vulkan, steps, format)
                .unwrap_or_else(|e| panic!("depth plane: {e}\n{}", explain(device)));
        }
        let root = crate::planes::root_signature(device).unwrap();
        for (format, blend) in [
            (DXGI_FORMAT_R8G8B8A8_UNORM, false),
            (DXGI_FORMAT_R10G10B10A2_UNORM, true),
        ] {
            crate::planes::pipeline(device, &root, vulkan, format, blend)
                .unwrap_or_else(|e| panic!("planes: {e}\n{}", explain(device)));
        }
        let pass =
            crate::overlay::blend::make(device, vulkan).unwrap_or_else(|e| panic!("overlay: {e}"));
        for format in [DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT] {
            crate::overlay::blend::create(device, &pass, format)
                .unwrap_or_else(|e| panic!("overlay: {e}\n{}", explain(device)));
        }
        true
    });
    same(WHAT, &results);
}

mod drawn;
