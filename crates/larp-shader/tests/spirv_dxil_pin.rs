//! The D3D12 output stays what it was: the DXIL of synthetic console
//! programs, pinned by hash. A change to the SPIR-V writer must not move
//! these; a deliberate change to the DXIL translation updates them.

#[path = "page_boundaries/page_boundary_input.rs"]
#[allow(dead_code)]
mod page_boundary_input;

use page_boundary_input::boundary_container;

/// `v_mov_b32 vdst, src` (VOP1).
fn v_mov(dst: u32, src: u32) -> u32 {
    0x7E00_0200 | dst << 17 | src
}

/// VOP2 `op vdst, src0, vsrc1`.
fn vop2(op: u32, dst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | dst << 17 | vsrc1 << 9 | src0
}

/// `global_store_dword v[addr:addr+1], vdata, off offset:offset`.
fn global_store(addr: u32, data: u32, offset: u32) -> [u32; 2] {
    [
        0xDC00_8000 | 0x1C << 18 | offset,
        125 << 16 | data << 8 | addr,
    ]
}

/// `global_load_dword vdst, v[addr:addr+1], off`.
fn global_load(addr: u32, dst: u32) -> [u32; 2] {
    [0xDC00_8000 | 0x0C << 18, dst << 24 | 125 << 16 | addr]
}

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT: u32 = 0xBF8C_0000;

/// The programs: arithmetic on the root constants, stored through the
/// address in `s[2:3]`; a load from the address in `s[0:1]`.
fn programs() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    // v0..v3 = s0..s3 (VGPR 256+ is a VGPR source, 0..105 an SGPR).
    let prologue = [v_mov(0, 0), v_mov(1, 1), v_mov(2, 2), v_mov(3, 3)];
    // add, sub, mul_lo (u24), and, or, xor, lshl, lshr
    for op in [0x25, 0x26, 0x09, 0x1B, 0x1C, 0x1D, 0x1A, 0x16] {
        let mut code = prologue.to_vec();
        code.push(vop2(op, 4, 256, 1));
        code.extend(global_store(2, 4, 0));
        code.push(S_ENDPGM);
        out.push(boundary_container(&code, 8, 4 << 1, [64, 1, 1]));
    }
    // float add, mul, max, min
    for op in [0x03, 0x08, 0x10, 0x0F] {
        let mut code = prologue.to_vec();
        code.push(vop2(op, 4, 256, 1));
        code.extend(global_store(2, 4, 4));
        code.push(S_ENDPGM);
        out.push(boundary_container(&code, 8, 4 << 1, [32, 1, 1]));
    }
    let mut code = prologue.to_vec();
    code.extend(global_load(0, 4));
    code.push(S_WAITCNT);
    code.extend(global_store(2, 4, 0));
    code.push(S_ENDPGM);
    out.push(boundary_container(&code, 8, 4 << 1, [1, 1, 1]));
    out
}

/// The hash of each program's DXIL, or of its refusal.
fn hashes() -> Vec<String> {
    programs()
        .iter()
        .map(|c| match larp_shader::emit::translate(c) {
            Ok(shader) => blake3::hash(&shader.dxil).to_hex()[..16].to_owned(),
            Err(e) => format!("refused: {e}"),
        })
        .collect()
}

#[test]
fn the_dxil_of_synthetic_programs_is_unchanged() {
    // Reference: upstream 3c5225dc without the SPIR-V writer.
    let pinned = [
        "90ef8476a328de37",
        "181d0c4b0dc14b9f",
        "45e9e9dc332e3680",
        "06ee0b88f6239322",
        "286f5ecf57a2d6eb",
        "2913aa7b9ef3edc6",
        "3b4419c76b3c4f62",
        "cf6c871a6b6d7a09",
        "a8e424a58e004ebe",
        "774e595864fcc6d2",
        "1594a79848b159bb",
        "1b5e619a7652aca3",
        "3d0cac8f7fd64693",
    ];
    assert_eq!(hashes(), pinned);
}
