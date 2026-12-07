//! Synthetic console compute containers for the page-directory tests, the
//! programs in them and what each must leave in memory.

use larp_shader::emit::MEMORY_FAULTS;

/// Packages GFX10 instructions and one four-DWORD root-constants parameter
/// (input and output guest addresses) using the layouts in `native.rs`.
pub(crate) fn boundary_container(
    code: &[u32],
    vgprs: u16,
    rsrc2: u32,
    threads: [u32; 3],
) -> Vec<u8> {
    fn write_word(bytes: &mut [u8], at: usize, value: u32) {
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn write_qword(bytes: &mut [u8], at: usize, value: u64) {
        bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }

    const COMPUTE_RECORD: usize = 0x68;
    const STAGE_DATA: usize = COMPUTE_RECORD + 0x54;
    const ROOT_LAYOUT: usize = STAGE_DATA + 0x34;
    const CODE: usize = ROOT_LAYOUT + 20;

    let mut payload = vec![0; CODE];
    write_qword(&mut payload, 0, 6);
    for slot in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
        write_qword(&mut payload, slot, 0xDEAD_BEEF_DEAD_BEEF);
    }
    write_qword(&mut payload, 0x60, COMPUTE_RECORD as u64);
    write_qword(&mut payload, COMPUTE_RECORD, CODE as u64);
    write_qword(&mut payload, COMPUTE_RECORD + 8, (code.len() * 4) as u64);
    write_word(&mut payload, COMPUTE_RECORD + 0x14, 1 << 5); // Wave32.
    write_qword(&mut payload, COMPUTE_RECORD + 0x28, ROOT_LAYOUT as u64);
    write_word(&mut payload, COMPUTE_RECORD + 0x38, 1);
    write_word(&mut payload, COMPUTE_RECORD + 0x50, u32::from(vgprs));
    write_word(&mut payload, STAGE_DATA + 0x24, rsrc2);
    for (axis, size) in threads.into_iter().enumerate() {
        write_word(&mut payload, STAGE_DATA + 0x28 + 4 * axis, size);
    }
    write_word(&mut payload, ROOT_LAYOUT + 8, 4); // s[0:3].
    payload.extend(code.iter().flat_map(|word| word.to_le_bytes()));

    let mut fssm = b"FSSM".to_vec();
    fssm.extend(0x101_u32.to_le_bytes());
    fssm.extend((payload.len() as u64).to_le_bytes());
    fssm.extend(payload);
    let mut compressed = vec![0; zlib_rs::compress_bound(fssm.len())];
    let (packed, status) = zlib_rs::compress_slice(&mut compressed, &fssm, Default::default());
    assert_eq!(status, zlib_rs::ReturnCode::Ok);

    const DXIL_PART: usize = 36;
    const PART_DATA: usize = DXIL_PART + 8;
    const XDAT: usize = PART_DATA + 24;
    const NATIVE_BLOB: usize = XDAT + 24;

    let mut container = vec![0; NATIVE_BLOB];
    container[..4].copy_from_slice(b"DXBC");
    write_word(&mut container, 20, 1); // Container version.
    write_word(&mut container, 28, 1);
    write_word(&mut container, 32, DXIL_PART as u32);
    container[DXIL_PART..DXIL_PART + 4].copy_from_slice(b"DXIL");
    write_word(&mut container, PART_DATA, 0x50066); // Compute SM 6.6.
    container[PART_DATA + 8..PART_DATA + 12].copy_from_slice(b"DXIL");
    write_word(&mut container, PART_DATA + 12, 0x106);
    container[XDAT..XDAT + 4].copy_from_slice(b"XDAT");
    write_word(&mut container, XDAT + 4, 1);
    write_word(&mut container, XDAT + 8, 0x24);
    write_word(&mut container, XDAT + 12, 0x0d); // Native code.
    write_word(&mut container, XDAT + 16, (NATIVE_BLOB - PART_DATA) as u32);
    write_word(&mut container, XDAT + 20, (24 + packed.len()) as u32);
    container.extend(b"XBCH");
    container.extend(3_u32.to_le_bytes());
    container.extend((packed.len() as u64).to_le_bytes());
    container.extend((fssm.len() as u64).to_le_bytes());
    container.extend_from_slice(packed);

    let size = container.len().next_multiple_of(4);
    container.resize(size, 0);
    write_word(&mut container, 24, size as u32);
    write_word(&mut container, DXIL_PART + 4, (size - PART_DATA) as u32);
    write_word(
        &mut container,
        PART_DATA + 4,
        ((size - PART_DATA) / 4) as u32,
    );
    container
}

pub(crate) const PAGE_WORDS: usize = 0x4000;
pub(crate) const PAGE_BYTES: u64 = 0x1_0000;
// Make the incorrect use of the first UAV past its guest page deterministic.
pub(crate) const VIEW_WORDS: usize = PAGE_WORDS + 16;
pub(crate) const OUTPUT_WORDS: usize = 16;
pub(crate) const OUTPUT_ADDRESS: u64 = 0x2_0000;
pub(crate) const UNWRITTEN: u32 = 0xCDCD_CDCD;
pub(crate) const STORE_BASE: u32 = 0xC000_0100;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Operation {
    GlobalLoad,
    GlobalStore,
    ScalarLoad,
}

/// Encode only the guest instructions needed by the fixture. The console
/// root constants are s[0:1] (address under test) and s[2:3] (load result).
pub(crate) fn boundary_shader(op: Operation, width: u8, active: bool) -> Vec<u8> {
    const NULL: u32 = 125;
    const EXEC_LO: u32 = 126;
    let mut code = Vec::new();
    let v_mov = |dst: u32, src: u32| 0x7E00_0200 | dst << 17 | src;
    let s_mov = |dst: u32, src: u32| 0xBE80_0300 | dst << 16 | src;
    let global = |opcode: u32, addr: u32, data: u32, dst: u32, offset: u32| {
        [
            0xDC00_8000 | opcode << 18 | offset,
            dst << 24 | NULL << 16 | data << 8 | addr,
        ]
    };
    let vector_width = || match width {
        2 => 1,
        3 => 3,
        4 => 2,
        _ => unreachable!(),
    };
    if op != Operation::ScalarLoad {
        code.extend([v_mov(0, 0), v_mov(1, 1)]);
    }
    if op == Operation::GlobalStore || !active {
        for k in 0..u32::from(width) {
            code.extend([v_mov(4 + k, 255), STORE_BASE + k]);
        }
    }
    if !active {
        // Save EXEC and keep lanes whose dynamically supplied address low
        // word is zero. The test deliberately passes a nonzero low word.
        code.push(s_mov(4, EXEC_LO));
        code.push(0x7C00_0000 | 0xD2 << 17 | 128); // v_cmpx_eq_u32 0, v0
    }
    match op {
        Operation::GlobalLoad => code.extend(global(0x0C + vector_width(), 0, 0, 4, 0)),
        Operation::GlobalStore => code.extend(global(0x1C + vector_width(), 0, 4, 0, 0)),
        Operation::ScalarLoad => {
            assert!(active && matches!(width, 2 | 4 | 8 | 16));
            // s_load_dwordxN s[8:...], s[0:1], 0
            code.extend([0xF400_0000 | width.ilog2() << 18 | 8 << 6, NULL << 25]);
        }
    }
    if !active {
        code.push(s_mov(EXEC_LO, 4));
    }
    if op != Operation::GlobalStore {
        code.extend([0xBF8C_0000, v_mov(2, 2), v_mov(3, 3)]); // s_waitcnt 0
        for k in 0..u32::from(width) {
            if op == Operation::ScalarLoad {
                code.push(v_mov(4 + k, 8 + k));
            }
            // Individual stores keep the observation independent of the
            // vector lowering under test.
            code.extend(global(0x1C, 2, 4 + k, 0, 4 * k));
        }
    }
    code.push(0xBF81_0000); // s_endpgm
    boundary_container(&code, 4 + u16::from(width), 4 << 1, [1, 1, 1])
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Case {
    pub(crate) op: Operation,
    pub(crate) width: u8,
    pub(crate) before_boundary: usize,
    pub(crate) boundary: u64,
    pub(crate) resident: bool,
    pub(crate) active: bool,
}

impl Case {
    pub(crate) fn resident_load() -> Self {
        Self {
            op: Operation::GlobalLoad,
            width: 2,
            before_boundary: 1,
            boundary: 1 << 32,
            resident: true,
            active: true,
        }
    }

    pub(crate) fn address(self) -> u64 {
        self.boundary - (4 * self.before_boundary) as u64
    }

    pub(crate) fn initial(self) -> [Vec<u32>; 4] {
        [
            (0..VIEW_WORDS as u32).map(|i| 0xA000_0000 + i).collect(),
            (0..VIEW_WORDS as u32).map(|i| 0xB000_0000 + i).collect(),
            vec![UNWRITTEN; OUTPUT_WORDS],
            vec![0; MEMORY_FAULTS as usize],
        ]
    }

    pub(crate) fn expected(self, mut data: [Vec<u32>; 4]) -> [Vec<u32>; 4] {
        for k in 0..usize::from(self.width) {
            let index = PAGE_WORDS - self.before_boundary + k;
            let (page, word) = (index / PAGE_WORDS, index % PAGE_WORDS);
            let mapped = page == 0 || self.resident;
            if self.active && !mapped {
                let page = (self.boundary / PAGE_BYTES) as u32;
                data[3][(page % (MEMORY_FAULTS - 1) + 1) as usize] = page;
            }
            let store = STORE_BASE + k as u32;
            match self.op {
                Operation::GlobalStore if self.active && mapped => data[page][word] = store,
                Operation::GlobalStore => (),
                _ => {
                    data[2][k] = match (self.active, mapped) {
                        (false, _) => store,
                        (true, false) => 0,
                        (true, true) => data[page][word],
                    };
                }
            }
        }
        data
    }
}
