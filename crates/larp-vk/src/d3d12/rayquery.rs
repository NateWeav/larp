//! Reads of a ray query's committed intersection, made safe when nothing
//! was committed.
//!
//! D3D12 lets a shader read the committed intersection's instance index,
//! instance ID, hit-group contribution, geometry index, primitive index,
//! barycentrics, facing and object-space values after a walk that
//! committed nothing: the values are undefined, the read is harmless.
//! HLSL compiled to SPIR-V (DXC) and the translator's SPIR-V keep those
//! reads as they are, and in SPIR-V they are undefined *behaviour*
//! (`SPV_KHR_ray_query`: "If Intersection is RayQueryCommittedIntersectionKHR,
//! behavior is undefined if there is no current committed intersection").
//! AMD's driver reads the committed instance's node at address 0 when the
//! walk went through a top level of no instances, and the device is lost
//! with a page fault at 0x0. The layer's replacement programs read those
//! fields after every trace, hit or miss, and trace through an empty top
//! level of the layer's until the title has built its own.
//!
//! So every module with ray queries has each such read of the committed
//! intersection replaced by a call to a function of its own that asks the
//! committed intersection's type first and reads only where there is one,
//! giving a null value (0, false, zero vectors) where there is none, as a
//! D3D12 shader may get. The committed `T` (the ray's `TMax` where nothing
//! was committed, held by the query itself) and type are read as they
//! are; reads of the candidate intersection, which a shader makes only
//! while `Proceed` says there is one, are left alone.

use std::collections::HashMap;

/// `OpCapability RayQueryKHR`.
const CAP_RAY_QUERY: u32 = 4472;

/// `OpRayQueryGetIntersectionTypeKHR`.
const OP_INTERSECTION_TYPE: u32 = 4479;

/// The reads of an intersection that are undefined behaviour without one:
/// instance custom index, instance ID, hit-group record offset, geometry
/// index, primitive index, barycentrics, front face, object-space ray
/// direction and origin, object-to-world and world-to-object, and the
/// triangle's vertex positions (`SPV_KHR_ray_tracing_position_fetch`).
const GUARDED: [u32; 12] = [
    6019, 6020, 6021, 6022, 6023, 6024, 6025, 6027, 6028, 6031, 6032, 5340,
];

// The opcodes the rewrite reads or writes.
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_NULL: u32 = 46;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_VARIABLE: u32 = 59;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_I_NOT_EQUAL: u32 = 171;
const OP_PHI: u32 = 245;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN_VALUE: u32 = 254;

fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(operands.len() + 1);
    v.push(((operands.len() as u32 + 1) << 16) | op);
    v.extend_from_slice(operands);
    v
}

/// The module's instructions: where each starts and its word count;
/// `None` for words that are not a module.
fn instructions(words: &[u32]) -> Option<Vec<(usize, usize)>> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            return None;
        }
        out.push((at, n));
        at += n;
    }
    Some(out)
}

/// `words` with every read of a committed intersection that needs one
/// ([`GUARDED`]) made through a function that reads it only where there
/// is one (the module's notes); `None` where the module has no such read
/// (no ray queries, or none of those reads) or cannot be read.
pub fn guard_committed_reads(words: &[u32]) -> Option<Vec<u32>> {
    let list = instructions(words)?;
    let op = |&(at, _): &(usize, usize)| words[at] & 0xffff;
    let w = |&(at, n): &(usize, usize)| &words[at..at + n];
    if !list
        .iter()
        .any(|i| op(i) == OP_CAPABILITY && w(i).get(1) == Some(&CAP_RAY_QUERY))
    {
        return None;
    }
    // What the declarations and the functions hold that the rewrite needs.
    let mut bool_ty = None;
    let mut uint_ty = None;
    let mut fn_tys: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut ones: Vec<u32> = Vec::new();
    let mut ptr_of: HashMap<u32, u32> = HashMap::new();
    let mut first_function = None;
    for (k, i) in list.iter().enumerate() {
        let v = w(i);
        match op(i) {
            OP_TYPE_BOOL if v.len() == 2 => bool_ty = Some(v[1]),
            OP_TYPE_INT if v.len() == 4 && v[2] == 32 && v[3] == 0 => uint_ty = Some(v[1]),
            OP_TYPE_FUNCTION if v.len() >= 3 => {
                fn_tys.insert(v[2..].to_vec(), v[1]);
            }
            OP_CONSTANT if v.len() == 4 && v[3] == 1 => ones.push(v[2]),
            OP_VARIABLE | OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_FUNCTION_PARAMETER
                if v.len() >= 3 =>
            {
                ptr_of.insert(v[2], v[1]);
            }
            OP_FUNCTION => {
                first_function.get_or_insert(k);
            }
            _ => {}
        }
    }
    let first_function = first_function?;
    // The reads to guard: (instruction, opcode, result type, the query's
    // pointer type, the committed operand).
    let mut reads = Vec::new();
    for (k, i) in list.iter().enumerate().skip(first_function) {
        let v = w(i);
        if GUARDED.contains(&op(i)) && v.len() == 5 && ones.contains(&v[4]) {
            let Some(&ptr) = ptr_of.get(&v[3]) else {
                continue;
            };
            reads.push((k, op(i), v[1], ptr, v[4]));
        }
    }
    if reads.is_empty() {
        return None;
    }
    let mut bound = words[3];
    let mut fresh = || {
        let id = bound;
        bound += 1;
        id
    };
    let mut globals: Vec<u32> = Vec::new();
    let bool_ty = bool_ty.unwrap_or_else(|| {
        let id = fresh();
        globals.extend(inst(OP_TYPE_BOOL, &[id]));
        id
    });
    let uint_ty = uint_ty.unwrap_or_else(|| {
        let id = fresh();
        globals.extend(inst(OP_TYPE_INT, &[id, 32, 0]));
        id
    });
    let zero = fresh();
    globals.extend(inst(OP_CONSTANT, &[uint_ty, zero, 0]));
    let mut nulls: HashMap<u32, u32> = HashMap::new();
    let mut guards: HashMap<(u32, u32, u32, u32), u32> = HashMap::new();
    let mut functions: Vec<u32> = Vec::new();
    let mut calls: HashMap<usize, u32> = HashMap::new();
    for &(k, opcode, ty, ptr, one) in &reads {
        let key = (opcode, ty, ptr, one);
        let f = match guards.get(&key) {
            Some(&f) => f,
            None => {
                let null = *nulls.entry(ty).or_insert_with(|| {
                    let id = fresh();
                    globals.extend(inst(OP_CONSTANT_NULL, &[ty, id]));
                    id
                });
                let sig = vec![ty, ptr];
                let fn_ty = match fn_tys.get(&sig) {
                    Some(&t) => t,
                    None => {
                        let id = fresh();
                        globals.extend(inst(OP_TYPE_FUNCTION, &[id, ty, ptr]));
                        fn_tys.insert(sig, id);
                        id
                    }
                };
                let (f, q, entry, then, merge) = (fresh(), fresh(), fresh(), fresh(), fresh());
                let (kind, has, value, result) = (fresh(), fresh(), fresh(), fresh());
                for i in [
                    inst(OP_FUNCTION, &[ty, f, 0, fn_ty]),
                    inst(OP_FUNCTION_PARAMETER, &[ptr, q]),
                    inst(OP_LABEL, &[entry]),
                    inst(OP_INTERSECTION_TYPE, &[uint_ty, kind, q, one]),
                    inst(OP_I_NOT_EQUAL, &[bool_ty, has, kind, zero]),
                    inst(OP_SELECTION_MERGE, &[merge, 0]),
                    inst(OP_BRANCH_CONDITIONAL, &[has, then, merge]),
                    inst(OP_LABEL, &[then]),
                    inst(opcode, &[ty, value, q, one]),
                    inst(OP_BRANCH, &[merge]),
                    inst(OP_LABEL, &[merge]),
                    inst(OP_PHI, &[ty, result, value, then, null, entry]),
                    inst(OP_RETURN_VALUE, &[result]),
                    inst(OP_FUNCTION_END, &[]),
                ] {
                    functions.extend(i);
                }
                guards.insert(key, f);
                f
            }
        };
        calls.insert(k, f);
    }
    let mut out = Vec::with_capacity(words.len() + globals.len() + functions.len());
    out.extend_from_slice(&words[..5]);
    out[3] = bound;
    for (k, i) in list.iter().enumerate() {
        if k == first_function {
            out.extend_from_slice(&globals);
        }
        match calls.get(&k) {
            // `%r = OpFunctionCall %T %guard %q` in place of the read.
            Some(&f) => {
                let v = w(i);
                out.extend(inst(OP_FUNCTION_CALL, &[v[1], v[2], f, v[3]]));
            }
            None => out.extend_from_slice(w(i)),
        }
    }
    out.extend(functions);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_module_without_ray_queries_is_left_alone() {
        let mut m = vec![0x0723_0203, 0x0001_0600, 0, 4, 0];
        m.extend(inst(OP_CAPABILITY, &[1]));
        assert!(guard_committed_reads(&m).is_none());
        assert!(guard_committed_reads(&[1, 2, 3]).is_none());
    }
}
