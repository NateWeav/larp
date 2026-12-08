//! A small SPIR-V assembler for the tests' shaders, which naga cannot
//! write: push constants holding `PhysicalStorageBuffer` pointers, a block
//! of root arguments read through its address, runtime arrays of
//! descriptors in the heap's set.
//!
//! The text is `spirv-as`'s: one instruction a line, `%name = OpXxx`
//! for a result, ids by name, numbers, quoted strings, and enumerants by
//! name. Only the opcodes and enumerants the tests use are known; anything
//! else panics with the line. Ids are numbered in the order they first
//! appear. 32-bit constants only. Instructions before the first function
//! are put in the sections SPIR-V's logical layout wants (capabilities,
//! memory model, entry points, modes, debug, annotations, the rest), each
//! in the order written, so a text may declare a type's decorations next
//! to it.

const OPS: &[(&str, u32)] = &[
    ("OpName", 5),
    ("OpExtension", 10),
    ("OpExtInstImport", 11),
    ("OpMemoryModel", 14),
    ("OpEntryPoint", 15),
    ("OpExecutionMode", 16),
    ("OpCapability", 17),
    ("OpTypeVoid", 19),
    ("OpTypeBool", 20),
    ("OpTypeInt", 21),
    ("OpTypeFloat", 22),
    ("OpTypeVector", 23),
    ("OpTypeImage", 25),
    ("OpTypeSampler", 26),
    ("OpTypeSampledImage", 27),
    ("OpTypeArray", 28),
    ("OpTypeRuntimeArray", 29),
    ("OpTypeStruct", 30),
    ("OpTypePointer", 32),
    ("OpTypeFunction", 33),
    ("OpConstant", 43),
    ("OpConstantComposite", 44),
    ("OpFunction", 54),
    ("OpFunctionEnd", 56),
    ("OpVariable", 59),
    ("OpLoad", 61),
    ("OpStore", 62),
    ("OpAccessChain", 65),
    ("OpDecorate", 71),
    ("OpMemberDecorate", 72),
    ("OpCompositeConstruct", 80),
    ("OpCompositeExtract", 81),
    ("OpSampledImage", 86),
    ("OpImageSampleExplicitLod", 88),
    ("OpImageFetch", 95),
    ("OpImageWrite", 99),
    ("OpConvertFToU", 109),
    ("OpConvertUToF", 112),
    ("OpBitcast", 124),
    ("OpIAdd", 128),
    ("OpISub", 130),
    ("OpFAdd", 129),
    ("OpFSub", 131),
    ("OpIMul", 132),
    ("OpFMul", 133),
    ("OpUMod", 137),
    ("OpEmitVertex", 218),
    ("OpAtomicIAdd", 234),
    ("OpEndPrimitive", 219),
    ("OpLogicalAnd", 167),
    ("OpIEqual", 170),
    ("OpULessThan", 176),
    ("OpPhi", 245),
    ("OpLoopMerge", 246),
    ("OpBranch", 249),
    ("OpBranchConditional", 250),
    ("OpLabel", 248),
    ("OpReturn", 253),
    ("OpModuleProcessed", 330),
];

const CAPABILITIES: &[(&str, u32)] = &[
    ("Shader", 1),
    ("Geometry", 2),
    ("SampledBuffer", 46),
    ("DrawParameters", 4427),
    ("ShaderNonUniform", 5301),
    ("RuntimeDescriptorArray", 5302),
    ("SampledImageArrayNonUniformIndexing", 5307),
    ("StorageBufferArrayNonUniformIndexing", 5308),
    ("PhysicalStorageBufferAddresses", 5347),
];
const ADDRESSING: &[(&str, u32)] = &[("Logical", 0), ("PhysicalStorageBuffer64", 5348)];
const MEMORY: &[(&str, u32)] = &[("GLSL450", 1)];
const MODELS: &[(&str, u32)] = &[
    ("Vertex", 0),
    ("Geometry", 3),
    ("Fragment", 4),
    ("GLCompute", 5),
];
const MODES: &[(&str, u32)] = &[
    ("Invocations", 0),
    ("OriginUpperLeft", 7),
    ("LocalSize", 17),
    ("Triangles", 22),
    ("OutputVertices", 26),
    ("OutputTriangleStrip", 29),
];
const DECORATIONS: &[(&str, u32)] = &[
    ("Block", 2),
    ("ArrayStride", 6),
    ("BuiltIn", 11),
    ("Flat", 14),
    ("NonWritable", 24),
    ("Location", 30),
    ("Binding", 33),
    ("DescriptorSet", 34),
    ("Offset", 35),
    ("NonUniform", 5300),
];
const BUILTINS: &[(&str, u32)] = &[
    ("Position", 0),
    ("FragCoord", 15),
    ("GlobalInvocationId", 28),
    ("VertexIndex", 42),
    ("InstanceIndex", 43),
    ("BaseVertex", 4424),
    ("BaseInstance", 4425),
];
const STORAGE: &[(&str, u32)] = &[
    ("UniformConstant", 0),
    ("Input", 1),
    ("Output", 3),
    ("Function", 7),
    ("PushConstant", 9),
    ("StorageBuffer", 12),
    ("PhysicalStorageBuffer", 5349),
];
const CONTROL: &[(&str, u32)] = &[("None", 0)];
// `VolatileAligned`: both bits (one word for the two, as the mask is).
const ACCESS: &[(&str, u32)] = &[("None", 0), ("Aligned", 2), ("VolatileAligned", 3)];
const IMAGE_OPERANDS: &[(&str, u32)] = &[("Lod", 2)];

/// The enumerants operand `index` (after the result id, if any, is taken
/// out) of `op` is one of, given the operands before it.
fn enumerants(op: &str, index: usize, before: &[String]) -> Option<&'static [(&'static str, u32)]> {
    Some(match (op, index) {
        ("OpCapability", 0) => CAPABILITIES,
        ("OpMemoryModel", 0) => ADDRESSING,
        ("OpMemoryModel", 1) => MEMORY,
        ("OpEntryPoint", 0) => MODELS,
        ("OpExecutionMode", 1) => MODES,
        ("OpDecorate", 1) => DECORATIONS,
        ("OpDecorate", 2) if before[1] == "BuiltIn" => BUILTINS,
        ("OpMemberDecorate", 2) => DECORATIONS,
        ("OpMemberDecorate", 3) if before[2] == "BuiltIn" => BUILTINS,
        ("OpTypePointer", 0) => STORAGE,
        ("OpVariable", 1) => STORAGE,
        ("OpFunction", 1) | ("OpLoopMerge", 2) => CONTROL,
        ("OpLoad", 2) | ("OpStore", 2) => ACCESS,
        ("OpImageSampleExplicitLod", 3) | ("OpImageFetch", 3) => IMAGE_OPERANDS,
        _ => return None,
    })
}

/// Whether `op` has a result type before its result id.
fn typed(op: &str) -> bool {
    !(op.starts_with("OpType") || matches!(op, "OpLabel" | "OpExtInstImport"))
}

fn string_words(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    b.resize(b.len().next_multiple_of(4), 0);
    b.chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Splits a line into tokens, a quoted string being one (its quotes
/// kept).
fn tokens(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
        } else if c == '"' {
            chars.next();
            let mut s = String::from("\"");
            for c in chars.by_ref() {
                if c == '"' {
                    break;
                }
                s.push(c);
            }
            out.push(s);
        } else {
            let mut s = String::new();
            while let Some(&c) = chars.peek() {
                if c.is_whitespace() {
                    break;
                }
                s.push(c);
                chars.next();
            }
            out.push(s);
        }
    }
    out
}

/// The SPIR-V 1.5 module `text` holds.
pub fn assemble(text: &str) -> Vec<u32> {
    let mut ids: Vec<String> = Vec::new();
    let id = |name: &str, ids: &mut Vec<String>| -> u32 {
        match ids.iter().position(|n| n == name) {
            Some(i) => i as u32 + 1,
            None => {
                ids.push(name.to_owned());
                ids.len() as u32
            }
        }
    };
    let mut body: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut in_functions = false;
    for line in text.lines() {
        let line = line.split(';').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let mut t = tokens(line);
        let result = if t.len() > 2 && t[1] == "=" {
            let r = t.remove(0);
            t.remove(0);
            Some(r)
        } else {
            None
        };
        let op = t.remove(0);
        let code = OPS
            .iter()
            .find(|(n, _)| *n == op)
            .unwrap_or_else(|| panic!("unknown opcode in `{line}`"))
            .1;
        let mut operands: Vec<u32> = Vec::new();
        let mut result_at = None;
        if let Some(r) = &result {
            if !typed(&op) {
                operands.push(id(r, &mut ids));
            } else {
                result_at = Some(r.clone());
            }
        }
        for (i, tok) in t.iter().enumerate() {
            if let Some(name) = tok.strip_prefix('%') {
                operands.push(id(&format!("%{name}"), &mut ids));
            } else if let Some(s) = tok.strip_prefix('"') {
                operands.extend(string_words(s));
            } else if let Some(table) = enumerants(&op, i, &t) {
                let v = table
                    .iter()
                    .find(|(n, _)| n == tok)
                    .unwrap_or_else(|| panic!("unknown enumerant `{tok}` in `{line}`"))
                    .1;
                operands.push(v);
            } else if tok.contains('.') {
                operands.push(
                    tok.parse::<f32>()
                        .unwrap_or_else(|_| panic!("`{tok}` in `{line}`"))
                        .to_bits(),
                );
            } else if let Some(hex) = tok.strip_prefix("0x") {
                operands.push(u32::from_str_radix(hex, 16).unwrap());
            } else {
                let v: i64 = tok
                    .parse()
                    .unwrap_or_else(|_| panic!("`{tok}` in `{line}`"));
                operands.push(v as u32);
            }
            // The result id goes after the result type.
            if i == 0
                && let Some(r) = result_at.take()
            {
                operands.push(id(&r, &mut ids));
            }
        }
        if let Some(r) = result_at {
            operands.push(id(&r, &mut ids));
        }
        in_functions |= op == "OpFunction";
        let section = match op.as_str() {
            _ if in_functions => 9,
            "OpCapability" => 0,
            "OpExtension" => 1,
            "OpExtInstImport" => 2,
            "OpMemoryModel" => 3,
            "OpEntryPoint" => 4,
            "OpExecutionMode" => 5,
            "OpName" => 6,
            "OpModuleProcessed" => 7,
            "OpDecorate" | "OpMemberDecorate" => 8,
            _ => 9,
        };
        let mut words = vec![(((operands.len() + 1) as u32) << 16) | code];
        words.extend(operands);
        body.push((section, words));
    }
    // Stable: each section in the order written.
    body.sort_by_key(|(section, _)| *section);
    let body: Vec<u32> = body.into_iter().flat_map(|(_, w)| w).collect();
    let mut words = vec![0x0723_0203, 0x0001_0500, 0, ids.len() as u32 + 1, 0];
    words.extend(body);
    words
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_module_is_assembled_with_its_result_after_its_type() {
        let w = super::assemble(
            "OpCapability Shader\n%uint = OpTypeInt 32 0\n%one = OpConstant %uint 1 ; a comment",
        );
        assert_eq!(&w[5..7], &[2 << 16 | 17, 1]);
        assert_eq!(&w[7..11], &[4 << 16 | 21, 1, 32, 0]);
        assert_eq!(&w[11..], &[4 << 16 | 43, 1, 2, 1]);
        assert_eq!(w[3], 3);
    }
}
