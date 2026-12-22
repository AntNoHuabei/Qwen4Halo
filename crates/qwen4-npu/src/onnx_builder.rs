//! Zero-dependency minimal ONNX Protobuf encoder for building single-op `MatMulNBits`
//! (`com.microsoft` domain, `bits=4, block_size=64`) models directly in memory from Q4_G64 weights!

fn write_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        buf.push(b);
        if v == 0 {
            break;
        }
    }
}

fn write_tag(buf: &mut Vec<u8>, field: u32, wire_type: u32) {
    write_varint(buf, ((field as u64) << 3) | (wire_type as u64));
}

fn write_int64(buf: &mut Vec<u8>, field: u32, val: i64) {
    write_tag(buf, field, 0);
    write_varint(buf, val as u64);
}

fn write_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    write_tag(buf, field, 2);
    write_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn write_str(buf: &mut Vec<u8>, field: u32, s: &str) {
    write_bytes(buf, field, s.as_bytes());
}

fn encode_dim(dim: i64) -> Vec<u8> {
    let mut b = Vec::new();
    write_int64(&mut b, 1, dim); // dim_value = 1
    b
}

fn encode_tensor_shape(dims: &[i64]) -> Vec<u8> {
    let mut b = Vec::new();
    for &d in dims {
        let dm = encode_dim(d);
        write_bytes(&mut b, 1, &dm); // dim = 1
    }
    b
}

fn encode_type_proto_tensor(elem_type: i64, dims: &[i64]) -> Vec<u8> {
    let mut t = Vec::new();
    write_int64(&mut t, 1, elem_type); // elem_type = 1
    let shape = encode_tensor_shape(dims);
    write_bytes(&mut t, 2, &shape); // shape = 2
    let mut tp = Vec::new();
    write_bytes(&mut tp, 1, &t); // tensor_type = 1
    tp
}

fn encode_value_info(name: &str, elem_type: i64, dims: &[i64]) -> Vec<u8> {
    let mut b = Vec::new();
    write_str(&mut b, 1, name);
    let tp = encode_type_proto_tensor(elem_type, dims);
    write_bytes(&mut b, 2, &tp);
    b
}

fn encode_attr_int(name: &str, val: i64) -> Vec<u8> {
    let mut b = Vec::new();
    write_str(&mut b, 1, name);
    write_int64(&mut b, 3, val); // i = 3
    write_int64(&mut b, 20, 2); // type = INT (2)
    b
}

fn encode_tensor_raw(name: &str, data_type: i64, dims: &[i64], raw: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    for &d in dims {
        write_int64(&mut b, 1, d); // dims = 1
    }
    write_int64(&mut b, 2, data_type); // data_type = 2
    write_str(&mut b, 8, name); // name = 8
    write_bytes(&mut b, 9, raw); // raw_data = 9
    b
}

fn encode_opset_import(domain: &str, version: i64) -> Vec<u8> {
    let mut b = Vec::new();
    if !domain.is_empty() {
        write_str(&mut b, 1, domain);
    }
    write_int64(&mut b, 2, version);
    b
}

/// Build an in-memory ONNX `ModelProto` containing a single `com.microsoft::MatMulNBits` node
/// (`bits=4`, `block_size=64`, symmetric zero-point = 8) using our exact `Q4_G64` packed weights:
/// - Input `X`: `[M, K]` FP32 (`elem_type=1`) or FP16 (`elem_type=10`)
/// - Weight `B`: `[N, K/64, 32]` uint8 (`elem_type=2`) — identical byte layout to `Q4_G64`!
/// - Scales `S`: `[N * (K/64)]` FP32 (`elem_type=1`) or FP16 (`elem_type=10`)
/// - Output `Y`: `[M, N]`
#[allow(clippy::too_many_arguments)]
pub fn build_matmul_nbits_q4g64_onnx(
    m: i64,
    k: i64,
    n: i64,
    w_qs: &[u8],
    w_scales_f32: &[f32],
    elem_type: i64, // 1=FLOAT, 10=FLOAT16, 16=BFLOAT16
    domain: &str,
    op_type: &str,
) -> Vec<u8> {
    assert_eq!(k % 64, 0);
    let n_blocks = k / 64;
    let blob_bytes = 32i64; // 64 4-bit weights = 32 bytes
    assert_eq!(w_qs.len(), (n * n_blocks * blob_bytes) as usize);
    assert_eq!(w_scales_f32.len(), (n * n_blocks) as usize);

    // NodeProto: MatMulNBits(X, B, scales, zero_points) -> Y
    let mut node = Vec::new();
    write_str(&mut node, 1, "X");
    write_str(&mut node, 1, "B");
    write_str(&mut node, 1, "scales");
    write_str(&mut node, 1, "zero_points");
    write_str(&mut node, 2, "Y");
    write_str(&mut node, 3, "matmul_nbits_0");
    write_str(&mut node, 4, op_type);
    write_str(&mut node, 7, domain);
    for attr in [
        encode_attr_int("K", k),
        encode_attr_int("N", n),
        encode_attr_int("bits", 4),
        encode_attr_int("block_size", 64),
    ] {
        write_bytes(&mut node, 5, &attr);
    }

    // Initializers:
    //   B           [N, n_blocks, 32] uint8 (elem_type=2)
    //   scales      [N * n_blocks] elem_type
    //   zero_points [N * ((n_blocks + 1) / 2)] uint8 (0x88 = symmetric zero-point 8!)
    let init_b = encode_tensor_raw("B", 2, &[n, n_blocks, blob_bytes], w_qs);
    let scales_raw: Vec<u8> = match elem_type {
        10 => w_scales_f32
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect(),
        16 => w_scales_f32
            .iter()
            .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        _ => w_scales_f32
            .iter()
            .flat_map(|&v| v.to_le_bytes())
            .collect(),
    };
    let init_s = encode_tensor_raw("scales", elem_type, &[n * n_blocks], &scales_raw);
    let zp_cols = (n_blocks + 1) / 2;
    let zp_raw = vec![0x88u8; (n * zp_cols) as usize];
    let init_zp = encode_tensor_raw("zero_points", 2, &[n * zp_cols], &zp_raw);

    let in_vi = encode_value_info("X", elem_type, &[m, k]);
    let out_vi = encode_value_info("Y", elem_type, &[m, n]);

    let mut graph = Vec::new();
    write_bytes(&mut graph, 1, &node); // node = 1
    write_str(&mut graph, 2, "qwen4_npu_matmul_nbits"); // name = 2
    write_bytes(&mut graph, 5, &init_b); // initializer = 5
    write_bytes(&mut graph, 5, &init_s);
    write_bytes(&mut graph, 5, &init_zp);
    write_bytes(&mut graph, 11, &in_vi); // input = 11
    write_bytes(&mut graph, 12, &out_vi); // output = 12

    let mut model = Vec::new();
    write_int64(&mut model, 1, 9); // ir_version = 9
    write_bytes(&mut model, 7, &graph); // graph = 7
    write_bytes(&mut model, 8, &encode_opset_import("", 19)); // opset_import = 8
    write_bytes(&mut model, 8, &encode_opset_import(domain, 1));
    model
}

pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        return sign;
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

/// Build an in-memory ONNX `ModelProto` containing a standard INT8 QDQ `MatMul`
/// (`DequantizeLinear(X_i8) x DequantizeLinear(W_i8) -> MatMul -> QuantizeLinear -> DequantizeLinear`)
/// that `VitisAIExecutionProvider` compiles directly onto the Strix Halo XDNA2 50 TOPS NPU!
pub fn build_qdq_matmul_i8_onnx(m: i64, k: i64, n: i64, w_i8: &[i8]) -> Vec<u8> {
    assert_eq!(w_i8.len(), (k * n) as usize);

    let f32_scalar = |name: &str, v: f32| encode_tensor_raw(name, 1, &[], &v.to_le_bytes());
    let i8_scalar = |name: &str, v: i8| encode_tensor_raw(name, 3, &[], &[v as u8]);
    let w_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(w_i8.as_ptr() as *const u8, w_i8.len()) };

    let mk_node = |op: &str, name: &str, ins: &[&str], outs: &[&str]| {
        let mut nd = Vec::new();
        for &i in ins {
            write_str(&mut nd, 1, i);
        }
        for &o in outs {
            write_str(&mut nd, 2, o);
        }
        write_str(&mut nd, 3, name);
        write_str(&mut nd, 4, op);
        nd
    };

    // X (f32) -> QL -> DQL -> MatMul(with DQL(W_i8)) -> QL -> DQL -> Y (f32)
    let n1 = mk_node("QuantizeLinear", "ql_x", &["X", "x_sc", "x_zp"], &["x_q"]);
    let n2 = mk_node("DequantizeLinear", "dql_x", &["x_q", "x_sc", "x_zp"], &["x_dq"]);
    let n3 = mk_node("DequantizeLinear", "dql_w", &["W", "w_sc", "w_zp"], &["w_dq"]);
    let n4 = mk_node("MatMul", "mm_0", &["x_dq", "w_dq"], &["mm_out"]);
    let n5 = mk_node("QuantizeLinear", "ql_y", &["mm_out", "y_sc", "y_zp"], &["y_q"]);
    let n6 = mk_node("DequantizeLinear", "dql_y", &["y_q", "y_sc", "y_zp"], &["Y"]);

    let in_vi = encode_value_info("X", 1, &[m, k]);
    let out_vi = encode_value_info("Y", 1, &[m, n]);

    let mut graph = Vec::new();
    for nd in [&n1, &n2, &n3, &n4, &n5, &n6] {
        write_bytes(&mut graph, 1, nd);
    }
    write_str(&mut graph, 2, "qwen4_npu_qdq_matmul");
    for init in [
        encode_tensor_raw("W", 3, &[k, n], w_bytes),
        f32_scalar("x_sc", 0.01),
        i8_scalar("x_zp", 0),
        f32_scalar("w_sc", 0.01),
        i8_scalar("w_zp", 0),
        f32_scalar("y_sc", 0.05),
        i8_scalar("y_zp", 0),
    ] {
        write_bytes(&mut graph, 5, &init);
    }
    write_bytes(&mut graph, 11, &in_vi);
    write_bytes(&mut graph, 12, &out_vi);

    let mut model = Vec::new();
    write_int64(&mut model, 1, 10);
    write_bytes(&mut model, 7, &graph);
    write_bytes(&mut model, 8, &encode_opset_import("", 21));
    model
}

/// Build an in-memory ONNX `ModelProto` for dynamic-weight INT8 QDQ `MatMul(X_i8[M, K], W_i8[K, N]) -> Y[M, N]`
/// (1 compiled XDNA2 NPU session reused across all 40 layers, zero FP32->INT8 overhead in ORT!).
pub fn build_dynamic_qdq_matmul_i8_onnx(m: i64, k: i64, n: i64) -> Vec<u8> {
    let f32_scalar = |name: &str, v: f32| encode_tensor_raw(name, 1, &[], &v.to_le_bytes());
    let i8_scalar = |name: &str, v: i8| encode_tensor_raw(name, 3, &[], &[v as u8]);

    let mk_node = |op: &str, name: &str, ins: &[&str], outs: &[&str]| {
        let mut nd = Vec::new();
        for &i in ins {
            write_str(&mut nd, 1, i);
        }
        for &o in outs {
            write_str(&mut nd, 2, o);
        }
        write_str(&mut nd, 3, name);
        write_str(&mut nd, 4, op);
        nd
    };

    let n1 = mk_node("DequantizeLinear", "dql_x", &["X", "x_sc", "x_zp"], &["x_dq"]);
    let n2 = mk_node("DequantizeLinear", "dql_w", &["W", "w_sc", "w_zp"], &["w_dq"]);
    let n3 = mk_node("MatMul", "mm_0", &["x_dq", "w_dq"], &["mm_out"]);
    let n4 = mk_node("QuantizeLinear", "ql_y", &["mm_out", "y_sc", "y_zp"], &["y_q"]);
    let n5 = mk_node("DequantizeLinear", "dql_y", &["y_q", "y_sc", "y_zp"], &["Y"]);

    let in_x = encode_value_info("X", 3, &[m, k]); // INT8 = 3
    let in_w = encode_value_info("W", 3, &[k, n]);
    let out_y = encode_value_info("Y", 1, &[m, n]); // FLOAT = 1

    let mut graph = Vec::new();
    for nd in [&n1, &n2, &n3, &n4, &n5] {
        write_bytes(&mut graph, 1, nd);
    }
    write_str(&mut graph, 2, "qwen4_npu_dyn_i8_matmul");
    for init in [
        f32_scalar("x_sc", 0.01),
        i8_scalar("x_zp", 0),
        f32_scalar("w_sc", 0.01),
        i8_scalar("w_zp", 0),
        f32_scalar("y_sc", 0.15),
        i8_scalar("y_zp", 0),
    ] {
        write_bytes(&mut graph, 5, &init);
    }
    write_bytes(&mut graph, 11, &in_x);
    write_bytes(&mut graph, 11, &in_w);
    write_bytes(&mut graph, 12, &out_y);

    let mut model = Vec::new();
    write_int64(&mut model, 1, 9);
    write_bytes(&mut model, 7, &graph);
    write_bytes(&mut model, 8, &encode_opset_import("", 19));
    model
}
