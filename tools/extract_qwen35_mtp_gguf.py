"""Extract Qwen3.5-397B Native MTP layer (mtp.layers.0) from HF BF16 shards 00091..00094
into:
  1) <out_dense.gguf>  (~150 MiB, Q8_0 matrices + F32 norms with +1.0 offset verified)
  2) <out_exps_bf16.gguf> (temporary ~12.8 GB single-layer GGUF so pack_qwen35_pg24.exe packs
     all 512 MTP experts to a 1.20 GiB .pg24 file in ~6 seconds on RTX 3080 Ti!)
"""
import json, os, struct, sys
import numpy as np

def load_st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
        return hdr, 8 + n

def read_bf16_tensor(path, hdr, base_off, key):
    info = hdr[key]
    s, e = info["data_offsets"]
    shape = info["shape"]
    with open(path, "rb") as f:
        f.seek(base_off + s)
        raw = f.read(e - s)
    return raw, shape, info["dtype"]

def bf16_bytes_to_f32(raw):
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)

def quant_q8_0(arr_f32):
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(arr), axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / d, 0.0)
    q = np.clip(np.rint(arr * inv[:, None]), -127, 127).astype(np.int8)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    q_u8 = q.view(np.uint8).reshape(-1, 32)
    return np.concatenate([d_f16, q_u8], axis=1).tobytes()

def write_gguf(out_path, kvs, tensors):
    # tensors: list of (name, dims_gguf_ne0_first, ggml_type, raw_bytes)
    align = 32
    cur = 0
    entries = []
    for name, dims, tt, raw in tensors:
        cur = ((cur + align - 1) // align) * align
        entries.append((name, dims, tt, cur, raw))
        cur += len(raw)
    with open(out_path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(entries), len(kvs)))
        for k, vt, val in kvs:
            kb = k.encode("utf-8")
            f.write(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt))
            if vt == 4: f.write(struct.pack("<I", val))
            elif vt == 8:
                vb = val.encode("utf-8")
                f.write(struct.pack("<Q", len(vb)) + vb)
        for name, dims, tt, off, _ in entries:
            nb = name.encode("utf-8")
            f.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)))
            for d in dims: f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", tt, off))
        pad = ((f.tell() + align - 1) // align) * align - f.tell()
        if pad: f.write(b"\0" * pad)
        base = f.tell()
        for name, dims, tt, off, raw in entries:
            need = base + off - f.tell()
            if need > 0: f.write(b"\0" * need)
            f.write(raw)

def main():
    if len(sys.argv) < 4:
        print("Usage: extract_qwen35_mtp_gguf.py <mtp_bf16_dir> <out_dense.gguf> <out_exps_tmp.gguf>")
        sys.exit(1)
    mtp_dir, out_dense, out_exps = sys.argv[1], sys.argv[2], sys.argv[3]
    idx = json.load(open(os.path.join(mtp_dir, "model.safetensors.index.json")))["weight_map"]
    st_cache = {}
    def get_t(key):
        sh = idx[key]
        if sh not in st_cache:
            p = os.path.join(mtp_dir, sh)
            st_cache[sh] = (p, *load_st_header(p))
        p, hdr, bo = st_cache[sh]
        return read_bf16_tensor(p, hdr, bo, key)

    dense_map = [
        ("mtp.pre_fc_norm_embedding.weight",            "mtp.enorm.weight",               "norm"),
        ("mtp.pre_fc_norm_hidden.weight",               "mtp.hnorm.weight",               "norm"),
        ("mtp.fc.weight",                               "mtp.eh_proj.weight",             "q8"),
        ("mtp.layers.0.input_layernorm.weight",         "mtp.attn_norm.weight",           "norm"),
        ("mtp.layers.0.self_attn.q_proj.weight",        "mtp.attn_q.weight",              "q8"),
        ("mtp.layers.0.self_attn.k_proj.weight",        "mtp.attn_k.weight",              "q8"),
        ("mtp.layers.0.self_attn.v_proj.weight",        "mtp.attn_v.weight",              "q8"),
        ("mtp.layers.0.self_attn.q_norm.weight",        "mtp.attn_q_norm.weight",         "norm"),
        ("mtp.layers.0.self_attn.k_norm.weight",        "mtp.attn_k_norm.weight",         "norm"),
        ("mtp.layers.0.self_attn.o_proj.weight",        "mtp.attn_output.weight",         "q8"),
        ("mtp.layers.0.post_attention_layernorm.weight","mtp.post_attention_norm.weight", "norm"),
        ("mtp.layers.0.mlp.gate.weight",                "mtp.ffn_gate_inp.weight",        "f32"),
        ("mtp.layers.0.mlp.shared_expert_gate.weight",  "mtp.ffn_gate_inp_shexp.weight",  "f32"),
        ("mtp.layers.0.mlp.shared_expert.gate_proj.weight","mtp.ffn_gate_shexp.weight",   "q8"),
        ("mtp.layers.0.mlp.shared_expert.up_proj.weight",  "mtp.ffn_up_shexp.weight",     "q8"),
        ("mtp.layers.0.mlp.shared_expert.down_proj.weight","mtp.ffn_down_shexp.weight",   "q8"),
        ("mtp.norm.weight",                             "mtp.shared_head_norm.weight",    "norm"),
    ]
    dense_t = []
    for hf_k, gg_k, kind in dense_map:
        raw, shape, dt = get_t(hf_k)
        arr = bf16_bytes_to_f32(raw) if dt == "BF16" else np.frombuffer(raw, dtype=np.float32).copy()
        if kind == "norm":
            m = float(np.mean(arr))
            arr = arr + 1.0
            print(f"  [NORM +1.0] {gg_k}: mean {m:.4f} -> {float(np.mean(arr)):.4f} (min={float(np.min(arr)):.4f})")
            dense_t.append((gg_k, [arr.size], 0, arr.astype(np.float32).tobytes()))
        elif kind == "f32":
            dims = list(reversed(shape)) if len(shape) > 1 and shape[0] > 1 else [arr.size]
            dense_t.append((gg_k, dims, 0, arr.astype(np.float32).tobytes()))
            print(f"  [F32] {gg_k}: dims={dims}")
        elif kind == "q8":
            dims = list(reversed(shape))
            qraw = quant_q8_0(arr)
            dense_t.append((gg_k, dims, 8, qraw))
            print(f"  [Q8_0] {gg_k}: dims={dims} ({len(qraw)/1e6:.2f} MB)")

    kvs_d = [("general.architecture", 8, "qwen35moe_mtp")]
    write_gguf(out_dense, kvs_d, dense_t)
    print(f"Wrote dense MTP GGUF: {out_dense} ({os.path.getsize(out_dense)/1e6:.1f} MB)")
    if out_exps == "--dense-only":
        return

    # Stack 512 experts into blk.0.ffn_{gate,up,down}_exps.weight (BF16 = type 30) for pack_qwen35_pg24.exe!
    exp_t = []
    for short, hf_sub, dims in [
        ("ffn_gate_exps", "gate_proj", [4096, 1024, 512]),
        ("ffn_up_exps",   "up_proj",   [4096, 1024, 512]),
        ("ffn_down_exps", "down_proj", [1024, 4096, 512]),
    ]:
        buf = bytearray()
        for e in range(512):
            raw, shape, dt = get_t(f"mtp.layers.0.mlp.experts.{e}.{hf_sub}.weight")
            assert dt == "BF16", f"Expected BF16, got {dt}"
            buf.extend(raw)
        exp_t.append((f"blk.0.{short}.weight", dims, 30, bytes(buf)))
        print(f"  [EXPS BF16] blk.0.{short}.weight: {len(buf)/1e9:.2f} GB")

    kvs_e = [
        ("general.architecture", 8, "qwen35moe"),
        ("qwen35moe.block_count", 4, 1),
        ("qwen35moe.embedding_length", 4, 4096),
        ("qwen35moe.expert_count", 4, 512),
        ("qwen35moe.expert_feed_forward_length", 4, 1024),
    ]
    write_gguf(out_exps, kvs_e, exp_t)
    print(f"Wrote temp MTP experts GGUF: {out_exps} ({os.path.getsize(out_exps)/1e9:.2f} GB)")

if __name__ == "__main__":
    main()
