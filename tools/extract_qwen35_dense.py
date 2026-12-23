"""Extract a standalone ~4.1 GB dense-only GGUF (metadata + tokenizer + all dense/attn/router/shexp tensors,
skipping the 217 GB routed *_exps.weight tensors) from a multi-shard Qwen3.5-397B GGUF so the 221 GB source
can be deleted right after packing .pg24!"""
import glob, os, struct, sys

def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)

def read_kv_raw(f):
    p0 = f.tell()
    k = read_str(f)
    vt = struct.unpack("<I", f.read(4))[0]
    def skip_val(t):
        if t in (0, 1, 7): f.read(1)
        elif t in (2, 3): f.read(2)
        elif t in (4, 5, 6): f.read(4)
        elif t in (10, 11, 12): f.read(8)
        elif t == 8: read_str(f)
        elif t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et == 8:
                for _ in range(cnt): read_str(f)
            else:
                sz = {0:1,1:1,7:1,2:2,3:2,4:4,5:4,6:4,10:8,11:8,12:8}[et]
                f.seek(cnt * sz, 1)
    skip_val(vt)
    p1 = f.tell()
    f.seek(p0)
    raw = f.read(p1 - p0)
    return k.decode("utf-8", "replace"), raw

def calc_nbytes(t, dims):
    n = 1
    for d in dims: n *= d
    if t == 0: return n * 4
    if t in (1, 30): return n * 2
    if t == 8: return (n // 32) * 34
    if t == 12: return (n // 256) * 144
    if t == 13: return (n // 256) * 176
    if t == 14: return (n // 256) * 210
    if t == 39: return (n // 32) * 17
    raise ValueError(f"Unsupported type {t} for dims {dims}")

def main():
    if len(sys.argv) < 3:
        print("Usage: extract_qwen35_dense.py <shard1.gguf> <out_dense.gguf>")
        sys.exit(1)
    s1, out_path = sys.argv[1], sys.argv[2]
    prefix = s1.split("-00001-of-")[0]
    shards = sorted(glob.glob(prefix + "-*-of-*.gguf"))
    print(f"Found {len(shards)} shards")

    kvs = []
    tensors = []
    for si, sp in enumerate(shards):
        with open(sp, "rb") as f:
            magic = f.read(4)
            assert magic == b"GGUF"
            ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
            align = 32
            for _ in range(nkv):
                k, raw = read_kv_raw(f)
                if k == "general.alignment":
                    align = struct.unpack("<I", raw[-4:])[0]
                if si == 0 and not k.startswith("split."):
                    kvs.append(raw)
            local = []
            for _ in range(nt):
                nb = read_str(f)
                name = nb.decode("utf-8")
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                tt, off = struct.unpack("<IQ", f.read(12))
                local.append((name, dims, tt, off))
            data_start = ((f.tell() + align - 1) // align) * align
            for name, dims, tt, off in local:
                if "_exps.weight" in name:
                    continue
                nbytes = calc_nbytes(tt, dims)
                tensors.append((name, dims, tt, sp, data_start + off, nbytes))

    print(f"Keeping {len(tensors)} dense tensors ({sum(t[5] for t in tensors)/1e9:.2f} GB) + {len(kvs)} KVs")
    align = 32
    cur_off = 0
    t_entries = []
    for name, dims, tt, sp, abs_off, nbytes in tensors:
        cur_off = ((cur_off + align - 1) // align) * align
        t_entries.append((name, dims, tt, cur_off, sp, abs_off, nbytes))
        cur_off += nbytes

    with open(out_path, "wb") as fo:
        fo.write(b"GGUF")
        fo.write(struct.pack("<IQQ", 3, len(t_entries), len(kvs)))
        for raw in kvs:
            fo.write(raw)
        for name, dims, tt, rel_off, *_ in t_entries:
            nb = name.encode("utf-8")
            fo.write(struct.pack("<Q", len(nb)))
            fo.write(nb)
            fo.write(struct.pack("<I", len(dims)))
            for d in dims: fo.write(struct.pack("<Q", d))
            fo.write(struct.pack("<IQ", tt, rel_off))
        pad = ((fo.tell() + align - 1) // align) * align - fo.tell()
        if pad: fo.write(b"\0" * pad)
        base_data = fo.tell()
        for name, dims, tt, rel_off, sp, abs_off, nbytes in t_entries:
            need = base_data + rel_off - fo.tell()
            if need > 0: fo.write(b"\0" * need)
            with open(sp, "rb") as fs:
                fs.seek(abs_off)
                rem = nbytes
                while rem > 0:
                    chunk = fs.read(min(rem, 64 * 1024 * 1024))
                    fo.write(chunk)
                    rem -= len(chunk)
    print(f"DONE! Wrote {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB)")

if __name__ == "__main__":
    main()
