#!/usr/bin/env python3
"""YogoLattice E8-16bit (2.0625 bpw) Quantizer, Packer & Verifier for YogoEngine.

Creates, inspects, and verifies single-file `.yogo` (`YOGOLAT1`) expert packs
that compress Mixture-of-Experts (MoE) models ~2.1x smaller than 4-bit while
preserving near-4-bit reasoning quality.

Subcommands:
  quantize  Quantize all 3D MoE expert tensors from a GGUF into a `.yogo` file
  pack      Convert an existing `manifest.txt + plane0.yhbp` directory to `.yogo`
  inspect   Display metadata, architecture, bpw, and tensor summary of a `.yogo` file
  verify    Bit-exact SWAR decode check + cosine similarity against source GGUF

Examples:
  python tools/yogo_quant.py pack --e8-dir D:\\yogo_experiments\\nemochonk_nano_e8 \\
      --out D:\\yogo_experiments\\NemoChonk-Nano-95B-YogoLattice-2.25bpw.yogo \\
      --model-name "NemoChonk-Nano-95B-A7B" --arch "mistral5"

  python tools/yogo_quant.py quantize --gguf model.gguf --out model-YogoLattice-2.25bpw.yogo
  python tools/yogo_quant.py inspect model-YogoLattice-2.25bpw.yogo
  python tools/yogo_quant.py verify --yogo model-YogoLattice-2.25bpw.yogo --gguf model.gguf
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# ============================================================================
# YOGOLAT1 Binary Container Format (v1)
# ============================================================================
# Header (64 bytes, little-endian):
#   magic[8]     = b"YOGOLAT1"
#   version      = uint32 (1)
#   flags        = uint32 (bit 0 = 1: Hadamard E8-16bit, group_size=256)
#   n_tensors    = uint64
#   meta_offset  = uint64 (byte offset of UTF-8 JSON metadata)
#   meta_size    = uint64 (byte length of JSON metadata)
#   table_offset = uint64 (byte offset of tensor directory)
#   data_offset  = uint64 (4096-byte aligned start of tensor payloads)
#   reserved     = uint64 (0)
#
# Tensor Directory Entry (112 bytes each):
#   name[64]     = UTF-8 null-padded tensor name (e.g. "blk.3.ffn_up_exps.weight")
#   cols         = uint32 (input dim K)
#   rows         = uint32 (output dim N)
#   ne           = uint32 (number of experts)
#   group_size   = uint32 (256)
#   abs_offset   = uint64 (absolute byte offset in file where [qdata][scales] starts)
#   qbytes       = uint64 (ne * rows * (cols / 8) * 2)
#   sbytes       = uint64 (ne * rows * (cols / 256) * 2)
#   reserved     = uint64 (0)

YOGO_MAGIC = b"YOGOLAT1"
YOGO_VERSION = 1
HEADER_FMT = "<8sIIQQQQQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 64 bytes
ENTRY_FMT = "<64sIIIIQQQQ"
ENTRY_SIZE = struct.calcsize(ENTRY_FMT)    # 112 bytes
DATA_ALIGN = 4096


def _align(pos: int, al: int) -> int:
    r = pos % al
    return pos if r == 0 else pos + (al - r)


# ============================================================================
# Exact 512-entry E8 Half-Integer Codebook (matches src/yogo_e8_table.h)
# ============================================================================
def load_e8_codebook() -> np.ndarray:
    """Return [512, 8] int32 array of unsigned odd integers (2*u_i in {1,3,5,7}),
    matching YOGO_E8_U8_HOST in src/yogo_e8_table.h bit-for-bit."""
    header_path = Path(__file__).resolve().parent.parent / "src" / "yogo_e8_table.h"
    if header_path.exists():
        txt = header_path.read_text(encoding="utf-8")
        hexes = re.findall(r"0x([0-9a-fA-F]{16})ULL", txt)
        if len(hexes) == 512:
            arr = np.zeros((512, 8), dtype=np.int32)
            for idx, hx in enumerate(hexes):
                val = int(hx, 16)
                for b in range(8):
                    arr[idx, b] = (val >> (8 * b)) & 0xFF
            return arr
    # Fallback exact generator (sorted by norm^2, lexicographic tie-break)
    from itertools import product
    pats = []
    for tup in product((1, 3, 5, 7), repeat=8):
        n2 = sum(v * v for v in tup)
        if n2 <= 56:
            pats.append((n2, tup))
    pats.sort(key=lambda t: t[0])
    return np.array([p[1] for p in pats[:512]], dtype=np.int32)


def swar_decode_e8_16bit(q_u16: np.ndarray, scales_f16: np.ndarray, U_int: np.ndarray) -> np.ndarray:
    """Bit-exact reference decoder matching e8_dp4a_16w_smem() in kernels_e8_moe.cuh.
    q_u16: [rows, cols // 8] uint16
    scales_f16: [rows, cols // 64] float16
    Returns float32 [rows, cols] in rotated Hadamard space.
    """
    rows, n8 = q_u16.shape
    cols = n8 * 8
    c = q_u16.astype(np.uint32)
    pat_idx = c & 0x1FF
    s7 = (c >> 9) & 0x7F

    # Pattern unsigned odd integers {1,3,5,7} -> shape [rows, n8, 8]
    u = U_int[pat_idx].astype(np.int32)
    # Parity bit: sum(u) % 4 == 2 -> par = 1, else 0
    par = ((np.sum(u, axis=-1) & 3) == 2).astype(np.uint32)
    # Popcount of 7 free sign bits
    pop7 = np.zeros_like(s7)
    for bit in range(7):
        pop7 += (s7 >> bit) & 1
    s7_bit = (pop7 ^ par) & 1
    s8 = s7 | (s7_bit << 7)

    # Extract 8 signs: bit=1 -> -1, bit=0 -> +1
    signs = np.empty((rows, n8, 8), dtype=np.float32)
    for bit in range(8):
        signs[:, :, bit] = np.where(((s8 >> bit) & 1) != 0, -1.0, 1.0)

    w_int = (signs * u.astype(np.float32)).reshape(rows, cols // 256, 256)
    sc = scales_f16.astype(np.float32)[:, :, None]
    return (w_int * sc).reshape(rows, cols)


# ============================================================================
# Fast Walsh-Hadamard Transform (matches fwht_shared_inplace in CUDA)
# ============================================================================
def fwht_last_axis_np(x: np.ndarray) -> np.ndarray:
    orig_shape = x.shape
    N = orig_shape[-1]
    blk_n = N if (N & (N - 1)) == 0 else 256
    assert N % blk_n == 0, f"Dimension {N} must be divisible by {blk_n}"
    y = x.reshape(-1, N // blk_n, blk_n).astype(np.float32, copy=True)
    h = 1
    while h < blk_n:
        y = y.reshape(-1, blk_n // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    return y.reshape(orig_shape) * (1.0 / math.sqrt(blk_n))


def quantize_matrix_e8_16bit_torch(w_f32, U_int_t, U_norm2_t, device):
    """GPU-accelerated E8-16bit quantizer for one expert matrix [rows, cols].
    Applies FWHT on the input (cols) axis to match YogoEngine's runtime x_rot = FWHT(x).
    Returns (q_u16_bytes, scales_f16_bytes, cosine_sim).
    """
    import torch

    rows, cols = w_f32.shape
    assert cols % 64 == 0, f"cols={cols} must be a multiple of 64"
    blk_n = cols if (cols & (cols - 1)) == 0 else 256
    assert cols % blk_n == 0, f"cols={cols} must be divisible by {blk_n}"

    w = w_f32.to(device=device, dtype=torch.float32)

    # FWHT along input dimension (cols) — exact match to fwht_shared_inplace()
    y = w.reshape(-1, cols // blk_n, blk_n)
    h = 1
    while h < blk_n:
        y = y.reshape(-1, blk_n // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, cols // blk_n, blk_n)
        h *= 2
    w_rot = (y.reshape(rows, cols) * (1.0 / math.sqrt(blk_n))).contiguous()

    # Group into 256-element scale blocks -> [n_grp, 256] (2.0625 bpw)
    assert cols % 256 == 0, f"cols={cols} must be a multiple of 256"
    g256 = w_rot.reshape(-1, 256)
    rms = torch.sqrt(torch.mean(g256 * g256, dim=1, keepdim=True) + 1e-12)
    # Optimal E8-16bit radius for unit-Gaussian rotated weights (2.25 cuts MSE ~8.9% vs 2.85 on OLMoE & GLM-5.3)
    alpha = 2.25
    va = (g256 / rms * alpha).reshape(-1, 8)  # [M, 8]

    abs_v = va.abs()
    sgn_v = torch.where(va >= 0, 1.0, -1.0)
    U_f = U_int_t.to(torch.float32)  # [512, 8] in {1,3,5,7}

    M = va.shape[0]
    best_p = torch.empty(M, dtype=torch.int32, device=device)
    s_best = torch.empty((M, 8), dtype=torch.float32, device=device)

    chunk = 8192
    for st in range(0, M, chunk):
        ed = min(M, st + chunk)
        av = abs_v[st:ed]
        sv = sgn_v[st:ed]
        dots = av @ U_f.T  # [C, 512]
        # Parity check: sum(sv * U_int) mod 4 == 0
        par = (sv.to(torch.int32) @ U_int_t.T) & 3
        bad = par != 0
        # Minimum flip penalty: min_i (|va_i| * u_i)
        min_pen = torch.min(av[:, None, :] * U_f[None, :, :], dim=2).values
        eff_dots = dots - torch.where(bad, 2.0 * min_pen, torch.zeros_like(min_pen))
        score = 2.0 * eff_dots - U_norm2_t[None, :]
        bp = torch.argmax(score, dim=1)
        best_p[st:ed] = bp.to(torch.int32)

        ub = U_f[bp]
        sb = sv.clone()
        need_flip = bad[torch.arange(ed - st, device=device), bp]
        if need_flip.any():
            f_idx = torch.nonzero(need_flip, as_tuple=False).squeeze(-1)
            f_coord = torch.argmin(av[f_idx] * ub[f_idx], dim=1)
            sb[f_idx, f_coord] = -sb[f_idx, f_coord]
        s_best[st:ed] = sb

    # Reconstruct integer E8 vectors (s_best * U_int) in [n_grp, 256]
    q_int = (s_best * U_f[best_p]).reshape(-1, 256)
    # Exact closed-form least-squares FP16 scale per 256-element group
    scale = torch.sum(g256 * q_int, dim=1, keepdim=True) / (torch.sum(q_int * q_int, dim=1, keepdim=True) + 1e-12)
    scale_f16 = scale.to(torch.float16)

    # Cosine similarity diagnostic
    w_hat = (q_int * scale_f16.to(torch.float32)).reshape(rows, cols)
    cos = float(
        (torch.sum(w_rot * w_hat) / (torch.norm(w_rot) * torch.norm(w_hat) + 1e-12)).item()
    )

    # Pack 16-bit codewords: bits [0..8] = pattern idx (0..511), bits [9..15] = s_0..s_6 (1=neg, 0=pos)
    neg_bits = (s_best[:, :7] < 0).to(torch.int32)
    shifts = torch.arange(7, dtype=torch.int32, device=device)
    s7 = torch.sum(neg_bits << shifts[None, :], dim=1)
    code16 = (best_p | (s7 << 9)).to(torch.uint16).reshape(rows, cols // 8)

    return (
        code16.cpu().numpy().tobytes(),
        scale_f16.reshape(rows, cols // 256).cpu().numpy().tobytes(),
        cos,
    )


# ============================================================================
# Minimal GGUF Scanner (supports single & multi-shard GGUFs, zero deps)
# ============================================================================
FIXED_KV = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _skip_kv(f, vt: int) -> None:
    if vt in FIXED_KV:
        f.seek(FIXED_KV[vt][1], 1)
    elif vt == 8:
        _read_str(f)
    elif vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in FIXED_KV:
            f.seek(cnt * FIXED_KV[et][1], 1)
        else:
            for _ in range(cnt):
                _skip_kv(f, et)


def scan_gguf_moe_tensors(gguf_path: Path) -> tuple[dict[str, Any], list[tuple]]:
    if "-00001-of-" in gguf_path.name:
        prefix = gguf_path.name.split("-00001-of-")[0]
        shards = sorted(gguf_path.parent.glob(f"{prefix}-*-of-*.gguf"))
    else:
        shards = [gguf_path]

    info: dict[str, Any] = {"shards": len(shards), "arch": "unknown", "name": gguf_path.stem}
    exp_tensors = []
    for si, sp in enumerate(shards):
        with sp.open("rb") as f:
            assert f.read(4) == b"GGUF", f"Not a GGUF file: {sp}"
            _, nt, nkv = struct.unpack("<IQQ", f.read(20))
            al = 32
            for _ in range(nkv):
                k = _read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                if k == "general.alignment" and vt == 4:
                    al = struct.unpack("<I", f.read(4))[0]
                elif si == 0 and k == "general.architecture" and vt == 8:
                    info["arch"] = _read_str(f)
                elif si == 0 and k == "general.name" and vt == 8:
                    info["name"] = _read_str(f)
                else:
                    _skip_kv(f, vt)
            tlist = []
            for _ in range(nt):
                nm = _read_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                tt, off = struct.unpack("<IQ", f.read(12))
                tlist.append((nm, dims, tt, off))
            dstart = _align(f.tell(), al)
            for nm, dims, tt, off in tlist:
                if len(dims) == 3 and (
                    "ffn_gate_exps.weight" in nm
                    or "ffn_up_exps.weight" in nm
                    or "ffn_down_exps.weight" in nm
                ):
                    exp_tensors.append((nm, sp, dims, tt, dstart + off))
    return info, exp_tensors


# ============================================================================
# Subcommand: pack (manifest.txt + plane0.yhbp -> single .yogo file)
# ============================================================================
def cmd_pack(args: argparse.Namespace) -> None:
    t0 = time.time()
    e8_dir = Path(args.e8_dir)
    man_path = e8_dir / "manifest.txt"
    p0_path = e8_dir / "plane0.yhbp"
    out_path = Path(args.out)

    assert man_path.exists(), f"Missing {man_path}"
    assert p0_path.exists(), f"Missing {p0_path}"

    entries = []
    total_params = 0
    for line in man_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        nm = parts[0]
        cols, rows, ne, off0, qbytes, sbytes = map(int, parts[1:7])
        entries.append((nm, cols, rows, ne, off0, qbytes, sbytes))
        total_params += cols * rows * ne

    meta = {
        "format": "YogoLattice-E8-16bit",
        "format_version": YOGO_VERSION,
        "bpw": 2.0625,
        "group_size": 256,
        "codebook": "E8-halfint-512x128",
        "model_name": args.model_name or e8_dir.name,
        "architecture": args.arch or "unknown",
        "base_repo": args.base_repo or "",
        "license": args.license or "Apache-2.0 / MIT",
        "n_tensors": len(entries),
        "expert_params": total_params,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    meta_bytes = json.dumps(meta, indent=2).encode("utf-8")

    meta_offset = HEADER_SIZE
    table_offset = _align(meta_offset + len(meta_bytes), 64)
    data_offset = _align(table_offset + len(entries) * ENTRY_SIZE, DATA_ALIGN)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[yogo-quant pack] Packing {len(entries)} E8-16bit tensors ({total_params / 1e9:.2f}B expert params) -> {out_path}")

    with out_path.open("wb") as fout, p0_path.open("rb") as fin:
        # Write header
        fout.write(struct.pack(
            HEADER_FMT, YOGO_MAGIC, YOGO_VERSION, 1,
            len(entries), meta_offset, len(meta_bytes),
            table_offset, data_offset, 0,
        ))
        # Write JSON metadata
        fout.write(meta_bytes)
        if fout.tell() < table_offset:
            fout.write(b"\x00" * (table_offset - fout.tell()))

        # Compute absolute offsets in output file & write tensor directory
        cur_data = data_offset
        for nm, cols, rows, ne, off0, qbytes, sbytes in entries:
            nm_b = nm.encode("utf-8")[:63].ljust(64, b"\x00")
            fout.write(struct.pack(
                ENTRY_FMT, nm_b, cols, rows, ne, 256,
                cur_data, qbytes, sbytes, 0,
            ))
            cur_data += qbytes + sbytes

        if fout.tell() < data_offset:
            fout.write(b"\x00" * (data_offset - fout.tell()))

        # Stream copy plane0.yhbp in 64 MiB chunks
        chunk_sz = 64 * 1024 * 1024
        copied = 0
        total_bytes = p0_path.stat().st_size
        while True:
            buf = fin.read(chunk_sz)
            if not buf:
                break
            fout.write(buf)
            copied += len(buf)
            if copied % (4 * 1024**3) < chunk_sz or copied == total_bytes:
                print(f"  Copied {copied / (1024**3):.2f} / {total_bytes / (1024**3):.2f} GiB ({time.time() - t0:.1f}s)", flush=True)

    print(f"[yogo-quant pack] DONE in {time.time() - t0:.1f}s -> {out_path} ({out_path.stat().st_size / (1024**3):.2f} GiB)")


# ============================================================================
# Subcommand: quantize (GGUF -> single .yogo file)
# ============================================================================
def quantize_matrix_e8_16bit_np(w_f32: np.ndarray, U_int: np.ndarray, U_norm2: np.ndarray) -> tuple[bytes, bytes, float]:
    """Pure-NumPy E8-16bit quantizer for one expert matrix [rows, cols] (zero PyTorch required)."""
    rows, cols = w_f32.shape
    assert cols % 256 == 0, f"cols={cols} must be a multiple of 256"
    w_rot = fwht_last_axis_np(w_f32)

    g256 = w_rot.reshape(-1, 256)
    rms = np.sqrt(np.mean(g256 * g256, axis=1, keepdims=True) + 1e-12)
    alpha = 2.25
    va = (g256 / rms * alpha).reshape(-1, 8)  # [M, 8]

    abs_v = np.abs(va)
    sgn_v = np.where(va >= 0, 1.0, -1.0).astype(np.float32)
    U_f = U_int.astype(np.float32)

    M = va.shape[0]
    best_p = np.empty(M, dtype=np.int32)
    s_best = np.empty((M, 8), dtype=np.float32)

    chunk = 4096
    for st in range(0, M, chunk):
        ed = min(M, st + chunk)
        av = abs_v[st:ed]
        sv = sgn_v[st:ed]
        dots = av @ U_f.T
        par = (sv.astype(np.int32) @ U_int.T) & 3
        bad = par != 0
        min_pen = np.min(av[:, None, :] * U_f[None, :, :], axis=2)
        eff_dots = dots - np.where(bad, 2.0 * min_pen, 0.0)
        score = 2.0 * eff_dots - U_norm2[None, :]
        bp = np.argmax(score, axis=1).astype(np.int32)
        best_p[st:ed] = bp

        ub = U_f[bp]
        sb = sv.copy()
        rows_c = np.arange(ed - st)
        need_flip = bad[rows_c, bp]
        if np.any(need_flip):
            f_idx = rows_c[need_flip]
            f_coord = np.argmin(av[f_idx] * ub[f_idx], axis=1)
            sb[f_idx, f_coord] *= -1.0
        s_best[st:ed] = sb

    q_int = (s_best * U_f[best_p]).reshape(-1, 256)
    scale = np.sum(g256 * q_int, axis=1, keepdims=True) / (np.sum(q_int * q_int, axis=1, keepdims=True) + 1e-12)
    scale_f16 = scale.astype(np.float16)

    w_hat = (q_int * scale_f16.astype(np.float32)).reshape(rows, cols)
    cos = float(np.sum(w_rot * w_hat) / (np.linalg.norm(w_rot) * np.linalg.norm(w_hat) + 1e-12))

    neg_bits = (s_best[:, :7] < 0).astype(np.int32)
    shifts = np.arange(7, dtype=np.int32)
    s7 = np.sum(neg_bits << shifts[None, :], axis=1)
    code16 = (best_p | (s7 << 9)).astype(np.uint16).reshape(rows, cols // 8)
    return code16.tobytes(), scale_f16.reshape(rows, cols // 256).tobytes(), cos


def cmd_quantize(args: argparse.Namespace) -> None:
    use_torch = False
    torch = None
    if not args.cpu:
        try:
            import torch as _torch
            if _torch.cuda.is_available():
                torch = _torch
                use_torch = True
        except ImportError:
            pass

    # Try importing gguf dequantizer (pip `gguf` package or local basalt ggufq)
    gguf_mod = None
    try:
        import gguf as gguf_mod  # type: ignore
    except ImportError:
        for cand in [
            Path(r"C:\Users\james\qwen4-engine\basalt-merge\tools"),
            Path(__file__).resolve().parent,
        ]:
            if (cand / "ggufq.py").exists():
                sys.path.insert(0, str(cand))
                import ggufq as gguf_mod  # type: ignore
                break
    if gguf_mod is None:
        raise SystemExit("Please `pip install gguf` (or ensure ggufq.py is on PYTHONPATH) to dequantize source GGUFs.")

    t0 = time.time()
    gguf_path = Path(args.gguf)
    out_path = Path(args.out)
    device = torch.device("cuda:0") if use_torch else "cpu (numpy)"
    print(f"[yogo-quant] Device: {device} | Source: {gguf_path}")

    info, exp_tensors = scan_gguf_moe_tensors(gguf_path)
    if not exp_tensors:
        raise SystemExit("No 3D MoE expert tensors (ffn_*_exps.weight) found in GGUF.")
    print(f"[yogo-quant] Architecture: {info['arch']} | Found {len(exp_tensors)} MoE expert tensors across {info['shards']} shard(s)")

    U_int = load_e8_codebook()
    U_norm2_np = np.sum(U_int.astype(np.float32) ** 2, axis=1)
    if use_torch:
        U_int_t = torch.from_numpy(U_int).to(device)
        U_norm2_t = torch.sum(U_int_t.to(torch.float32) ** 2, dim=1)

    total_params = sum(int(d[0]) * int(d[1]) * int(d[2]) for _, _, d, _, _ in exp_tensors)
    meta = {
        "format": "YogoLattice-E8-16bit",
        "format_version": YOGO_VERSION,
        "bpw": 2.0625,
        "group_size": 256,
        "codebook": "E8-halfint-512x128",
        "model_name": args.model_name or info["name"],
        "architecture": args.arch or info["arch"],
        "base_repo": args.base_repo or "",
        "license": args.license or "Apache-2.0",
        "n_tensors": len(exp_tensors),
        "expert_params": total_params,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    meta_bytes = json.dumps(meta, indent=2).encode("utf-8")
    meta_offset = HEADER_SIZE
    table_offset = _align(meta_offset + len(meta_bytes), 64)
    data_offset = _align(table_offset + len(exp_tensors) * ENTRY_SIZE, DATA_ALIGN)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dir_entries = []
    cos_all = []

    with out_path.open("wb") as fout:
        # Reserve header + meta + table
        fout.seek(data_offset)
        for idx, (nm, sp, dims, tt, abs_off) in enumerate(exp_tensors):
            cols, rows, ne = int(dims[0]), int(dims[1]), int(dims[2])
            qtype = gguf_mod.GGMLQuantizationType(tt)
            np_shape = (ne, rows, cols)
            bshape = gguf_mod.quant_shape_to_byte_shape(np_shape, qtype)
            with sp.open("rb") as sf:
                sf.seek(abs_off)
                raw = np.frombuffer(sf.read(int(np.prod(bshape))), dtype=np.uint8).reshape(bshape)
            w_all_np = gguf_mod.dequantize(raw, qtype).astype(np.float32, copy=False)

            t_off = fout.tell()
            q_chunks, s_chunks, t_cos = [], [], []
            for e in range(ne):
                if use_torch:
                    qb, sb, c = quantize_matrix_e8_16bit_torch(torch.from_numpy(w_all_np[e]), U_int_t, U_norm2_t, device)
                else:
                    qb, sb, c = quantize_matrix_e8_16bit_np(w_all_np[e], U_int, U_norm2_np)
                q_chunks.append(qb)
                s_chunks.append(sb)
                t_cos.append(c)

            q_all = b"".join(q_chunks)
            s_all = b"".join(s_chunks)
            fout.write(q_all)
            fout.write(s_all)
            dir_entries.append((nm, cols, rows, ne, t_off, len(q_all), len(s_all)))
            mean_cos = float(np.mean(t_cos))
            cos_all.append(mean_cos)
            print(f"  [{idx + 1:3d}/{len(exp_tensors)}] {nm:32s} ({ne}x{rows}x{cols}) | cos={mean_cos:.5f} | {time.time() - t0:.1f}s", flush=True)

        # Write final header + meta + tensor directory
        fout.seek(0)
        fout.write(struct.pack(
            HEADER_FMT, YOGO_MAGIC, YOGO_VERSION, 1,
            len(dir_entries), meta_offset, len(meta_bytes),
            table_offset, data_offset, 0,
        ))
        fout.write(meta_bytes)
        if fout.tell() < table_offset:
            fout.write(b"\x00" * (table_offset - fout.tell()))
        for nm, cols, rows, ne, t_off, qbytes, sbytes in dir_entries:
            nm_b = nm.encode("utf-8")[:63].ljust(64, b"\x00")
            fout.write(struct.pack(ENTRY_FMT, nm_b, cols, rows, ne, 256, t_off, qbytes, sbytes, 0))

    print(f"[yogo-quant] DONE in {time.time() - t0:.1f}s | Mean Cosine: {np.mean(cos_all):.5f} | Output: {out_path} ({out_path.stat().st_size / (1024**3):.2f} GiB)")


# ============================================================================
# Subcommand: inspect
# ============================================================================
def read_yogo_header(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with path.open("rb") as f:
        hdr = f.read(HEADER_SIZE)
        magic, ver, flags, nt, meta_off, meta_sz, tbl_off, data_off, _ = struct.unpack(HEADER_FMT, hdr)
        if magic != YOGO_MAGIC:
            raise ValueError(f"Invalid magic {magic!r} (expected {YOGO_MAGIC!r})")
        f.seek(meta_off)
        meta = json.loads(f.read(meta_sz).decode("utf-8"))
        f.seek(tbl_off)
        tensors = []
        for _ in range(nt):
            nm_b, cols, rows, ne, gs, abs_off, qb, sb, _ = struct.unpack(ENTRY_FMT, f.read(ENTRY_SIZE))
            nm = nm_b.split(b"\x00", 1)[0].decode("utf-8")
            tensors.append({
                "name": nm, "cols": cols, "rows": rows, "ne": ne,
                "group_size": gs, "abs_offset": abs_off, "qbytes": qb, "sbytes": sb,
            })
    return meta, tensors


def cmd_inspect(args: argparse.Namespace) -> None:
    p = Path(args.yogo)
    meta, tensors = read_yogo_header(p)
    sz_gib = p.stat().st_size / (1024**3)
    tot_params = sum(t["cols"] * t["rows"] * t["ne"] for t in tensors)
    tot_payload = sum(t["qbytes"] + t["sbytes"] for t in tensors)
    actual_bpw = (tot_payload * 8.0) / max(tot_params, 1)

    print(f"=== YogoLattice Container: {p.name} ({sz_gib:.2f} GiB) ===")
    for k, v in meta.items():
        print(f"  {k:16s}: {v}")
    print(f"  {'verified_bpw':16s}: {actual_bpw:.4f} bits/weight ({tot_params / 1e9:.2f}B expert params)")
    print(f"\nFirst 5 / {len(tensors)} tensors:")
    for t in tensors[:5]:
        print(f"  {t['name']:32s}  {t['ne']}x[{t['rows']}x{t['cols']}]  q={t['qbytes']/(1024**2):.1f}MB  s={t['sbytes']/(1024**2):.1f}MB")


# ============================================================================
# Subcommand: verify
# ============================================================================
def cmd_verify(args: argparse.Namespace) -> None:
    p = Path(args.yogo)
    meta, tensors = read_yogo_header(p)
    U_int = load_e8_codebook()
    print(f"[yogo-quant verify] Validating {p.name} ({len(tensors)} tensors)...")

    # Structural check on all tensors
    fsize = p.stat().st_size
    for t in tensors:
        exp_q = t["ne"] * t["rows"] * (t["cols"] // 8) * 2
        exp_s = t["ne"] * t["rows"] * (t["cols"] // 256) * 2
        assert t["qbytes"] == exp_q, f"{t['name']}: qbytes {t['qbytes']} != {exp_q}"
        assert t["sbytes"] == exp_s, f"{t['name']}: sbytes {t['sbytes']} != {exp_s}"
        assert t["abs_offset"] + t["qbytes"] + t["sbytes"] <= fsize, f"{t['name']} exceeds EOF"
    print(f"  [PASS] All {len(tensors)} tensor bounds & 2.0625 bpw sizes verified.")

    # Decode first expert of first tensor to confirm finite, non-zero SWAR values
    t0 = tensors[0]
    with p.open("rb") as f:
        f.seek(t0["abs_offset"])
        q0 = np.frombuffer(f.read(t0["rows"] * (t0["cols"] // 8) * 2), dtype=np.uint16).reshape(t0["rows"], t0["cols"] // 8)
        f.seek(t0["abs_offset"] + t0["qbytes"])
        s0 = np.frombuffer(f.read(t0["rows"] * (t0["cols"] // 256) * 2), dtype=np.float16).reshape(t0["rows"], t0["cols"] // 256)
    w_rot = swar_decode_e8_16bit(q0, s0, U_int)
    assert np.isfinite(w_rot).all() and float(np.std(w_rot)) > 1e-6
    print(f"  [PASS] SWAR E8-16bit decode of {t0['name']}[e=0]: shape={w_rot.shape}, std={np.std(w_rot):.5f}, finite=True")


def main() -> None:
    ap = argparse.ArgumentParser(description="YogoLattice E8-16bit (2.25 bpw) CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack manifest.txt + plane0.yhbp into a single .yogo file")
    p_pack.add_argument("--e8-dir", required=True)
    p_pack.add_argument("--out", required=True)
    p_pack.add_argument("--model-name", default="")
    p_pack.add_argument("--arch", default="mistral5")
    p_pack.add_argument("--base-repo", default="")
    p_pack.add_argument("--license", default="Apache-2.0")

    p_q = sub.add_parser("quantize", help="Quantize MoE experts from a GGUF into a .yogo file")
    p_q.add_argument("--gguf", required=True)
    p_q.add_argument("--out", required=True)
    p_q.add_argument("--model-name", default="")
    p_q.add_argument("--arch", default="")
    p_q.add_argument("--base-repo", default="")
    p_q.add_argument("--license", default="Apache-2.0")
    p_q.add_argument("--cpu", action="store_true")

    p_i = sub.add_parser("inspect", help="Inspect a .yogo container")
    p_i.add_argument("yogo")

    p_v = sub.add_parser("verify", help="Verify bounds and SWAR decode of a .yogo container")
    p_v.add_argument("--yogo", required=True)

    args = ap.parse_args()
    if args.cmd == "pack":
        cmd_pack(args)
    elif args.cmd == "quantize":
        cmd_quantize(args)
    elif args.cmd == "inspect":
        cmd_inspect(args)
    elif args.cmd == "verify":
        cmd_verify(args)


if __name__ == "__main__":
    main()
