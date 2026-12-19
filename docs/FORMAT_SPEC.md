# YogoLattice `.yogo` Format Specification (`YOGOLAT1`, v1)

**YogoLattice** is an open, MIT-licensed 2.0625-bit-per-weight (`E8-16bit`) vector quantization format designed specifically for **Mixture-of-Experts (MoE)** LLMs. It compresses MoE expert weights **~2.1× smaller than 4-bit** (`MXFP4` / `Q4_K`) while preserving near-4-bit reasoning, coding, and tool-calling quality, without calibration data or fine-tuning.

---

## Why YogoLattice Beats Standard 2-Bit Quantization

Standard low-bit formats (`Q2_K`, `IQ2`) round **one weight at a time** (scalar quantization). Below ~2.5 bits per weight, scalar rounding destroys the geometry of neural network weight matrices, causing hallucinations and broken tool calls.

**YogoLattice (`E8-16bit`)** solves this in three steps:
1. **Keep sensitive dense layers intact:** Attention, SSM/Mamba, routers, embeddings, and the LM head stay at high precision (`Q8_0` / `F16`) in the base GGUF.
2. **Hadamard rotation (`FWHT`):** Each MoE expert weight matrix is rotated along its input axis using a Fast Walsh-Hadamard Transform (`blk_n = K` if `K` is a power of 2, else `256`), turning heavy-tailed outlier weights into smooth Gaussian distributions.
3. **8D $E_8$ Lattice Vector Packing:** Instead of quantizing 1 weight at a time, **8 weights are packed together into one `uint16_t` (`2.000 bpw`)** using the mathematically densest sphere packing in 8 dimensions (the half-integer $E_8$ coset $D_8 + \frac{1}{2}$), paired with one `float16` least-squares scale per 256 weights (`+0.0625 bpw` → **`2.0625 bpw` total**).

At inference time, `YogoEngine` decodes 8 weights in **branchless GPU register SWAR instructions** directly inside the `__dp4a` matrix-vector kernel, with zero lookup memory bottlenecks and no calibration dataset required.

---

## Binary Container Layout (`YOGOLAT1`)

All integers are **little-endian**.

### 1. File Header (64 bytes, offset `0`)
| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | `8` | `char[8]` | `magic` | `"YOGOLAT1"` |
| `8` | `4` | `uint32` | `version` | `1` |
| `12` | `4` | `uint32` | `flags` | Bit `0` = `1` (Hadamard E8-16bit, group size `256`) |
| `16` | `8` | `uint64` | `n_tensors` | Number of 3D MoE expert tensors |
| `24` | `8` | `uint64` | `meta_offset` | Byte offset of UTF-8 JSON metadata block |
| `32` | `8` | `uint64` | `meta_size` | Byte length of UTF-8 JSON metadata block |
| `40` | `8` | `uint64` | `table_offset` | Byte offset of tensor directory (64-byte aligned) |
| `48` | `8` | `uint64` | `data_offset` | Byte offset of raw tensor payloads (4096-byte aligned) |
| `56` | `8` | `uint64` | `reserved` | `0` |

### 2. Tensor Directory (`n_tensors` × 112 bytes, at `table_offset`)
| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | `64` | `char[64]` | `name` | Null-padded GGUF tensor name (e.g. `blk.3.ffn_up_exps.weight`) |
| `64` | `4` | `uint32` | `cols` | Input dimension `K` (multiple of `256`) |
| `68` | `4` | `uint32` | `rows` | Output dimension `N` |
| `72` | `4` | `uint32` | `ne` | Number of experts `E` |
| `76` | `4` | `uint32` | `group_size` | `256` |
| `80` | `8` | `uint64` | `abs_offset` | Absolute byte offset of `[qdata][scales]` in file |
| `88` | `8` | `uint64` | `qbytes` | `ne * rows * (cols / 8) * 2` bytes (`uint16_t` codewords) |
| `96` | `8` | `uint64` | `sbytes` | `ne * rows * (cols / 256) * 2` bytes (`float16` scales) |
| `104` | `8` | `uint64` | `reserved` | `0` |

### 3. 16-Bit $E_8$ Codeword Bit Layout (`uint16_t`)
- **Bits `[0..8]` (9 bits):** Pattern index `p` (`0..511`) into the fixed 512-entry unsigned half-integer codebook (`src/yogo_e8_table.h`, where each byte is $2|u_i| \in \{1, 3, 5, 7\}$).
- **Bits `[9..15]` (7 bits):** Free sign bits `s_0..s_6` (`1` = negative, `0` = positive).
- **8th sign bit (`s_7`):** Reconstructed algebraically at zero bit cost via $E_8$ parity:
  `s_7 = (popcount(s_0..s_6) ^ par(p)) & 1`, where `par(p) = 1` iff $\sum_{i=0}^{7} (2|u_i|) \equiv 2 \pmod{4}$.

---

## Reference Tools

```bash
# Inspect any .yogo file
python tools/yogo_quant.py inspect model-YogoLattice-2.06bpw.yogo

# Verify tensor bounds & bit-exact SWAR decoding
python tools/yogo_quant.py verify --yogo model-YogoLattice-2.06bpw.yogo

# Quantize any MoE GGUF into YogoLattice E8-16bit (.yogo)
python tools/yogo_quant.py quantize --gguf model.gguf --out model-YogoLattice-2.06bpw.yogo
```
