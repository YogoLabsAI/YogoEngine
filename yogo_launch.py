#!/usr/bin/env python3
"""
YogoEngine Auto-Detect Launcher (yogo_launch.py)
Detects available NVIDIA GPU VRAM and free system RAM, computes safe WDDM/OS
headroom budgets, and launches YogoEngine for 320B Zero-NVMe or 95B MoE models.

Usage examples:
  # 320B GLM-5.3-Flash (Zero-NVMe Prompt Sieve, Balanced mode, Web Chat + OpenAI API)
  python yogo_launch.py --gguf GLM-5.3-Flash-00001-of-00004.gguf ^
      --yogo GLM-5.3-Flash-YogoLattice-2.06bpw.yogo ^
      --cold-e12 GLM-5.3-Flash-E8-12b-direct.e12

  # Zero-Drop mode (0% routed experts dropped)
  python yogo_launch.py --gguf ... --yogo ... --cold-e12 ... --mode zero-drop

  # Print resolved command without executing
  python yogo_launch.py --gguf ... --yogo ... --cold-e12 ... --dry-run
"""
import argparse
import ctypes
import os
import pathlib
import subprocess
import sys


def detect_gpus():
    """Return list of (index, name, total_mib, free_mib) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpus.append((int(parts[0]), parts[1], int(parts[2]), int(parts[3])))
        return gpus
    except Exception:
        return []


def detect_ram_gib():
    """Return (total_gib, avail_gib) on Windows or Linux."""
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullTotalPhys / (1024 ** 3), st.ullAvailPhys / (1024 ** 3)
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k.strip()] = int(v.strip().split()[0]) / (1024 ** 2)
        return info.get("MemTotal", 0.0), info.get("MemAvailable", 0.0)
    except Exception:
        return 0.0, 0.0


def main():
    ap = argparse.ArgumentParser(description="Auto-detect launcher for YogoEngine (95B-320B MoE)")
    ap.add_argument("--gguf", required=True, help="Path to source GGUF (or shard 00001)")
    ap.add_argument("--yogo", required=True, help="Path to E8-16b .yogo file (or folder for 95B)")
    ap.add_argument("--cold-e12", default="", help="Path to E8-12b .e12 file (enables 320B Zero-NVMe mode)")
    ap.add_argument("--mtp-e12", default="", help="Optional path to MTP blk.45 .e12 pack")
    ap.add_argument("--mtp", type=int, default=0, help="Optional MTP speculative draft depth (e.g. 2 or 3)")
    ap.add_argument("--mode", choices=["balanced", "zero-drop", "fast"], default="balanced",
                    help="RDTE mode: balanced (0.08, recommended), zero-drop (0.00), fast (0.10)")
    ap.add_argument("--ctx", type=int, default=4096, help="Context length (default: 4096)")
    ap.add_argument("--port", type=int, default=8080, help="HTTP server port (default: 8080)")
    ap.add_argument("--dyn-gb", type=float, default=None, help="Override GPU 0 expert VRAM budget (GiB)")
    ap.add_argument("--vault-gb", type=float, default=None, help="Override GPU 1 vault VRAM budget (GiB)")
    ap.add_argument("--ram-gb", type=float, default=None, help="Override host RAM expert budget (GiB)")
    ap.add_argument("--exe", default="", help="Path to yogo-engine.exe")
    ap.add_argument("--dry-run", action="store_true", help="Print command without launching")
    args = ap.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent
    exe = pathlib.Path(args.exe) if args.exe else (repo_root / "build" / "yogo-engine.exe")
    if not exe.exists() and not args.dry_run:
        print(f"[yogo_launch] Binary not found: {exe}")
        print("[yogo_launch] Build first with: .\\build.bat")
        sys.exit(1)

    for label, p in [("GGUF", args.gguf), ("YOGO", args.yogo)]:
        if not pathlib.Path(p).exists() and not args.dry_run:
            print(f"[yogo_launch] Missing {label} path: {p}")
            sys.exit(1)
    if args.cold_e12 and not pathlib.Path(args.cold_e12).exists() and not args.dry_run:
        print(f"[yogo_launch] Missing --cold-e12 file: {args.cold_e12}")
        sys.exit(1)

    gpus = detect_gpus()
    tot_ram, avail_ram = detect_ram_gib()
    print("[yogo_launch] Hardware probe:")
    if gpus:
        for idx, name, tot_m, free_m in gpus:
            print(f"  GPU {idx}: {name} ({free_m/1024:.2f} GiB free / {tot_m/1024:.2f} GiB total)")
    else:
        print("  GPU: nvidia-smi unavailable (using conservative defaults)")
    print(f"  RAM: {avail_ram:.2f} GiB available / {tot_ram:.2f} GiB total")

    # Compute safe WDDM/OS headroom budgets for 320B Zero-NVMe mode
    rdte_map = {"zero-drop": "0.00", "balanced": "0.08", "fast": "0.10"}
    cmd = [str(exe), args.gguf, args.yogo]

    if args.cold_e12:
        # Sort GPUs by total VRAM descending to match YogoEngine's fast/vault assignment
        if len(gpus) >= 2:
            # Conservative WDDM-safe defaults matching 12 GiB + 12 GiB verified layout
            # GPU 0 carries 6.68 GiB dense trunk + ~1.5 GiB runtime/WDDM headroom
            fast_tot = max(g[2] for g in gpus) / 1024.0
            vault_tot = min(g[2] for g in gpus) / 1024.0
            dyn_gb = args.dyn_gb if args.dyn_gb is not None else round(max(1.5, min(fast_tot - 9.4, 2.60 if fast_tot <= 13.0 else fast_tot - 9.0)), 2)
            vault_gb = args.vault_gb if args.vault_gb is not None else round(max(2.0, vault_tot - 1.4), 2)
        elif len(gpus) == 1:
            fast_tot = gpus[0][2] / 1024.0
            dyn_gb = args.dyn_gb if args.dyn_gb is not None else round(max(1.5, fast_tot - 9.2), 2)
            vault_gb = args.vault_gb if args.vault_gb is not None else 0.0
        else:
            dyn_gb = args.dyn_gb if args.dyn_gb is not None else 2.60
            vault_gb = args.vault_gb if args.vault_gb is not None else 10.6

        if args.ram_gb is not None:
            ram_gb = args.ram_gb
        elif avail_ram >= 49.0:
            ram_gb = 46.0
        elif avail_ram > 12.0:
            ram_gb = round(max(8.0, avail_ram - 4.5), 1)
        else:
            ram_gb = 46.0

        cmd += [
            "--cold-e12", args.cold_e12,
            "--ram-gb", f"{ram_gb:g}",
            "--dyn-gb", f"{dyn_gb:.2f}",
            "--sieve",
            "--vram-e12",
            "--rdte-ram", rdte_map[args.mode],
        ]
        if vault_gb > 0:
            cmd += ["--vault-gb", f"{vault_gb:g}"]
        if args.mtp > 0 and args.mtp_e12:
            cmd += ["--mtp", str(args.mtp), "--mtp-e12", args.mtp_e12]

    cmd += ["--ctx", str(args.ctx), "--serve", str(args.port)]

    print(f"[yogo_launch] Mode: {args.mode} | Endpoint: http://127.0.0.1:{args.port}/")
    print("[yogo_launch] Command:", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if args.dry_run:
        return

    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
