#!/usr/bin/env python3
"""
YogoEngine CLI (yogo) - Frontier MoE Inference Engine for Consumer Hardware
Zero-NVMe P-G24 (1.50 bpw) + Predictive Prompt Sieve + Sieve-Gravity + Regime-Flip MTP

Commands:
  yogo doctor                          Probe GPUs, VRAM, RAM, CUDA, and built binaries
  yogo build [--arch sm_86]            Compile yogo-engine and P-G24 GPU packers
  yogo pack qwen35 --gguf ... --out .. Extract Dense Q8 + pack 30,720 experts (+ optional MTP)
  yogo pack glm5   --gguf ... --out .. Pack GLM-5.3-Flash 320B experts to P-G24 (1.50 bpw)
  yogo run <model_dir> [options]       Auto-detect model & hardware, launch Web UI + OpenAI API
  yogo chat [--url http://127.0.0.1:8080]  Interactive streaming terminal chat client
  yogo repro-olmoe                     2-minute single-GPU cross-architecture Sieve-Gravity repro
"""
import argparse
import ctypes
import glob
import os
import pathlib
import shutil
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent
BUILD_DIR = REPO_ROOT / "build"

ANSI = os.name != "nt" or os.system("") == 0
BOLD   = "\033[1m"  if ANSI else ""
DIM    = "\033[90m" if ANSI else ""
CYAN   = "\033[96m" if ANSI else ""
GREEN  = "\033[92m" if ANSI else ""
YELLOW = "\033[93m" if ANSI else ""
RED    = "\033[91m" if ANSI else ""
RESET  = "\033[0m"  if ANSI else ""


def detect_gpus():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        gpus = []
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 4:
                pwr = p[4] if len(p) >= 5 else "?"
                gpus.append({
                    "index": int(p[0]),
                    "name": p[1],
                    "total_gib": int(p[2]) / 1024.0,
                    "free_gib": int(p[3]) / 1024.0,
                    "power_w": pwr,
                })
        return gpus
    except Exception:
        return []


def detect_ram_gib():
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


def find_bin(name: str) -> pathlib.Path:
    suffix = ".exe" if os.name == "nt" else ""
    return BUILD_DIR / f"{name}{suffix}"


def banner(title: str):
    print(f"\n{BOLD}{CYAN}YogoEngine v2.6{RESET} {DIM}| {title}{RESET}")
    print(f"{DIM}{'-' * 72}{RESET}")


def cmd_doctor(_args):
    banner("System & Hardware Doctor")
    gpus = detect_gpus()
    tot_ram, free_ram = detect_ram_gib()
    tot_vram = sum(g["total_gib"] for g in gpus)

    print(f"{BOLD}GPUs:{RESET}")
    if gpus:
        for g in gpus:
            print(f"  [{g['index']}] {g['name']} | {g['free_gib']:.2f} GiB free / {g['total_gib']:.2f} GiB total | cap {g['power_w']}W")
    else:
        print(f"  {YELLOW}No NVIDIA GPU detected via nvidia-smi{RESET}")

    print(f"\n{BOLD}Host RAM:{RESET} {free_ram:.2f} GiB free / {tot_ram:.2f} GiB total")
    print(f"{BOLD}CUDA (nvcc):{RESET} {shutil.which('nvcc') or YELLOW + 'not on PATH' + RESET}")

    print(f"\n{BOLD}Built Binaries:{RESET}")
    for b in ["yogo-engine", "pack_qwen35_pg24", "pack_pg24"]:
        p = find_bin(b)
        st = f"{GREEN}READY{RESET} ({p})" if p.exists() else f"{YELLOW}NOT BUILT{RESET} (run: yogo build)"
        print(f"  {b:18s}: {st}")

    print(f"\n{BOLD}Zero-SSD Frontier MoE Compatibility:{RESET}")
    if tot_vram >= 20.0 and tot_ram >= 60.0:
        print(f"  {GREEN}[OK]{RESET} Qwen3.5-397B-A17B (P-G24 1.50 bpw, 72.1 GiB) -> Fits 100% Zero-SSD (~40-53 tok/s)")
        print(f"  {GREEN}[OK]{RESET} GLM-5.3-Flash 320B (P-G24 1.50 bpw, 54.2 GiB) -> Fits 100% Zero-SSD (~35-41 tok/s)")
    elif tot_vram >= 10.0 and tot_ram >= 56.0:
        print(f"  {GREEN}[OK]{RESET} GLM-5.3-Flash 320B Single-12GB Mode (Zero-SSD, ~20-25 tok/s)")
        print(f"  {YELLOW}[NOTE]{RESET} Qwen3.5-397B Single-12GB Mode needs ~76+ GiB RAM for Zero-SSD")
    else:
        print(f"  {YELLOW}[INFO]{RESET} Under 12 GiB VRAM or 56 GiB RAM: run 'yogo repro-olmoe' for 7B MoE verification.")
    print()


def cmd_build(args):
    banner(f"Building YogoEngine + P-G24 Packers (arch={args.arch})")
    if os.name == "nt":
        env = os.environ.copy()
        env["YOGO_CUDA_ARCH"] = args.arch
        rc = subprocess.call(["cmd", "/c", str(REPO_ROOT / "build.bat")], cwd=str(REPO_ROOT), env=env)
        sys.exit(rc)
    else:
        env = os.environ.copy()
        env["YOGO_CUDA_ARCH"] = args.arch
        rc = subprocess.call(["bash", str(REPO_ROOT / "build_linux.sh")], cwd=str(REPO_ROOT), env=env)
        sys.exit(rc)


def cmd_pack(args):
    out_dir = pathlib.Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf = pathlib.Path(args.gguf).resolve()
    if not gguf.exists():
        print(f"{RED}Error:{RESET} GGUF not found: {gguf}")
        sys.exit(1)

    if args.arch == "qwen35":
        banner("Packing Qwen3.5-397B-A17B -> Zero-NVMe P-G24 (1.50 bpw)")
        packer = find_bin("pack_qwen35_pg24")
        if not packer.exists():
            print(f"{RED}Error:{RESET} {packer} not found. Run 'yogo build' first.")
            sys.exit(1)

        dense_out = out_dir / "Qwen3.5-397B-Dense-Q8.gguf"
        pg24_out  = out_dir / "Qwen3.5-397B-PG24-1.50bpw.pg24"

        if not dense_out.exists() or args.force:
            print(f"{BOLD}[1/3] Extracting standalone Dense Q8 trunk -> {dense_out.name}{RESET}")
            rc = subprocess.call([sys.executable, str(REPO_ROOT / "tools" / "extract_qwen35_dense.py"), str(gguf), str(dense_out)])
            if rc != 0: sys.exit(rc)

        if not pg24_out.exists() or args.force:
            print(f"\n{BOLD}[2/3] Packing 30,720 experts to P-G24 (1.50 bpw, 72.07 GiB) -> {pg24_out.name}{RESET}")
            rc = subprocess.call([str(packer), str(gguf), str(pg24_out), "60"])
            if rc != 0: sys.exit(rc)

        if args.mtp_dir:
            mtp_dir = pathlib.Path(args.mtp_dir).resolve()
            mtp_dense = out_dir / "Qwen3.5-397B-MTP-Dense-Q8.gguf"
            mtp_tmp   = out_dir / "mtp_exps_tmp.gguf"
            mtp_pg24  = out_dir / "Qwen3.5-397B-MTP.pg24"
            print(f"\n{BOLD}[3/3] Extracting & packing Native MTP speculative layer -> {mtp_pg24.name}{RESET}")
            rc = subprocess.call([sys.executable, str(REPO_ROOT / "tools" / "extract_qwen35_mtp_gguf.py"), str(mtp_dir), str(mtp_dense), str(mtp_tmp)])
            if rc != 0: sys.exit(rc)
            rc = subprocess.call([str(packer), str(mtp_tmp), str(mtp_pg24), "1"])
            try: mtp_tmp.unlink()
            except OSError: pass
            if rc != 0: sys.exit(rc)

        print(f"\n{GREEN}{BOLD}DONE!{RESET} Launch with:")
        print(f"  yogo run \"{out_dir}\" --profile balanced\n")

    elif args.arch == "glm5":
        banner("Packing GLM-5.3-Flash 320B -> Zero-NVMe P-G24 (1.50 bpw)")
        packer = find_bin("pack_pg24")
        if not packer.exists():
            print(f"{RED}Error:{RESET} {packer} not found. Run 'yogo build' first.")
            sys.exit(1)
        pg24_out = out_dir / "GLM-5.3-Flash-PG24-1.50bpw.pg24"
        rc = subprocess.call([str(packer), str(gguf), str(pg24_out)])
        sys.exit(rc)


def resolve_model_dir(model_path: pathlib.Path):
    """Auto-detect packed Qwen3.5-397B or GLM-5.3-320B bundle inside a directory."""
    if not model_path.exists():
        print(f"{RED}Error:{RESET} Model path not found: {model_path}")
        sys.exit(1)

    if model_path.is_dir():
        files = list(model_path.iterdir())
        dense = next((f for f in files if f.name.lower().endswith("-dense-q8.gguf") and "mtp" not in f.name.lower()), None)
        if not dense:
            dense = next((f for f in files if f.name.lower().endswith(".gguf") and "mtp" not in f.name.lower() and ("00001" in f.name or not any("00001" in x.name for x in files))), None)
        pg24 = next((f for f in files if f.name.lower().endswith(".pg24") and "mtp" not in f.name.lower()), None)
        mtp_dense = next((f for f in files if "mtp" in f.name.lower() and f.name.lower().endswith(".gguf")), None)
        mtp_pg24  = next((f for f in files if "mtp" in f.name.lower() and f.name.lower().endswith(".pg24")), None)
        mtp_e12   = next((f for f in files if "mtp" in f.name.lower() and f.name.lower().endswith(".e12")), None)
        is_q35 = (dense and "qwen" in dense.name.lower()) or (pg24 and "qwen" in pg24.name.lower())
        return {
            "arch": "qwen35" if is_q35 else "glm5",
            "dense": dense,
            "pg24": pg24,
            "mtp_dense": mtp_dense,
            "mtp_pg24": mtp_pg24,
            "mtp_e12": mtp_e12,
        }
    return {"arch": "unknown", "dense": model_path, "pg24": None, "mtp_dense": None, "mtp_pg24": None, "mtp_e12": None}


def cmd_run(args):
    exe = find_bin("yogo-engine")
    if not exe.exists() and not args.dry_run:
        print(f"{RED}Error:{RESET} {exe} not found. Run 'yogo build' first.")
        sys.exit(1)

    m = resolve_model_dir(pathlib.Path(args.model).resolve())
    dense = pathlib.Path(args.gguf).resolve() if args.gguf else m["dense"]
    pg24  = pathlib.Path(args.pg24).resolve() if args.pg24 else m["pg24"]
    if not dense or not pg24:
        print(f"{RED}Error:{RESET} Could not auto-detect Dense GGUF and .pg24 expert pack in {args.model}")
        print("Pass --gguf <dense.gguf> --pg24 <experts.pg24> explicitly.")
        sys.exit(1)

    arch = args.arch or m["arch"]
    gpus = detect_gpus()
    tot_ram, free_ram = detect_ram_gib()

    banner(f"Launching {arch.upper()} Zero-NVMe P-G24 ({args.profile} profile)")
    if gpus:
        for g in gpus:
            print(f"  GPU {g['index']}: {g['name']} ({g['free_gib']:.2f}/{g['total_gib']:.2f} GiB free, cap {g['power_w']}W)")
    print(f"  RAM  : {free_ram:.2f} GiB free / {tot_ram:.2f} GiB total")

    cmd = [str(exe), str(dense), str(pg24), "--dense-q4", "--sieve", "--ctx", str(args.ctx)]

    if arch == "qwen35":
        # Calibrated pre-softmax logit gravity profiles (e^delta odds tilt)
        profiles = {
            "exact":     (0.00, 0, False),
            "balanced":  (1.00, 0, True),   # Verified Golden Knee: 41.3 tok/s, 96% HE / 88% GSM8K
            "turbo":     (1.25, 0, True),   # Faster (~45 tok/s), slight math tradeoff
            "protected": (1.50, 2, True),   # Top-2 exact specialists protected
        }
        grav, prot, use_mtp = profiles[args.profile]
        if args.gravity is not None: grav = args.gravity
        if args.protect is not None: prot = args.protect
        cmd += ["--sieve-gravity", f"{grav:.2f}"]
        if prot > 0:
            cmd += ["--sieve-protect", str(prot)]
        if args.dyn_gb is not None:   cmd += ["--dyn-gb", f"{args.dyn_gb:.2f}"]
        if args.vault_gb is not None: cmd += ["--vault-gb", f"{args.vault_gb:.2f}"]
        if args.single_gpu:           cmd += ["--no-vault"]
        mtp_d = pathlib.Path(args.mtp_dense).resolve() if args.mtp_dense else m["mtp_dense"]
        mtp_p = pathlib.Path(args.mtp_pg24).resolve() if args.mtp_pg24 else m["mtp_pg24"]
        if use_mtp and not args.no_mtp and mtp_d and mtp_p and mtp_d.exists() and mtp_p.exists():
            cmd += ["--mtp", str(args.mtp), "--mtp-dense", str(mtp_d), "--mtp-pg24", str(mtp_p),
                    "--mtp-conf", "0.55", "--mtp-rdte", "0.05"]
    else:
        # GLM-5.3-Flash 320B sigmoid-space gravity profiles
        profiles = {
            "exact":     (0.00, 0, False),
            "balanced":  (0.12 if args.single_gpu else 0.15, 0, True),
            "turbo":     (0.18, 0, True),
            "protected": (0.15, 2, True),
        }
        grav, prot, use_mtp = profiles[args.profile]
        if args.gravity is not None: grav = args.gravity
        if args.protect is not None: prot = args.protect
        cmd += ["--pg24", str(pg24), "--sieve-gravity", f"{grav:.2f}"]
        if prot > 0:
            cmd += ["--sieve-protect", str(prot)]
        if args.single_gpu:
            cmd += ["--no-vault", "--dyn-gb", f"{args.dyn_gb or 5.80:.2f}", "--ram-gb", f"{args.ram_gb or 51.0:.1f}"]
        else:
            cmd += ["--dyn-gb", f"{args.dyn_gb or 4.00:.2f}", "--vault-gb", f"{args.vault_gb or 10.60:.2f}",
                    "--ram-gb", f"{args.ram_gb or 44.0:.1f}"]
        mtp_e = pathlib.Path(args.mtp_e12).resolve() if args.mtp_e12 else m["mtp_e12"]
        if use_mtp and not args.no_mtp and mtp_e and mtp_e.exists():
            cmd += ["--mtp", str(args.mtp), "--mtp-e12", str(mtp_e), "--mtp-conf", "0.55", "--mtp-rdte", "0.05"]

    if args.prompt:
        cmd += ["--bench", str(args.max_tokens), "--prompt", args.prompt]
        if args.no_think:
            cmd += ["--no-think"]
    else:
        cmd += ["--serve", str(args.port)]
        if args.bind_all:
            cmd += ["--bind-all"]
        print(f"\n  {GREEN}{BOLD}Web Chat UI:{RESET} http://127.0.0.1:{args.port}/")
        print(f"  {GREEN}{BOLD}OpenAI API :{RESET} http://127.0.0.1:{args.port}/v1/chat/completions")

    print(f"  {DIM}Command: {' '.join(cmd)}{RESET}\n")
    if args.dry_run:
        return
    sys.exit(subprocess.call(cmd))


def cmd_chat(args):
    extra = ["--url", args.url, "--effort", args.effort, "--temp", str(args.temp)]
    if args.prompt:
        extra += ["-p", args.prompt]
    sys.exit(subprocess.call([sys.executable, str(REPO_ROOT / "yogo_cli.py")] + extra))


def cmd_repro_olmoe(args):
    banner("2-Minute Single-GPU Cross-Architecture Proof (OLMoE-1B-7B)")
    script = REPO_ROOT / "benchmarks" / "repro_sieve_gravity_olmoe.py"
    cmd = [sys.executable, str(script)]
    if args.model_id:
        cmd += ["--model", args.model_id]
    if args.device:
        cmd += ["--device", args.device]
    sys.exit(subprocess.call(cmd))


def main():
    ap = argparse.ArgumentParser(
        prog="yogo",
        description="YogoEngine v2.6: Zero-NVMe P-G24 + Sieve-Gravity + Regime-Flip MoE Inference",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Probe GPUs, RAM, CUDA, and Zero-SSD model compatibility")

    pb = sub.add_parser("build", help="Compile yogo-engine and P-G24 GPU packers")
    pb.add_argument("--arch", default="sm_86", help="CUDA arch (default: sm_86; use sm_89 for RTX 40xx, sm_120 for RTX 50xx)")

    pp = sub.add_parser("pack", help="Pack a frontier MoE GGUF into Zero-NVMe 1.50 bpw P-G24")
    pp.add_argument("arch", choices=["qwen35", "glm5"], help="Model family")
    pp.add_argument("--gguf", required=True, help="Path to source GGUF (shard 00001)")
    pp.add_argument("--out", required=True, help="Output directory for packed runtime bundle")
    pp.add_argument("--mtp-dir", default="", help="(Qwen3.5) Optional HF BF16 directory containing MTP shards")
    pp.add_argument("--force", action="store_true", help="Overwrite existing packed files")

    pr = sub.add_parser("run", help="Launch Web Chat UI + OpenAI API (or one-shot prompt)")
    pr.add_argument("model", help="Directory containing packed model bundle (Dense GGUF + .pg24 + optional MTP)")
    pr.add_argument("--arch", choices=["qwen35", "glm5"], default=None, help="Override auto-detected architecture")
    pr.add_argument("--profile", choices=["exact", "balanced", "turbo", "protected"], default="balanced",
                    help="Routing profile: exact (grav=0), balanced (Golden Knee, default), turbo, protected (top-2)")
    pr.add_argument("--gravity", type=float, default=None, help="Override Sieve-Gravity delta")
    pr.add_argument("--protect", type=int, default=None, help="Override top-P protected exact specialists")
    pr.add_argument("--mtp", type=int, default=3, help="Speculative MTP draft depth K (default: 3)")
    pr.add_argument("--no-mtp", action="store_true", help="Disable Native MTP speculative decoding")
    pr.add_argument("--single-gpu", action="store_true", help="Single-GPU mode (disables GPU 1 Vault)")
    pr.add_argument("--ctx", type=int, default=16384, help="Context length (default: 16384)")
    pr.add_argument("--port", type=int, default=8080, help="HTTP server port (default: 8080)")
    pr.add_argument("--bind-all", action="store_true", help="Bind 0.0.0.0 instead of 127.0.0.1")
    pr.add_argument("--dyn-gb", type=float, default=None, help="Override GPU 0 expert VRAM budget (GiB)")
    pr.add_argument("--vault-gb", type=float, default=None, help="Override GPU 1 vault VRAM budget (GiB)")
    pr.add_argument("--ram-gb", type=float, default=None, help="Override host RAM expert budget (GiB)")
    pr.add_argument("--gguf", default="", help="Explicit Dense GGUF path")
    pr.add_argument("--pg24", default="", help="Explicit .pg24 expert pack path")
    pr.add_argument("--mtp-dense", default="", help="Explicit Qwen3.5 MTP Dense GGUF path")
    pr.add_argument("--mtp-pg24", default="", help="Explicit Qwen3.5 MTP .pg24 path")
    pr.add_argument("--mtp-e12", default="", help="Explicit GLM-5.3 MTP .e12 path")
    pr.add_argument("--prompt", default="", help="Run a one-shot CLI benchmark prompt instead of HTTP server")
    pr.add_argument("--max-tokens", type=int, default=350, help="Max tokens for --prompt mode")
    pr.add_argument("--no-think", action="store_true", help="Disable <think> reasoning block in --prompt mode")
    pr.add_argument("--dry-run", action="store_true", help="Print resolved engine command without launching")

    pc = sub.add_parser("chat", help="Terminal streaming chat client for a running YogoEngine server")
    pc.add_argument("--url", default="http://127.0.0.1:8080")
    pc.add_argument("--effort", default="none", choices=["none", "low", "medium", "high"])
    pc.add_argument("--temp", type=float, default=0.0)
    pc.add_argument("-p", "--prompt", default="")

    po = sub.add_parser("repro-olmoe", help="2-minute single-GPU OLMoE-1B-7B Sieve-Gravity verification")
    po.add_argument("--model", dest="model_id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    po.add_argument("--device", default="auto")

    args = ap.parse_args()
    dispatch = {
        "doctor": cmd_doctor,
        "build": cmd_build,
        "pack": cmd_pack,
        "run": cmd_run,
        "chat": cmd_chat,
        "repro-olmoe": cmd_repro_olmoe,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
