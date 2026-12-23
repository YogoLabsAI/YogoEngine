import os
import re
import sys
import json
import time
import subprocess

# Reuse the exact 5 Phase Diagram prompts from exp58_320b_gauntlet.py!
sys.path.insert(0, r"C:\Users\james\Dev\YogoEngine\benchmarks")
import exp58_320b_gauntlet as g

OUT_DIR = r"C:\Users\james\Dev\YogoEngine\benchmarks\exp59_out"
os.makedirs(OUT_DIR, exist_ok=True)
SUB = {"C01", "C02", "C04", "L01", "L02"}

def run_1gpu(name, extra_args):
    pfile = os.path.join(OUT_DIR, f"prompts_{name}.tsv")
    g.write_prompt_file(pfile, subset=SUB)
    cmd = [
        g.ENGINE, g.GGUF, g.E8_DIR,
        "--pg24", g.PG24,
        "--dense-q4",
        "--no-vault",
        "--dyn-gb", "5.8",
        "--ram-gb", "51.0",
        "--ctx", "1024",
        "--no-think",
        "--prompt-file", pfile,
    ] + extra_args
    print(f"\n=== SINGLE-12GB-GPU (1x GPU, 0 NVMe): {name} ===")
    print("CMD:", " ".join(cmd))
    sys.stdout.flush()
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    log_path = os.path.join(OUT_DIR, f"log_{name}.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(proc.stdout)
        if proc.stderr:
            f.write("\n--- STDERR ---\n" + proc.stderr)
    if proc.returncode != 0:
        print(f"ERROR rc={proc.returncode} in {dt:.1f}s")
        for ln in proc.stdout.splitlines()[-20:]:
            print("  ", ln)
        return None
    parsed = g.parse_run(proc.stdout)
    c_ok, c_tot, l_ok, l_tot = 0, 0, 0, 0
    c_toks, c_sec, l_toks, l_sec = 0, 0.0, 0, 0.0
    vram_list, acc_list = [], []
    det = {}
    for pid in ["C01", "C02", "C04", "L01", "L02"]:
        r = parsed.get(pid)
        if not r:
            continue
        vram_list.append(r["vram_pct"])
        if r["draft_acc"] > 0:
            acc_list.append(r["draft_acc"])
        if pid.startswith("C"):
            ok, msg = g.check_code(pid, r["output"], preimport=False)
            c_tot += 1; c_ok += int(ok)
            c_toks += r["n_tok"]; c_sec += r["n_tok"] / max(1e-6, r["tok_s"])
            det[pid] = {"ok": ok, "n_tok": r["n_tok"], "tok_s": r["tok_s"], "vram": r["vram_pct"], "acc": r["draft_acc"], "msg": msg}
        else:
            # Ignore decorative === / --- banner lines when checking loops
            clean_txt = re.sub(r"^[ /#*]*[=\-]{8,}.*$", "", r["output"], flags=re.M)
            looped, msg = g.detect_loop(clean_txt)
            ok = (not looped) and (r["n_tok"] >= 120)
            l_tot += 1; l_ok += int(ok)
            l_toks += r["n_tok"]; l_sec += r["n_tok"] / max(1e-6, r["tok_s"])
            det[pid] = {"ok": ok, "n_tok": r["n_tok"], "tok_s": r["tok_s"], "vram": r["vram_pct"], "acc": r["draft_acc"], "msg": msg}

    # Check NVMe lock line
    m_nv = re.search(r"Tier 4 NVMe tail\s*:\s*(\d+) experts", proc.stdout)
    nvme_exp = int(m_nv.group(1)) if m_nv else -1
    m_vr = re.search(r"VRAM total = (\d+) = ([\d.]+)%", proc.stdout)
    vram_exp = m_vr.group(0) if m_vr else "unknown"

    summary = {
        "name": name,
        "elapsed_s": round(dt, 1),
        "vram_plan": vram_exp,
        "nvme_experts": nvme_exp,
        "code_exec": f"{c_ok}/{c_tot}",
        "anti_loop": f"{l_ok}/{l_tot}",
        "code_tok_s": round(c_toks / max(1e-6, c_sec), 2),
        "long_tok_s": round(l_toks / max(1e-6, l_sec), 2),
        "overall_tok_s": round((c_toks + l_toks) / max(1e-6, c_sec + l_sec), 2),
        "mean_vram_pct": round(sum(vram_list) / max(1, len(vram_list)), 1),
        "mean_draft_acc": round(sum(acc_list) / max(1, len(acc_list)), 1) if acc_list else 0.0,
        "details": det,
    }
    print(f"[1GPU {name}] {vram_exp} | NVMe={nvme_exp} | Code={summary['code_exec']} @ {summary['code_tok_s']} tok/s | "
          f"Long={summary['anti_loop']} @ {summary['long_tok_s']} tok/s | Overall={summary['overall_tok_s']} tok/s | VRAM={summary['mean_vram_pct']}% | acc={summary['mean_draft_acc']}%")
    for pid, d in det.items():
        print(f"  {pid}: {'PASS' if d['ok'] else 'FAIL'} | {d['n_tok']:3d} tok | {d['tok_s']:5.2f} tok/s | VRAM={d['vram']:4.1f}% | {d['msg']}")
    sys.stdout.flush()
    return summary

if __name__ == "__main__":
    res = []
    res.append(run_1gpu("1gpu_static_b1", []))
    res.append(run_1gpu("1gpu_sieve_b1", ["--sieve"]))
    res.append(run_1gpu("1gpu_grav012_b1", ["--sieve", "--sieve-gravity", "0.12"]))
    res.append(run_1gpu("1gpu_regime2_k3_g012", [
        "--sieve", "--sieve-gravity", "0.12",
        "--mtp", "3", "--mtp-e12", g.MTP, "--mtp-conf", "0.55", "--mtp-rdte", "0.10"
    ]))
    res.append(run_1gpu("1gpu_regime2_k3_g015", [
        "--sieve", "--sieve-gravity", "0.15",
        "--mtp", "3", "--mtp-e12", g.MTP, "--mtp-conf", "0.55", "--mtp-rdte", "0.10"
    ]))
    out = os.path.join(OUT_DIR, "summary_single_12gb.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved Single-12GB-GPU summary to {out}")
