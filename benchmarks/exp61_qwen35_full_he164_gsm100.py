import os
import re
import sys
import json
import math
import time
import tempfile
import subprocess

ENGINE    = r"C:\Users\james\Dev\YogoEngine\build\yogo-engine.exe"
DENSE     = r"D:\yogo_experiments\qwen35_397b\Qwen3.5-397B-Dense-Q8.gguf"
PG24      = r"D:\yogo_experiments\qwen35_397b\Qwen3.5-397B-PG24-1.50bpw.pg24"
MTP_DENSE = r"D:\yogo_experiments\qwen35_397b\Qwen3.5-397B-MTP-Dense-Q8.gguf"
MTP_PG24  = r"D:\yogo_experiments\qwen35_397b\Qwen3.5-397B-MTP.pg24"
HE_PATH   = r"D:\yogo_experiments\cst_data\evals\HumanEval.jsonl"
GS_PATH   = r"D:\yogo_experiments\cst_data\evals\gsm8k_test.jsonl"
OUT_DIR   = r"C:\Users\james\Dev\YogoEngine\benchmarks\exp61_qwen35_full"

os.makedirs(OUT_DIR, exist_ok=True)

def load_datasets():
    he = [json.loads(line) for line in open(HE_PATH, encoding="utf-8")]
    gs = [json.loads(line) for line in open(GS_PATH, encoding="utf-8")][:100]
    return he, gs

def write_tsv(path, he, gs):
    with open(path, "w", encoding="utf-8") as f:
        for i, item in enumerate(he):
            pid = f"HE_{i:03d}"
            prompt = (
                "Complete the following Python 3 function. Output ONLY the complete valid Python 3 code "
                "(including imports and the function signature) inside a single ```python code block. No extra prose.\n\n"
                + item["prompt"]
            )
            esc = prompt.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ").replace("\n", "\\n")
            f.write(f"{pid}\t384\t{esc}\n")
        for i, item in enumerate(gs):
            pid = f"GS_{i:03d}"
            prompt = (
                "Solve this math word problem step by step concisely, and write the final numeric answer on the last line as: #### <number>\n\n"
                "Problem: " + item["question"]
            )
            esc = prompt.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ").replace("\n", "\\n")
            f.write(f"{pid}\t384\t{esc}\n")
        # 3-domain mid-session topic switch latency probe (Python -> History -> Rust)
        f.write("SW_01_PY\t240\tWrite a Python 3 function to compute the longest increasing subsequence length in O(n log n) time using bisect.\n")
        f.write("SW_02_HIST\t240\tExplain the primary economic and military causes of the Fall of Constantinople in 1453 in three concise paragraphs.\n")
        f.write("SW_03_RUST\t420\ti need a rust program for scraping a website that takes targets from a text file\n")

def extract_python_code(txt, item):
    m = re.search(r"```python\s*(.*?)```", txt, re.S | re.I)
    if m:
        code = m.group(1)
    else:
        m = re.search(r"```\s*(.*?)```", txt, re.S)
        code = m.group(1) if m else txt
    ep = item["entry_point"]
    if f"def {ep}" not in code:
        code = item["prompt"] + "\n" + code
    else:
        prefix_imports = []
        for ln in item["prompt"].splitlines():
            s = ln.strip()
            if (s.startswith("from ") or s.startswith("import ")) and s not in code:
                prefix_imports.append(ln)
        if prefix_imports:
            code = "\n".join(prefix_imports) + "\n" + code
    return code

def eval_humaneval_one(txt, item):
    code = extract_python_code(txt, item)
    test_script = code + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(test_script)
        tpath = tf.name
    try:
        p = subprocess.run([sys.executable, tpath], capture_output=True, text=True, timeout=4.0)
        ok = (p.returncode == 0)
        msg = "PASS" if ok else (p.stderr.strip().splitlines()[-1] if p.stderr.strip() else f"rc={p.returncode}")
    except subprocess.TimeoutExpired:
        ok, msg = False, "TIMEOUT"
    except Exception as e:
        ok, msg = False, str(e)
    finally:
        try: os.remove(tpath)
        except OSError: pass
    return ok, msg

def parse_gold_gsm8k(ans_str):
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", ans_str)
    return float(m.group(1).replace(",", "")) if m else None

def parse_pred_gsm8k(txt):
    m = re.findall(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", txt)
    if m:
        try: return float(m[-1].replace(",", ""))
        except ValueError: pass
    m = re.findall(r"\\boxed\{\$?\s*([-+]?[\d,]+(?:\.\d+)?)", txt)
    if m:
        try: return float(m[-1].replace(",", ""))
        except ValueError: pass
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", txt)
    if nums:
        try: return float(nums[-1].replace(",", ""))
        except ValueError: pass
    return None

def wilson_ci(k, n, z=1.959963984540054):
    if n == 0: return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z*z / n
    center = (p + z*z / (2*n)) / denom
    half = (z * math.sqrt((p*(1-p) + z*z/(4*n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))

def exact_mcnemar_p(b_a_only, c_b_only):
    n = b_a_only + c_b_only
    if n == 0: return 1.0
    k = min(b_a_only, c_b_only)
    p = 0.0
    for i in range(k + 1):
        p += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * p)

def parse_log(stdout_text):
    res = {}
    for m in re.finditer(r"<<<PROMPT_START id=(\S+) max_new=\d+>>>(.*?)<<<PROMPT_END id=\1>>>", stdout_text, re.S):
        pid, body = m.group(1), m.group(2)
        om = re.search(r"\[Output\] (.*?)(?:\n\[QWEN35)", body, re.S)
        out = om.group(1) if om else ""
        sm = re.search(r"\[QWEN35[^\]]*\] (\d+) tok \| ([0-9.]+) tok/s \| ([0-9.]+) ms/tok(.*)", body)
        toks = int(sm.group(1)) if sm else 0
        tps = float(sm.group(2)) if sm else 0.0
        ms_tok = float(sm.group(3)) if sm else 0.0
        rest = sm.group(4) if sm else ""
        vm = re.search(r"VRAM=([0-9.]+)%", rest)
        vram = float(vm.group(1)) if vm else 0.0
        am = re.search(r"acc=([0-9.]+)%", rest)
        acc = float(am.group(1)) if am else 0.0
        avgm = re.search(r"avg=([0-9.]+)", rest)
        avg = float(avgm.group(1)) if avgm else 1.0
        sv = re.search(r"\[QWEN35-SIEVE\] Carved (\d+)/(\d+) VRAM experts .* in ([0-9.]+)s", body)
        sieve_swaps = int(sv.group(1)) if sv else 0
        sieve_s = float(sv.group(3)) if sv else 0.0
        pf = re.search(r"\[Prefill\] (\d+) tok \| ([0-9.]+) tok/s \| TTFT ([0-9.]+) ms \| VRAM=([0-9.]+)%", body)
        ttft_ms = float(pf.group(3)) if pf else 0.0
        pf_vram = float(pf.group(4)) if pf else 0.0
        res[pid] = {
            "text": out, "toks": toks, "tps": tps,
            "sec": (toks * ms_tok) / 1000.0 if toks > 0 else 0.0,
            "vram": vram, "acc": acc, "avg": avg,
            "sieve_swaps": sieve_swaps, "sieve_s": sieve_s,
            "ttft_ms": ttft_ms, "pf_vram": pf_vram,
        }
    return res

def run_mode(name, extra_args, tsv_path, he, gs):
    log_path = os.path.join(OUT_DIR, f"{name}.log")
    cmd = [
        ENGINE, DENSE, PG24,
        "--dense-q4", "--ctx", "4096",
        "--sieve", "--no-think",
        "--prompt-file", tsv_path,
    ] + extra_args
    print(f"\n=== Running {name} ({len(he)} HumanEval + {len(gs)} GSM8K + 3 Topic-Switch) ===", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    wall = time.time() - t0
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(p.stdout)
        if p.stderr:
            f.write("\n=== STDERR ===\n" + p.stderr)
    if p.returncode != 0:
        print(f"ERROR: {name} exited {p.returncode}", flush=True)
        return None, None
    parsed = parse_log(p.stdout)

    he_flags, he_toks, he_sec, he_vram = [], 0, 0.0, []
    for i, item in enumerate(he):
        r = parsed.get(f"HE_{i:03d}")
        if not r:
            he_flags.append(False); continue
        ok, _ = eval_humaneval_one(r["text"], item)
        he_flags.append(ok)
        he_toks += r["toks"]; he_sec += r["sec"]; he_vram.append(r["vram"])

    gs_flags, gs_toks, gs_sec, gs_vram = [], 0, 0.0, []
    for i, item in enumerate(gs):
        r = parsed.get(f"GS_{i:03d}")
        if not r:
            gs_flags.append(False); continue
        gold = parse_gold_gsm8k(item["answer"])
        pred = parse_pred_gsm8k(r["text"])
        ok = (gold is not None and pred is not None and abs(gold - pred) < 1e-4)
        gs_flags.append(ok)
        gs_toks += r["toks"]; gs_sec += r["sec"]; gs_vram.append(r["vram"])

    he_pass = sum(he_flags); gs_pass = sum(gs_flags)
    tot_toks = he_toks + gs_toks; tot_sec = he_sec + gs_sec
    accs = [v["acc"] for k, v in parsed.items() if (k.startswith("HE_") or k.startswith("GS_")) and v["acc"] > 0]
    sw = {k: {
        "tps": parsed[k]["tps"], "vram": parsed[k]["vram"], "pf_vram": parsed[k]["pf_vram"],
        "sieve_swaps": parsed[k]["sieve_swaps"], "sieve_s": parsed[k]["sieve_s"], "ttft_ms": parsed[k]["ttft_ms"],
        "acc": parsed[k]["acc"], "toks": parsed[k]["toks"]
    } for k in ["SW_01_PY", "SW_02_HIST", "SW_03_RUST"] if k in parsed}

    summary = {
        "name": name, "wall_s": round(wall, 1),
        "he_pass": he_pass, "he_total": len(he), "he_pct": round(100.0 * he_pass / len(he), 2),
        "he_ci95": wilson_ci(he_pass, len(he)),
        "he_tps": round(he_toks / max(1e-6, he_sec), 2), "he_toks": he_toks,
        "he_vram": round(sum(he_vram) / max(1, len(he_vram)), 1),
        "gs_pass": gs_pass, "gs_total": len(gs), "gs_pct": round(100.0 * gs_pass / len(gs), 2),
        "gs_ci95": wilson_ci(gs_pass, len(gs)),
        "gs_tps": round(gs_toks / max(1e-6, gs_sec), 2), "gs_toks": gs_toks,
        "gs_vram": round(sum(gs_vram) / max(1, len(gs_vram)), 1),
        "combined_pass": he_pass + gs_pass, "combined_total": len(he) + len(gs),
        "combined_pct": round(100.0 * (he_pass + gs_pass) / (len(he) + len(gs)), 2),
        "combined_ci95": wilson_ci(he_pass + gs_pass, len(he) + len(gs)),
        "overall_tps": round(tot_toks / max(1e-6, tot_sec), 2),
        "overall_toks": tot_toks,
        "mean_acc": round(sum(accs) / max(1, len(accs)), 1) if accs else 0.0,
        "topic_switch": sw,
    }
    print(f"RESULT {name}: HE={he_pass}/{len(he)} ({summary['he_pct']}%, CI {summary['he_ci95']}) @ {summary['he_tps']} tok/s | "
          f"GS={gs_pass}/{len(gs)} ({summary['gs_pct']}%, CI {summary['gs_ci95']}) @ {summary['gs_tps']} tok/s | "
          f"COMB={summary['combined_pass']}/{summary['combined_total']} ({summary['combined_pct']}%) @ {summary['overall_tps']} tok/s | "
          f"VRAM={summary['he_vram']}/{summary['gs_vram']}% | acc={summary['mean_acc']}% | wall={summary['wall_s']}s", flush=True)
    return summary, {"he": he_flags, "gs": gs_flags}

def mcnemar_report(flags_a, flags_b):
    both_p = sum(1 for a, b in zip(flags_a, flags_b) if a and b)
    a_only = sum(1 for a, b in zip(flags_a, flags_b) if a and not b)
    b_only = sum(1 for a, b in zip(flags_a, flags_b) if not a and b)
    both_f = sum(1 for a, b in zip(flags_a, flags_b) if not a and not b)
    return {
        "both_pass": both_p, "A_only": a_only, "B_only": b_only, "both_fail": both_f,
        "exact_mcnemar_p": round(exact_mcnemar_p(a_only, b_only), 4)
    }

def main():
    he, gs = load_datasets()
    tsv_path = os.path.join(OUT_DIR, "qwen35_he164_gsm100.tsv")
    write_tsv(tsv_path, he, gs)

    mtp_args = [
        "--mtp", "3",
        "--mtp-dense", MTP_DENSE,
        "--mtp-pg24", MTP_PG24,
        "--mtp-conf", "0.55",
        "--mtp-rdte", "0.05",
    ]
    # Run Mode B first (fast ~32 min) then Mode A Exact Control (~65 min)
    res_b, fl_b = run_mode("B_regime2_g1.00_mtp3", ["--sieve-gravity", "1.0"] + mtp_args, tsv_path, he, gs)
    out = {"modes": [x for x in [res_b] if x]}
    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    res_a, fl_a = run_mode("A_control_sieve_b1_g0.00", ["--sieve-gravity", "0.0"], tsv_path, he, gs)
    if res_a:
        out["modes"].insert(0, res_a)
    if fl_a and fl_b:
        out["mcnemar"] = {
            "humaneval_164": mcnemar_report(fl_a["he"], fl_b["he"]),
            "gsm8k_100": mcnemar_report(fl_a["gs"], fl_b["gs"]),
            "combined_264": mcnemar_report(fl_a["he"] + fl_a["gs"], fl_b["he"] + fl_b["gs"]),
        }
    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n=== FINAL FULL HE-164 + GSM8K-100 SUMMARY ===")
    print(json.dumps(out, indent=2), flush=True)

if __name__ == "__main__":
    main()
