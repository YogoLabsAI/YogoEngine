import os
import re
import sys
import json
import time
import tempfile
import subprocess

ENGINE   = r"C:\Users\james\Dev\YogoEngine\build\yogo-engine.exe"
GGUF     = r"D:\yogo_experiments\glm53\GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf"
E8_DIR   = r"D:\yogo_experiments\GLM-5.3-Flash-YogoLattice-2.06bpw.yogo"
PG24     = r"D:\yogo_experiments\GLM-5.3-Flash-PG24-1.50bpw.pg24"
MTP      = r"D:\yogo_experiments\GLM-5.3-Flash-MTP-blk45.e12"
HE_PATH  = r"D:\yogo_experiments\cst_data\evals\HumanEval.jsonl"
GS_PATH  = r"D:\yogo_experiments\cst_data\evals\gsm8k_test.jsonl"
OUT_DIR  = r"C:\Users\james\Dev\YogoEngine\benchmarks\exp59_out"

os.makedirs(OUT_DIR, exist_ok=True)

def load_datasets(n_he=50, n_gs=50):
    he = [json.loads(line) for line in open(HE_PATH, encoding="utf-8")][:n_he]
    gs = [json.loads(line) for line in open(GS_PATH, encoding="utf-8")][:n_gs]
    return he, gs

def write_benchmark_tsv(path, he, gs):
    with open(path, "w", encoding="utf-8") as f:
        for i, item in enumerate(he):
            pid = f"HE_{i:02d}"
            prompt = (
                "Complete the following Python 3 function. Output ONLY the complete valid Python 3 code "
                "(including imports and the function signature) inside a single ```python code block. No extra prose.\n\n"
                + item["prompt"]
            )
            esc = prompt.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ").replace("\n", "\\n")
            f.write(f"{pid}\t256\t{esc}\n")
        for i, item in enumerate(gs):
            pid = f"GS_{i:02d}"
            prompt = (
                "Solve this math word problem step by step concisely, and write the final numeric answer on the last line as: #### <number>\n\n"
                "Problem: " + item["question"]
            )
            esc = prompt.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ").replace("\n", "\\n")
            f.write(f"{pid}\t256\t{esc}\n")

def extract_python_code(txt, item):
    m = re.search(r"```python\s*(.*?)```", txt, re.S | re.I)
    if m:
        code = m.group(1)
    else:
        m = re.search(r"```\s*(.*?)```", txt, re.S)
        code = m.group(1) if m else txt
    # If model returned only the body (indented) without def entry_point, prepend item["prompt"]
    ep = item["entry_point"]
    if f"def {ep}" not in code:
        # Check if it starts indented or can be attached to item["prompt"]
        code = item["prompt"] + "\n" + code
    else:
        # Ensure any top-level imports from item["prompt"] (like from typing import List) are present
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
        try:
            os.remove(tpath)
        except OSError:
            pass
    return ok, msg

def parse_gold_gsm8k(ans_str):
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", ans_str)
    if not m:
        return None
    return float(m.group(1).replace(",", ""))

def parse_pred_gsm8k(txt):
    # 1. Preferred #### <num>
    m = re.findall(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", txt)
    if m:
        try:
            return float(m[-1].replace(",", ""))
        except ValueError:
            pass
    # 2. \boxed{num}
    m = re.findall(r"\\boxed\{\$?\s*([-+]?[\d,]+(?:\.\d+)?)", txt)
    if m:
        try:
            return float(m[-1].replace(",", ""))
        except ValueError:
            pass
    # 3. Last number in output
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", txt)
    if nums:
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            pass
    return None

def parse_engine_stdout(stdout_text):
    results = {}
    blocks = re.findall(r"<<<PROMPT_START id=(\S+) max_new=(\d+)>>>(.*?)<<<PROMPT_END id=\1>>>", stdout_text, re.S)
    for pid, mnew, body in blocks:
        out_m = re.search(r"\[Output\] (.*?)(?:\n\[(?:Decode|MTP K=\d+)\])", body, re.S)
        output = out_m.group(1).strip() if out_m else ""
        n_tok, tok_s, vram_pct, draft_acc, avg_tr = 0, 0.0, 0.0, 0.0, 0.0
        m_dec = re.search(r"\[Decode\]\s+(\d+)\s+tok\s+\|\s+([\d.]+)\s+tok/s", body)
        m_mtp = re.search(r"\[MTP K=\d+\]\s+(\d+)\s+tok\s+\|\s+([\d.]+)\s+tok/s.*?avg_tok/round=([\d.]+)\s+\|\s+draft_accept=([\d.]+)%", body)
        if m_dec:
            n_tok = int(m_dec.group(1))
            tok_s = float(m_dec.group(2))
            dec_tail = body[m_dec.start():]
            mh = re.search(r"\(VRAM=([\d.]+)%\)", dec_tail)
            if mh:
                vram_pct = float(mh.group(1))
        elif m_mtp:
            n_tok = int(m_mtp.group(1))
            tok_s = float(m_mtp.group(2))
            avg_tr = float(m_mtp.group(3))
            draft_acc = float(m_mtp.group(4))
            mh = re.search(r"vault=([\d.]+)%\s+dyn=([\d.]+)%", body[m_mtp.start():])
            if mh:
                vram_pct = float(mh.group(1)) + float(mh.group(2))
        results[pid] = {
            "output": output,
            "n_tok": n_tok,
            "tok_s": tok_s,
            "vram_pct": vram_pct,
            "draft_acc": draft_acc,
            "avg_tok_rd": avg_tr,
        }
    return results

def run_benchmark(name, extra_args, he, gs):
    tsv = os.path.join(OUT_DIR, f"prompts_{name}.tsv")
    write_benchmark_tsv(tsv, he, gs)
    cmd = [
        ENGINE, GGUF, E8_DIR,
        "--pg24", PG24,
        "--dense-q4",
        "--vault-gb", "10.6",
        "--dyn-gb", "3.8",
        "--ram-gb", "46.0",
        "--ctx", "1536",
        "--no-think",
        "--prompt-file", tsv,
    ] + extra_args
    print(f"\n================ RUNNING {name} ({len(he)} HumanEval + {len(gs)} GSM8K) ================")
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
        return None

    parsed = parse_engine_stdout(proc.stdout)
    he_pass, he_toks, he_sec, he_vram, he_acc = 0, 0, 0.0, [], []
    gs_pass, gs_toks, gs_sec, gs_vram, gs_acc = 0, 0, 0.0, [], []
    he_fails, gs_fails = [], []

    for i, item in enumerate(he):
        pid = f"HE_{i:02d}"
        r = parsed.get(pid)
        if not r:
            he_fails.append((pid, "missing"))
            continue
        ok, msg = eval_humaneval_one(r["output"], item)
        he_pass += int(ok)
        if not ok:
            he_fails.append((pid, msg[:100]))
        if r["n_tok"] > 0 and r["tok_s"] > 0:
            he_toks += r["n_tok"]
            he_sec += r["n_tok"] / r["tok_s"]
            he_vram.append(r["vram_pct"])
            if r["draft_acc"] > 0:
                he_acc.append(r["draft_acc"])

    for i, item in enumerate(gs):
        pid = f"GS_{i:02d}"
        r = parsed.get(pid)
        if not r:
            gs_fails.append((pid, "missing"))
            continue
        gold = parse_gold_gsm8k(item["answer"])
        pred = parse_pred_gsm8k(r["output"])
        ok = (gold is not None and pred is not None and abs(gold - pred) < 1e-3)
        gs_pass += int(ok)
        if not ok:
            gs_fails.append((pid, f"gold={gold} pred={pred}"))
        if r["n_tok"] > 0 and r["tok_s"] > 0:
            gs_toks += r["n_tok"]
            gs_sec += r["n_tok"] / r["tok_s"]
            gs_vram.append(r["vram_pct"])
            if r["draft_acc"] > 0:
                gs_acc.append(r["draft_acc"])

    summary = {
        "name": name,
        "elapsed_s": round(dt, 1),
        "humaneval_pass": he_pass,
        "humaneval_total": len(he),
        "humaneval_pass_at_1": round(100.0 * he_pass / max(1, len(he)), 1),
        "humaneval_tok_s": round(he_toks / max(1e-6, he_sec), 2),
        "humaneval_toks": he_toks,
        "humaneval_vram_pct": round(sum(he_vram) / max(1, len(he_vram)), 1),
        "humaneval_acc_pct": round(sum(he_acc) / max(1, len(he_acc)), 1) if he_acc else 0.0,
        "gsm8k_pass": gs_pass,
        "gsm8k_total": len(gs),
        "gsm8k_acc": round(100.0 * gs_pass / max(1, len(gs)), 1),
        "gsm8k_tok_s": round(gs_toks / max(1e-6, gs_sec), 2),
        "gsm8k_toks": gs_toks,
        "gsm8k_vram_pct": round(sum(gs_vram) / max(1, len(gs_vram)), 1),
        "gsm8k_acc_pct": round(sum(gs_acc) / max(1, len(gs_acc)), 1) if gs_acc else 0.0,
        "overall_tok_s": round((he_toks + gs_toks) / max(1e-6, he_sec + gs_sec), 2),
        "he_fails_sample": he_fails[:10],
        "gs_fails_sample": gs_fails[:10],
    }
    print(f"[DONE {name}] elapsed={dt:.1f}s")
    print(f"  HumanEval-{len(he)}: {he_pass}/{len(he)} ({summary['humaneval_pass_at_1']}%) @ {summary['humaneval_tok_s']} tok/s (toks={he_toks}, VRAM={summary['humaneval_vram_pct']}%, draft_acc={summary['humaneval_acc_pct']}%)")
    print(f"  GSM8K-{len(gs)}    : {gs_pass}/{len(gs)} ({summary['gsm8k_acc']}%) @ {summary['gsm8k_tok_s']} tok/s (toks={gs_toks}, VRAM={summary['gsm8k_vram_pct']}%, draft_acc={summary['gsm8k_acc_pct']}%)")
    print(f"  Overall Decode : {summary['overall_tok_s']} tok/s across {he_toks + gs_toks} audited tokens")
    sys.stdout.flush()
    return summary

if __name__ == "__main__":
    n_he = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    n_gs = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    he, gs = load_datasets(n_he, n_gs)
    res = []
    # 1. Frontier Regime II Flip (Sieve-Gravity 0.15 + Lossless Adaptive-K MTP K=3, 100% 3P, 0% drop!)
    res.append(run_benchmark("regime2_flip_k3_grav015", [
        "--sieve", "--sieve-gravity", "0.15",
        "--mtp", "3", "--mtp-e12", MTP, "--mtp-conf", "0.55", "--mtp-rdte", "0.10"
    ], he, gs))
    # 2. Exact Prompt-Sieve Control (grav=0.00, B=1, 100% 3P, 0% drop)
    res.append(run_benchmark("ctrl_sieve_exact_b1", ["--sieve"], he, gs))

    out_json = os.path.join(OUT_DIR, f"summary_he{n_he}_gs{n_gs}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved complete benchmark summary to {out_json}")
