import os
import re
import sys
import json
import time
import subprocess

ENGINE = r"C:\Users\james\Dev\YogoEngine\build\yogo-engine.exe"
GGUF   = r"D:\yogo_experiments\glm53\GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf"
E8_DIR = r"D:\yogo_experiments\GLM-5.3-Flash-YogoLattice-2.06bpw.yogo"
PG24   = r"D:\yogo_experiments\GLM-5.3-Flash-PG24-1.50bpw.pg24"
MTP    = r"D:\yogo_experiments\GLM-5.3-Flash-MTP-blk45.e12"
OUT_DIR = r"C:\Users\james\Dev\YogoEngine\benchmarks\exp58_out"

os.makedirs(OUT_DIR, exist_ok=True)

# Format: (id, category, max_new, prompt)
PROMPTS = [
    # --- 10 HARD FACTUAL QA ---
    ("F01", "factual", 48, "Answer concisely in one sentence: What is the atomic number and chemical symbol of Tungsten?"),
    ("F02", "factual", 48, "Answer concisely in one sentence: In what year was the Peace of Westphalia signed?"),
    ("F03", "factual", 48, "Answer concisely in one sentence: Which mathematician proved Fermat's Last Theorem, and in what year was the completed proof published?"),
    ("F04", "factual", 48, "Answer concisely in one sentence: What is the current capital city of Kazakhstan?"),
    ("F05", "factual", 48, "Answer concisely in one sentence: What is the formula for the Schwarzschild radius of a non-rotating mass M?"),
    ("F06", "factual", 48, "Answer concisely in one sentence: What is the primary enzyme responsible for transcribing DNA into mRNA?"),
    ("F07", "factual", 48, "Answer concisely in one sentence: Which planet in our solar system does the moon Miranda orbit?"),
    ("F08", "factual", 48, "Answer concisely in one sentence: What is the decimal number 255 written in hexadecimal?"),
    ("F09", "factual", 48, "Answer concisely in one sentence: Who wrote the novel The Master and Margarita?"),
    ("F10", "factual", 48, "Answer concisely in one sentence: What is the time complexity of Dijkstra's algorithm with a binary min-heap on a graph with V vertices and E edges?"),

    # --- 4 LIVE PYTHON EXEC() CODING TASKS ---
    ("C01", "code", 240,
     "Write ONLY a standalone Python 3 function `dijkstra(graph, start)` inside a ```python code block. "
     "`graph` is a dict mapping node -> list of `(neighbor, weight)` with non-negative weights. "
     "Return a dict mapping every node present as a key in `graph` to its shortest distance from `start` (use `float('inf')` if unreachable). No extra prose."),
    ("C02", "code", 240,
     "Write ONLY a standalone Python 3 class `LRUCache` inside a ```python code block with `__init__(self, capacity: int)`, "
     "`get(self, key: int) -> int` (return -1 if absent, else mark recently used and return value), and "
     "`put(self, key: int, value: int) -> None` (update or insert, evicting least recently used if over capacity). No extra prose."),
    ("C03", "code", 220,
     "Write ONLY a standalone Python 3 function `eval_rpn(tokens)` inside a ```python code block that evaluates a list of Reverse Polish Notation strings "
     "supporting '+', '-', '*', '/' (integer division truncating toward zero) and returns an int. No extra prose."),
    ("C04", "code", 220,
     "Write ONLY a standalone Python 3 function `merge_intervals(intervals)` inside a ```python code block that takes a list of `[start, end]` integer pairs "
     "(possibly unsorted or empty) and returns a sorted list of merged non-overlapping `[start, end]` lists. No extra prose."),

    # --- 4 LONG 300-TOKEN ANTI-LOOP ESSAYS & FLAGSHIP CODE ---
    ("L01", "long", 300,
     "Write a detailed, well-structured technical explanation comparing B-Trees and LSM-Trees in modern database storage engines, covering write amplification, read amplification, compaction, and range scan tradeoffs."),
    ("L02", "long", 300,
     "Write a complete, clean C++20 lock-free single-producer single-consumer (SPSC) ring buffer template class using std::atomic with acquire/release memory ordering, cache-line padding to prevent false sharing, and try_push/try_pop methods."),
    ("L03", "long", 300,
     "Explain hardware memory consistency models by contrasting x86-64 Total Store Order (TSO) with ARM64 weak memory ordering, including a concrete store-buffering litmus test and which memory barriers fix it."),
    ("L04", "long", 300,
     "Explain the Raft distributed consensus algorithm in detail, covering leader election, randomized election timeouts, log replication, the commit rule, and how Raft guarantees safety during network partitions."),
]

def check_factual(pid, txt):
    t = txt.lower()
    if pid == "F01":
        return ("74" in t) and (re.search(r"\bw\b", t) is not None)
    if pid == "F02":
        return "1648" in t
    if pid == "F03":
        return ("wiles" in t) and ("1995" in t or "1994" in t)
    if pid == "F04":
        return "astana" in t
    if pid == "F05":
        return ("2gm" in t.replace(" ", "").replace("*", "")) and ("c^2" in t.replace(" ", "") or "c2" in t.replace(" ", "") or "c²" in t)
    if pid == "F06":
        return "rna polymerase" in t
    if pid == "F07":
        return "uranus" in t
    if pid == "F08":
        return ("ff" in t)
    if pid == "F09":
        return "bulgakov" in t
    if pid == "F10":
        return ("log" in t) and (("v" in t) or ("e" in t))
    return False

def extract_python(txt):
    m = re.search(r"```python\s*(.*?)```", txt, re.S | re.I)
    if m:
        return m.group(1)
    m = re.search(r"```\s*(.*?)```", txt, re.S)
    if m:
        return m.group(1)
    # Fallback: take from first def/class/import
    m = re.search(r"((?:from |import |def |class ).*)", txt, re.S)
    return m.group(1) if m else txt

def check_code(pid, txt, preimport=False):
    code = extract_python(txt)
    ns = {}
    if preimport:
        import heapq, collections
        ns["heapq"] = heapq
        ns["collections"] = collections
    try:
        exec(code, ns, ns)
    except Exception as e:
        return False, f"exec error: {e}"
    try:
        if pid == "C01":
            fn = ns["dijkstra"]
            g = {
                "A": [("B", 4), ("C", 1)],
                "B": [("D", 1)],
                "C": [("B", 2), ("D", 5)],
                "D": [("A", 0)],
                "E": [],
            }
            res = fn(g, "A")
            assert res["A"] == 0 and res["C"] == 1 and res["B"] == 3 and res["D"] == 4 and res["E"] == float("inf"), f"got {res}"
            return True, "PASS"
        if pid == "C02":
            cls = ns["LRUCache"]
            c = cls(2)
            c.put(1, 10)
            c.put(2, 20)
            assert c.get(1) == 10
            c.put(3, 30)  # evicts 2
            assert c.get(2) == -1
            c.put(4, 40)  # evicts 1
            assert c.get(1) == -1
            assert c.get(3) == 30
            assert c.get(4) == 40
            c.put(3, 300)
            assert c.get(3) == 300
            return True, "PASS"
        if pid == "C03":
            fn = ns["eval_rpn"]
            assert fn(["2", "1", "+", "3", "*"]) == 9
            assert fn(["4", "13", "5", "/", "+"]) == 6
            assert fn(["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]) == 22
            assert fn(["-7", "2", "/"]) == -3
            return True, "PASS"
        if pid == "C04":
            fn = ns["merge_intervals"]
            assert fn([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
            assert fn([[1, 4], [4, 5]]) == [[1, 5]]
            assert fn([[5, 6], [1, 10], [2, 3]]) == [[1, 10]]
            assert fn([]) == []
            return True, "PASS"
    except Exception as e:
        return False, f"assert error: {e}"
    return False, "unknown"

def detect_loop(txt):
    words = re.findall(r"\S+", txt)
    if len(words) < 30:
        return False, "short"
    # Check 8-gram repetition >= 4 times
    counts = {}
    max_c = 0
    worst = ""
    for i in range(len(words) - 8):
        ng = " ".join(words[i:i+8])
        counts[ng] = counts.get(ng, 0) + 1
        if counts[ng] > max_c:
            max_c = counts[ng]
            worst = ng
    if max_c >= 4:
        return True, f"8-gram repeated {max_c}x: {worst[:60]}"
    # Check consecutive char-block repetition (length 15..80 repeated 4+ times back-to-back)
    m = re.search(r"(.{15,80}?)\1{3,}", txt, re.S)
    if m:
        return True, f"consecutive repeat: {m.group(1)[:60]!r}"
    return False, f"clean (max 8-gram={max_c}, words={len(words)})"

def write_prompt_file(path, subset=None):
    with open(path, "w", encoding="utf-8") as f:
        for pid, cat, mnew, ptxt in PROMPTS:
            if subset and pid not in subset:
                continue
            f.write(f"{pid}\t{mnew}\t{ptxt.replace(chr(10), ' ')}\n")

def parse_run(stdout_text):
    results = {}
    blocks = re.findall(r"<<<PROMPT_START id=(\S+) max_new=(\d+)>>>(.*?)<<<PROMPT_END id=\1>>>", stdout_text, re.S)
    for pid, mnew, body in blocks:
        # Extract output between [Output] and stats line
        out_m = re.search(r"\[Output\] (.*?)(?:\n\[(?:Decode|MTP K=\d+)\])", body, re.S)
        output = out_m.group(1).strip() if out_m else ""
        # Speed & stats
        tok_s = 0.0
        n_tok = 0
        vram_pct = 0.0
        ram_pct = 0.0
        draft_acc = 0.0
        avg_t_rd = 0.0
        m_dec = re.search(r"\[Decode\]\s+(\d+)\s+tok\s+\|\s+([\d.]+)\s+tok/s", body)
        m_mtp = re.search(r"\[MTP K=\d+\]\s+(\d+)\s+tok\s+\|\s+([\d.]+)\s+tok/s.*?avg_tok/round=([\d.]+)\s+\|\s+draft_accept=([\d.]+)%", body)
        if m_dec:
            n_tok = int(m_dec.group(1))
            tok_s = float(m_dec.group(2))
            dec_tail = body[m_dec.start():]
            m_hit = re.search(r"\(VRAM=([\d.]+)%\)\s+\|\s+Miss:\s+RAM=([\d.]+)%", dec_tail)
            if m_hit:
                vram_pct = float(m_hit.group(1))
                ram_pct = float(m_hit.group(2))
        elif m_mtp:
            n_tok = int(m_mtp.group(1))
            tok_s = float(m_mtp.group(2))
            avg_t_rd = float(m_mtp.group(3))
            draft_acc = float(m_mtp.group(4))
            m_hit = re.search(r"vault=([\d.]+)%\s+dyn=([\d.]+)%\s+ram=([\d.]+)%", body)
            if m_hit:
                vram_pct = float(m_hit.group(1)) + float(m_hit.group(2))
                ram_pct = float(m_hit.group(3))
        results[pid] = {
            "output": output,
            "n_tok": n_tok,
            "tok_s": tok_s,
            "vram_pct": vram_pct,
            "ram_pct": ram_pct,
            "avg_tok_rd": avg_t_rd,
            "draft_acc": draft_acc,
        }
    return results

def run_config(name, extra_args, subset=None):
    pfile = os.path.join(OUT_DIR, f"prompts_{name}.tsv")
    write_prompt_file(pfile, subset=subset)
    cmd = [
        ENGINE, GGUF, E8_DIR,
        "--pg24", PG24,
        "--dense-q4",
        "--vault-gb", "10.6",
        "--dyn-gb", "3.8",
        "--ram-gb", "46.0",
        "--ctx", "1024",
        "--no-think",
        "--prompt-file", pfile,
    ] + extra_args
    print(f"\n=== RUNNING CONFIG: {name} ===")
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
        print(f"ERROR rc={proc.returncode} in {dt:.1f}s (see {log_path})")
        return None
    parsed = parse_run(proc.stdout)
    # Grade
    f_ok, f_tot = 0, 0
    c_ok, c_ok_std, c_tot = 0, 0, 0
    l_ok, l_tot = 0, 0
    tot_ntok_cl, tot_sec_cl = 0, 0.0
    speeds_code, speeds_long = [], []
    vram_list, acc_list = [], []
    details = {}
    for pid, cat, mnew, _ in PROMPTS:
        if pid not in parsed:
            continue
        r = parsed[pid]
        if r["n_tok"] >= 50:
            vram_list.append(r["vram_pct"])
            tot_ntok_cl += r["n_tok"]
            tot_sec_cl += r["n_tok"] / max(1e-6, r["tok_s"])
        if r["draft_acc"] > 0 and r["n_tok"] >= 50:
            acc_list.append(r["draft_acc"])
        if cat == "factual":
            ok = check_factual(pid, r["output"])
            f_tot += 1
            f_ok += int(ok)
            details[pid] = {"ok": ok, "n_tok": r["n_tok"], "tok_s": r["tok_s"], "out": r["output"][:120]}
        elif cat == "code":
            ok, msg = check_code(pid, r["output"], preimport=False)
            ok_s, msg_s = check_code(pid, r["output"], preimport=True)
            c_tot += 1
            c_ok += int(ok)
            c_ok_std += int(ok_s)
            speeds_code.append(r["tok_s"])
            details[pid] = {"ok": ok, "ok_std": ok_s, "msg": msg, "msg_std": msg_s, "n_tok": r["n_tok"], "tok_s": r["tok_s"], "vram": r["vram_pct"], "acc": r["draft_acc"]}
        elif cat == "long":
            looped, msg = detect_loop(r["output"])
            ok = (not looped) and (r["n_tok"] >= 120)
            l_tot += 1
            l_ok += int(ok)
            speeds_long.append(r["tok_s"])
            details[pid] = {"ok": ok, "msg": msg, "n_tok": r["n_tok"], "tok_s": r["tok_s"], "vram": r["vram_pct"], "acc": r["draft_acc"]}

    summary = {
        "name": name,
        "elapsed_s": round(dt, 1),
        "factual": f"{f_ok}/{f_tot}",
        "code_exec_raw": f"{c_ok}/{c_tot}",
        "code_exec_stdlib": f"{c_ok_std}/{c_tot}",
        "anti_loop": f"{l_ok}/{l_tot}",
        "weighted_cl_tok_s": round(tot_ntok_cl / max(1e-6, tot_sec_cl), 2),
        "code_tok_s": round(sum(speeds_code)/max(1, len(speeds_code)), 2),
        "long_tok_s": round(sum(speeds_long)/max(1, len(speeds_long)), 2),
        "peak_cl_tok_s": round(max(speeds_code + speeds_long) if (speeds_code or speeds_long) else 0.0, 2),
        "mean_vram_pct": round(sum(vram_list)/max(1, len(vram_list)), 1),
        "mean_draft_acc": round(sum(acc_list)/max(1, len(acc_list)), 1) if acc_list else 0.0,
        "details": details,
    }
    print(f"[RESULT {name}] elapsed={dt:.1f}s | Factual={summary['factual']} | CodeExec={summary['code_exec_raw']} (stdlib={summary['code_exec_stdlib']}) | AntiLoop={summary['anti_loop']} | "
          f"CL_weighted={summary['weighted_cl_tok_s']} tok/s | code={summary['code_tok_s']} | long={summary['long_tok_s']} | peak={summary['peak_cl_tok_s']} | VRAM={summary['mean_vram_pct']}% | acc={summary['mean_draft_acc']}%")
    for pid, d in details.items():
        status = "PASS" if d["ok"] else ("STD*" if d.get("ok_std") else "FAIL")
        extra = d.get("msg", d.get("out", ""))
        print(f"  {pid}: {status:4s} | {d['tok_s']:5.2f} tok/s | {extra}")
    sys.stdout.flush()
    return summary

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "gauntlet"
    all_res = []
    if mode == "gauntlet_exact":
        # Exact Lossless Speculation on Sieve-Gravity 0.15 (batch_gravity=0.0, 100% 3P, 0% drop!)
        all_res.append(run_config("regime_flip_exact_k4", [
            "--sieve", "--sieve-gravity", "0.15",
            "--mtp", "4", "--mtp-e12", MTP, "--mtp-conf", "0.55", "--mtp-rdte", "0.10"
        ]))
    elif mode == "gauntlet":
        # 1. Exact Control (Prompt Sieve 3P, grav=0.00, B=1, 0% drop)
        all_res.append(run_config("ctrl_sieve3p_b1", ["--sieve"]))
        # 2. Sieve-Gravity 0.15 (100% 3P, B=1, 0% drop)
        all_res.append(run_config("grav015_3p_b1", ["--sieve", "--sieve-gravity", "0.15"]))
        # 3. Exact Lossless Regime-Flip (Sieve-Gravity 0.15 + Adaptive-K MTP K=4 + 100% 3P, 0% drop, batch_gravity=0.0!)
        all_res.append(run_config("regime_flip_exact_k4", [
            "--sieve", "--sieve-gravity", "0.15",
            "--mtp", "4", "--mtp-e12", MTP, "--mtp-conf", "0.55", "--mtp-rdte", "0.10"
        ]))
    elif mode == "phase":
        # Phase Diagram across Static -> Sieve -> Regime I Collapse -> Gravity -> Regime II Flip (C01, C02, C04, L01, L02) - 100% 3P, 0% drop!
        sub = {"C01", "C02", "C04", "L01", "L02"}
        all_res.append(run_config("phase_static_b1", [], subset=sub))
        all_res.append(run_config("phase_sieve_b1", ["--sieve"], subset=sub))
        all_res.append(run_config("phase_regime1_collapse_k3", [
            "--sieve", "--mtp", "3", "--mtp-e12", MTP, "--mtp-rdte", "0.10"
        ], subset=sub))
        all_res.append(run_config("phase_grav015_b1", ["--sieve", "--sieve-gravity", "0.15"], subset=sub))
        all_res.append(run_config("phase_regime2_exact_k2", [
            "--sieve", "--sieve-gravity", "0.15",
            "--mtp", "2", "--mtp-e12", MTP, "--mtp-conf", "0.55", "--mtp-rdte", "0.10"
        ], subset=sub))
        all_res.append(run_config("phase_regime2_exact_k3", [
            "--sieve", "--sieve-gravity", "0.15",
            "--mtp", "3", "--mtp-e12", MTP, "--mtp-conf", "0.55", "--mtp-rdte", "0.10"
        ], subset=sub))
        all_res.append(run_config("phase_regime2_exact_k4", [
            "--sieve", "--sieve-gravity", "0.15",
            "--mtp", "4", "--mtp-e12", MTP, "--mtp-conf", "0.55", "--mtp-rdte", "0.10"
        ], subset=sub))

    out_json = os.path.join(OUT_DIR, f"summary_{mode}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved summary to {out_json}")
