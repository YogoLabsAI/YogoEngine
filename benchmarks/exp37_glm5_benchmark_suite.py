#!/usr/bin/env python3
"""
exp37_glm5_benchmark_suite.py
Automated, deterministic 16-task evaluation suite for GLM-5.3-Flash 320B via YogoEngine OpenAI API:
  - 6 GSM8K-style multi-step arithmetic / word problems (exact numeric verification)
  - 6 HumanEval-style Python coding tasks (live Python exec() unit-test assertions)
  - 4 Systems / Security QA tasks (strict technical concept verification)
Logs pass rate, decode tok/s, TTFT, and saves full JSON report.
"""
import argparse, json, re, time, urllib.request

BASE = "http://127.0.0.1:8080"

def call_chat(prompt, effort="none", max_tokens=512, temp=0.0):
    payload = json.dumps({
        "model": "glm-5.3-flash-yogo",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    tf = None
    ans, think = [], []
    ntok = 0
    with urllib.request.urlopen(req, timeout=240) as r:
        for raw in r:
            s = raw.decode("utf-8", "replace").strip()
            if not s.startswith("data:"):
                continue
            p = s[5:].strip()
            if p == "[DONE]":
                break
            d = json.loads(p)["choices"][0]["delta"]
            if tf is None:
                tf = time.perf_counter()
            if d.get("reasoning_content"):
                think.append(d["reasoning_content"])
                ntok += 1
            if d.get("content"):
                ans.append(d["content"])
                ntok += 1
    te = time.perf_counter()
    ttft = (tf - t0) if tf else (te - t0)
    gen_s = max(1e-4, te - (tf or t0))
    return {
        "content": "".join(ans),
        "think": "".join(think),
        "ntok": ntok,
        "ttft_s": ttft,
        "tok_s": ntok / gen_s,
    }

def extract_code(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1)
    # Fallback: take from first 'def '
    idx = text.find("def ")
    return text[idx:] if idx >= 0 else text

def has_repetition_loop(text):
    # Explicit automated loop detector: repeated 4-gram >= 6x OR repeated 24-char slice >= 4x
    words = re.findall(r"\S+", text.lower())
    if len(words) >= 24:
        counts = {}
        for i in range(len(words) - 3):
            g = (words[i], words[i+1], words[i+2], words[i+3])
            counts[g] = counts.get(g, 0) + 1
            if counts[g] >= 6:
                return True
    if len(text) >= 120:
        for step, thresh in ((8, 8), (16, 4), (24, 4)):
            seen = {}
            for i in range(0, len(text) - step, 4):
                sub = text[i:i+step]
                if len(set(sub.strip())) <= 2:
                    continue
                seen[sub] = seen.get(sub, 0) + 1
                if seen[sub] >= thresh:
                    return True
    return False

def check_number(text, expected):
    # Check final line / bold number / all numbers; prefer exact match near the end
    cleaned = text.replace(",", "").replace("$", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not nums:
        return False
    # Check last 3 numbers extracted from visible answer
    for tok in reversed(nums[-3:]):
        try:
            if abs(float(tok) - float(expected)) < 1e-4:
                return True
        except ValueError:
            pass
    return False

MATH_TASKS = [
    ("M1_bat_ball", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in dollars? End with the final number.", 0.05),
    ("M2_arith", "Calculate 37 * 24 + 15 carefully step by step. End with the final integer.", 903),
    ("M3_gsm_eggs", "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast every morning and bakes muffins for her friends every day with 4. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market? End with the final number.", 18),
    ("M4_gsm_robe", "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take? End with the final number.", 3),
    ("M5_gsm_sprint", "James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week? End with the final number.", 540),
    ("M6_gsm_download", "Carla is downloading a 200 GB file. Normally she can download 2 GB/minute, but 40% of the way through the download, Windows forces a restart to install updates, which takes 20 minutes. Then Carla has to restart the download from the beginning. How many minutes does it take to download the file? End with the final number.", 160),
]

CODE_TASKS = [
    (
        "C1_binary_search",
        "Write a Python function `def binary_search(nums, target):` that returns the index of `target` in sorted list `nums`, or `-1` if not found. Output only a Python code block.",
        "assert binary_search([1,3,5,7,9], 5) == 2\nassert binary_search([1,3,5,7,9], 1) == 0\nassert binary_search([1,3,5,7,9], 9) == 4\nassert binary_search([1,3,5,7,9], 4) == -1\nassert binary_search([], 1) == -1"
    ),
    (
        "C2_valid_parens",
        "Write a Python function `def is_valid_parens(s):` that returns True if brackets `()[]{}` in string `s` are properly balanced and nested, else False. Output only a Python code block.",
        "assert is_valid_parens('()[]{}') is True\nassert is_valid_parens('([{}])') is True\nassert is_valid_parens('(]') is False\nassert is_valid_parens('([)]') is False\nassert is_valid_parens('') is True"
    ),
    (
        "C3_merge_intervals",
        "Write a Python function `def merge_intervals(intervals):` that merges all overlapping `[start, end]` intervals and returns a sorted list of non-overlapping intervals. Output only a Python code block.",
        "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([[5,7],[1,3],[2,6]]) == [[1,7]]\nassert merge_intervals([]) == []"
    ),
    (
        "C4_two_sum",
        "Write a Python function `def two_sum(nums, target):` that returns a list `[i, j]` (`i < j`) of indices of the two numbers in `nums` that add up to `target`. Output only a Python code block.",
        "assert two_sum([2,7,11,15], 9) == [0,1]\nassert two_sum([3,2,4], 6) == [1,2]\nassert two_sum([3,3], 6) == [0,1]"
    ),
    (
        "C5_is_palindrome",
        "Write a Python function `def is_alnum_palindrome(s):` that returns True if string `s` is a palindrome considering only alphanumeric characters and ignoring case, else False. Output only a Python code block.",
        "assert is_alnum_palindrome('A man, a plan, a canal: Panama') is True\nassert is_alnum_palindrome('race a car') is False\nassert is_alnum_palindrome(' ') is True\nassert is_alnum_palindrome('0P') is False"
    ),
    (
        "C6_lru_cache_or_fib",
        "Write a Python function `def longest_unique_substring(s):` that returns the integer length of the longest substring without repeating characters. Output only a Python code block.",
        "assert longest_unique_substring('abcabcbb') == 3\nassert longest_unique_substring('bbbbb') == 1\nassert longest_unique_substring('pwwkew') == 3\nassert longest_unique_substring('') == 0"
    ),
]

QA_TASKS = [
    ("Q1_uaf", "In C, explain what a use-after-free vulnerability is and how setting the pointer to NULL helps prevent it.", ["free", "dangling", "null"]),
    ("Q2_syn_cookie", "Explain the TCP 3-way handshake and how SYN cookies mitigate SYN flood attacks.", ["syn", "syn-ack", "ack", "cookie"]),
    ("Q3_sqli", "Explain how parameterized queries (prepared statements) prevent SQL injection compared to string concatenation.", ["parameter", "query", "sql", "inject"]),
    ("Q4_aslr", "Briefly explain how ASLR and DEP/NX work together to mitigate stack buffer overflow exploitation.", ["address", "random", "exec", "stack"]),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    results = []
    math_ok = code_ok = qa_ok = 0

    print(f"\n=== YogoEngine GLM-5.3-Flash 320B Automated 16-Task Suite [{args.tag}] ===")
    for name, prompt, exp in MATH_TASKS:
        r = call_chat(prompt, effort="high", max_tokens=600, temp=0.0)
        ok = check_number(r["content"], exp)
        math_ok += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:18s} | {r['tok_s']:5.2f} tok/s | TTFT {r['ttft_s']:4.2f}s | {r['ntok']:3d} tok | ans={r['content'].strip().splitlines()[-1][:60] if r['content'].strip() else ''}")
        results.append({"task": name, "cat": "math", "pass": ok, **r})

    for name, prompt, tests in CODE_TASKS:
        r = call_chat(prompt, effort="none", max_tokens=280, temp=0.0)
        code = extract_code(r["content"])
        ok = False
        err = ""
        try:
            ns = {}
            exec(code, ns)
            exec(tests, ns)
            ok = True
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        code_ok += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:18s} | {r['tok_s']:5.2f} tok/s | TTFT {r['ttft_s']:4.2f}s | {r['ntok']:3d} tok {('| ' + err[:50]) if err else ''}")
        results.append({"task": name, "cat": "code", "pass": ok, "err": err, **r})

    for name, prompt, kws in QA_TASKS:
        r = call_chat(prompt, effort="none", max_tokens=420, temp=0.0)
        low = r["content"].lower()
        looped = has_repetition_loop(r["content"])
        ok = (not looped) and all(k in low for k in kws) and len(r["content"]) >= 120
        qa_ok += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:18s} | {r['tok_s']:5.2f} tok/s | TTFT {r['ttft_s']:4.2f}s | {r['ntok']:3d} tok | loop={looped}")
        results.append({"task": name, "cat": "qa", "pass": ok, "loop": looped, **r})

    tot_ok = math_ok + code_ok + qa_ok
    tot_n = len(results)
    avg_tps = sum(x["tok_s"] for x in results) / tot_n
    avg_ttft = sum(x["ttft_s"] for x in results) / tot_n
    print(f"\nSUMMARY [{args.tag}]: Total={tot_ok}/{tot_n} ({100.0*tot_ok/tot_n:.1f}%) | Math={math_ok}/{len(MATH_TASKS)} | Code={code_ok}/{len(CODE_TASKS)} | QA={qa_ok}/{len(QA_TASKS)} | Avg={avg_tps:.2f} tok/s | AvgTTFT={avg_ttft:.2f}s\n")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"tag": args.tag, "total_ok": tot_ok, "total_n": tot_n, "math_ok": math_ok, "code_ok": code_ok, "qa_ok": qa_ok, "avg_tok_s": avg_tps, "avg_ttft_s": avg_ttft, "results": results}, f, indent=2)

if __name__ == "__main__":
    main()
