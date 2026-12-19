#!/usr/bin/env python3
"""
YogoCLI — Ultra-lightweight streaming terminal & local agent harness for YogoEngine (NemoChonk-Nano-95B).
Zero external dependencies. Keeps system prompts tiny (<160 tokens) so prefix caching + TTFT stay instant.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

# ANSI colors (Windows 10/11 VT100)
os.system("")
DIM = "\033[90m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
RESET = "\033[0m"

AGENT_SYSTEM_PROMPT = (
    "You are Yogo, a sharp local coding and security engineer running on NemoChonk-Nano-95B. "
    "Be concise and direct. When you need to inspect or modify files or run a shell command, "
    "emit ONE tool call block in this exact format:\n"
    "<tool>{\"name\": \"read_file\", \"path\": \"...\"}</tool>\n"
    "<tool>{\"name\": \"write_file\", \"path\": \"...\", \"content\": \"...\"}</tool>\n"
    "<tool>{\"name\": \"list_files\", \"path\": \".\"}</tool>\n"
    "<tool>{\"name\": \"run_cmd\", \"cmd\": \"...\"}</tool>\n"
    "Wait for the tool result before continuing."
)


def exec_tool(call: dict, auto_yes: bool = False) -> str:
    name = call.get("name", "")
    try:
        if name == "read_file":
            path = call["path"]
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                data = f.read()
            if len(data) > 12000:
                data = data[:12000] + f"\n... [truncated, {len(data)} bytes total]"
            return data
        elif name == "list_files":
            path = call.get("path", ".")
            items = sorted(os.listdir(path))[:200]
            return "\n".join(items)
        elif name == "write_file":
            path = call["path"]
            content = call["content"]
            if not auto_yes:
                ans = input(f"{YELLOW}[Agent wants to write {path} ({len(content)} bytes)] Allow? [y/N]: {RESET}").strip().lower()
                if ans != "y":
                    return "Denied by user."
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"Wrote {len(content)} bytes to {path}."
        elif name == "run_cmd":
            cmd = call["cmd"]
            if not auto_yes:
                ans = input(f"{YELLOW}[Agent wants to run: {cmd}] Allow? [y/N]: {RESET}").strip().lower()
                if ans != "y":
                    return "Denied by user."
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
            out = (r.stdout or "") + (r.stderr or "")
            if len(out) > 8000:
                out = out[:8000] + "\n... [truncated]"
            return f"Exit {r.returncode}:\n{out}"
        else:
            return f"Unknown tool: {name}"
    except Exception as e:
        return f"Tool error: {e}"


def stream_chat(url: str, messages: list, effort: str, temp: float, max_tokens: int, show_think: bool):
    payload = json.dumps({
        "model": "nemochonk-nano-95b-e8",
        "messages": messages,
        "reasoning_effort": effort,
        "temperature": temp,
        "max_tokens": max_tokens,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first = None
    n_tok = 0
    in_think = False
    full_ans = []

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except Exception:
                continue
            delta = j.get("choices", [{}])[0].get("delta", {})
            if t_first is None and (delta.get("reasoning_content") or delta.get("content")):
                t_first = time.perf_counter()

            if "reasoning_content" in delta and delta["reasoning_content"]:
                n_tok += 1
                if show_think:
                    if not in_think:
                        sys.stdout.write(f"{DIM}[think] ")
                        in_think = True
                    sys.stdout.write(delta["reasoning_content"])
                    sys.stdout.flush()

            if "content" in delta and delta["content"]:
                n_tok += 1
                if in_think:
                    sys.stdout.write(f"{RESET}\n\n")
                    in_think = False
                piece = delta["content"]
                full_ans.append(piece)
                sys.stdout.write(piece)
                sys.stdout.flush()

    if in_think:
        sys.stdout.write(RESET)
    t_end = time.perf_counter()
    ttft = (t_first - t_start) if t_first else (t_end - t_start)
    gen_s = max(0.001, t_end - (t_first or t_start))
    print(f"\n{CYAN}[{n_tok} tok · {n_tok / gen_s:.1f} tok/s · TTFT {ttft:.2f}s]{RESET}\n")
    return "".join(full_ans)


def main():
    ap = argparse.ArgumentParser(description="YogoCLI — Ultra-lightweight CLI harness for YogoEngine")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="YogoEngine server URL")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--agent", action="store_true", help="Enable lightweight local coding/security tools")
    ap.add_argument("--hide-think", action="store_true", help="Hide <think> stream in terminal")
    ap.add_argument("--yes", action="store_true", help="Auto-approve agent tool calls")
    ap.add_argument("-p", "--prompt", default="", help="One-shot prompt (non-interactive)")
    args = ap.parse_args()

    agent_mode = args.agent
    effort = args.effort
    temp = args.temp
    show_think = not args.hide_think

    def make_history():
        return [{"role": "system", "content": AGENT_SYSTEM_PROMPT}] if agent_mode else []

    history = make_history()

    if args.prompt:
        history.append({"role": "user", "content": args.prompt})
        stream_chat(args.url, history, effort, temp, args.max_tokens, show_think)
        return

    print(f"{BOLD}{CYAN}YogoCLI{RESET} connected to {args.url} | effort={effort} | temp={temp} | agent={'ON' if agent_mode else 'OFF'}")
    print(f"{DIM}Commands: /clear  /effort low|medium|high  /temp 0.6  /agent on|off  /think on|off  /exit{RESET}\n")

    while True:
        try:
            user = input(f"{GREEN}you>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/clear":
            history = make_history()
            print(f"{DIM}[cleared history]{RESET}\n")
            continue
        if user.startswith("/effort "):
            effort = user.split()[1]
            print(f"{DIM}[effort={effort}]{RESET}\n")
            continue
        if user.startswith("/temp "):
            temp = float(user.split()[1])
            print(f"{DIM}[temp={temp}]{RESET}\n")
            continue
        if user.startswith("/think "):
            show_think = user.split()[1].lower() == "on"
            print(f"{DIM}[think={'ON' if show_think else 'OFF'}]{RESET}\n")
            continue
        if user.startswith("/agent "):
            agent_mode = user.split()[1].lower() == "on"
            history = make_history()
            print(f"{DIM}[agent={'ON' if agent_mode else 'OFF'}, history reset]{RESET}\n")
            continue

        history.append({"role": "user", "content": user})
        while True:
            ans = stream_chat(args.url, history, effort, temp, args.max_tokens, show_think)
            history.append({"role": "assistant", "content": ans})
            if not agent_mode:
                break
            m = re.search(r"<tool>(\{[\s\S]*?\})</tool>", ans)
            if not m:
                break
            try:
                call = json.loads(m.group(1))
            except Exception as e:
                history.append({"role": "user", "content": f"Invalid tool JSON: {e}"})
                continue
            print(f"{YELLOW}[tool:{call.get('name')}] executing...{RESET}")
            res = exec_tool(call, auto_yes=args.yes)
            print(f"{DIM}{res[:400]}{'...' if len(res) > 400 else ''}{RESET}\n")
            history.append({"role": "user", "content": f"Tool result ({call.get('name')}):\n{res}"})


if __name__ == "__main__":
    main()
