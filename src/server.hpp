#pragma once
// YogoEngine — Zero-Dependency Winsock2 OpenAI-Compatible Streaming HTTP Server & Built-in Chat UI
// Copyright (c) 2026 Yogo Labs (MIT License)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")

#include "tokenizer.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace yogo {

struct ChatRequest {
    std::vector<ChatMessage> messages;
    std::string tools_json;
    std::string reasoning_effort = "low";
    float temperature = 0.6f;
    float top_p = 0.95f;
    int max_tokens = 1024;
    bool stream = false; // OpenAI default is false when omitted!
};

// Minimal, rock-solid JSON helpers (zero external deps!)
inline std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\b': o += "\\b";  break;
            case '\f': o += "\\f";  break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o += buf;
                } else {
                    o.push_back((char)c);
                }
        }
    }
    return o;
}

inline void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
}

inline std::string parse_json_str(const std::string& s, size_t& i) {
    std::string out;
    if (i >= s.size() || s[i] != '"') return out;
    i++; // skip '"'
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') break;
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (i + 4 <= s.size()) {
                        unsigned int cp = 0;
                        sscanf(s.substr(i, 4).c_str(), "%x", &cp);
                        out += TekkenTokenizer::cp_to_utf8(cp);
                        i += 4;
                    }
                    break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

inline void skip_json_val(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') { parse_json_str(s, i); return; }
    if (s[i] == '{' || s[i] == '[') {
        char open = s[i], close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (i < s.size()) {
            if (s[i] == '"') { parse_json_str(s, i); continue; }
            if (s[i] == open) depth++;
            else if (s[i] == close) { depth--; i++; if (depth == 0) break; continue; }
            i++;
        }
        return;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r') i++;
}

inline ChatRequest parse_chat_request(const std::string& body) {
    ChatRequest req;
    size_t i = 0;
    skip_ws(body, i);
    if (i >= body.size() || body[i] != '{') return req;
    i++;
    while (i < body.size()) {
        skip_ws(body, i);
        if (i >= body.size() || body[i] == '}') break;
        if (body[i] == ',') { i++; continue; }
        std::string key = parse_json_str(body, i);
        skip_ws(body, i);
        if (i < body.size() && body[i] == ':') i++;
        skip_ws(body, i);

        if (key == "messages" && i < body.size() && body[i] == '[') {
            i++;
            while (i < body.size()) {
                skip_ws(body, i);
                if (i >= body.size() || body[i] == ']') { i++; break; }
                if (body[i] == ',') { i++; continue; }
                if (body[i] == '{') {
                    i++;
                    ChatMessage msg;
                    while (i < body.size()) {
                        skip_ws(body, i);
                        if (i >= body.size() || body[i] == '}') { i++; break; }
                        if (body[i] == ',') { i++; continue; }
                        std::string mk = parse_json_str(body, i);
                        skip_ws(body, i);
                        if (i < body.size() && body[i] == ':') i++;
                        skip_ws(body, i);
                        if (mk == "role" && i < body.size() && body[i] == '"') msg.role = parse_json_str(body, i);
                        else if (mk == "tool_call_id" && i < body.size() && body[i] == '"') msg.tool_call_id = parse_json_str(body, i);
                        else if (mk == "tool_calls" && i < body.size() && body[i] == '[') {
                            i++;
                            while (i < body.size()) {
                                skip_ws(body, i);
                                if (i >= body.size() || body[i] == ']') { i++; break; }
                                if (body[i] == ',') { i++; continue; }
                                if (body[i] == '{') {
                                    i++;
                                    ToolCall tc;
                                    while (i < body.size()) {
                                        skip_ws(body, i);
                                        if (i >= body.size() || body[i] == '}') { i++; break; }
                                        if (body[i] == ',') { i++; continue; }
                                        std::string tk = parse_json_str(body, i);
                                        skip_ws(body, i);
                                        if (i < body.size() && body[i] == ':') i++;
                                        skip_ws(body, i);
                                        if (tk == "id" && i < body.size() && body[i] == '"') tc.id = parse_json_str(body, i);
                                        else if (tk == "function" && i < body.size() && body[i] == '{') {
                                            i++;
                                            while (i < body.size()) {
                                                skip_ws(body, i);
                                                if (i >= body.size() || body[i] == '}') { i++; break; }
                                                if (body[i] == ',') { i++; continue; }
                                                std::string fk = parse_json_str(body, i);
                                                skip_ws(body, i);
                                                if (i < body.size() && body[i] == ':') i++;
                                                skip_ws(body, i);
                                                if (fk == "name" && i < body.size() && body[i] == '"') tc.name = parse_json_str(body, i);
                                                else if (fk == "arguments" && i < body.size() && body[i] == '"') tc.arguments = parse_json_str(body, i);
                                                else skip_json_val(body, i);
                                            }
                                        } else skip_json_val(body, i);
                                    }
                                    if (!tc.name.empty()) msg.tool_calls.push_back(std::move(tc));
                                } else skip_json_val(body, i);
                            }
                        } else if (mk == "content" && i < body.size() && body[i] == '"') msg.content = parse_json_str(body, i);
                        else if (mk == "content" && i < body.size() && body[i] == '[') {
                            // OpenAI multimodal/array content: [{"type":"text","text":"..."}]
                            i++;
                            while (i < body.size()) {
                                skip_ws(body, i);
                                if (i >= body.size() || body[i] == ']') { i++; break; }
                                if (body[i] == ',') { i++; continue; }
                                if (body[i] == '{') {
                                    i++;
                                    while (i < body.size()) {
                                        skip_ws(body, i);
                                        if (i >= body.size() || body[i] == '}') { i++; break; }
                                        if (body[i] == ',') { i++; continue; }
                                        std::string bk = parse_json_str(body, i);
                                        skip_ws(body, i);
                                        if (i < body.size() && body[i] == ':') i++;
                                        skip_ws(body, i);
                                        if (bk == "text" && i < body.size() && body[i] == '"') {
                                            if (!msg.content.empty()) msg.content += "\n";
                                            msg.content += parse_json_str(body, i);
                                        } else skip_json_val(body, i);
                                    }
                                } else skip_json_val(body, i);
                            }
                        } else skip_json_val(body, i);
                    }
                    if (!msg.role.empty()) req.messages.push_back(std::move(msg));
                } else {
                    skip_json_val(body, i);
                }
            }
        } else if (key == "tools" && i < body.size() && body[i] == '[') {
            size_t st = i; skip_json_val(body, i);
            req.tools_json = body.substr(st, i - st);
        } else if (key == "reasoning_effort" && i < body.size() && body[i] == '"') {
            req.reasoning_effort = parse_json_str(body, i);
        } else if (key == "temperature") {
            size_t st = i; skip_json_val(body, i);
            req.temperature = (float)atof(body.substr(st, i - st).c_str());
        } else if (key == "top_p") {
            size_t st = i; skip_json_val(body, i);
            req.top_p = (float)atof(body.substr(st, i - st).c_str());
        } else if (key == "max_tokens" || key == "max_completion_tokens") {
            size_t st = i; skip_json_val(body, i);
            req.max_tokens = atoi(body.substr(st, i - st).c_str());
        } else if (key == "stream") {
            size_t st = i; skip_json_val(body, i);
            req.stream = (body.substr(st, i - st).find("true") != std::string::npos);
        } else {
            skip_json_val(body, i);
        }
    }
    return req;
}

inline const char* YOGO_CHAT_HTML = R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>YogoEngine — NemoChonk-Nano-95B (E8-16bit)</title>
<style>
  :root{--bg:#0b0f17;--panel:#111827;--border:#1f2937;--text:#e5e7eb;--muted:#9ca3af;--accent:#38bdf8;--accent2:#818cf8;}
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,Segoe UI,sans-serif;height:100vh;display:flex;flex-direction:column}
  header{background:var(--panel);border-bottom:1px solid var(--border);padding:12px 20px;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
  .brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:16px}
  .pill{background:#0c2d48;color:var(--accent);border:1px solid #1e3a5f;border-radius:999px;padding:3px 10px;font-size:12px;font-weight:600}
  .controls{display:flex;align-items:center;gap:10px;font-size:13px;color:var(--muted)}
  select,input[type=number]{background:#0b0f17;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 8px;font-size:13px}
  button.sec{background:#1f2937;color:var(--text);border:1px solid #374151;border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12px}
  button.sec:hover{background:#374151}
  #chat{flex:1;overflow-y:auto;padding:24px 16px;max-width:900px;width:100%;margin:0 auto;display:flex;flex-direction:column;gap:18px}
  .msg{padding:14px 16px;border-radius:12px;line-height:1.65;word-wrap:break-word;font-size:15px}
  .user{background:#1e293b;align-self:flex-end;max-width:82%;border:1px solid #334155;white-space:pre-wrap}
  .assistant{background:var(--panel);align-self:flex-start;max-width:100%;width:100%;border:1px solid var(--border)}
  .md p{margin:0 0 10px 0}
  .md p:last-child{margin-bottom:0}
  .md h1,.md h2,.md h3,.md h4{margin:14px 0 8px 0;color:#f8fafc;line-height:1.3}
  .md h1{font-size:1.35em}.md h2{font-size:1.2em}.md h3{font-size:1.08em}
  .md ul,.md ol{margin:6px 0 12px 22px;padding:0}
  .md li{margin:4px 0}
  .md strong{color:#f8fafc;font-weight:700}
  .md em{color:#cbd5e1;font-style:italic}
  .md blockquote{border-left:3px solid var(--accent);padding:4px 12px;margin:8px 0;color:#94a3b8;background:#0d1320;border-radius:0 6px 6px 0}
  .md hr{border:none;border-top:1px solid var(--border);margin:14px 0}
  .md table{width:100%;border-collapse:collapse;margin:12px 0;font-size:14px;background:#0b101b;border-radius:8px;overflow:hidden;border:1px solid var(--border)}
  .md th,.md td{border:1px solid #1f2937;padding:8px 11px;text-align:left;vertical-align:top}
  .md th{background:#162033;color:var(--accent);font-weight:600}
  .md tr:nth-child(even) td{background:#0e1525}
  .md .code-wrap{position:relative;margin:10px 0}
  .md .copy-btn{position:absolute;top:6px;right:8px;background:#1f2937;color:#cbd5e1;border:1px solid #374151;border-radius:5px;padding:2px 8px;font-size:11px;cursor:pointer}
  .md .copy-btn:hover{background:#374151;color:#fff}
  details.think{background:#0d1320;border:1px solid #1e293b;border-radius:8px;padding:8px 12px;margin-bottom:12px;color:#94a3b8;font-size:13px;white-space:pre-wrap}
  details.think summary{cursor:pointer;color:var(--accent2);font-weight:600;user-select:none}
  .stats{margin-top:10px;font-size:12px;color:var(--accent);font-family:ui-monospace,Consolas,monospace}
  pre{background:#06090f;border:1px solid #1f2937;border-radius:8px;padding:12px;overflow-x:auto;margin:0;font-family:ui-monospace,Consolas,monospace;font-size:13px;line-height:1.5}
  code{font-family:ui-monospace,Consolas,monospace;font-size:13px;background:#1e293b;padding:1px 5px;border-radius:4px;color:#7dd3fc}
  pre code{background:none;padding:0;color:#e2e8f0}
  footer{background:var(--panel);border-top:1px solid var(--border);padding:14px 16px}
  .composer{max-width:900px;margin:0 auto;display:flex;gap:10px}
  textarea{flex:1;background:#0b0f17;color:var(--text);border:1px solid var(--border);border-radius:10px;padding:12px;font-size:15px;font-family:inherit;resize:none;min-height:48px;max-height:180px}
  textarea:focus{outline:none;border-color:var(--accent)}
  button.send{background:var(--accent);color:#04111d;border:none;border-radius:10px;padding:0 20px;font-weight:700;font-size:15px;cursor:pointer}
  button.send:disabled{opacity:.5;cursor:not-allowed}
</style>
</head>
<body>
<header>
  <div class="brand">YogoEngine <span class="pill">NemoChonk-Nano-95B &middot; E8-16bit</span></div>
  <div class="controls">
    <label>Reasoning:
      <select id="effort"><option value="low" selected>Low (Fast)</option><option value="medium">Medium</option><option value="high">High</option></select>
    </label>
    <label>Temp: <input id="temp" type="number" step="0.1" min="0" max="1.5" value="0.6" style="width:58px"></label>
    <label>MaxTok: <input id="maxtok" type="number" step="128" min="64" max="4096" value="1024" style="width:72px"></label>
    <button class="sec" onclick="clearChat()">Clear</button>
  </div>
</header>
<main id="chat"></main>
<footer>
  <div class="composer">
    <textarea id="input" rows="1" placeholder="Ask NemoChonk-Nano-95B anything... (Enter to send, Shift+Enter for newline)"></textarea>
    <button class="send" id="sendBtn" onclick="send()">Send</button>
  </div>
</footer>
<script>
let history = [];
const chatEl = document.getElementById('chat');
const inp = document.getElementById('input');
const sendBtn = document.getElementById('sendBtn');

inp.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});

function clearChat(){ history = []; chatEl.innerHTML = ''; }

function copyCode(btn) {
  const code = btn.nextElementSibling.innerText;
  navigator.clipboard.writeText(code).then(() => {
    btn.textContent = 'Copied!';
    setTimeout(() => btn.textContent = 'Copy', 1200);
  });
}

function inlineMd(s) {
  let o = s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  // Protect inline code spans first
  const codes = [];
  o = o.replace(/`([^`]+)`/g, (_, c) => { codes.push('<code>' + c + '</code>'); return '\x00C' + (codes.length - 1) + '\x00'; });
  o = o.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  o = o.replace(/__([^_]+)__/g, '<strong>$1</strong>');
  o = o.replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, '<em>$1</em>');
  o = o.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" style="color:var(--accent)">$1</a>');
  o = o.replace(/\x00C(\d+)\x00/g, (_, i) => codes[i]);
  return o;
}

function renderMarkdown(txt) {
  // Split out fenced code blocks first (also handles unclosed streaming code block!)
  const parts = txt.split(/(```[\s\S]*?```|```[\s\S]*$)/g);
  let html = '';
  for (const part of parts) {
    if (!part) continue;
    if (part.startsWith('```')) {
      const m = part.match(/^```(\w*)\n?([\s\S]*?)(?:```)?$/);
      const code = (m ? m[2] : part.slice(3)).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
      html += '<div class="code-wrap"><button class="copy-btn" onclick="copyCode(this)">Copy</button><pre><code>' + code + '</code></pre></div>';
      continue;
    }
    const lines = part.split('\n');
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      const trim = line.trim();
      if (!trim) { i++; continue; }

      // Markdown table: | a | b | followed by |---|---|
      if (trim.startsWith('|') && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
        const parseRow = r => r.trim().replace(/^\|/,'').replace(/\|$/,'').split('|').map(c => c.trim());
        const hdr = parseRow(lines[i]);
        i += 2;
        html += '<table><thead><tr>' + hdr.map(h => '<th>' + inlineMd(h) + '</th>').join('') + '</tr></thead><tbody>';
        while (i < lines.length && lines[i].trim().startsWith('|')) {
          const cells = parseRow(lines[i]);
          html += '<tr>' + cells.map(c => '<td>' + inlineMd(c) + '</td>').join('') + '</tr>';
          i++;
        }
        html += '</tbody></table>';
        continue;
      }

      // Headings
      const hm = trim.match(/^(#{1,4})\s+(.*)$/);
      if (hm) {
        const lvl = hm[1].length;
        html += `<h${lvl}>${inlineMd(hm[2])}</h${lvl}>`;
        i++; continue;
      }

      // Horizontal rule
      if (/^(-{3,}|\*{3,}|_{3,})$/.test(trim)) { html += '<hr>'; i++; continue; }

      // Blockquote
      if (trim.startsWith('>')) {
        let bq = [];
        while (i < lines.length && lines[i].trim().startsWith('>')) {
          bq.push(inlineMd(lines[i].trim().replace(/^>\s?/, '')));
          i++;
        }
        html += '<blockquote>' + bq.join('<br>') + '</blockquote>';
        continue;
      }

      // Unordered list
      if (/^[-*+]\s+/.test(trim)) {
        html += '<ul>';
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          html += '<li>' + inlineMd(lines[i].replace(/^\s*[-*+]\s+/, '')) + '</li>';
          i++;
        }
        html += '</ul>';
        continue;
      }

      // Ordered list
      if (/^\d+\.\s+/.test(trim)) {
        html += '<ol>';
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          html += '<li>' + inlineMd(lines[i].replace(/^\s*\d+\.\s+/, '')) + '</li>';
          i++;
        }
        html += '</ol>';
        continue;
      }

      // Paragraph
      let para = [];
      while (i < lines.length && lines[i].trim() && !lines[i].trim().startsWith('|') && !/^#{1,4}\s/.test(lines[i].trim()) && !/^\s*[-*+]\s+/.test(lines[i]) && !/^\s*\d+\.\s+/.test(lines[i]) && !lines[i].trim().startsWith('>')) {
        para.push(inlineMd(lines[i]));
        i++;
      }
      html += '<p>' + para.join('<br>') + '</p>';
    }
  }
  return html;
}

async function send() {
  const text = inp.value.trim();
  if (!text || sendBtn.disabled) return;
  inp.value = '';
  sendBtn.disabled = true;

  history.push({role:'user', content:text});
  const uDiv = document.createElement('div');
  uDiv.className = 'msg user';
  uDiv.textContent = text;
  chatEl.appendChild(uDiv);

  const aDiv = document.createElement('div');
  aDiv.className = 'msg assistant';
  const thinkDet = document.createElement('details');
  thinkDet.className = 'think';
  thinkDet.style.display = 'none';
  thinkDet.open = true;
  thinkDet.innerHTML = '<summary>Thinking...</summary><div class="tbox"></div>';
  const bodyDiv = document.createElement('div');
  bodyDiv.className = 'md';
  const statDiv = document.createElement('div');
  statDiv.className = 'stats';
  statDiv.textContent = 'Prefilling prompt...';
  aDiv.appendChild(thinkDet); aDiv.appendChild(bodyDiv); aDiv.appendChild(statDiv);
  chatEl.appendChild(aDiv);
  chatEl.scrollTop = chatEl.scrollHeight;

  let fullAns = '', fullThink = '', nTok = 0;
  let tFirst = 0;
  const tStart = performance.now();

  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type':'application/json', 'Authorization':'Bearer __YOGO_API_KEY__'},
      body: JSON.stringify({
        model: 'nemochonk-nano-95b-e8',
        messages: history,
        reasoning_effort: document.getElementById('effort').value,
        temperature: parseFloat(document.getElementById('temp').value),
        max_tokens: parseInt(document.getElementById('maxtok').value),
        stream: true
      })
    });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream:true});
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (payload === '[DONE]') break;
        const j = JSON.parse(payload);
        const delta = j.choices?.[0]?.delta || {};
        if (!tFirst) tFirst = performance.now();
        if (delta.reasoning_content) {
          thinkDet.style.display = 'block';
          fullThink += delta.reasoning_content;
          thinkDet.querySelector('.tbox').textContent = fullThink;
          nTok++;
        }
        if (delta.content) {
          if (thinkDet.open && fullThink.length > 0) {
            thinkDet.open = false;
            thinkDet.querySelector('summary').textContent = 'Thought Process';
          }
          fullAns += delta.content;
          bodyDiv.innerHTML = renderMarkdown(fullAns);
          nTok++;
        }
        const elapsed = Math.max(0.001, (performance.now() - tFirst) / 1000);
        const ttft = ((tFirst - tStart) / 1000).toFixed(2);
        statDiv.textContent = `${nTok} tokens · ${(nTok / elapsed).toFixed(1)} tok/s · TTFT ${ttft}s`;
        chatEl.scrollTop = chatEl.scrollHeight;
      }
    }
    history.push({role:'assistant', content: fullAns});
  } catch (err) {
    bodyDiv.textContent = 'Error: ' + err.message;
  } finally {
    sendBtn.disabled = false;
    inp.focus();
  }
}
</script>
</body>
</html>)HTML";

inline bool send_all(SOCKET s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int r = send(s, data + sent, (int)(len - sent), 0);
        if (r <= 0) return false;
        sent += (size_t)r;
    }
    return true;
}

inline bool send_str(SOCKET s, const std::string& str) {
    return send_all(s, str.data(), str.size());
}

// Callback signature: (req, on_token(piece, is_thinking) -> bool, on_tool_call(tc))
using GenerateFn = std::function<void(const ChatRequest&, std::function<bool(const std::string&, bool)>, std::function<void(const ToolCall&)>)>;

inline void run_http_server(int port, GenerateFn gen_fn, const std::string& api_key = "", bool bind_all = false, int max_ctx = 65536) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[YogoServer] WSAStartup failed\n");
        return;
    }
    SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = bind_all ? htonl(INADDR_ANY) : htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((u_short)port);
    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
        fprintf(stderr, "[YogoServer] bind(:%d) failed (err=%d)\n", port, WSAGetLastError());
        closesocket(srv); WSACleanup(); return;
    }
    listen(srv, 16);
    printf("\n====================================================================\n");
    printf("[YogoServer] LIVE on http://%s:%d\n", bind_all ? "0.0.0.0" : "127.0.0.1", port);
    printf("[YogoServer] Web Chat UI:  http://127.0.0.1:%d/\n", port);
    printf("[YogoServer] OpenAI API:   http://127.0.0.1:%d/v1/chat/completions\n", port);
    if (!api_key.empty()) printf("[YogoServer] API Key Auth: ENABLED (Bearer / x-api-key)\n");
    printf("====================================================================\n\n");
    fflush(stdout);

    while (true) {
        SOCKET cli = accept(srv, nullptr, nullptr);
        if (cli == INVALID_SOCKET) continue;

        // Read HTTP headers + body
        std::string raw;
        char buf[8192];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        while (true) {
            int n = recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, n);
            if (header_end == std::string::npos) {
                header_end = raw.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    std::string hdrs = raw.substr(0, header_end);
                    auto clp = hdrs.find("Content-Length:");
                    if (clp == std::string::npos) clp = hdrs.find("content-length:");
                    if (clp != std::string::npos) content_len = (size_t)atoll(hdrs.c_str() + clp + 15);
                }
            }
            if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_len) break;
        }
        if (raw.empty()) { closesocket(cli); continue; }

        std::string method, path;
        {
            std::istringstream iss(raw);
            iss >> method >> path;
        }
        std::string hdrs_str = (header_end != std::string::npos) ? raw.substr(0, header_end) : "";
        std::string body = (header_end != std::string::npos) ? raw.substr(header_end + 4) : "";

        // Check API key auth on /v1/* endpoints when api_key is configured
        auto check_auth = [&]() -> bool {
            if (api_key.empty()) return true;
            if (hdrs_str.find("Bearer " + api_key) != std::string::npos) return true;
            if (hdrs_str.find("bearer " + api_key) != std::string::npos) return true;
            if (hdrs_str.find("x-api-key: " + api_key) != std::string::npos) return true;
            if (hdrs_str.find("X-API-Key: " + api_key) != std::string::npos) return true;
            return false;
        };

        if (method == "OPTIONS") {
            send_str(cli, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        } else if (method == "GET" && (path == "/" || path == "/index.html")) {
            std::string html = YOGO_CHAT_HTML;
            auto kp = html.find("__YOGO_API_KEY__");
            if (kp != std::string::npos) html.replace(kp, 16, api_key);
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: "
                             + std::to_string(html.size()) + "\r\nConnection: close\r\n\r\n" + html;
            send_str(cli, resp);
        } else if (path.rfind("/v1/", 0) == 0 && !check_auth()) {
            std::string err = "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"authentication_error\"}}";
            std::string resp = "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: "
                             + std::to_string(err.size()) + "\r\nConnection: close\r\n\r\n" + err;
            send_str(cli, resp);
        } else if (method == "GET" && (path == "/v1/models" || path == "/models")) {
            std::string js = "{\"object\":\"list\",\"data\":[{\"id\":\"nemochonk-nano-95b-e8\",\"object\":\"model\",\"owned_by\":\"yogo-labs\",\"max_model_len\":"
                           + std::to_string(max_ctx) + ",\"context_length\":" + std::to_string(max_ctx) + "}]}";
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: "
                             + std::to_string(js.size()) + "\r\nConnection: close\r\n\r\n" + js;
            send_str(cli, resp);
        } else if (method == "POST" && path == "/v1/chat/completions") {
            ChatRequest req = parse_chat_request(body);
            if (req.stream) {
                send_str(cli, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
                int tc_idx = 0;
                gen_fn(req,
                    [&](const std::string& piece, bool is_think) -> bool {
                        std::string field = is_think ? "reasoning_content" : "content";
                        std::string chunk = "data: {\"id\":\"chatcmpl-yogo\",\"object\":\"chat.completion.chunk\",\"model\":\"nemochonk-nano-95b-e8\",\"choices\":[{\"index\":0,\"delta\":{\""
                                          + field + "\":\"" + json_escape(piece) + "\"},\"finish_reason\":null}]}\n\n";
                        return send_str(cli, chunk);
                    },
                    [&](const ToolCall& tc) {
                        std::string id = tc.id.empty() ? ("call_yogo_" + std::to_string(tc_idx)) : tc.id;
                        std::string args = tc.arguments.empty() ? "{}" : tc.arguments;
                        std::string chunk = "data: {\"id\":\"chatcmpl-yogo\",\"object\":\"chat.completion.chunk\",\"model\":\"nemochonk-nano-95b-e8\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":"
                                          + std::to_string(tc_idx) + ",\"id\":\"" + json_escape(id) + "\",\"type\":\"function\",\"function\":{\"name\":\""
                                          + json_escape(tc.name) + "\",\"arguments\":\"" + json_escape(args) + "\"}}]},\"finish_reason\":null}]}\n\n";
                        send_str(cli, chunk);
                        tc_idx++;
                    }
                );
                std::string fin = (tc_idx > 0) ? "tool_calls" : "stop";
                send_str(cli, "data: {\"id\":\"chatcmpl-yogo\",\"object\":\"chat.completion.chunk\",\"model\":\"nemochonk-nano-95b-e8\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fin + "\"}]}\n\n");
                send_str(cli, "data: [DONE]\n\n");
            } else {
                std::string full_ans, full_think;
                std::vector<ToolCall> tool_calls;
                int n_gen = 0;
                auto t0 = std::chrono::steady_clock::now();
                gen_fn(req,
                    [&](const std::string& piece, bool is_think) -> bool {
                        if (is_think) full_think += piece;
                        else full_ans += piece;
                        n_gen++;
                        return true;
                    },
                    [&](const ToolCall& tc) {
                        tool_calls.push_back(tc);
                    }
                );
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                char tbuf[128];
                snprintf(tbuf, sizeof(tbuf), "%.2f", n_gen / std::max(0.001, sec));
                std::string tc_json;
                if (!tool_calls.empty()) {
                    tc_json = ",\"tool_calls\":[";
                    for (size_t k = 0; k < tool_calls.size(); ++k) {
                        if (k > 0) tc_json += ",";
                        std::string id = tool_calls[k].id.empty() ? ("call_yogo_" + std::to_string(k)) : tool_calls[k].id;
                        std::string args = tool_calls[k].arguments.empty() ? "{}" : tool_calls[k].arguments;
                        tc_json += "{\"id\":\"" + json_escape(id) + "\",\"type\":\"function\",\"function\":{\"name\":\""
                                 + json_escape(tool_calls[k].name) + "\",\"arguments\":\"" + json_escape(args) + "\"}}";
                    }
                    tc_json += "]";
                }
                std::string fin = tool_calls.empty() ? "stop" : "tool_calls";
                std::string content_val = (full_ans.empty() && !tool_calls.empty()) ? "null" : ("\"" + json_escape(full_ans) + "\"");
                std::string js = "{\"id\":\"chatcmpl-yogo\",\"object\":\"chat.completion\",\"model\":\"nemochonk-nano-95b-e8\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
                               + content_val + ",\"reasoning_content\":\"" + json_escape(full_think)
                               + "\"" + tc_json + "},\"finish_reason\":\"" + fin + "\"}],\"usage\":{\"completion_tokens\":" + std::to_string(n_gen)
                               + "},\"yogo_tok_s\":" + tbuf + "}";
                std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: "
                                 + std::to_string(js.size()) + "\r\nConnection: close\r\n\r\n" + js;
                send_str(cli, resp);
            }
        } else {
            send_str(cli, "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found");
        }
        closesocket(cli);
    }
}

} // namespace yogo
