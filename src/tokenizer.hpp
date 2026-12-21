#pragma once
// YogoEngine — Exact GPT-2 / Tekken Byte-Level BPE Tokenizer & Mistral v15 Chat Formatter
// Copyright (c) 2026 Yogo Labs (MIT License)

#include "gguf.hpp"
#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace yogo {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

struct ChatMessage {
    std::string role;    // "system", "user", "assistant", "tool"
    std::string content;
    std::string tool_call_id;
    std::vector<ToolCall> tool_calls;
};

struct TekkenTokenizer {
    const GGUFModel* model = nullptr;
    std::string byte_to_utf8[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    // Mistral v15 (NemoChonk) special token IDs
    static constexpr int TOK_BOS             = 1;  // <s>
    static constexpr int TOK_EOS             = 2;  // </s>
    static constexpr int TOK_INST            = 3;  // [INST]
    static constexpr int TOK_END_INST        = 4;  // [/INST]
    static constexpr int TOK_AVAIL_TOOLS     = 5;  // [AVAILABLE_TOOLS]
    static constexpr int TOK_END_AVAIL_TOOLS = 6;  // [/AVAILABLE_TOOLS]
    static constexpr int TOK_TOOL_RESULTS    = 7;  // [TOOL_RESULTS]
    static constexpr int TOK_END_TOOL_RESULTS= 8;  // [/TOOL_RESULTS]
    static constexpr int TOK_TOOL_CALLS      = 9;  // [TOOL_CALLS]
    static constexpr int TOK_SYS             = 17; // [SYSTEM_PROMPT]
    static constexpr int TOK_END_SYS         = 18; // [/SYSTEM_PROMPT]
    static constexpr int TOK_TOOL_CONTENT    = 19; // [TOOL_CONTENT]
    static constexpr int TOK_ARGS            = 32; // [ARGS]
    static constexpr int TOK_CALL_ID         = 33; // [CALL_ID]
    static constexpr int TOK_THINK           = 34; // [THINK]
    static constexpr int TOK_END_THINK       = 35; // [/THINK]
    static constexpr int TOK_MODEL_SETTINGS  = 36; // [MODEL_SETTINGS]
    static constexpr int TOK_END_SETTINGS    = 37; // [/MODEL_SETTINGS]

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back((char)cp);
        } else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void init(const GGUFModel* m) {
        model = m;
        // Exact GPT-2 bytes_to_unicode() table
        bool direct[256] = {false};
        for (int b = 33;  b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : extra++;
            byte_to_utf8[b] = cp_to_utf8(cp);
            cp_to_byte[cp] = (uint8_t)b;
        }
    }

    // Fast Tekken-style pre-tokenization (words with optional leading space, <=3 digit groups, newlines, punctuation)
    static std::vector<std::string> pretokenize(const std::string& text) {
        std::vector<std::string> chunks;
        size_t n = text.size(), i = 0;
        auto is_letter = [](unsigned char c) { return std::isalpha(c) || c >= 0x80; };
        auto is_digit  = [](unsigned char c) { return std::isdigit(c) != 0; };
        while (i < n) {
            unsigned char c = (unsigned char)text[i];
            if (c == '\r' || c == '\n') {
                size_t j = i + 1;
                while (j < n && (text[j] == '\r' || text[j] == '\n')) j++;
                chunks.push_back(text.substr(i, j - i));
                i = j;
            } else if (c == ' ') {
                if (i + 1 < n && is_letter((unsigned char)text[i + 1])) {
                    size_t j = i + 2;
                    while (j < n && is_letter((unsigned char)text[j])) j++;
                    chunks.push_back(text.substr(i, j - i));
                    i = j;
                } else if (i + 1 < n && is_digit((unsigned char)text[i + 1])) {
                    chunks.push_back(" ");
                    i++;
                } else if (i + 1 < n && text[i + 1] == ' ') {
                    size_t j = i + 1;
                    while (j < n && text[j] == ' ') j++;
                    chunks.push_back(text.substr(i, j - i));
                    i = j;
                } else {
                    size_t j = i + 1;
                    if (j < n && text[j] != '\n' && text[j] != '\r' && !is_letter((unsigned char)text[j]) && !is_digit((unsigned char)text[j]) && text[j] != ' ') {
                        j++;
                    }
                    chunks.push_back(text.substr(i, j - i));
                    i = j;
                }
            } else if (is_letter(c)) {
                size_t j = i + 1;
                while (j < n && is_letter((unsigned char)text[j])) j++;
                chunks.push_back(text.substr(i, j - i));
                i = j;
            } else if (is_digit(c)) {
                size_t j = i + 1;
                // tekken-num3: groups of up to 3 digits
                while (j < n && is_digit((unsigned char)text[j]) && (j - i) < 3) j++;
                chunks.push_back(text.substr(i, j - i));
                i = j;
            } else {
                // Punctuation / symbols
                size_t j = i + 1;
                while (j < n && text[j] == (char)c && (j - i) < 8) j++;
                chunks.push_back(text.substr(i, j - i));
                i = j;
            }
        }
        return chunks;
    }

    void encode_chunk_bpe(const std::string& raw_chunk, std::vector<int>& out) const {
        if (raw_chunk.empty()) return;
        std::vector<std::string> syms;
        syms.reserve(raw_chunk.size());
        for (unsigned char b : raw_chunk) syms.push_back(byte_to_utf8[b]);

        while (syms.size() > 1) {
            int best_rank = INT_MAX;
            int best_idx = -1;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string key = syms[i] + " " + syms[i + 1];
                auto it = model->merge_ranks.find(key);
                if (it != model->merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = (int)i;
                }
            }
            if (best_idx < 0) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + best_idx + 1);
        }

        for (const auto& s : syms) {
            auto it = model->token_to_id.find(s);
            if (it != model->token_to_id.end()) {
                out.push_back(it->second);
            } else {
                // Byte fallback (guaranteed in vocab for GPT-2/Tekken)
                for (unsigned char b : s) {
                    auto bit = model->token_to_id.find(byte_to_utf8[b]);
                    if (bit != model->token_to_id.end()) out.push_back(bit->second);
                }
            }
        }
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids;
        auto chunks = pretokenize(text);
        for (const auto& ch : chunks) encode_chunk_bpe(ch, ids);
        return ids;
    }

    // Format messages + OpenAI tools using exact Mistral v15 (NemoChonk) reasoning & tool-calling chat template!
    std::vector<int> format_chat(const std::vector<ChatMessage>& msgs, const std::string& reasoning_effort = "medium", const std::string& tools_json = "") const {
        std::vector<int> ids;
        ids.push_back(TOK_BOS);

        auto append_enc = [&](const std::string& s) {
            if (s.empty()) return;
            auto v = encode(s);
            ids.insert(ids.end(), v.begin(), v.end());
        };

        size_t start = 0;
        if (!msgs.empty() && msgs[0].role == "system") {
            ids.push_back(TOK_SYS);
            append_enc(msgs[0].content);
            ids.push_back(TOK_END_SYS);
            start = 1;
        }

        if (!tools_json.empty() && tools_json != "[]" && tools_json != "null") {
            ids.push_back(TOK_AVAIL_TOOLS);
            append_enc(tools_json);
            ids.push_back(TOK_END_AVAIL_TOOLS);
        }

        std::string eff = reasoning_effort.empty() ? "medium" : reasoning_effort;
        ids.push_back(TOK_MODEL_SETTINGS);
        append_enc("{\"reasoning_effort\": \"" + eff + "\"}");
        ids.push_back(TOK_END_SETTINGS);

        for (size_t i = start; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (m.role == "user") {
                ids.push_back(TOK_INST);
                append_enc(m.content);
                ids.push_back(TOK_END_INST);
            } else if (m.role == "assistant") {
                append_enc(m.content);
                for (const auto& tc : m.tool_calls) {
                    ids.push_back(TOK_TOOL_CALLS);
                    append_enc(tc.name);
                    if (!tc.id.empty()) {
                        ids.push_back(TOK_CALL_ID);
                        append_enc(tc.id);
                    }
                    ids.push_back(TOK_ARGS);
                    append_enc(tc.arguments.empty() ? "{}" : tc.arguments);
                }
                ids.push_back(TOK_EOS);
            } else if (m.role == "tool") {
                ids.push_back(TOK_TOOL_RESULTS);
                if (!m.tool_call_id.empty()) {
                    ids.push_back(TOK_CALL_ID);
                    append_enc(m.tool_call_id);
                    ids.push_back(TOK_TOOL_CONTENT);
                }
                append_enc(m.content);
                ids.push_back(TOK_END_TOOL_RESULTS);
            }
        }
        return ids;
    }

    // Decode a single token ID -> exact UTF-8 byte string!
    std::string decode_token(int id) const {
        if (id < 0 || id >= (int)model->vocab.size()) return "";
        if (model->cfg.arch.find("mistral") != std::string::npos) {
            if (id < 45) return ""; // Mistral/Tekken control/special tokens handled explicitly by caller
        } else if (model->cfg.arch == "glm5-next") {
            if (id >= 154820) return ""; // GLM-5 control/special tokens handled explicitly by caller
        }
        const std::string& piece = model->vocab[id];
        std::string out;
        out.reserve(piece.size());
        size_t i = 0, n = piece.size();
        while (i < n) {
            uint32_t cp = 0;
            unsigned char c = (unsigned char)piece[i];
            if (c < 0x80) { cp = c; i += 1; }
            else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
                cp = ((c & 0x1F) << 6) | ((unsigned char)piece[i + 1] & 0x3F);
                i += 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
                cp = ((c & 0x0F) << 12) | (((unsigned char)piece[i + 1] & 0x3F) << 6) | ((unsigned char)piece[i + 2] & 0x3F);
                i += 3;
            } else {
                out.push_back((char)c);
                i += 1;
                continue;
            }
            auto it = cp_to_byte.find(cp);
            if (it != cp_to_byte.end()) out.push_back((char)it->second);
            else out += cp_to_utf8(cp);
        }
        return out;
    }
};

} // namespace yogo
