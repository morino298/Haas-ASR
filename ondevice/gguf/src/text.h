// UTF-8 and SentencePiece text helpers shared by the detokenizer and the custom
// vocabulary code. Header-only.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace txt {

// gguf's token types (llama.cpp's convention).
enum TokenType { NORMAL = 1, UNKNOWN = 2, CONTROL = 3, USER_DEFINED = 4, UNUSED = 5, BYTE = 6 };

inline const std::string kWordStart = "\xE2\x96\x81";    // U+2581, SentencePiece's word-start mark
inline const std::string kReplacement = "\xEF\xBF\xBD";  // U+FFFD

// Length of the valid UTF-8 sequence at s[0 .. len), or 0 if there is none (truncated,
// overlong, a surrogate, or past U+10FFFF).
inline size_t utf8_char_len(const uint8_t *s, size_t len) {
    if (len == 0) return 0;
    const uint8_t c = s[0];
    const size_t n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
    if (n == 0 || n > len) return 0;
    for (size_t k = 1; k < n; ++k)
        if ((s[k] >> 6) != 0x2) return 0;
    if (n == 2 && c < 0xC2) return 0;
    if (n == 3 && ((c == 0xE0 && s[1] < 0xA0) || (c == 0xED && s[1] >= 0xA0))) return 0;
    if (n == 4 && ((c == 0xF0 && s[1] < 0x90) || c > 0xF4 || (c == 0xF4 && s[1] >= 0x90))) return 0;
    return n;
}

inline size_t utf8_char_len(const std::string &s, size_t i) {
    return utf8_char_len((const uint8_t *)s.data() + i, s.size() - i);
}

// `bytes` with every byte that starts no valid UTF-8 sequence replaced by U+FFFD.
inline std::string valid_utf8(const std::string &bytes) {
    std::string out;
    for (size_t i = 0; i < bytes.size();) {
        const size_t n = utf8_char_len(bytes, i);
        if (n) {
            out.append(bytes, i, n);
            i += n;
        } else {
            out += kReplacement;
            i += 1;
        }
    }
    return out;
}

// Unicode scalars of a UTF-8 string; every byte that starts no valid sequence is U+FFFD.
inline std::u32string utf8_to_u32(const std::string &s) {
    std::u32string out;
    const auto *p = (const uint8_t *)s.data();
    const size_t n = s.size();
    for (size_t i = 0; i < n;) {
        const size_t k = utf8_char_len(p + i, n - i);
        if (k == 0) {
            out.push_back(0xFFFD);
            ++i;
            continue;
        }
        char32_t cp = 0;
        if (k == 1) cp = p[i];
        else if (k == 2) cp = ((char32_t)(p[i] & 0x1F) << 6) | (p[i + 1] & 0x3F);
        else if (k == 3) cp = ((char32_t)(p[i] & 0x0F) << 12) | ((char32_t)(p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
        else cp = ((char32_t)(p[i] & 0x07) << 18) | ((char32_t)(p[i + 1] & 0x3F) << 12) |
                  ((char32_t)(p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
        out.push_back(cp);
        i += k;
    }
    return out;
}

inline void append_u32_char(std::string &out, char32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

inline std::string u32_to_utf8(const std::u32string &s, size_t pos = 0, size_t count = std::u32string::npos) {
    std::string out;
    const size_t end = count == std::u32string::npos ? s.size() : std::min(s.size(), pos + count);
    for (size_t i = pos; i < end; ++i) append_u32_char(out, s[i]);
    return out;
}

// Python's str.isspace() for the characters a transcript can hold.
inline bool is_space_cp(char32_t c) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r') return true;
    if (c >= 0x1C && c <= 0x1F) return true;
    if (c == 0x85 || c == 0xA0 || c == 0x1680 || c == 0x2028 || c == 0x2029 || c == 0x202F ||
        c == 0x205F || c == 0x3000)
        return true;
    return c >= 0x2000 && c <= 0x200A;
}

// Whether `piece` is a SentencePiece byte piece, "<0xNN>" with two hexadecimal digits.
inline bool is_byte_piece(const std::string &piece) {
    auto hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); };
    return piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && hex(piece[3]) && hex(piece[4]) && piece[5] == '>';
}

}  // namespace txt
