// SentencePiece decoding as NeMo uses it: "▁" is a space, runs of byte pieces (<0xNN>)
// are joined into UTF-8 (an invalid byte becomes U+FFFD), the unknown piece reads " ⁇ ",
// control pieces vanish. NeMo then drops a whitespace character directly before a
// punctuation mark of the vocabulary and strips the ends.
#include "tokenizer.h"

#include <cstddef>
#include <cstdlib>
#include <string>
#include <vector>

#include "text.h"

namespace {

const std::string UNKNOWN_SURFACE = " \xE2\x81\x87 ";  // " U+2047 ", SentencePiece's default

void replace_all(std::string &s, const std::string &from, const std::string &to) {
    for (size_t pos = 0; (pos = s.find(from, pos)) != std::string::npos; pos += to.size())
        s.replace(pos, from.size(), to);
}

// The characters of a UTF-8 string; a byte that starts no valid sequence stands alone.
std::vector<std::string> characters(const std::string &s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        const size_t len = txt::utf8_char_len(s, i);
        const size_t n = len ? len : 1;
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

bool is_space(const std::string &c) {
    const std::u32string u = txt::utf8_to_u32(c);
    return u.size() == 1 && txt::is_space_cp(u[0]);
}

}  // namespace

std::string detokenize(const Model &m, const std::vector<int> &ids) {
    using txt::BYTE, txt::CONTROL, txt::UNKNOWN;
    std::string text, bytes;
    for (int id : ids) {
        const int type = m.token_types[id];
        if (type == BYTE) {
            bytes += (char)std::strtol(m.pieces[id].substr(3, 2).c_str(), nullptr, 16);  // "<0xNN>"
            continue;
        }
        text += txt::valid_utf8(bytes);
        bytes.clear();
        if (type == UNKNOWN) {
            text += UNKNOWN_SURFACE;
        } else if (type != CONTROL) {
            std::string piece = m.pieces[id];
            replace_all(piece, txt::kWordStart, " ");
            text += piece;
        }
    }
    text += txt::valid_utf8(bytes);

    const std::vector<std::string> chars = characters(text), punct = characters(m.no_space_before);
    auto is_punct = [&](const std::string &c) {
        for (const auto &p : punct)
            if (c == p) return true;
        return false;
    };
    std::vector<std::string> kept;
    for (size_t i = 0; i < chars.size(); ++i)
        if (!(is_space(chars[i]) && i + 1 < chars.size() && is_punct(chars[i + 1]))) kept.push_back(chars[i]);
    size_t first = 0, last = kept.size();
    while (first < last && is_space(kept[first])) ++first;
    while (last > first && is_space(kept[last - 1])) --last;
    std::string out;
    for (size_t i = first; i < last; ++i) out += kept[i];
    return out;
}
