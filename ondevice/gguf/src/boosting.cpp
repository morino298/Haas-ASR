#include "boosting.h"

#include "text.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <queue>
#include <stdexcept>

namespace {

using txt::append_u32_char;
using txt::is_space_cp;
using txt::kWordStart;
using txt::u32_to_utf8;
using txt::utf8_char_len;
using txt::utf8_to_u32;
using txt::BYTE, txt::CONTROL, txt::NORMAL, txt::UNKNOWN;

char32_t to_lower_cp(char32_t c) {
    if (c >= 'A' && c <= 'Z') return c + 32;
    if ((c >= 0xC0 && c <= 0xD6) || (c >= 0xD8 && c <= 0xDE)) return c + 32;
    if (c >= 0xFF21 && c <= 0xFF3A) return c + 32;
    return c;
}

std::string to_lower_utf8(const std::string &s) {
    std::u32string u = utf8_to_u32(s);
    for (char32_t &c : u) c = to_lower_cp(c);
    return u32_to_utf8(u);
}

std::string strip_utf8(const std::string &s) {
    const std::u32string u = utf8_to_u32(s);
    size_t a = 0, b = u.size();
    while (a < b && is_space_cp(u[a])) ++a;
    while (b > a && is_space_cp(u[b - 1])) --b;
    return u32_to_utf8(u, a, b - a);
}

std::string katakana_utf8(const std::string &s) {
    std::u32string u = utf8_to_u32(s);
    for (char32_t &c : u)
        if (c >= 0x3041 && c <= 0x3096) c += 0x60;
    return u32_to_utf8(u);
}

char32_t fold_cp(char32_t c) {
    if (c >= 0xFF01 && c <= 0xFF5E) c -= 0xFEE0;  // full-width ASCII -> ASCII
    if (c == 0x3000) return ' ';
    return to_lower_cp(c);
}

int script_of(char32_t c) {
    const char32_t lc = to_lower_cp(c);
    if (lc >= 'a' && lc <= 'z') return 1;                             // latin
    if (c >= '0' && c <= '9') return 2;                               // digit
    if ((c >= 0x3040 && c <= 0x30FF)) return 3;                       // kana
    if ((c >= 0x3400 && c <= 0x9FFF) || c == 0x3005) return 4;        // kanji
    return 1000 + (int)c;
}

bool is_latin_cp(char32_t c) { return script_of(c) == 1; }
bool is_katakana_letter_cp(char32_t c) { return c >= 0x30A1 && c <= 0x30FA; }
bool is_katakana_cont_cp(char32_t c) { return (c >= 0x30A1 && c <= 0x30FA) || c == 0x30FC; }
bool is_katakana_base_at(const std::u32string &chars, size_t idx) {
    size_t k = idx;
    while (chars[k] == 0x30FC) {
        if (k == 0) return false;
        --k;
    }
    return is_katakana_letter_cp(chars[k]);
}
bool is_all_kana_u32(const std::u32string &u) {
    if (u.empty()) return false;
    for (char32_t c : u)
        if (c < 0x3040 || c > 0x30FF) return false;
    return true;
}
bool is_guard_punct_cp(char32_t c) {
    return c == 0x3001 || c == 0x3002 || c == 0xFF1F || c == 0xFF01 || c == '?' || c == '!' || c == ',' || c == '.';
}
bool is_ascii_digit_cp(char32_t c) { return c >= '0' && c <= '9'; }
bool has_interior_punct(const std::u32string &a, size_t i1, size_t i2) {
    if (i2 - i1 < 3) return false;
    for (size_t i = i1 + 1; i + 1 < i2; ++i) {
        const char32_t c = a[i];
        if (is_guard_punct_cp(c)) {
            if ((c == '.' || c == ',') && is_ascii_digit_cp(a[i - 1]) && is_ascii_digit_cp(a[i + 1])) continue;
            return true;
        }
    }
    return false;
}
int script_len(const std::u32string &s, size_t a, size_t b) {
    int total = 0;
    for (size_t i = a; i < b; ++i) {
        const char32_t c = s[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= 0xFF21 && c <= 0xFF3A) ||
            (c >= 0xFF41 && c <= 0xFF5A)) {
            total += 3;
        } else if ((c >= 0x3400 && c <= 0x9FFF) || c == 0x3005) {
            total += 2;
        } else {
            total += 1;
        }
    }
    return total;
}
int spoken_len_budget(const std::u32string &b, size_t j1, size_t j2, const Vocabulary &vocab,
                      const std::vector<VocabMatch> &spans) {
    int reading_budget = 0;
    for (const auto &sp : spans) {
        int best = (int)(sp.end - sp.start);
        if (const auto *rs = vocab.readings_for(sp.written)) {
            for (const auto &r : *rs) {
                const int n = (int)utf8_to_u32(r).size();
                if (n > best) best = n;
            }
        }
        reading_budget += best;
    }
    return std::max((int)(j2 - j1), std::max(reading_budget, script_len(b, j1, j2)));
}

bool has_gap(const std::vector<size_t> &gaps, size_t k) {
    return std::binary_search(gaps.begin(), gaps.end(), k);
}

Vocabulary::Form make_form(const std::string &spelling, const std::string &write) {
    Vocabulary::Form form;
    form.write = write;
    for (char32_t c : utf8_to_u32(spelling)) {
        if (is_space_cp(c)) {
            if (!form.chars.empty() && (form.gaps.empty() || form.gaps.back() != form.chars.size()))
                form.gaps.push_back(form.chars.size());
            continue;
        }
        const char32_t f = fold_cp(c);
        if (!form.chars.empty() && script_of(form.chars.back()) != script_of(f)) {
            if (form.gaps.empty() || form.gaps.back() != form.chars.size())
                form.gaps.push_back(form.chars.size());
        }
        form.chars.push_back(f);
    }
    return form;
}

int match_form(const std::u32string &text, const std::u32string &folded, size_t i,
               const Vocabulary::Form &form) {
    if (is_latin_cp(form.chars[0]) && i > 0 && is_latin_cp(folded[i - 1])) return -1;
    if (is_katakana_letter_cp(form.chars[0]) && i > 0 && is_katakana_base_at(folded, i - 1)) return -1;
    size_t j = i;
    for (size_t k = 0; k < form.chars.size(); ++k) {
        if (has_gap(form.gaps, k))
            while (j < text.size() && is_space_cp(text[j])) ++j;
        if (j >= text.size() || folded[j] != form.chars[k]) return -1;
        ++j;
    }
    if (is_latin_cp(form.chars.back()) && j < text.size() && is_latin_cp(folded[j])) return -1;
    if (is_katakana_base_at(folded, j - 1) && j < text.size() && is_katakana_cont_cp(folded[j])) return -1;
    return (int)j;
}

bool open_form(const std::u32string &text, const std::u32string &folded, size_t i,
               const Vocabulary::Form &form) {
    if (is_latin_cp(form.chars[0]) && i > 0 && is_latin_cp(folded[i - 1])) return false;
    if (is_katakana_letter_cp(form.chars[0]) && i > 0 && is_katakana_base_at(folded, i - 1)) return false;
    size_t j = i;
    for (size_t k = 0; k < form.chars.size(); ++k) {
        if (has_gap(form.gaps, k))
            while (j < text.size() && is_space_cp(text[j])) ++j;
        if (j >= text.size()) return true;
        if (folded[j] != form.chars[k]) return false;
        ++j;
    }
    return j == text.size() && (is_latin_cp(form.chars.back()) || is_katakana_base_at(folded, j - 1));
}

size_t word_run_start(const std::u32string &text, size_t pos) {
    if (pos == 0) return 0;
    std::u32string folded(text.size(), 0);
    for (size_t i = 0; i < text.size(); ++i) folded[i] = fold_cp(text[i]);
    if (is_latin_cp(folded[pos - 1]) && (pos == text.size() || is_latin_cp(folded[pos]))) {
        while (pos > 0 && is_latin_cp(folded[pos - 1])) --pos;
    } else if (is_katakana_base_at(folded, pos - 1) &&
               (pos == text.size() || is_katakana_cont_cp(folded[pos]))) {
        while (pos > 0 && is_katakana_cont_cp(folded[pos - 1]) && is_katakana_base_at(folded, pos - 1)) --pos;
    }
    return pos;
}

// --- Base64 decoder for precompiled_charsmap ---------------------------------
std::vector<uint8_t> base64_decode(const std::string &in) {
    static const int8_t kTable[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int bits = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        const int8_t d = kTable[c];
        if (d < 0) continue;
        val = (val << 6) | (uint32_t)d;
        bits += 6;
        if (bits >= 0) {
            out.push_back((uint8_t)((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

// --- Python difflib.SequenceMatcher(None, a, b, autojunk=False) --------------
struct MatchBlock {
    size_t i, j, k;
};

struct Opcode {
    enum Tag { Replace, Delete, Insert, Equal } tag;
    size_t i1, i2, j1, j2;
};

std::vector<MatchBlock> matching_blocks(const std::u32string &a, const std::u32string &b) {
    std::unordered_map<char32_t, std::vector<size_t>> b2j;
    for (size_t j = 0; j < b.size(); ++j) b2j[b[j]].push_back(j);

    auto longest_match = [&](size_t alo, size_t ahi, size_t blo, size_t bhi) -> MatchBlock {
        size_t besti = alo, bestj = blo, bestsize = 0;
        std::unordered_map<size_t, size_t> j2len;
        for (size_t i = alo; i < ahi; ++i) {
            std::unordered_map<size_t, size_t> newj2len;
            auto it = b2j.find(a[i]);
            if (it != b2j.end()) {
                for (size_t j : it->second) {
                    if (j < blo) continue;
                    if (j >= bhi) break;
                    const size_t k = (j > 0 && j2len.count(j - 1) ? j2len[j - 1] : 0) + 1;
                    newj2len[j] = k;
                    if (k > bestsize) {
                        besti = i - k + 1;
                        bestj = j - k + 1;
                        bestsize = k;
                    }
                }
            }
            j2len.swap(newj2len);
        }
        while (besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1]) {
            --besti;
            --bestj;
            ++bestsize;
        }
        while (besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] == b[bestj + bestsize]) {
            ++bestsize;
        }
        return {besti, bestj, bestsize};
    };

    struct Span { size_t alo, ahi, blo, bhi; };
    std::vector<Span> queue = {{0, a.size(), 0, b.size()}};
    std::vector<MatchBlock> blocks;
    while (!queue.empty()) {
        const Span s = queue.back();
        queue.pop_back();
        const MatchBlock m = longest_match(s.alo, s.ahi, s.blo, s.bhi);
        if (m.k == 0) continue;
        blocks.push_back(m);
        if (s.alo < m.i && s.blo < m.j) queue.push_back({s.alo, m.i, s.blo, m.j});
        if (m.i + m.k < s.ahi && m.j + m.k < s.bhi) queue.push_back({m.i + m.k, s.ahi, m.j + m.k, s.bhi});
    }
    std::sort(blocks.begin(), blocks.end(), [](const MatchBlock &x, const MatchBlock &y) {
        if (x.i != y.i) return x.i < y.i;
        if (x.j != y.j) return x.j < y.j;
        return x.k < y.k;
    });
    std::vector<MatchBlock> collapsed;
    size_t i1 = 0, j1 = 0, k1 = 0;
    for (const auto &m : blocks) {
        if (i1 + k1 == m.i && j1 + k1 == m.j) {
            k1 += m.k;
        } else {
            if (k1 > 0) collapsed.push_back({i1, j1, k1});
            i1 = m.i;
            j1 = m.j;
            k1 = m.k;
        }
    }
    if (k1 > 0) collapsed.push_back({i1, j1, k1});
    collapsed.push_back({a.size(), b.size(), 0});
    return collapsed;
}

std::vector<Opcode> get_opcodes(const std::u32string &a, const std::u32string &b) {
    std::vector<Opcode> out;
    size_t i = 0, j = 0;
    for (const auto &m : matching_blocks(a, b)) {
        if (i < m.i && j < m.j) out.push_back({Opcode::Replace, i, m.i, j, m.j});
        else if (i < m.i) out.push_back({Opcode::Delete, i, m.i, j, m.j});
        else if (j < m.j) out.push_back({Opcode::Insert, i, m.i, j, m.j});
        i = m.i + m.k;
        j = m.j + m.k;
        if (m.k > 0) out.push_back({Opcode::Equal, m.i, i, m.j, j});
    }
    return out;
}

std::string guarded_u32(const std::u32string &a, const std::u32string &b, const Vocabulary &vocab) {
    constexpr size_t kMaxWholeInsert = 2;
    constexpr int kMaxExtraBoost = 3;
    constexpr int kMaxExtraPlain = 4;
    const std::string boosted_utf8 = u32_to_utf8(b);
    const auto found = vocab.find(boosted_utf8);
    const auto ops = get_opcodes(a, b);
    struct Group {
        size_t lo, hi;
        std::vector<VocabMatch> spans;
    };
    std::vector<Group> intervals;
    for (const auto &f : found) {
        size_t lo = ops.size(), hi = 0;
        for (size_t k = 0; k < ops.size(); ++k) {
            const auto &op = ops[k];
            const bool touches =
                ((op.tag == Opcode::Replace || op.tag == Opcode::Insert) && f.start < op.j2 && f.end > op.j1) ||
                (op.tag == Opcode::Delete && f.start < op.j1 && op.j1 < f.end) ||
                (op.tag == Opcode::Delete && (op.i2 - op.i1) <= 1 && (op.j1 == f.start || op.j1 == f.end));
            if (touches) {
                if (lo == ops.size()) lo = k;
                hi = k;
            }
        }
        if (lo < ops.size()) intervals.push_back({lo, hi, {f}});
    }
    std::sort(intervals.begin(), intervals.end(), [](const Group &x, const Group &y) { return x.lo < y.lo; });
    std::vector<Group> merged;
    for (auto &item : intervals) {
        if (!merged.empty() && item.lo <= merged.back().hi) {
            merged.back().hi = std::max(merged.back().hi, item.hi);
            for (const auto &sp : item.spans) merged.back().spans.push_back(sp);
        } else {
            merged.push_back(std::move(item));
        }
    }
    std::unordered_map<size_t, size_t> by_start;
    for (size_t idx = 0; idx < merged.size(); ++idx) by_start[merged[idx].lo] = idx;

    std::u32string out;
    for (size_t k = 0; k < ops.size();) {
        auto git = by_start.find(k);
        if (git != by_start.end()) {
            const Group &g = merged[git->second];
            const size_t i1 = ops[k].i1, i2 = ops[g.hi].i2;
            const size_t j1 = ops[k].j1, j2 = ops[g.hi].j2;
            bool h_punct = false;
            for (size_t j = j1; j < j2; ++j)
                if (is_guard_punct_cp(b[j])) {
                    h_punct = true;
                    break;
                }
            const bool cross_punct = has_interior_punct(a, i1, i2) && !h_punct;
            bool covers_whole = false;
            for (const auto &sp : g.spans)
                if (sp.start >= j1 && sp.end <= j2) {
                    covers_whole = true;
                    break;
                }
            const bool pure_whole_insert = (i1 == i2) && (j2 - j1) > kMaxWholeInsert && covers_whole;
            const bool too_much_boost = ((int)(j2 - j1) - script_len(a, i1, i2)) > kMaxExtraBoost;
            const int budget = spoken_len_budget(b, j1, j2, vocab, g.spans);
            const bool too_much_plain = ((int)(i2 - i1) - budget) > kMaxExtraPlain;
            if (!cross_punct && !pure_whole_insert && !too_much_boost && !too_much_plain) {
                out.append(b, j1, j2 - j1);
            } else {
                out.append(a, i1, i2 - i1);
            }
            k = g.hi + 1;
        } else {
            const auto &op = ops[k];
            if (op.tag == Opcode::Equal) out.append(b, op.j1, op.j2 - op.j1);
            else out.append(a, op.i1, op.i2 - op.i1);
            ++k;
        }
    }
    return u32_to_utf8(out);
}

// The text to keep for one stretch of audio: the plain decode where the two agree or the
// audio has no speech, else the boosted decode's whole-word edits; written forms applied.
std::string chosen_text(const std::u32string &plain, const std::u32string &boosted, bool speech,
                        const Vocabulary &vocab) {
    const std::string chosen =
        (plain == boosted || !speech) ? u32_to_utf8(plain) : guarded_u32(plain, boosted, vocab);
    return vocab.format(chosen);
}

}  // namespace

// --- Vocabulary --------------------------------------------------------------
float Vocabulary::default_alpha(size_t num_words) {
    if (num_words <= 20) return 2.0f;
    const double t = std::log((double)num_words / 20.0) / std::log(500.0 / 20.0);
    const double raw = std::max(1.25, 2.0 - 0.75 * std::min(t, 1.0));
    return (float)(std::floor(raw * 100.0 + 0.5) / 100.0);
}

const std::vector<std::string> *Vocabulary::readings_for(const std::string &written) const {
    auto it = readings_by_written_.find(written);
    return it == readings_by_written_.end() ? nullptr : &it->second;
}

Vocabulary::Vocabulary(const std::vector<VocabEntry> &entries, std::optional<float> alpha) {
    if (alpha.has_value() && (!std::isfinite(*alpha) || *alpha <= 0.0f))
        throw std::runtime_error("alpha must be a positive number");
    std::vector<std::string> order;
    std::unordered_map<std::string, std::vector<std::string>> table;
    for (const auto &e : entries) {
        const std::string text = strip_utf8(e.written);
        if (text.empty()) throw std::runtime_error("a word's written form is empty");
        std::vector<std::string> kept;
        for (const auto &raw : e.readings) {
            const std::string r = strip_utf8(raw);
            if (!r.empty() && r != text && std::find(kept.begin(), kept.end(), r) == kept.end())
                kept.push_back(r);
        }
        if (!table.count(text)) order.push_back(text);
        table[text] = std::move(kept);
    }
    for (const auto &text : order) entries_.push_back({text, table[text]});
    readings_by_written_ = std::move(table);
    alpha_ = alpha.has_value() ? *alpha : default_alpha(entries_.size());

    // Boosted spellings: each reading, also in katakana if kana-only, then written form, lowercased.
    auto add_spelling = [&](const std::string &s) {
        const std::string ls = to_lower_utf8(s);
        if (std::find(spellings_.begin(), spellings_.end(), ls) == spellings_.end()) spellings_.push_back(ls);
    };
    for (const auto &e : entries_) {
        for (const auto &r : e.readings) {
            add_spelling(r);
            if (is_all_kana_u32(utf8_to_u32(r))) add_spelling(katakana_utf8(r));
        }
        add_spelling(e.written);
    }

    std::vector<Form> unique;
    for (const auto &e : entries_) {
        std::vector<std::string> all;
        auto add_match = [&](const std::string &s) {
            all.push_back(s);
            if (is_all_kana_u32(utf8_to_u32(s))) {
                const std::string kata = katakana_utf8(s);
                if (kata != s) all.push_back(kata);
            }
        };
        for (const auto &r : e.readings) add_match(r);
        add_match(e.written);
        for (const auto &sp : all) {
            Form form = make_form(sp, e.written);
            if (form.chars.empty()) continue;
            auto it = std::find_if(unique.begin(), unique.end(), [&](const Form &f) {
                return f.chars == form.chars && f.write == form.write;
            });
            if (it != unique.end()) *it = std::move(form);
            else unique.push_back(std::move(form));
        }
    }
    std::stable_sort(unique.begin(), unique.end(),
                     [](const Form &a, const Form &b) { return a.chars.size() > b.chars.size(); });
    for (auto &form : unique) forms_[form.chars[0]].push_back(std::move(form));
}

Vocabulary Vocabulary::parse(const std::vector<std::string> &specs, std::optional<float> alpha) {
    std::vector<std::string> order;
    std::unordered_map<std::string, std::vector<std::string>> readings;
    for (const auto &spec : specs) {
        const std::u32string u = utf8_to_u32(spec);
        size_t eq = std::u32string::npos;
        for (size_t i = 0; i < u.size(); ++i) {
            if (u[i] == U'=' || u[i] == 0xFF1D) {
                eq = i;
                break;
            }
        }
        const std::string text = strip_utf8(u32_to_utf8(u, 0, eq));
        if (!readings.count(text)) order.push_back(text);
        if (eq != std::u32string::npos) {
            size_t start = eq + 1;
            for (size_t i = start; i <= u.size(); ++i) {
                if (i == u.size() || u[i] == U',' || u[i] == 0x3001 || u[i] == 0xFF0C) {
                    readings[text].push_back(u32_to_utf8(u, start, i - start));
                    start = i + 1;
                }
            }
        }
    }
    std::vector<VocabEntry> entries;
    for (const auto &text : order) entries.push_back({text, readings[text]});
    return Vocabulary(entries, alpha);
}

std::vector<VocabMatch> Vocabulary::find(const std::string &text) const {
    const std::u32string u = utf8_to_u32(text);
    std::u32string folded(u.size(), 0);
    for (size_t i = 0; i < u.size(); ++i) folded[i] = fold_cp(u[i]);
    std::vector<VocabMatch> found;
    for (size_t i = 0; i < u.size();) {
        bool matched = false;
        auto it = forms_.find(folded[i]);
        if (it != forms_.end()) {
            for (const auto &form : it->second) {
                const int end = match_form(u, folded, i, form);
                if (end > (int)i) {
                    found.push_back({i, (size_t)end, form.write});
                    i = (size_t)end;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) ++i;
    }
    return found;
}

std::string Vocabulary::format(const std::string &text) const {
    const auto matches = find(text);
    if (matches.empty()) return text;
    const std::u32string u = utf8_to_u32(text);
    std::string out;
    size_t last = 0;
    for (const auto &m : matches) {
        out += u32_to_utf8(u, last, m.start - last);
        out += m.written;
        last = m.end;
    }
    out += u32_to_utf8(u, last);
    return out;
}

size_t Vocabulary::unfinished(const std::string &text) const {
    const std::u32string u = utf8_to_u32(text);
    std::u32string folded(u.size(), 0);
    for (size_t i = 0; i < u.size(); ++i) folded[i] = fold_cp(u[i]);
    for (size_t i = 0; i < u.size(); ++i) {
        auto it = forms_.find(folded[i]);
        if (it == forms_.end()) continue;
        for (const auto &form : it->second)
            if (open_form(u, folded, i, form)) return i;
    }
    return u.size();
}

// --- TextEncoder (SentencePiece BPE + Darts-clone CharsMap) ------------------
bool TextEncoder::CharsMap::longest_match(const uint8_t *data, size_t len, size_t &matched_len,
                                          std::string &replacement) const {
    if (units.empty()) return false;
    auto has_leaf = [](uint32_t u) { return ((u >> 8) & 1u) != 0; };
    auto value = [](uint32_t u) { return u & ((1u << 31) - 1u); };
    auto label = [](uint32_t u) { return u & ((1u << 31) | 0xFFu); };
    auto offset = [](uint32_t u) { return (u >> 10) << ((u & (1u << 9)) >> 6); };

    size_t pos = offset(units[0]);
    bool found = false;
    size_t best_len = 0, best_val = 0;
    for (size_t i = 0; i < len; ++i) {
        pos ^= (size_t)data[i];
        if (pos >= units.size()) break;
        const uint32_t u = units[pos];
        if (label(u) != (uint32_t)data[i]) break;
        pos ^= (size_t)offset(u);
        if (has_leaf(u) && pos < units.size()) {
            found = true;
            best_len = i + 1;
            best_val = value(units[pos]);
        }
    }
    if (!found || best_val >= strings.size()) return false;
    size_t end = best_val;
    while (end < strings.size() && strings[end] != 0) ++end;
    matched_len = best_len;
    replacement.assign((const char *)&strings[best_val], end - best_val);
    return true;
}

TextEncoder::TextEncoder(const Model &m)
    : pieces_(m.pieces),
      scores_(m.token_scores),
      unk_id_(m.unk_token_id),
      add_dummy_prefix_(m.tok_add_dummy_prefix),
      remove_extra_whitespaces_(m.tok_remove_extra_whitespaces),
      escape_whitespaces_(m.tok_escape_whitespaces) {
    if (m.tok_model_type != "bpe")
        throw std::runtime_error("this model's tokenizer does not support a custom vocabulary "
                                 "(it needs a BPE tokenizer with byte fallback)");
    if (scores_.size() != pieces_.size())
        throw std::runtime_error("GGUF file is missing tokenizer.ggml.scores");
    for (size_t i = 0; i < pieces_.size(); ++i) {
        const int type = m.token_types[i];
        if (type == NORMAL) normal_ids_[pieces_[i]] = (int)i;
        else if (type == UNKNOWN || type == BYTE || type == CONTROL) reserved_ids_[pieces_[i]] = (int)i;
        else throw std::runtime_error("unsupported tokenizer piece type for custom vocabulary");
    }
    if (!m.tok_precompiled_charsmap.empty()) {
        const std::vector<uint8_t> blob = base64_decode(m.tok_precompiled_charsmap);
        if (blob.size() < 4) throw std::runtime_error("malformed tokenizer normalisation table");
        const uint32_t trie_size = (uint32_t)blob[0] | ((uint32_t)blob[1] << 8) |
                                   ((uint32_t)blob[2] << 16) | ((uint32_t)blob[3] << 24);
        if (trie_size % 4 != 0 || trie_size > blob.size() - 4)
            throw std::runtime_error("malformed tokenizer normalisation table");
        normalizer_.units.resize(trie_size / 4);
        for (size_t i = 0; i < normalizer_.units.size(); ++i) {
            const size_t p = 4 + i * 4;
            normalizer_.units[i] = (uint32_t)blob[p] | ((uint32_t)blob[p + 1] << 8) |
                                   ((uint32_t)blob[p + 2] << 16) | ((uint32_t)blob[p + 3] << 24);
        }
        normalizer_.strings.assign(blob.begin() + 4 + trie_size, blob.end());
        has_normalizer_ = true;
    }
}

std::string TextEncoder::normalize(const std::string &text) const {
    const auto *data = (const uint8_t *)text.data();
    size_t pos = 0, len = text.size();
    if (remove_extra_whitespaces_)
        while (pos < len && data[pos] == 0x20) ++pos;
    if (pos >= len) return "";

    std::string out;
    const std::string space = escape_whitespaces_ ? kWordStart : " ";
    if (add_dummy_prefix_) out += space;
    bool prev_space = remove_extra_whitespaces_;
    while (pos < len) {
        size_t consumed = 0;
        std::string repl;
        if (!has_normalizer_ || !normalizer_.longest_match(data + pos, len - pos, consumed, repl)) {
            const size_t k = utf8_char_len(data + pos, len - pos);
            if (k > 0) {
                repl.assign((const char *)(data + pos), k);
                consumed = k;
            } else {
                repl = txt::kReplacement;
                consumed = 1;
            }
        }
        size_t p = 0;
        while (prev_space && p < repl.size() && repl[p] == ' ') ++p;
        if (p < repl.size()) {
            for (size_t i = p; i < repl.size(); ++i) {
                if (escape_whitespaces_ && repl[i] == ' ') out += space;
                else out.push_back(repl[i]);
            }
            prev_space = (repl.back() == ' ');
        }
        pos += consumed;
        if (!remove_extra_whitespaces_) prev_space = false;
    }
    if (remove_extra_whitespaces_) {
        while (out.size() >= space.size() &&
               out.compare(out.size() - space.size(), space.size(), space) == 0) {
            out.erase(out.size() - space.size());
        }
    }
    return out;
}

std::vector<int> TextEncoder::encode(const std::string &text) const {
    const std::string norm = normalize(text);
    const std::u32string scalars = utf8_to_u32(norm);
    if (scalars.empty()) return {};

    std::vector<std::string> syms(scalars.size());
    std::vector<int> prev(scalars.size()), next(scalars.size());
    for (size_t i = 0; i < scalars.size(); ++i) {
        append_u32_char(syms[i], scalars[i]);
        prev[i] = (int)i - 1;
        next[i] = (i + 1 < scalars.size()) ? (int)i + 1 : -1;
    }

    struct Pair {
        int left, right;
        float score;
        size_t size;
        // std::priority_queue returns largest element; reverse order so higher score, then smaller left wins.
        bool operator<(const Pair &o) const {
            return score != o.score ? score < o.score : left > o.left;
        }
    };
    std::priority_queue<Pair> agenda;
    auto add_pair = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        const std::string merged = syms[l] + syms[r];
        auto it = normal_ids_.find(merged);
        if (it != normal_ids_.end()) agenda.push({l, r, scores_[it->second], merged.size()});
    };
    for (int i = 1; i < (int)syms.size(); ++i) add_pair(i - 1, i);
    while (!agenda.empty()) {
        const Pair top = agenda.top();
        agenda.pop();
        if (syms[top.left].empty() || syms[top.right].empty() ||
            syms[top.left].size() + syms[top.right].size() != top.size)
            continue;
        syms[top.left] += syms[top.right];
        next[top.left] = next[top.right];
        if (next[top.right] >= 0) prev[next[top.right]] = top.left;
        syms[top.right].clear();
        add_pair(prev[top.left], top.left);
        add_pair(top.left, next[top.left]);
    }

    std::vector<int> out;
    for (int i = 0; i >= 0; i = next[i]) {
        const std::string &piece = syms[i];
        int id = -1;
        if (auto it = reserved_ids_.find(piece); it != reserved_ids_.end()) id = it->second;
        else if (auto it2 = normal_ids_.find(piece); it2 != normal_ids_.end()) id = it2->second;
        if (id >= 0 && id != unk_id_) {
            out.push_back(id);
        } else {
            for (unsigned char byte : piece) {
                char hex[8];
                std::snprintf(hex, sizeof(hex), "<0x%02X>", (unsigned)byte);
                auto it = reserved_ids_.find(hex);
                out.push_back(it != reserved_ids_.end() ? it->second : unk_id_);
            }
        }
    }
    return out;
}

std::vector<std::vector<int>> TextEncoder::word_forms(const std::string &word) const {
    const std::vector<int> ids = encode(word);
    if (ids.empty()) return {ids};
    const std::string &first = pieces_[ids[0]];
    if (first.size() < kWordStart.size() || first.compare(0, kWordStart.size(), kWordStart) != 0)
        return {ids};
    const std::string rest = first.substr(kWordStart.size());
    auto lookup = [&](const std::string &p) -> int {
        if (auto it = reserved_ids_.find(p); it != reserved_ids_.end()) return it->second;
        if (auto it = normal_ids_.find(p); it != normal_ids_.end()) return it->second;
        return -1;
    };
    std::vector<int> inside;
    if (!rest.empty()) {
        const int one = lookup(rest);
        if (one >= 0) {
            inside.push_back(one);
        } else {
            const std::u32string ru = utf8_to_u32(rest);
            for (char32_t c : ru) {
                std::string s;
                append_u32_char(s, c);
                const int cid = lookup(s);
                if (cid < 0) return {ids};
                inside.push_back(cid);
            }
        }
    }
    inside.insert(inside.end(), ids.begin() + 1, ids.end());
    if (inside.empty()) return {ids};
    return {inside, ids};
}

// --- BoostingTree (NeMo ContextGraph) ----------------------------------------
BoostingTree::BoostingTree(const Vocabulary &vocab, const TextEncoder &encoder)
    : alpha_(vocab.alpha()), vocab_size_(encoder.vocab_size()) {
    nodes_.push_back(Node{});  // root
    std::vector<std::vector<int>> seqs;
    for (const auto &sp : vocab.spellings()) {
        auto forms = encoder.word_forms(sp);
        for (auto &f : forms) seqs.push_back(std::move(f));
    }
    build(seqs);
    fill_fail();
}

void BoostingTree::build(const std::vector<std::vector<int>> &sequences) {
    constexpr double kContextScore = 1.0;
    constexpr double kDepthScaling = 0.5;
    for (const auto &tokens : sequences) {
        int node = kRoot;
        for (size_t i = 0; i < tokens.size(); ++i) {
            const int tok = tokens[i];
            const bool is_last = (i + 1 == tokens.size());
            auto it = nodes_[node].children.find(tok);
            if (it != nodes_[node].children.end()) {
                const int child = it->second;
                const double ts = std::max(kContextScore, nodes_[child].token_score);
                nodes_[child].token_score = ts;
                nodes_[child].node_score = nodes_[node].node_score + ts;
                nodes_[child].is_end = is_last || nodes_[child].is_end;
                node = child;
            } else {
                const double ts = i > 0 ? kContextScore * kDepthScaling + std::log((double)(i + 1)) : kContextScore;
                Node n;
                n.token = tok;
                n.token_score = ts;
                n.node_score = nodes_[node].node_score + ts;
                n.is_end = is_last;
                n.level = (int)i + 1;
                const int child = (int)nodes_.size();
                nodes_.push_back(std::move(n));
                nodes_[node].children[tok] = child;
                nodes_[node].order.push_back(tok);
                node = child;
            }
        }
    }
}

void BoostingTree::fill_fail() {
    std::vector<int> q;
    for (int tok : nodes_[kRoot].order) {
        const int child = nodes_[kRoot].children[tok];
        nodes_[child].fail = kRoot;
        q.push_back(child);
    }
    for (size_t head = 0; head < q.size(); ++head) {
        const int cur = q[head];
        for (int tok : nodes_[cur].order) {
            const int child = nodes_[cur].children[tok];
            int fail = nodes_[cur].fail;
            if (auto it = nodes_[fail].children.find(tok); it != nodes_[fail].children.end()) {
                fail = it->second;
            } else {
                fail = nodes_[fail].fail;
                while (nodes_[fail].children.find(tok) == nodes_[fail].children.end()) {
                    fail = nodes_[fail].fail;
                    if (nodes_[fail].token == -1) break;
                }
                if (auto it2 = nodes_[fail].children.find(tok); it2 != nodes_[fail].children.end())
                    fail = it2->second;
            }
            nodes_[child].fail = fail;
            q.push_back(child);
        }
    }
}

float BoostingTree::backoff_weight(int s) const {
    return nodes_[s].is_end ? 0.0f : (float)(nodes_[nodes_[s].fail].node_score - nodes_[s].node_score);
}

const BoostingTree::AdvanceResult &BoostingTree::advance(int state) const {
    auto it = cache_.find(state);
    if (it != cache_.end()) return it->second;
    AdvanceResult res;
    res.scores.assign((size_t)vocab_size_, 0.0f);
    res.next.assign((size_t)vocab_size_, -1);
    float backoff = 0.0f;
    int s = state;
    while (s != kRoot) {
        for (int tok : nodes_[s].order) {
            if (res.next[tok] < 0) {
                const int child = nodes_[s].children.at(tok);
                res.scores[tok] = backoff + (float)nodes_[child].token_score;
                res.next[tok] = child;
            }
        }
        backoff += backoff_weight(s);
        s = nodes_[s].fail;
    }
    for (int tok = 0; tok < vocab_size_; ++tok) {
        if (res.next[tok] < 0) {
            auto rit = nodes_[kRoot].children.find(tok);
            if (rit != nodes_[kRoot].children.end()) {
                res.scores[tok] = backoff + (float)nodes_[rit->second].token_score;
                res.next[tok] = rit->second;
            } else {
                res.scores[tok] = backoff;
                res.next[tok] = kRoot;
            }
        }
    }
    for (float &v : res.scores) v *= alpha_;
    return cache_.emplace(state, std::move(res)).first->second;
}

// --- Guard + StreamGuard -----------------------------------------------------
bool has_speech(const float *audio, size_t count, int sample_rate) {
    constexpr float kSpeechRMS = 0.012f;
    const size_t frame = (size_t)(0.03 * sample_rate);
    if (count == 0 || frame == 0) return false;
    for (size_t start = 0; start < count; start += frame) {
        const size_t end = std::min(start + frame, count);
        float sum = 0.0f;
        for (size_t i = start; i < end; ++i) sum += audio[i] * audio[i];
        if (std::sqrt(sum / (float)frame) >= kSpeechRMS) return true;
    }
    return false;
}

std::string guarded_text(const std::string &plain, const std::string &boosted, const Vocabulary &vocab) {
    return guarded_u32(utf8_to_u32(plain), utf8_to_u32(boosted), vocab);
}

std::string choose_boosted(const std::string &plain, const std::string &boosted,
                           const float *audio, size_t count, int sample_rate,
                           const Vocabulary &vocab) {
    if (boosted == plain) return vocab.format(plain);  // no need to look at the audio
    return chosen_text(utf8_to_u32(plain), utf8_to_u32(boosted), has_speech(audio, count, sample_rate), vocab);
}

void StreamGuard::settle(const std::u32string &plain, const std::u32string &boosted, bool speech) {
    text_ += chosen_text(plain, boosted, speech, vocab_);
}

const std::string &StreamGuard::update(const std::string &plain, const std::string &boosted, bool speech) {
    constexpr size_t kAgreed = 3;
    const std::u32string pu = utf8_to_u32(plain), bu = utf8_to_u32(boosted);
    const std::u32string rp = settled_plain_ < pu.size() ? pu.substr(settled_plain_) : std::u32string();
    const std::u32string rb = settled_boosted_ < bu.size() ? bu.substr(settled_boosted_) : std::u32string();
    const std::string rps = u32_to_utf8(rp), rbs = u32_to_utf8(rb);

    auto open_from = [&](const std::u32string &u, const std::string &s) -> size_t {
        size_t limit = vocab_.unfinished(s);
        const size_t half = u.find(0xFFFD);
        if (half != std::u32string::npos && half < limit) limit = half;
        return limit;
    };
    const size_t limits[2] = {open_from(rp, rps), open_from(rb, rbs)};
    const auto spans0 = vocab_.find(rps), spans1 = vocab_.find(rbs);
    const std::u32string *texts[2] = {&rp, &rb};
    const std::vector<VocabMatch> *spans[2] = {&spans0, &spans1};

    auto before = [&](size_t pos, int side) -> size_t {
        pos = std::min(pos, limits[side]);
        while (true) {
            size_t moved = word_run_start(*texts[side], pos);
            for (const auto &sp : *spans[side]) {
                if (sp.start < moved && moved < sp.end) {
                    moved = sp.start;
                    break;
                }
            }
            if (moved == pos) return pos;
            pos = moved;
        }
    };

    const auto blocks = matching_blocks(rp, rb);
    for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) {
        if ((it->i > 0 || it->j > 0) && it->k < kAgreed) continue;
        size_t end = it->j + it->k;
        while (true) {
            const size_t b1 = before(end, 1);
            if (b1 < it->j) {
                end = it->j;
                break;
            }
            const size_t b0 = before(it->i + (b1 - it->j), 0);
            if (b0 < it->i) {
                end = it->j;
                break;
            }
            const size_t moved = (b0 - it->i) + it->j;
            if (moved == end) break;
            end = moved;
        }
        if (end > it->j) {
            const size_t cut_p = it->i + (end - it->j);
            const size_t cut_b = end;
            settle(rp.substr(0, cut_p), rb.substr(0, cut_b), speech);
            settled_plain_ += cut_p;
            settled_boosted_ += cut_b;
            break;
        }
    }
    return text_;
}

const std::string &StreamGuard::finish(const std::string &plain, const std::string &boosted, bool speech) {
    const std::u32string pu = utf8_to_u32(plain), bu = utf8_to_u32(boosted);
    const std::u32string rp = settled_plain_ < pu.size() ? pu.substr(settled_plain_) : std::u32string();
    const std::u32string rb = settled_boosted_ < bu.size() ? bu.substr(settled_boosted_) : std::u32string();
    settle(rp, rb, speech);
    settled_plain_ = pu.size();
    settled_boosted_ = bu.size();
    return text_;
}
