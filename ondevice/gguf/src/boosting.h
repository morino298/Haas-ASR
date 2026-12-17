// Custom vocabulary boosting, guard, and SentencePiece BPE encoding for haas-gguf.
// Mirrors haas_asr.vocabulary, haas_asr.boosting, and HaasCoreML's Boosting/TextEncoder.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model.h"

struct VocabEntry {
    std::string written;
    std::vector<std::string> readings;
};

struct VocabMatch {
    size_t start;  // Unicode scalar offsets
    size_t end;
    std::string written;
};

class Vocabulary {
public:
    Vocabulary() = default;
    // std::nullopt selects default_alpha(word_count) automatically.
    Vocabulary(const std::vector<VocabEntry> &entries, std::optional<float> alpha = std::nullopt);

    static float default_alpha(size_t num_words);

    // Parse "written=reading1,reading2" CLI specs.
    static Vocabulary parse(const std::vector<std::string> &specs, std::optional<float> alpha = std::nullopt);

    bool empty() const { return entries_.empty(); }
    float alpha() const { return alpha_; }
    const std::vector<std::string> &spellings() const { return spellings_; }
    const std::vector<std::string> *readings_for(const std::string &written) const;

    std::vector<VocabMatch> find(const std::string &text) const;
    std::string format(const std::string &text) const;
    size_t unfinished(const std::string &text) const;

    struct Form {
        std::u32string chars;
        std::vector<size_t> gaps;  // sorted positions where spaces are allowed
        std::string write;
    };

private:
    std::vector<VocabEntry> entries_;
    std::unordered_map<std::string, std::vector<std::string>> readings_by_written_;
    float alpha_ = 2.0f;
    std::vector<std::string> spellings_;
    std::unordered_map<char32_t, std::vector<Form>> forms_;
};

class TextEncoder {
public:
    explicit TextEncoder(const Model &model);

    int vocab_size() const { return (int)pieces_.size(); }
    std::vector<int> encode(const std::string &text) const;
    std::vector<std::vector<int>> word_forms(const std::string &word) const;

private:
    struct CharsMap {
        std::vector<uint32_t> units;
        std::vector<uint8_t> strings;
        bool longest_match(const uint8_t *data, size_t len, size_t &matched_len,
                           std::string &replacement) const;
    };

    std::string normalize(const std::string &text) const;

    std::vector<std::string> pieces_;
    std::vector<float> scores_;
    std::unordered_map<std::string, int> normal_ids_;
    std::unordered_map<std::string, int> reserved_ids_;
    int unk_id_ = 0;
    bool add_dummy_prefix_ = true;
    bool remove_extra_whitespaces_ = false;
    bool escape_whitespaces_ = true;
    bool has_normalizer_ = false;
    CharsMap normalizer_;
};

class BoostingTree {
public:
    static constexpr int kRoot = 0;

    struct AdvanceResult {
        std::vector<float> scores;  // [vocab_size], already multiplied by alpha
        std::vector<int> next;      // [vocab_size]
    };

    BoostingTree(const Vocabulary &vocab, const TextEncoder &encoder);

    int vocab_size() const { return vocab_size_; }
    const AdvanceResult &advance(int state) const;

private:
    struct Node {
        int token = -1;
        double token_score = 0.0;
        double node_score = 0.0;
        bool is_end = false;
        int level = 0;
        int fail = 0;
        std::unordered_map<int, int> children;
        std::vector<int> order;
    };

    void build(const std::vector<std::vector<int>> &sequences);
    void fill_fail();
    float backoff_weight(int s) const;

    float alpha_ = 2.0f;
    int vocab_size_ = 0;
    std::vector<Node> nodes_;
    mutable std::unordered_map<int, AdvanceResult> cache_;
};

// Offline boosting guard: keeps boosted edits only where they make a bounded whole-word
// edit for a listed word and audio has speech, then formats written forms.
bool has_speech(const float *audio, size_t count, int sample_rate);
std::string guarded_text(const std::string &plain, const std::string &boosted, const Vocabulary &vocab);
std::string choose_boosted(const std::string &plain, const std::string &boosted,
                           const float *audio, size_t count, int sample_rate,
                           const Vocabulary &vocab);

// Streaming boosting guard: settles text monotonically as plain and boosted decodes agree.
class StreamGuard {
public:
    explicit StreamGuard(const Vocabulary &vocab) : vocab_(vocab) {}

    const std::string &update(const std::string &plain, const std::string &boosted, bool speech);
    const std::string &finish(const std::string &plain, const std::string &boosted, bool speech);
    const std::string &text() const { return text_; }

private:
    void settle(const std::u32string &plain, const std::u32string &boosted, bool speech);

    const Vocabulary &vocab_;
    std::string text_;
    size_t settled_plain_ = 0;
    size_t settled_boosted_ = 0;
};
