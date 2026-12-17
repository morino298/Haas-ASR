// Unit tests for the live session's phrase segmenter (live.h), on synthetic signals.
// Mirrors the segmenter tests of tests/test_live.py.
//
// With arguments it is a helper for tests/ondevice/test_gguf_live.py, which compares it
// with ondevice.common.live on the same input (raw float32 samples on stdin):
//   test_gguf_live phrases [key=value ...]   one "start size speech_end" line per phrase
//                                            (samples), keys as PhraseConfig's fields
//   test_gguf_live session stream|draft      the session's output with stand-in
//                                            transcription (see Stream and read below)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "live.h"

namespace {

int g_failed = 0;

void check(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failed;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

constexpr int kRate = live::kSampleRate;
constexpr size_t kFrame = kRate / 10;  // 100 ms frames, as LiveSession pushes them

using Audio = std::vector<float>;

size_t n_samples(double seconds) { return (size_t)(seconds * kRate); }

// Uniform noise in [-0.3, 0.3): speech, as far as the segmenter can tell.
Audio speech(double seconds, uint32_t seed = 0) {
    uint64_t state = 0x9E3779B97F4A7C15ull ^ ((uint64_t)seed * 0xBF58476D1CE4E5B9ull + 1);
    Audio a(n_samples(seconds));
    for (float &x : a) {
        state ^= state << 13, state ^= state >> 7, state ^= state << 17;
        x = (float)(((double)(state >> 11) / 9007199254740992.0 - 0.5) * 0.6);
    }
    return a;
}

Audio silence(double seconds) { return Audio(n_samples(seconds), 0.0f); }

Audio concat(std::initializer_list<Audio> parts) {
    Audio out;
    for (const Audio &p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

// `audio` scaled to an RMS of `db` dBFS.
Audio at_db(Audio audio, double db) {
    double sum = 0.0;
    for (float x : audio) sum += (double)x * x;
    const double scale = std::pow(10.0, db / 20.0) / std::sqrt(sum / (double)audio.size());
    for (float &x : audio) x = (float)(x * scale);
    return audio;
}

void feed(live::PhraseSegmenter &seg, const Audio &audio) {
    for (size_t start = 0; start < audio.size(); start += kFrame)
        seg.push(audio.data() + start, std::min(kFrame, audio.size() - start));
}

bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

void test_leading_silence_is_dropped() {
    live::PhraseSegmenter seg;
    feed(seg, concat({silence(2.0), speech(1.0)}));
    CHECK(near(seg.start_seconds(), 2.0));
    CHECK(seg.audio().size() == (size_t)kRate);
}

void test_short_fragment_is_not_readable() {
    live::PhraseSegmenter seg;
    feed(seg, speech(0.5));
    CHECK(!seg.readable());
    feed(seg, speech(0.5, 1));
    CHECK(seg.readable());
}

void test_pause_ends_a_phrase() {
    live::PhraseSegmenter seg;
    feed(seg, speech(2.0));
    CHECK(!seg.ended_by_pause());
    feed(seg, silence(live::kDefaultPauseSeconds - live::kFrameSeconds));
    CHECK(!seg.ended_by_pause());
    feed(seg, silence(live::kFrameSeconds));
    CHECK(seg.ended_by_pause());
    const live::Phrase phrase = seg.take_phrase();
    CHECK(phrase.start == 0);
    CHECK(phrase.speech_end == 2 * kRate);
    CHECK(phrase.audio.size() == 2 * (size_t)kRate + n_samples(live::kDefaultPauseSeconds));
    CHECK(seg.audio().empty());
}

void test_trailing_silence_after_length_cut_is_dropped() {
    live::PhraseConfig config;
    config.max_seconds = 6.0, config.cut_search_seconds = 2.0, config.pause_seconds = 1.5;
    live::PhraseSegmenter seg(config);
    feed(seg, concat({speech(5.0), silence(1.2)}));
    CHECK(seg.too_long());
    const live::Phrase phrase = seg.take_phrase();
    CHECK(phrase.audio.size() <= n_samples(6.0));
    CHECK(seg.audio().empty());
}

void test_noise_followed_by_a_pause_is_dropped() {
    live::PhraseSegmenter seg;
    feed(seg, concat({speech(0.1), silence(1.0)}));
    CHECK(seg.audio().empty());
    CHECK(!seg.ended_by_pause());
}

void test_long_phrase_is_cut_at_the_quietest_point_and_nothing_is_lost() {
    live::PhraseConfig config;
    config.max_seconds = 14.0, config.cut_search_seconds = 3.0;
    live::PhraseSegmenter seg(config);
    // A 0.3 s dip (quiet, but too short to end the phrase) 2 s before the limit.
    const Audio audio = concat({speech(11.7), Audio(n_samples(0.3), 0.001f), speech(2.0, 1)});
    feed(seg, audio);
    CHECK(seg.too_long());
    const live::Phrase phrase = seg.take_phrase();
    const size_t cut = phrase.audio.size();
    CHECK(n_samples(11.7) <= cut && cut <= n_samples(12.0));
    CHECK(seg.start() == (int64_t)cut);
    CHECK(concat({phrase.audio, seg.audio()}) == audio);
}

void test_quiet_speech_counts_above_the_noise_floor() {
    // A whisper at -50 dBFS over a -75 dBFS floor: below the loud level, above the floor.
    const Audio audio =
        concat({at_db(speech(1.0, 3), -75), at_db(speech(1.5), -50), at_db(speech(1.0, 4), -75)});
    live::PhraseSegmenter seg;
    feed(seg, audio);
    CHECK(seg.ended_by_pause());
    const live::Phrase phrase = seg.take_phrase();
    CHECK(phrase.start == (int64_t)n_samples(1.0));
    CHECK(phrase.speech_end == (int64_t)n_samples(2.5));
    // A fixed level does not hear it.
    live::PhraseConfig config;
    config.silence_rms = 0.012;
    live::PhraseSegmenter fixed(config);
    feed(fixed, audio);
    CHECK(!fixed.readable() && fixed.audio().empty());
}

void test_loud_audio_is_always_speech() {
    // Anything louder than about -38 dBFS is speech, even a loud room's noise: there,
    // phrases end at max_seconds.
    const Audio room = at_db(speech(3.0, 5), -30);
    live::PhraseSegmenter seg;
    feed(seg, room);
    CHECK(!seg.ended_by_pause() && seg.audio().size() == room.size());
}

void test_the_floor_follows_the_room() {
    // After digital silence, a -50 dBFS room first sounds like speech; once the silence is
    // older than floor_seconds, the room is the floor and its noise is a pause.
    live::PhraseConfig config;
    config.floor_seconds = 2.0;
    live::PhraseSegmenter seg(config);
    feed(seg, concat({silence(1.0), at_db(speech(3.0, 7), -50)}));
    CHECK(seg.ended_by_pause());
    CHECK(seg.take_phrase().start == kRate);
}

void test_a_length_cut_without_a_search_span_takes_all_the_audio() {
    live::PhraseConfig config;
    config.max_seconds = 2.0, config.cut_search_seconds = 0.0;
    live::PhraseSegmenter seg(config);
    feed(seg, speech(2.0));
    const live::Phrase phrase = seg.take_phrase();
    CHECK(phrase.audio.size() == 2 * (size_t)kRate && seg.audio().empty());
}

void test_method_defaults() {
    const live::PhraseConfig stream = live::PhraseConfig{}.for_method(live::Method::Stream);
    const live::PhraseConfig draft = live::PhraseConfig{}.for_method(live::Method::Draft);
    CHECK(*stream.max_seconds == 30.0 && *stream.cut_search_seconds == 0.0);
    CHECK(*draft.max_seconds == 14.0 && *draft.cut_search_seconds == 3.0);
    CHECK(near(live::kLoudDb, 20.0 * std::log10(0.012)));
    // Unset limits get the draft method's defaults, whatever else is set.
    live::PhraseConfig config;
    config.max_seconds = 5.0;
    live::PhraseSegmenter seg(config);
    CHECK(*seg.config().max_seconds == 5.0 && *seg.config().cut_search_seconds == 3.0);
    // With no floor span, the floor is the newest frame's level: a quiet sound after
    // digital silence is not speech, as it would be over the silence's floor.
    live::PhraseConfig no_span;
    no_span.floor_seconds = 0.0;
    live::PhraseSegmenter flat(no_span);
    feed(flat, concat({silence(1.0), at_db(speech(1.0), -50)}));
    CHECK(flat.audio().empty());
    bool refused = false;
    try {
        live::parse_method("offline");
    } catch (const std::runtime_error &) {
        refused = true;
    }
    CHECK(refused);
}

template <class F>
bool throws_runtime(F f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

template <class F>
bool throws(F f) {
    try {
        f();
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

void test_invalid_configs_are_refused() {
    const double inf = std::numeric_limits<double>::infinity(), nan = std::nan("");
    auto refused = [](void (*change)(live::PhraseConfig &)) {
        live::PhraseConfig c;
        change(c);
        return throws([&] { live::PhraseSegmenter seg(c); });
    };
    CHECK(refused([](live::PhraseConfig &c) { c.pause_seconds = 0.0; }));
    CHECK(refused([](live::PhraseConfig &c) { c.max_seconds = 0.0; }));
    CHECK(refused([](live::PhraseConfig &c) { c.max_seconds = 0.05; }));  // under one frame
    CHECK(refused([](live::PhraseConfig &c) { c.floor_margin_db = -1.0; }));
    CHECK(refused([](live::PhraseConfig &c) { c.cut_search_seconds = -1.0; }));
    CHECK(refused([](live::PhraseConfig &c) { c.min_audio_seconds = -0.1; }));
    CHECK(refused([](live::PhraseConfig &c) { c.min_speech_seconds = -0.1; }));
    CHECK(refused([](live::PhraseConfig &c) { c.floor_seconds = -1.0; }));
    CHECK(refused([](live::PhraseConfig &c) { c.silence_rms = 0.0; }));
    live::PhraseConfig c;
    c.floor_margin_db = nan;
    CHECK(throws([&] { live::PhraseSegmenter seg(c); }));
    c = {};
    c.max_seconds = inf;
    CHECK(throws([&] { live::PhraseSegmenter seg(c); }));
    // Defaults are filled in after the check: a short limit with the draft's search is fine.
    c = {};
    c.max_seconds = 2.0;
    CHECK(!throws([&] { live::PhraseSegmenter seg(c); }));
}

std::string read_letters(const std::vector<float> &audio) { return std::string(audio.size() / 8000 + 1, 'r'); }

// A stream whose text is one letter per 0.5 s of audio, failing its first `failures` flushes.
class LetterStream : public live::LiveStream {
  public:
    explicit LetterStream(int &failures) : failures_(failures) {}
    void push(const float *, size_t count) override { size_ += count; }
    bool ready() const override { return false; }
    bool step() override { return false; }
    std::string flush() override {
        if (failures_ > 0) {
            --failures_;
            throw std::runtime_error("flush failed");
        }
        return std::string(size_ / 8000, 's') + ".";
    }
    std::string text() const override { return ""; }

  private:
    int &failures_;
    size_t size_ = 0;
};

void test_stream_refuses_a_cut_search_span() {
    int failures = 0;
    auto open = [&] { return std::make_unique<LetterStream>(failures); };
    live::PhraseConfig c;
    c.cut_search_seconds = 1.0;
    CHECK(throws([&] { live::LiveSession s(live::Method::Stream, read_letters, open, c); }));
    CHECK(!throws([&] { live::LiveSession s(live::Method::Draft, read_letters, nullptr, c); }));
    CHECK(!throws([&] { live::LiveSession s(live::Method::Stream, read_letters, open); }));
}

void test_flush_keeps_a_short_last_phrase() {
    // 0.25 s of speech: too short to read while the stream runs, read at its end.
    for (const live::Method method : {live::Method::Stream, live::Method::Draft}) {
        int failures = 0;
        live::LiveSession::OpenStream open;
        if (method == live::Method::Stream) open = [&] { return std::make_unique<LetterStream>(failures); };
        live::LiveSession session(method, read_letters, open);
        const Audio audio = concat({silence(0.5), speech(0.25)});
        session.push(audio.data(), audio.size());
        while (session.step()) {}
        CHECK(session.text().empty() && session.phrases().empty());
        CHECK(session.flush() == (method == live::Method::Stream ? "." : "r"));
        CHECK(session.phrases().size() == 1 && near(session.phrases()[0].start_seconds, 0.5));
    }
    // Silence alone gives no phrase.
    live::LiveSession session(live::Method::Draft, read_letters);
    const Audio quiet = silence(1.25);
    session.push(quiet.data(), quiet.size());
    CHECK(session.flush().empty() && session.phrases().empty());
}

void test_a_failed_commit_keeps_the_phrase() {
    const Audio audio = concat({speech(1.0), silence(1.5), speech(1.0, 1), silence(1.5)});
    // Each phrase is its speech and the pause that ends it.
    const size_t phrase = n_samples(1.0) + n_samples(live::kDefaultPauseSeconds);
    // Draft: the read of each phrase fails once.
    int reads = 0;
    auto flaky = [&](const std::vector<float> &a) -> std::string {
        if (++reads % 2) throw std::runtime_error("read failed");
        return read_letters(a);
    };
    live::LiveSession draft(live::Method::Draft, flaky, nullptr, {}, std::nullopt);
    draft.push(audio.data(), audio.size());
    for (int i = 0; i < 2; ++i) {
        bool failed = false;
        try {
            draft.step();
        } catch (const std::runtime_error &) {
            failed = true;
        }
        CHECK(failed && draft.phrases().size() == (size_t)i);
        CHECK(draft.step() && draft.phrases().size() == (size_t)i + 1);
    }
    const std::string read_text = read_letters(Audio(phrase));
    CHECK(draft.text() == read_text + read_text && !draft.step());
    // Stream: the flush fails once; the same stream is flushed again, with nothing fed twice.
    int failures = 1;
    live::LiveSession stream(live::Method::Stream, read_letters,
                             [&] { return std::make_unique<LetterStream>(failures); });
    stream.push(audio.data(), audio.size());
    CHECK(throws_runtime([&] { stream.flush(); }));
    CHECK(stream.phrases().empty());
    const std::string stream_text = std::string(phrase / 8000, 's') + ".";
    CHECK(stream.flush() == stream_text + stream_text && stream.phrases().size() == 2);
}

// -- helpers for the Python comparison ------------------------------------------------

Audio read_stdin() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    Audio audio;
    float buf[4096];
    size_t got;
    while ((got = std::fread(buf, sizeof(float), 4096, stdin)) > 0) audio.insert(audio.end(), buf, buf + got);
    return audio;
}

int print_phrases(int argc, char **argv) {
    live::PhraseConfig config;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const size_t eq = arg.find('=');
        if (eq == std::string::npos) throw std::runtime_error("expected key=value, got " + arg);
        const std::string key = arg.substr(0, eq);
        const double v = std::stod(arg.substr(eq + 1));
        if (key == "pause_seconds") config.pause_seconds = v;
        else if (key == "max_seconds") config.max_seconds = v;
        else if (key == "cut_search_seconds") config.cut_search_seconds = v;
        else if (key == "min_audio_seconds") config.min_audio_seconds = v;
        else if (key == "min_speech_seconds") config.min_speech_seconds = v;
        else if (key == "floor_margin_db") config.floor_margin_db = v;
        else if (key == "floor_seconds") config.floor_seconds = v;
        else if (key == "silence_rms") config.silence_rms = v;
        else throw std::runtime_error("unknown key " + key);
    }
    live::PhraseSegmenter seg(config.for_method(live::Method::Draft));
    const Audio audio = read_stdin();
    auto print = [](const live::Phrase &p) {
        std::printf("%lld %zu %lld\n", (long long)p.start, p.audio.size(), (long long)p.speech_end);
    };
    for (size_t start = 0; start < audio.size(); start += kFrame) {
        seg.push(audio.data() + start, std::min(kFrame, audio.size() - start));
        if (seg.ended()) print(seg.take_phrase());
    }
    while (seg.readable()) print(seg.take_phrase());
    return 0;
}

// A stand-in stream: its text is one letter per 0.5 s of audio decoded.
class Stream : public live::LiveStream {
  public:
    void push(const float *, size_t count) override { size_ += count; }
    bool ready() const override { return size_ >= decoded_ + 4000; }
    bool step() override {
        decoded_ += 2000;
        text_ = std::string(decoded_ / 8000, 's');
        return true;
    }
    std::string flush() override {
        decoded_ = size_;
        text_ = std::string(decoded_ / 8000, 's') + ".";
        return text_;
    }
    std::string text() const override { return text_; }

  private:
    size_t size_ = 0, decoded_ = 0;
    std::string text_;
};

std::string read(const std::vector<float> &audio) { return std::string(audio.size() / 8000, 'r') + "."; }

// Pushes stdin in blocks of 3000 samples, stepping after each; prints "text|open_text" after
// every step that did work, then "flush|<text>" and "phrase|text|start|end" lines.
int print_session(const std::string &method_name) {
    const live::Method method = live::parse_method(method_name);
    live::LiveSession::OpenStream open_stream;
    if (method == live::Method::Stream) open_stream = [] { return std::make_unique<Stream>(); };
    live::LiveSession session(method, read, open_stream);
    const Audio audio = read_stdin();
    for (size_t start = 0; start < audio.size(); start += 3000) {
        session.push(audio.data() + start, std::min<size_t>(3000, audio.size() - start));
        while (session.step()) std::printf("%s|%s\n", session.text().c_str(), session.open_text().c_str());
    }
    std::printf("flush|%s\n", session.flush().c_str());
    for (const auto &p : session.phrases())
        std::printf("phrase|%s|%.17g|%.17g\n", p.text.c_str(), p.start_seconds, p.end_seconds);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "phrases") == 0) return print_phrases(argc, argv);
        if (argc == 3 && std::strcmp(argv[1], "session") == 0) return print_session(argv[2]);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    if (argc != 1) {
        std::fprintf(stderr, "usage: test_gguf_live [phrases [key=value ...] | session stream|draft]\n");
        return 2;
    }

    test_leading_silence_is_dropped();
    test_short_fragment_is_not_readable();
    test_pause_ends_a_phrase();
    test_trailing_silence_after_length_cut_is_dropped();
    test_noise_followed_by_a_pause_is_dropped();
    test_long_phrase_is_cut_at_the_quietest_point_and_nothing_is_lost();
    test_quiet_speech_counts_above_the_noise_floor();
    test_loud_audio_is_always_speech();
    test_the_floor_follows_the_room();
    test_a_length_cut_without_a_search_span_takes_all_the_audio();
    test_method_defaults();
    test_invalid_configs_are_refused();
    test_stream_refuses_a_cut_search_span();
    test_flush_keeps_a_short_last_phrase();
    test_a_failed_commit_keeps_the_phrase();

    if (g_failed) {
        std::fprintf(stderr, "%d test(s) FAILED\n", g_failed);
        return 1;
    }
    std::printf("test_gguf_live: ALL PASSED\n");
    return 0;
}
