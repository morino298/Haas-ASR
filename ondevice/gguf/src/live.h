// Live transcription of an unbounded stream (a microphone, say), phrase by phrase,
// matching haas_asr.live (see its docstring for the methods and how a stream is split into
// phrases).
//
// A live stream has no end to wait for, so LiveSession splits it into phrases at pauses
// (PhraseSegmenter) and transcribes each phrase with one of two methods:
//   - Method::Stream: each phrase runs its own streaming session; text is final as soon
//     as it appears, and the phrase is committed with the stream's flush.
//   - Method::Draft (draft and commit): the open phrase is re-read from its start with
//     offline recognition every read_interval seconds of new audio and shown as a draft,
//     and committed with one more offline read once it ends.
//
// This file knows no model: the session takes the runner's work as callables (one
// offline read, and for Method::Stream a factory of streaming sessions).
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace live {

enum class Method { Stream, Draft };

// "stream" or "draft"; throws std::runtime_error for anything else.
Method parse_method(const std::string &name);

constexpr int kSampleRate = 16000;
constexpr double kFrameSeconds = 0.1;  // the segmenter's frame: speech or silence is decided per frame
extern const double kLoudDb;           // 20 * log10(0.012), about -38 dBFS: always speech
constexpr double kQuietDb = -70.0;     // never speech
constexpr double kDefaultReadInterval = 0.25;  // seconds of new audio between draft re-reads

// PhraseConfig defaults.
constexpr double kDefaultPauseSeconds = 1.0;
// Longest phrase by default: a stream keeps its phrase's audio; offline reads take up to
// about 30 s.
constexpr double kDefaultMaxSecondsStream = 30.0;
constexpr double kDefaultMaxSecondsDraft = 14.0;
constexpr double kDefaultCutSearchSecondsStream = 0.0;  // cut at the limit
constexpr double kDefaultCutSearchSecondsDraft = 3.0;
constexpr double kDefaultMinAudioSeconds = 0.8;
constexpr double kDefaultMinSpeechSeconds = 0.3;
constexpr double kDefaultFloorMarginDb = 6.0;
constexpr double kDefaultFloorSeconds = 10.0;

// How a live stream is split into phrases. An unset max_seconds or cut_search_seconds is
// the method's default; silence_rms, if set, is a fixed RMS of a float frame below which
// it counts as silence, in place of the noise floor.
struct PhraseConfig {
    double pause_seconds = kDefaultPauseSeconds;
    std::optional<double> max_seconds;
    std::optional<double> cut_search_seconds;
    double min_audio_seconds = kDefaultMinAudioSeconds;
    double min_speech_seconds = kDefaultMinSpeechSeconds;
    double floor_margin_db = kDefaultFloorMarginDb;
    double floor_seconds = kDefaultFloorSeconds;
    std::optional<double> silence_rms;

    // This config with the method's defaults filled in.
    PhraseConfig for_method(Method method) const;
    // Throws std::invalid_argument unless every value is finite, pause_seconds is positive,
    // max_seconds (if set) is at least one frame (0.1 s), cut_search_seconds (if set),
    // floor_margin_db, the minimums and floor_seconds are at least 0, and silence_rms (if
    // set) is positive.
    void validate() const;
};

// A phrase cut from the stream: its audio, and its start and the end of its speech (before
// the trailing pause, if it ended at one), in samples since the session started.
struct Phrase {
    std::vector<float> audio;
    int64_t start = 0;
    int64_t speech_end = 0;
};

// A committed phrase: its text, start and speech end (seconds since the session started).
struct LivePhrase {
    std::string text;
    double start_seconds = 0.0;
    double end_seconds = 0.0;
};

// Accumulates audio frames and splits them into phrases.
class PhraseSegmenter {
  public:
    // Unset limits in `config` get the defaults of Method::Draft. Throws
    // std::invalid_argument for an invalid config (PhraseConfig::validate).
    explicit PhraseSegmenter(const PhraseConfig &config = {}, int sample_rate = kSampleRate);

    // Add one frame of mono float audio at the sample rate.
    void push(const float *frame, size_t count);

    const std::vector<float> &audio() const { return audio_; }  // the open phrase so far
    int64_t start() const { return start_; }  // session sample where the open phrase starts
    int64_t received() const { return received_; }  // samples received in the session
    double start_seconds() const { return (double)start_ / sample_rate_; }
    const PhraseConfig &config() const { return config_; }

    bool readable() const;  // whether the open phrase is long enough to be worth reading
    bool has_speech() const { return speech_ > 0; }  // whether the open phrase holds any speech
    bool ended_by_pause() const;
    bool too_long() const;
    bool ended() const { return too_long() || ended_by_pause(); }

    // Close the open phrase: at a pause, all of it; when too long, up to a cut.
    Phrase take_phrase();

  private:
    bool silent(const float *frame, size_t count);
    int64_t samples(double seconds) const;
    void reset(int64_t start);
    size_t cut(const std::vector<float> &audio) const;

    PhraseConfig config_;
    int sample_rate_;
    std::vector<float> audio_;
    int64_t speech_ = 0;    // speech samples in the open phrase
    int64_t silence_ = 0;   // trailing silent samples
    int64_t received_ = 0;  // samples received in the session
    int64_t start_ = 0;
    std::deque<std::pair<double, int64_t>> levels_;  // recent (dBFS, samples) frames
    int64_t level_samples_ = 0;
};

// One phrase's streaming session, as LiveSession drives it.
class LiveStream {
  public:
    virtual ~LiveStream() = default;
    virtual void push(const float *samples, size_t count) = 0;
    virtual bool ready() const = 0;  // whether a step can decode more
    virtual bool step() = 0;         // decode the next chunk; whether any work was done
    virtual std::string flush() = 0;  // decode the rest; the phrase's text
    virtual std::string text() const = 0;  // the text so far (final)
};

// Transcribe an unbounded live stream phrase by phrase. Push audio as it arrives and call
// step() until it returns false; text() is the final transcript so far and draft() the
// provisional text after it (Method::Draft only). flush() ends the stream.
class LiveSession {
  public:
    using Read = std::function<std::string(const std::vector<float> &)>;
    using OpenStream = std::function<std::unique_ptr<LiveStream>()>;

    // `read` is one offline read; `open_stream` (Method::Stream only) starts a phrase's
    // stream. `read_interval` unset: no drafts, only commits. Method::Stream cuts phrases at
    // max_seconds, so it refuses a cut search span (the stream has already decoded the audio
    // up to the limit).
    LiveSession(Method method, Read read, OpenStream open_stream = nullptr, const PhraseConfig &phrases = {},
                std::optional<double> read_interval = kDefaultReadInterval, int sample_rate = kSampleRate);

    // Append mono float samples and split them into phrases; transcription waits for step().
    void push(const float *samples, size_t count);
    // Do the next piece of work: commit a finished phrase, or stream or re-read the open
    // one. Whether any work was done.
    bool step();
    // Transcribe everything pushed so far, short phrases with any speech included, ending
    // the session; the final text. If a transcription throws, the phrase stays to be
    // committed by the next step() or flush().
    std::string flush();

    std::string text() const;
    const std::string &draft() const { return draft_; }
    // The text of the earliest phrase not yet committed: its stream's or its draft.
    std::string open_text() const;
    const std::vector<LivePhrase> &phrases() const { return phrases_; }
    const PhraseSegmenter &segmenter() const { return segmenter_; }
    bool done() const { return done_; }

  private:
    void push_frame(const float *frame, size_t count);
    LiveStream &open(int64_t start);
    bool stream_open();
    void commit(const Phrase &phrase);

    Method method_;
    Read read_;
    OpenStream open_stream_;
    std::optional<double> read_interval_;
    int sample_rate_;
    PhraseSegmenter segmenter_;
    size_t frame_;
    std::vector<LivePhrase> phrases_;
    std::string draft_, committed_;
    bool done_ = false;
    std::vector<float> input_;   // less than a frame, not yet segmented
    std::deque<Phrase> ended_;   // cut, not yet committed
    std::unique_ptr<LiveStream> stream_;
    int64_t stream_start_ = -1;  // start of the phrase the stream is decoding
    size_t fed_ = 0;             // samples of that phrase pushed to the stream
    size_t drafted_ = 0;         // samples of the open phrase at its last draft
};

}  // namespace live
