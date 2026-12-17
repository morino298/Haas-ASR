#include "live.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace live {

const double kLoudDb = 20.0 * std::log10(0.012);

namespace {

// The sum of `n` values as NumPy adds them (pairwise), so frame levels match
// haas_asr.live to the last bit.
double pairwise_sum(const double *a, size_t n) {
    if (n < 8) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += a[i];
        return s;
    }
    if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; ++k) r[k] = a[k];
        size_t i = 8;
        for (; i < n - n % 8; i += 8)
            for (int k = 0; k < 8; ++k) r[k] += a[i + k];
        double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) s += a[i];
        return s;
    }
    size_t half = n / 2;
    half -= half % 8;
    return pairwise_sum(a, half) + pairwise_sum(a + half, n - half);
}

double frame_rms(const float *frame, size_t count) {
    if (count == 0) return 0.0;
    std::vector<double> squares(count);
    for (size_t i = 0; i < count; ++i) squares[i] = (double)frame[i] * (double)frame[i];
    return std::sqrt(pairwise_sum(squares.data(), count) / (double)count);
}

}  // namespace

Method parse_method(const std::string &name) {
    if (name == "stream") return Method::Stream;
    if (name == "draft") return Method::Draft;
    throw std::runtime_error("method '" + name + "': one of stream, draft");
}

PhraseConfig PhraseConfig::for_method(Method method) const {
    PhraseConfig c = *this;
    const bool draft = method == Method::Draft;
    if (!c.max_seconds) c.max_seconds = draft ? kDefaultMaxSecondsDraft : kDefaultMaxSecondsStream;
    if (!c.cut_search_seconds)
        c.cut_search_seconds = draft ? kDefaultCutSearchSecondsDraft : kDefaultCutSearchSecondsStream;
    return c;
}

void PhraseConfig::validate() const {
    auto finite = [](const char *name, double v) {
        if (!std::isfinite(v)) throw std::invalid_argument(std::string(name) + " must be finite");
    };
    finite("pause_seconds", pause_seconds);
    finite("min_audio_seconds", min_audio_seconds);
    finite("min_speech_seconds", min_speech_seconds);
    finite("floor_margin_db", floor_margin_db);
    finite("floor_seconds", floor_seconds);
    if (max_seconds) finite("max_seconds", *max_seconds);
    if (floor_margin_db < 0) throw std::invalid_argument("floor_margin_db must be at least 0");
    if (cut_search_seconds) finite("cut_search_seconds", *cut_search_seconds);
    if (silence_rms) finite("silence_rms", *silence_rms);
    if (!(pause_seconds > 0)) throw std::invalid_argument("pause_seconds must be positive");
    if (max_seconds && !(*max_seconds >= kFrameSeconds))
        throw std::invalid_argument("max_seconds must be at least one frame (0.1 s)");
    if (cut_search_seconds && !(*cut_search_seconds >= 0))
        throw std::invalid_argument("cut_search_seconds must be at least 0");
    if (!(min_audio_seconds >= 0)) throw std::invalid_argument("min_audio_seconds must be at least 0");
    if (!(min_speech_seconds >= 0)) throw std::invalid_argument("min_speech_seconds must be at least 0");
    if (!(floor_seconds >= 0)) throw std::invalid_argument("floor_seconds must be at least 0");
    if (silence_rms && !(*silence_rms > 0)) throw std::invalid_argument("silence_rms must be positive");
}

// -- PhraseSegmenter ---------------------------------------------------------------

PhraseSegmenter::PhraseSegmenter(const PhraseConfig &config, int sample_rate)
    : config_(config.for_method(Method::Draft)), sample_rate_(sample_rate) {
    config_.validate();
}

void PhraseSegmenter::push(const float *frame, size_t count) {
    const bool is_silent = silent(frame, count);
    if (is_silent && speech_ == 0) {
        // Nothing said yet: drop the silence so the phrase starts at speech.
        received_ += (int64_t)count;
        return;
    }
    if (audio_.empty()) start_ = received_;
    audio_.insert(audio_.end(), frame, frame + count);
    received_ += (int64_t)count;
    if (is_silent) {
        silence_ += (int64_t)count;
        // A short noise followed by a pause is not a phrase: drop it.
        if (silence_ >= samples(config_.pause_seconds) && !readable()) reset(received_);
    } else {
        silence_ = 0;
        speech_ += (int64_t)count;
    }
}

bool PhraseSegmenter::readable() const {
    return (int64_t)audio_.size() >= samples(config_.min_audio_seconds) &&
           speech_ >= samples(config_.min_speech_seconds);
}

bool PhraseSegmenter::ended_by_pause() const {
    return readable() && silence_ >= samples(config_.pause_seconds);
}

bool PhraseSegmenter::too_long() const { return (int64_t)audio_.size() >= samples(*config_.max_seconds); }

Phrase PhraseSegmenter::take_phrase() {
    Phrase phrase;
    phrase.start = start_;
    if (!too_long()) {
        phrase.speech_end = start_ + (int64_t)audio_.size() - silence_;
        phrase.audio = std::move(audio_);
        reset(received_);
        return phrase;
    }
    std::vector<float> audio = std::move(audio_);
    const size_t at = cut(audio);
    const int64_t rest = (int64_t)(audio.size() - at), silence = silence_;
    if (rest <= silence) {
        // Only the pause after the cut is left: drop it so the next phrase starts at speech.
        reset(received_);
    } else {
        reset(phrase.start + (int64_t)at);
        audio_.assign(audio.begin() + (std::ptrdiff_t)at, audio.end());
        silence_ = std::min(silence, rest);
        speech_ = rest - silence_;
    }
    audio.resize(at);
    phrase.audio = std::move(audio);
    phrase.speech_end = phrase.start + (int64_t)at;
    return phrase;
}

bool PhraseSegmenter::silent(const float *frame, size_t count) {
    const double rms = frame_rms(frame, count);
    if (config_.silence_rms) return rms < *config_.silence_rms;
    const double level = 20.0 * std::log10(std::max(rms, 1e-10));
    levels_.emplace_back(level, (int64_t)count);
    level_samples_ += (int64_t)count;
    // The noise floor is the quietest frame of the last floor_seconds; the newest is always kept.
    const int64_t span = samples(config_.floor_seconds);
    while (levels_.size() > 1 && level_samples_ - levels_.front().second >= span) {
        level_samples_ -= levels_.front().second;
        levels_.pop_front();
    }
    double floor = levels_.front().first;
    for (const auto &l : levels_) floor = std::min(floor, l.first);
    const double threshold = std::min(std::max(floor + config_.floor_margin_db, kQuietDb), kLoudDb);
    return level < threshold;
}

int64_t PhraseSegmenter::samples(double seconds) const { return (int64_t)(seconds * sample_rate_); }

void PhraseSegmenter::reset(int64_t start) {
    audio_.clear();
    speech_ = silence_ = 0;
    start_ = start;
}

// Centre of the lowest-energy 100 ms window in cut_search_seconds before max_seconds; with
// no search span, all of the audio.
size_t PhraseSegmenter::cut(const std::vector<float> &audio) const {
    const int64_t search = samples(*config_.cut_search_seconds);
    if (search <= 0) return audio.size();
    const size_t window = (size_t)(sample_rate_ / 10);
    const size_t limit = std::min(audio.size(), (size_t)samples(*config_.max_seconds));
    const size_t first = limit > (size_t)search ? limit - (size_t)search : 0;
    const size_t span = limit - first;
    if (span <= window) return limit;
    std::vector<double> energy(span + 1, 0.0);
    for (size_t i = 0; i < span; ++i) {
        const double x = audio[first + i];
        energy[i + 1] = energy[i] + x * x;
    }
    size_t best = 0;
    double best_e = energy[window] - energy[0];
    for (size_t i = 1; i + window <= span; ++i) {
        const double e = energy[i + window] - energy[i];
        if (e < best_e) {
            best_e = e;
            best = i;
        }
    }
    return first + best + window / 2;
}

// -- LiveSession --------------------------------------------------------------------

LiveSession::LiveSession(Method method, Read read, OpenStream open_stream, const PhraseConfig &phrases,
                         std::optional<double> read_interval, int sample_rate)
    : method_(method),
      read_(std::move(read)),
      open_stream_(std::move(open_stream)),
      read_interval_(read_interval),
      sample_rate_(sample_rate),
      segmenter_(phrases.for_method(method), sample_rate),
      frame_((size_t)(kFrameSeconds * sample_rate)) {
    if (!read_) throw std::invalid_argument("a live session needs an offline read");
    if (method == Method::Stream && !open_stream_)
        throw std::invalid_argument("the stream method needs a streaming session");
    if (read_interval && !(std::isfinite(*read_interval) && *read_interval > 0))
        throw std::invalid_argument("the read interval must be positive seconds");
    if (method == Method::Stream && *segmenter_.config().cut_search_seconds > 0)
        throw std::invalid_argument(
            "method=\"stream\" cuts phrases at max_seconds: cut_search_seconds must be 0");
}

void LiveSession::push(const float *samples, size_t count) {
    if (done_) throw std::logic_error("the live session has ended");
    input_.insert(input_.end(), samples, samples + count);
    const size_t whole = input_.size() - input_.size() % frame_;
    for (size_t start = 0; start < whole; start += frame_) push_frame(input_.data() + start, frame_);
    input_.erase(input_.begin(), input_.begin() + (std::ptrdiff_t)whole);
}

void LiveSession::push_frame(const float *frame, size_t count) {
    segmenter_.push(frame, count);
    if (segmenter_.ended()) {
        ended_.push_back(segmenter_.take_phrase());
        drafted_ = 0;
    }
}

bool LiveSession::step() {
    if (!ended_.empty()) {
        // Dropped only once committed: a phrase whose transcription throws stays.
        commit(ended_.front());
        ended_.pop_front();
        return true;
    }
    if (!segmenter_.readable()) return false;
    if (method_ == Method::Stream) return stream_open();
    const std::vector<float> &audio = segmenter_.audio();
    if (!read_interval_ || (int64_t)audio.size() - (int64_t)drafted_ < (int64_t)(*read_interval_ * sample_rate_))
        return false;
    drafted_ = audio.size();
    draft_ = read_(audio);
    return true;
}

std::string LiveSession::flush() {
    if (!done_) {
        if (!input_.empty()) {
            const std::vector<float> rest = std::move(input_);
            input_.clear();
            push_frame(rest.data(), rest.size());
        }
        // A short phrase at the end (a quick "yes" before the stream stops) is kept.
        while (segmenter_.has_speech()) ended_.push_back(segmenter_.take_phrase());
        while (!ended_.empty()) {
            commit(ended_.front());
            ended_.pop_front();
        }
        done_ = true;
    }
    return text();
}

LiveStream &LiveSession::open(int64_t start) {
    if (!stream_ || stream_start_ != start) {
        stream_ = open_stream_();
        stream_start_ = start;
        fed_ = 0;
    }
    return *stream_;
}

bool LiveSession::stream_open() {
    const std::vector<float> &audio = segmenter_.audio();
    LiveStream &stream = open(segmenter_.start());
    if (audio.size() > fed_) {
        stream.push(audio.data() + fed_, audio.size() - fed_);
        fed_ = audio.size();
    }
    return stream.ready() ? stream.step() : false;
}

void LiveSession::commit(const Phrase &phrase) {
    std::string text;
    if (method_ == Method::Stream) {
        LiveStream &stream = open(phrase.start);
        if (phrase.audio.size() > fed_) {
            stream.push(phrase.audio.data() + fed_, phrase.audio.size() - fed_);
            fed_ = phrase.audio.size();
        }
        text = stream.flush();
        stream_.reset();  // only once flushed: a retry decodes the same stream
    } else {
        text = read_(phrase.audio);
        draft_.clear();
    }
    if (!text.empty()) {
        committed_ += text;
        phrases_.push_back({text, (double)phrase.start / sample_rate_, (double)phrase.speech_end / sample_rate_});
    }
}

std::string LiveSession::text() const {
    // A stream always belongs to the earliest phrase not yet committed.
    return stream_ ? committed_ + stream_->text() : committed_;
}

std::string LiveSession::open_text() const { return stream_ ? stream_->text() : draft_; }

}  // namespace live
