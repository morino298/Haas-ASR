// haas-gguf: transcribe WAV files with a Haas GGUF model.
//
//   haas-gguf -m model.gguf -f audio.wav [-f more.wav ...] [--mode NAME] [--speaker emb.f32]
//             [--word "Haas=ハース" ...] [--alpha 2.0] [--chunk-seconds S]
//             [--stream | --stream-stdin] [--chunk N] [--right N]
//             [--live-stdin [--method stream|draft] [--pause S] [--max-phrase S]]
//             [--threads N] [--backend auto|cpu|metal|vulkan|cuda] [--warmup N] [--repeat N]
//             [--dump DIR] [--verbose]
//
// The transcript goes to stdout (one line per file, "file<TAB>text" when there are several);
// timings go to stderr. usage() below describes every option.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "boosting.h"
#include "decoder.h"
#include "encoder.h"
#include "live.h"
#include "mel.h"
#include "model.h"
#include "npy.h"
#include "tokenizer.h"
#include "wav.h"

namespace {

// Long-form quiet-point chunking defaults (matches haas_asr.longform).
constexpr double kDefaultChunkSeconds = 30.0;
constexpr double kSearchSeconds = 2.0;
constexpr double kQuietWindowSeconds = 0.1;

struct Options {
    std::string model, mode, speaker, backend, dump;
    std::vector<std::string> files;
    std::vector<std::string> words;
    std::optional<float> alpha;
    double chunk_seconds = kDefaultChunkSeconds;
    bool stream = false;
    bool stream_stdin = false;
    bool live_stdin = false;
    std::string method;  // --live-stdin: "stream" (default) or "draft"
    std::optional<double> pause_seconds, max_phrase_seconds;
    int stream_chunk = -1;  // -1 = model default
    int stream_right = -1;  // -1 = model default
    int threads = 0, warmup = 0, repeat = 1;
    bool timed = false;  // --warmup or --repeat given
    bool verbose = false;
};

// ggml reports every Metal pipeline it compiles; show only warnings and errors unless --verbose.
void quiet_log(ggml_log_level level, const char *text, void *) {
    static ggml_log_level last = GGML_LOG_LEVEL_NONE;
    if (level != GGML_LOG_LEVEL_CONT) last = level;
    if (last >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

void usage() {
    std::fprintf(stderr,
                 "usage: haas-gguf -m model.gguf -f audio.wav [-f more.wav ...] [options]\n"
                 "  --mode NAME          output mode (default: the model's default mode)\n"
                 "  --speaker FILE       voiceprint of the speaker to follow: unit-length raw little-endian float32\n"
                 "  --word SPEC          custom vocabulary entry (repeatable), e.g. \"Haas=ハース\"\n"
                 "  --alpha VAL          custom vocabulary boosting strength (default: auto by vocabulary size)\n"
                 "  --stream             buffered streaming transcription (for models with unified streaming)\n"
                 "  --stream-stdin       live incremental streaming over stdin (uint32 sample_count + float32 PCM frames at the model's sample rate; 0 = flush)\n"
                 "  --live-stdin         live transcription phrase by phrase over stdin (framed as --stream-stdin); prints\n"
                 "                       \"committed<TAB>draft\" after every frame\n"
                 "  --method M           --live-stdin method: stream (models with streaming) or draft (any model) (default: stream)\n"
                 "  --pause S            --live-stdin: seconds of silence that end a phrase (default: %.1f)\n"
                 "  --max-phrase S       --live-stdin: longest phrase in seconds (default: %.0f for stream, %.0f for draft)\n"
                 "  --chunk N            streaming chunk size in encoder frames: 1 or 2 (default: the model's)\n"
                 "  --right N            streaming right context in encoder frames (default: the model's)\n"
                 "  --chunk-seconds S    long-form chunk target in seconds (default: %.0f)\n"
                 "  --threads N          CPU threads (default: min(16, cores))\n"
                 "  --backend B          auto, cpu, metal, vulkan, or cuda (default: auto)\n"
                 "  --warmup N           untimed runs of the first file before timing (default 0)\n"
                 "  --repeat N           timed runs per file; the median is reported (default 1)\n"
                 "  --dump DIR           write mel, encoder, logits and tokens as .npy files (offline, single chunk)\n"
                 "  --verbose            show ggml's log\n"
                 "audio: WAV, mono, 16-bit PCM or 32-bit float, at the model's sample rate\n",
                 live::kDefaultPauseSeconds, live::kDefaultMaxSecondsStream, live::kDefaultMaxSecondsDraft,
                 kDefaultChunkSeconds);
}

int parse_int(const std::string &option, const std::string &text, int min_value) {
    size_t used = 0;
    int v = 0;
    try {
        v = std::stoi(text, &used);
    } catch (const std::exception &) {
        used = 0;
    }
    if (used == 0 || used != text.size()) throw std::runtime_error(option + " needs an integer, got '" + text + "'");
    if (v < min_value)
        throw std::runtime_error(option + " must be at least " + std::to_string(min_value) + ", got " + text);
    return v;
}

double parse_double(const std::string &option, const std::string &text, double min_value) {
    size_t used = 0;
    double v = 0.0;
    try {
        v = std::stod(text, &used);
    } catch (const std::exception &) {
        used = 0;
    }
    if (used == 0 || used != text.size() || !std::isfinite(v))
        throw std::runtime_error(option + " needs a number, got '" + text + "'");
    if (v < min_value)
        throw std::runtime_error(option + " must be at least " + std::to_string(min_value) + ", got " + text);
    return v;
}

std::string stem(const std::string &path) {
    const size_t slash = path.find_last_of("/\\");
    std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    const size_t dot = name.rfind('.');
    return dot == std::string::npos ? name : name.substr(0, dot);
}

Options parse(int argc, char **argv) {
    Options o;
    o.backend = "auto";
    o.threads = (int)std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            usage();
            std::exit(0);
        } else if (a == "-m" || a == "--model") {
            o.model = value();
        } else if (a == "-f" || a == "--file") {
            o.files.push_back(value());
        } else if (a == "--mode") {
            o.mode = value();
        } else if (a == "--speaker") {
            o.speaker = value();
        } else if (a == "--word") {
            o.words.push_back(value());
        } else if (a == "--alpha") {
            o.alpha = (float)parse_double(a, value(), 1e-6);
        } else if (a == "--stream") {
            o.stream = true;
        } else if (a == "--stream-stdin") {
            o.stream = true;
            o.stream_stdin = true;
        } else if (a == "--live-stdin") {
            o.live_stdin = true;
        } else if (a == "--method") {
            o.method = value();
            live::parse_method(o.method);
        } else if (a == "--pause") {
            o.pause_seconds = parse_double(a, value(), live::kFrameSeconds);
        } else if (a == "--max-phrase") {
            o.max_phrase_seconds = parse_double(a, value(), 1.0);
        } else if (a == "--chunk") {
            o.stream_chunk = parse_int(a, value(), 1);
        } else if (a == "--right") {
            o.stream_right = parse_int(a, value(), 0);
        } else if (a == "--chunk-seconds") {
            o.chunk_seconds = parse_double(a, value(), 5.0);
        } else if (a == "-t" || a == "--threads") {
            o.threads = parse_int(a, value(), 1);
        } else if (a == "--backend") {
            o.backend = value();
        } else if (a == "--warmup") {
            o.warmup = parse_int(a, value(), 0);
            o.timed = true;
        } else if (a == "--repeat") {
            o.repeat = parse_int(a, value(), 1);
            o.timed = true;
        } else if (a == "--dump") {
            o.dump = value();
        } else if (a == "--verbose") {
            o.verbose = true;
        } else if (!a.empty() && a[0] == '-') {
            throw std::runtime_error("unknown option " + a);
        } else {
            o.files.push_back(a);
        }
    }
    if (o.model.empty() || (!o.stream_stdin && !o.live_stdin && o.files.empty())) {
        usage();
        std::exit(2);
    }
    if (o.live_stdin) {
        if (o.stream) throw std::runtime_error("--live-stdin cannot be combined with --stream or --stream-stdin");
        if (!o.files.empty()) throw std::runtime_error("--live-stdin reads its audio from stdin; it takes no files");
        if (o.timed) throw std::runtime_error("--warmup and --repeat are for files, not --live-stdin");
        if (o.method.empty()) o.method = "stream";
        if (o.method == "draft" && (o.stream_chunk >= 0 || o.stream_right >= 0))
            throw std::runtime_error("--chunk and --right are for --method stream");
    } else if (!o.method.empty() || o.pause_seconds || o.max_phrase_seconds) {
        throw std::runtime_error("--method, --pause and --max-phrase are for --live-stdin");
    }
    if (!o.dump.empty()) {
        if (o.stream || o.live_stdin) throw std::runtime_error("--dump is only supported for offline transcription");
        if (!std::filesystem::is_directory(o.dump)) throw std::runtime_error("--dump " + o.dump + ": no such directory");
        std::set<std::string> stems;
        for (const auto &f : o.files)
            if (!stems.insert(stem(f)).second)
                throw std::runtime_error("--dump: two inputs are named " + stem(f) + "; their dumps would overwrite each other");
    }
    return o;
}

std::vector<float> read_floats(const std::string &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    const std::streamsize size = in.tellg();
    if (size <= 0 || size % 4) throw std::runtime_error(path + ": expected raw float32 values");
    std::vector<float> v(size / 4);
    in.seekg(0);
    in.read((char *)v.data(), size);
    return v;
}

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Quiet-point long-form splitting (matches haas_asr.longform.split_at_quiet_points).
size_t quietest_window(const float *data, size_t span, size_t window) {
    constexpr size_t kHop = 160;
    if (window >= kHop && window % kHop == 0 && span >= window) {
        const size_t n_frames = span / kHop;
        const size_t w_frames = window / kHop;
        if (n_frames > w_frames) {
            std::vector<double> energy(n_frames + 1, 0.0);
            for (size_t f = 0; f < n_frames; ++f) {
                float fe = 0.0f;
                const float *p = data + f * kHop;
                for (size_t k = 0; k < kHop; ++k) fe += p[k] * p[k];
                energy[f + 1] = energy[f] + (double)fe;
            }
            size_t best = 0;
            double best_e = std::numeric_limits<double>::infinity();
            for (size_t f = 0; f <= n_frames - w_frames; ++f) {
                const double e = energy[f + w_frames] - energy[f];
                if (e < best_e) {
                    best_e = e;
                    best = f;
                }
            }
            return best * kHop;
        }
    }
    std::vector<double> energy(span + 1, 0.0);
    for (size_t i = 0; i < span; ++i) {
        const double x = data[i];
        energy[i + 1] = energy[i] + x * x;
    }
    size_t best = 0;
    double best_e = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i <= span - window; ++i) {
        const double e = energy[i + window] - energy[i];
        if (e < best_e) {
            best_e = e;
            best = i;
        }
    }
    return best;
}

std::vector<std::pair<size_t, size_t>> split_at_quiet_points(const std::vector<float> &audio,
                                                             size_t chunk, size_t search,
                                                             size_t window) {
    std::vector<std::pair<size_t, size_t>> bounds;
    const size_t n = audio.size();
    size_t start = 0;
    while (n - start > chunk) {
        const size_t target = start + chunk;
        const size_t low = std::max(start + chunk / 2, target > search ? target - search : 0);
        const size_t high = (n > window) ? std::min(n - window, target + search) : low;
        size_t cut = target;
        if (high > low) {
            const size_t span = high + window - low;
            cut = low + quietest_window(audio.data() + low, span, window) + window / 2;
        }
        bounds.push_back({start, cut});
        start = cut;
    }
    if (start < n) bounds.push_back({start, n});
    return bounds;
}

struct Run {
    std::string text;
    double mel_ms = 0, encoder_ms = 0, decoder_ms = 0;
};

Run transcribe_offline_chunk(Model &model, const std::vector<float> &audio, const std::vector<float> &mode_vec,
                             const std::vector<float> &film, const Vocabulary *vocab,
                             const BoostingTree *boost, const std::string &dump_prefix) {
    Run r;
    const bool dump = !dump_prefix.empty();
    auto t0 = std::chrono::steady_clock::now();
    int mel_frames = 0;
    const std::vector<float> mel = log_mel(model, audio, mel_frames);
    r.mel_ms = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    const EncoderResult enc = run_encoder(model, mel, mel_frames, film, dump);
    r.encoder_ms = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<float>> trace;
    const std::vector<int> ids =
        greedy_decode(model, enc.projected, enc.frames, mode_vec, nullptr, dump ? &trace : nullptr);
    const std::string plain = detokenize(model, ids);
    if (vocab && boost) {
        const std::vector<int> bids = greedy_decode(model, enc.projected, enc.frames, mode_vec, boost, nullptr);
        r.text = choose_boosted(plain, detokenize(model, bids), audio.data(), audio.size(),
                                model.hp.sample_rate, *vocab);
    } else {
        r.text = plain;
    }
    r.decoder_ms = ms_since(t0);

    if (dump) {
        const size_t d = model.hp.d_model, T = enc.frames;
        write_npy(dump_prefix + "mel.npy", mel.data(), {(size_t)mel_frames, (size_t)model.hp.n_mels});
        write_npy(dump_prefix + "subsampled.npy", enc.subsampled.data(), {T, d});
        write_npy(dump_prefix + "encoded.npy", enc.encoded.data(), {T, d});
        write_npy(dump_prefix + "projected.npy", enc.projected.data(), {T, (size_t)model.hp.joint_hidden});
        std::vector<float> logits;
        for (const auto &l : trace) logits.insert(logits.end(), l.begin(), l.end());
        const size_t width = trace.empty() ? 0 : trace[0].size();
        write_npy(dump_prefix + "logits.npy", logits.data(), {trace.size(), width});
        write_npy(dump_prefix + "tokens.npy", ids.data(), {ids.size()});
    }
    return r;
}

Run transcribe_offline(Model &model, const std::vector<float> &audio, const std::vector<float> &mode_vec,
                       const std::vector<float> &film, const Vocabulary *vocab, const BoostingTree *boost,
                       double chunk_seconds, const std::string &dump_prefix) {
    if (!(chunk_seconds > 0.0 && chunk_seconds <= 300.0))
        throw std::runtime_error("--chunk-seconds must be in (0, 300]");
    const size_t sr = (size_t)model.hp.sample_rate;
    const size_t chunk = (size_t)(chunk_seconds * sr);
    if (audio.size() <= chunk)
        return transcribe_offline_chunk(model, audio, mode_vec, film, vocab, boost, dump_prefix);
    if (!dump_prefix.empty())
        throw std::runtime_error("--dump requires audio within a single chunk (increase --chunk-seconds or split first)");

    const auto ranges = split_at_quiet_points(audio, chunk, (size_t)(kSearchSeconds * sr),
                                              (size_t)(kQuietWindowSeconds * sr));
    Run total;
    for (const auto &[a, b] : ranges) {
        if ((int)(b - a) < 2 * model.hp.hop_length) continue;
        std::vector<float> slice(audio.begin() + (std::ptrdiff_t)a, audio.begin() + (std::ptrdiff_t)b);
        const Run part = transcribe_offline_chunk(model, slice, mode_vec, film, vocab, boost, "");
        total.text += part.text;
        total.mel_ms += part.mel_ms;
        total.encoder_ms += part.encoder_ms;
        total.decoder_ms += part.decoder_ms;
    }
    return total;
}

StreamingWindow resolve_stream_window(const Model &model, int chunk_opt, int right_opt) {
    const Hparams &hp = model.hp;
    if (!hp.has_streaming)
        throw std::runtime_error("this model does not support streaming");
    StreamingWindow w;
    w.left = hp.stream_left;
    w.chunk = chunk_opt > 0 ? chunk_opt : hp.stream_chunk;
    w.right = right_opt >= 0 ? right_opt : hp.stream_right;
    if (w.chunk > kMaxStreamFrames || w.right > kMaxStreamFrames)
        throw std::runtime_error("--chunk and --right must be at most " + std::to_string(kMaxStreamFrames) +
                                 " encoder frames");
    if (w.chunk != 1 && w.chunk != 2)  // the chunk sizes offered, as haas_asr.streaming.CHUNKS
        throw std::runtime_error("--chunk must be 1 or 2, got " + std::to_string(w.chunk));
    if (!hp.stream_rights.empty()) {
        const auto [lo, hi] = std::minmax_element(hp.stream_rights.begin(), hp.stream_rights.end());
        if (w.right < *lo || w.right > *hi)
            throw std::runtime_error("--right " + std::to_string(w.right) + " is outside trained range [" +
                                     std::to_string(*lo) + ", " + std::to_string(*hi) + "]");
    }
    return w;
}

// Stateful buffered streaming session matching haas_asr.streaming.StreamSession. It keeps
// only the audio it still needs (the left context onwards), and the tokens of the whole
// session, so one session is meant for one utterance or recording.
struct GgufStreamSession {
    Model &model;
    const std::vector<float> &film;
    const Vocabulary *vocab;
    StreamingWindow win;
    size_t per_frame, left_s, chunk_s, right_s;
    TDTDecoder plain_dec;
    std::unique_ptr<TDTDecoder> boost_dec;
    std::unique_ptr<StreamGuard> guard;
    std::vector<float> audio;  // the samples from position `base` on
    std::vector<int> plain_ids, boost_ids;
    // Positions in samples since the start of the session.
    size_t base = 0, received = 0, decoded = 0, heard = 0;
    bool speech = false, done = false;
    double mel_ms = 0, encoder_ms = 0, decoder_ms = 0;

    GgufStreamSession(Model &m, const std::vector<float> &mode_vec, const std::vector<float> &f,
                      const Vocabulary *v, const BoostingTree *b, StreamingWindow w)
        : model(m),
          film(f),
          vocab(v),
          win(w),
          per_frame((size_t)m.hp.hop_length * (1u << m.hp.sub_stages)),
          left_s((size_t)w.left * per_frame),
          chunk_s((size_t)w.chunk * per_frame),
          right_s((size_t)w.right * per_frame),
          plain_dec(m, mode_vec, nullptr) {
        if (v && b) {
            boost_dec = std::make_unique<TDTDecoder>(m, mode_vec, b);
            guard = std::make_unique<StreamGuard>(*v);
        }
    }

    void push(const float *samples, size_t count) {
        if (count) audio.insert(audio.end(), samples, samples + count);
        received += count;
    }

    bool ready() const { return !done && received > decoded + chunk_s + right_s; }

    bool step(bool final) {
        const Hparams &hp = model.hp;
        const size_t total = received;
        const size_t end = decoded + chunk_s + right_s;
        const bool last = end >= total;
        if (done || total <= decoded || (last && !final)) return false;

        const size_t start = decoded > left_s ? decoded - left_s : 0;
        const size_t stop = std::min(end, total);
        const int left_frames = (int)((decoded - start) / per_frame);

        if ((int)(stop - start) >= 2 * hp.hop_length) {
            std::vector<float> buf(audio.begin() + (std::ptrdiff_t)(start - base),
                                   audio.begin() + (std::ptrdiff_t)(stop - base));
            auto t0 = std::chrono::steady_clock::now();
            int mel_frames = 0;
            const std::vector<float> mel = log_mel(model, buf, mel_frames);
            mel_ms += ms_since(t0);

            StreamingWindow aligned = win;
            aligned.offset = left_frames;
            t0 = std::chrono::steady_clock::now();
            const EncoderResult enc = run_encoder(model, mel, mel_frames, film, false, &aligned);
            encoder_ms += ms_since(t0);

            const int avail = std::max(0, enc.frames - left_frames);
            const int to_decode = last ? avail : std::min(win.chunk, avail);
            t0 = std::chrono::steady_clock::now();
            if (to_decode > 0) {
                const float *chunk_proj = enc.projected.data() + (size_t)left_frames * hp.joint_hidden;
                plain_dec.decode_chunk(chunk_proj, to_decode, plain_ids);
                if (boost_dec) boost_dec->decode_chunk(chunk_proj, to_decode, boost_ids);
            }
            if (guard) {
                if (!speech && stop > heard)
                    speech = has_speech(audio.data() + (heard - base), stop - heard, hp.sample_rate);
                heard = std::max(heard, stop);
                const std::string ptxt = detokenize(model, plain_ids);
                const std::string btxt = detokenize(model, boost_ids);
                if (last) guard->finish(ptxt, btxt, speech);
                else guard->update(ptxt, btxt, speech);
            }
            decoder_ms += ms_since(t0);
        } else if (guard && last) {
            guard->finish(detokenize(model, plain_ids), detokenize(model, boost_ids), speech);
        }
        decoded = last ? total : decoded + chunk_s;
        done = last;
        // Later steps read from the left context of `decoded` on; drop what is before it.
        const size_t keep = decoded > left_s ? decoded - left_s : 0;
        if (keep > base) {
            audio.erase(audio.begin(), audio.begin() + (std::ptrdiff_t)(keep - base));
            base = keep;
        }
        return true;
    }

    std::string flush() {
        while (step(true)) {}
        done = true;
        if (guard && decoded == 0) guard->finish("", "", false);
        return text();
    }

    std::string text() const { return guard ? guard->text() : detokenize(model, plain_ids); }
};

// Buffered streaming transcription matching haas_asr.streaming.StreamSession.
Run transcribe_streaming(Model &model, const std::vector<float> &audio, const std::vector<float> &mode_vec,
                         const std::vector<float> &film, const Vocabulary *vocab, const BoostingTree *boost,
                         StreamingWindow win) {
    GgufStreamSession sess(model, mode_vec, film, vocab, boost, win);
    sess.push(audio.data(), audio.size());
    Run r;
    r.text = sess.flush();
    r.mel_ms = sess.mel_ms;
    r.encoder_ms = sess.encoder_ms;
    r.decoder_ms = sess.decoder_ms;
    return r;
}

// Reads framed audio from stdin until it ends: little-endian uint32 sample_count followed by
// sample_count float32 PCM samples (mono, at the model's sample rate), at most 60 s a frame.
// A sample_count of 0, or the end of the input between frames, ends it. Calls
// on_frame(samples, count) for every frame.
template <class OnFrame>
void read_stdin_frames(int sample_rate, OnFrame on_frame) {
    const uint32_t max_frame_samples = (uint32_t)(60 * sample_rate);
    std::vector<float> chunk;
    for (;;) {
        uint32_t count = 0;  // little-endian hosts only, as the samples
        const size_t got = std::fread(&count, 1, sizeof(count), stdin);
        if (got == 0) break;  // the input ended between frames
        if (got != sizeof(count)) throw std::runtime_error("truncated frame count on stdin");
        if (count == 0) break;
        if (count > max_frame_samples)
            throw std::runtime_error("stdin stream frame exceeds 60 s limit");
        chunk.resize(count);
        if (std::fread(chunk.data(), sizeof(float), count, stdin) != count)
            throw std::runtime_error("truncated PCM frame on stdin");
        on_frame(chunk.data(), (size_t)count);
    }
}

// Sets stdin and stdout to binary and prints READY, once the model is loaded.
void start_stdin_protocol() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::fputs("READY\n", stdout);
    std::fflush(stdout);
}

// `text` with each of `breaks` replaced by a space.
std::string one_line(std::string text, const char *breaks) {
    for (char &c : text)
        if (c != '\0' && std::strchr(breaks, c)) c = ' ';
    return text;
}

void print_line(const std::string &line) {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

void print_stats(const char *label, double seconds, const Run &r) {
    const double compute_ms = r.mel_ms + r.encoder_ms + r.decoder_ms;
    std::fprintf(stderr, "%s: audio %.2f s | mel %.1f ms | encoder %.1f ms | decoder %.1f ms | RTFx %.1f\n", label,
                 seconds, r.mel_ms, r.encoder_ms, r.decoder_ms, compute_ms > 0 ? seconds * 1000.0 / compute_ms : 0.0);
}

// Live incremental streaming over stdin (read_stdin_frames). Prints one sanitized line
// (finalized transcript so far) to stdout after every frame, and the final transcript.
void run_stream_stdin(Model &model, const std::vector<float> &mode_vec, const std::vector<float> &film,
                      const Vocabulary *vocab, const BoostingTree *boost, StreamingWindow win) {
    GgufStreamSession sess(model, mode_vec, film, vocab, boost, win);
    start_stdin_protocol();
    read_stdin_frames(model.hp.sample_rate, [&](const float *samples, size_t count) {
        sess.push(samples, count);
        while (sess.ready()) sess.step(false);
        print_line(one_line(sess.text(), "\n\r"));
    });
    print_line(one_line(sess.flush(), "\n\r"));
    Run r;
    r.mel_ms = sess.mel_ms, r.encoder_ms = sess.encoder_ms, r.decoder_ms = sess.decoder_ms;
    print_stats("stream", (double)sess.received / model.hp.sample_rate, r);
}

// One phrase's GgufStreamSession for a live session; adds its timings to `totals` when the
// phrase is done.
class LivePhraseStream : public live::LiveStream {
  public:
    LivePhraseStream(Model &model, const std::vector<float> &mode_vec, const std::vector<float> &film,
                     const Vocabulary *vocab, const BoostingTree *boost, StreamingWindow win, Run &totals)
        : sess_(model, mode_vec, film, vocab, boost, win), totals_(totals) {}
    ~LivePhraseStream() override {
        totals_.mel_ms += sess_.mel_ms;
        totals_.encoder_ms += sess_.encoder_ms;
        totals_.decoder_ms += sess_.decoder_ms;
    }
    void push(const float *samples, size_t count) override { sess_.push(samples, count); }
    bool ready() const override { return sess_.ready(); }
    bool step() override { return sess_.step(false); }
    std::string flush() override { return sess_.flush(); }
    std::string text() const override { return sess_.text(); }

  private:
    GgufStreamSession sess_;
    Run &totals_;
};

// Live transcription phrase by phrase over stdin (read_stdin_frames), as haas_asr.LiveSession.
// After every frame, prints one line: the committed text, a tab, and the current draft
// (empty for the stream method), with line breaks and tabs in the texts printed as spaces.
// Prints the final transcript last.
void run_live_stdin(Model &model, const std::vector<float> &mode_vec, const std::vector<float> &film,
                    const Vocabulary *vocab, const BoostingTree *boost, StreamingWindow win, live::Method method,
                    const live::PhraseConfig &phrases, double chunk_seconds) {
    Run totals;
    auto read = [&](const std::vector<float> &audio) -> std::string {
        // Too short for two mel frames (a tail at the end of the stream, say): no text, as
        // the streaming and long-form paths skip such pieces.
        if (audio.size() < 2 * (size_t)model.hp.hop_length) return "";
        const Run r = transcribe_offline(model, audio, mode_vec, film, vocab, boost, chunk_seconds, "");
        totals.mel_ms += r.mel_ms;
        totals.encoder_ms += r.encoder_ms;
        totals.decoder_ms += r.decoder_ms;
        return r.text;
    };
    live::LiveSession::OpenStream open_stream;
    if (method == live::Method::Stream)
        open_stream = [&]() -> std::unique_ptr<live::LiveStream> {
            return std::make_unique<LivePhraseStream>(model, mode_vec, film, vocab, boost, win, totals);
        };
    live::LiveSession session(method, read, open_stream, phrases, live::kDefaultReadInterval, model.hp.sample_rate);
    start_stdin_protocol();
    size_t received = 0;
    read_stdin_frames(model.hp.sample_rate, [&](const float *samples, size_t count) {
        session.push(samples, count);
        received += count;
        while (session.step()) {}
        print_line(one_line(session.text(), "\n\r\t") + "\t" + one_line(session.draft(), "\n\r\t"));
    });
    print_line(one_line(session.flush(), "\n\r\t"));
    print_stats("live", (double)received / model.hp.sample_rate, totals);
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const Options o = parse(argc, argv);
        if (!o.verbose) ggml_log_set(quiet_log, nullptr);
        Model model;
        load_model(model, o.model, o.backend, o.threads);
        const Hparams &hp = model.hp;

        const std::vector<float> mode_vec = mode_vector(model, o.mode);
        std::vector<float> film;
        if (!o.speaker.empty()) film = film_from_embedding(model, read_floats(o.speaker));

        std::unique_ptr<Vocabulary> vocab;
        std::unique_ptr<TextEncoder> text_enc;
        std::unique_ptr<BoostingTree> boost;
        if (!o.words.empty()) {
            vocab = std::make_unique<Vocabulary>(Vocabulary::parse(o.words, o.alpha));
            if (!vocab->empty()) {
                text_enc = std::make_unique<TextEncoder>(model);
                boost = std::make_unique<BoostingTree>(*vocab, *text_enc);
            }
        }

        StreamingWindow stream_win{};
        if (o.live_stdin) {
            const live::Method method = live::parse_method(o.method);
            if (method == live::Method::Stream) {
                if (!hp.has_streaming)
                    throw std::runtime_error("this model does not support streaming; use --method draft");
                stream_win = resolve_stream_window(model, o.stream_chunk, o.stream_right);
            }
            live::PhraseConfig phrases;
            if (o.pause_seconds) phrases.pause_seconds = *o.pause_seconds;
            phrases.max_seconds = o.max_phrase_seconds;
            run_live_stdin(model, mode_vec, film, vocab.get(), boost.get(), stream_win, method, phrases,
                           o.chunk_seconds);
            return 0;
        }
        if (o.stream) stream_win = resolve_stream_window(model, o.stream_chunk, o.stream_right);

        if (o.stream_stdin) {
            run_stream_stdin(model, mode_vec, film, vocab.get(), boost.get(), stream_win);
            return 0;
        }

        std::vector<std::vector<float>> audios;
        for (const auto &f : o.files) audios.push_back(read_wav(f, hp.sample_rate));

        auto run_one = [&](const std::vector<float> &audio, const std::string &prefix) -> Run {
            if (o.stream)
                return transcribe_streaming(model, audio, mode_vec, film, vocab.get(), boost.get(), stream_win);
            return transcribe_offline(model, audio, mode_vec, film, vocab.get(), boost.get(), o.chunk_seconds, prefix);
        };

        for (int i = 0; i < o.warmup; ++i) run_one(audios[0], "");

        double total_audio = 0, total_ms = 0;
        for (size_t i = 0; i < audios.size(); ++i) {
            const double seconds = (double)audios[i].size() / hp.sample_rate;
            std::vector<double> mel, encoder, decoder;
            Run r;
            for (int k = 0; k < o.repeat; ++k) {
                const std::string prefix = !o.dump.empty() && k == 0 ? o.dump + "/" + stem(o.files[i]) + "." : "";
                try {
                    r = run_one(audios[i], prefix);
                } catch (const std::exception &e) {
                    throw std::runtime_error(o.files[i] + ": " + e.what());
                }
                mel.push_back(r.mel_ms), encoder.push_back(r.encoder_ms), decoder.push_back(r.decoder_ms);
            }
            const double m = median(mel), e = median(encoder), d = median(decoder), total = m + e + d;
            total_audio += seconds, total_ms += total;
            if (audios.size() > 1)
                std::printf("%s\t%s\n", o.files[i].c_str(), r.text.c_str());
            else
                std::printf("%s\n", r.text.c_str());
            std::fflush(stdout);
            std::fprintf(stderr, "%s: audio %.2f s | mel %.1f ms | encoder %.1f ms | decoder %.1f ms | RTFx %.1f\n",
                         o.files[i].c_str(), seconds, m, e, d, seconds * 1000.0 / total);
        }
        if (audios.size() > 1)
            std::fprintf(stderr, "total: audio %.2f s in %.1f ms | RTFx %.1f\n", total_audio, total_ms,
                         total_audio * 1000.0 / total_ms);
        std::fprintf(stderr, "model %s (%s), backend %s, %d threads%s\n", model.name.c_str(),
                     model.weight_type.c_str(), ggml_backend_name(model.backend), o.threads,
                     o.stream ? ", streaming" : "");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
