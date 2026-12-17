// The prediction network is pre-norm residual Kimi Delta Attention (flash-linear-attention
// 0.5.2's KimiDeltaAttention, one label per step) and a final LayerNorm; the joint is
// out(relu(enc_proj + pred_proj(g))). The decoding loop is NeMo's greedy_batch TDT loop
// for a batch of one (see ondevice/reference/tdt.py, which this mirrors line by line).
#include "decoder.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef HAAS_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#elif defined(HAAS_USE_CBLAS)
#include <cblas.h>
#endif

namespace {

constexpr double kUnitTolerance = 1e-3;
// For a model without a limit on labels per frame: decoding that emits this many labels at
// one frame without moving on is stopped with an error instead of running forever.
constexpr int kRunawayLabels = 1 << 16;

// y = W x (+ b), W row-major [rows][cols].
void matvec(const std::vector<float> &W, const float *x, float *y, int rows, int cols,
            const std::vector<float> *b = nullptr) {
#if defined(HAAS_USE_ACCELERATE) || defined(HAAS_USE_CBLAS)
    cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.0f, W.data(), cols, x, 1, 0.0f, y, 1);
#else
    int r = 0;
    for (; r + 3 < rows; r += 4) {
        const float *w0 = &W[(size_t)(r + 0) * cols];
        const float *w1 = &W[(size_t)(r + 1) * cols];
        const float *w2 = &W[(size_t)(r + 2) * cols];
        const float *w3 = &W[(size_t)(r + 3) * cols];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int c = 0; c < cols; ++c) {
            const float xc = x[c];
            a0 += w0[c] * xc;
            a1 += w1[c] * xc;
            a2 += w2[c] * xc;
            a3 += w3[c] * xc;
        }
        y[r + 0] = a0;
        y[r + 1] = a1;
        y[r + 2] = a2;
        y[r + 3] = a3;
    }
    for (; r < rows; ++r) {
        const float *w = &W[(size_t)r * cols];
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += w[c] * x[c];
        y[r] = acc;
    }
#endif
    if (b)
        for (int r = 0; r < rows; ++r) y[r] += (*b)[r];
}

void layer_norm(const float *x, float *y, int n, const std::vector<float> &w, const std::vector<float> &b,
                float eps) {
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    for (int i = 0; i < n; ++i) {
        const double d = x[i] - mean;
        var += d * d;
    }
    const float rstd = (float)(1.0 / std::sqrt(var / n + eps));
    const float mf = (float)mean;
    for (int i = 0; i < n; ++i) y[i] = (x[i] - mf) * rstd * w[i] + b[i];
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }  // torch's threshold

struct LayerState {
    std::vector<float> conv_q, conv_k, conv_v;  // [dim][W]: the last W inputs, oldest first
    std::vector<float> memory;                  // [heads][K][V]
};

struct PredState {
    std::vector<LayerState> layers;
};

// Preallocated scratch space reused across all tokens: zero heap allocations per token.
struct DecoderWorkspace {
    std::vector<float> x, normed, out;  // [D]
    std::vector<float> proj;            // [2*HK + HV + 2*V + H]
    std::vector<float> g, gate, o;      // [HK], [HV], [HV]
    std::vector<float> delta;           // [V]
    std::vector<float> p, hidden, logits;

    explicit DecoderWorkspace(const Hparams &hp) {
        const int H = hp.kda_heads, K = hp.kda_head_dim, V = hp.kda_head_v_dim, D = hp.pred_hidden;
        const int J = hp.joint_hidden, n_out = hp.blank_id + 1 + (int)hp.durations.size();
        x.resize(D);
        normed.resize(D);
        out.resize(D);
        proj.resize((size_t)(2 * H * K + H * V + 2 * V + H));
        g.resize((size_t)H * K);
        gate.resize((size_t)H * V);
        o.resize((size_t)H * V);
        delta.resize((size_t)V);
        p.resize((size_t)J);
        hidden.resize((size_t)J);
        logits.resize((size_t)n_out);
    }
};

PredState initial_state(const Hparams &hp) {
    PredState s;
    const size_t kd = hp.kda_heads * hp.kda_head_dim, vd = hp.kda_heads * hp.kda_head_v_dim;
    for (int i = 0; i < hp.pred_layers; ++i) {
        LayerState l;
        l.conv_q.assign(kd * hp.kda_conv, 0.0f);
        l.conv_k.assign(kd * hp.kda_conv, 0.0f);
        l.conv_v.assign(vd * hp.kda_conv, 0.0f);
        l.memory.assign((size_t)hp.kda_heads * hp.kda_head_dim * hp.kda_head_v_dim, 0.0f);
        s.layers.push_back(std::move(l));
    }
    return s;
}

// fla's ShortConvolution step: shift the cache, append x, depthwise dot, SiLU (in place on x).
void short_conv(float *x, int dim, std::vector<float> &cache, const std::vector<float> &w, int W) {
    for (int c = 0; c < dim; ++c) {
        float *row = &cache[(size_t)c * W];
        for (int j = 0; j + 1 < W; ++j) row[j] = row[j + 1];
        row[W - 1] = x[c];
        const float *wc = &w[(size_t)c * W];
        float acc = 0.0f;
        for (int j = 0; j < W; ++j) acc += row[j] * wc[j];
        x[c] = silu(acc);
    }
}

// One KimiDeltaAttention layer for one token: out = o_proj(gated_rmsnorm(q^T S)).
void kda_step(const Hparams &hp, const KDALayerWeights &L, const float *x, LayerState &st,
              DecoderWorkspace &ws, float *out) {
    const int H = hp.kda_heads, K = hp.kda_head_dim, V = hp.kda_head_v_dim, D = hp.pred_hidden;
    const int HK = H * K, HV = H * V;
    const int in_rows = 2 * HK + HV + 2 * V + H;

    matvec(L.in_proj, x, ws.proj.data(), in_rows, D);
    float *q = ws.proj.data();
    float *k = q + HK;
    float *v = k + HK;
    const float *f0 = v + HV;
    const float *g0 = f0 + V;
    const float *beta = g0 + V;

    short_conv(q, HK, st.conv_q, L.q_conv, hp.kda_conv);
    short_conv(k, HK, st.conv_k, L.k_conv, hp.kda_conv);
    short_conv(v, HV, st.conv_v, L.v_conv, hp.kda_conv);

    matvec(L.f1, f0, ws.g.data(), HK, V);
    matvec(L.g1, g0, ws.gate.data(), HV, V, &L.g1_bias);

    const float scale = 1.0f / std::sqrt((float)K);
    float *delta = ws.delta.data();
    for (int h = 0; h < H; ++h) {
        float *qh = q + h * K, *kh = k + h * K, *vh = v + h * V, *gh = &ws.g[h * K];
        float *S = &st.memory[(size_t)h * K * V];
        float qq = 0.0f, kk = 0.0f;
        for (int i = 0; i < K; ++i) {
            qq += qh[i] * qh[i];
            kk += kh[i] * kh[i];
        }
        const float qn = scale / std::sqrt(qq + hp.qk_l2norm_eps);
        const float kn = 1.0f / std::sqrt(kk + hp.qk_l2norm_eps);
        const float a = std::exp(L.a_log[h]), b = sigmoid(beta[h]);
        std::fill_n(delta, V, 0.0f);
        for (int i = 0; i < K; ++i) {
            qh[i] *= qn;
            const float ki = kh[i] * kn;
            kh[i] = ki;
            const float decay = std::exp(-a * softplus(gh[i] + L.dt_bias[h * K + i]));
            float *Si = &S[(size_t)i * V];
            for (int j = 0; j < V; ++j) {
                const float sij = Si[j] * decay;
                Si[j] = sij;
                delta[j] += ki * sij;
            }
        }
        for (int j = 0; j < V; ++j) delta[j] = (vh[j] - delta[j]) * b;
        float *oh = &ws.o[h * V];
        std::fill_n(oh, V, 0.0f);
        for (int i = 0; i < K; ++i) {
            const float ki = kh[i], qi = qh[i];
            float *Si = &S[(size_t)i * V];
            for (int j = 0; j < V; ++j) {
                const float sij = Si[j] + ki * delta[j];
                Si[j] = sij;
                oh[j] += qi * sij;
            }
        }
        // Gated RMSNorm per head.
        float ms = 0.0f;
        for (int j = 0; j < V; ++j) ms += oh[j] * oh[j];
        const float rstd = 1.0f / std::sqrt(ms / V + hp.pred_norm_eps);
        const float *gate_h = &ws.gate[h * V];
        for (int j = 0; j < V; ++j) oh[j] = oh[j] * rstd * L.o_norm[j] * sigmoid(gate_h[j]);
    }
    matvec(L.o, ws.o.data(), out, D, HV);
}

// Prediction network for one label: writes g [pred_hidden] into ws.x or ws.normed and returns pointer.
const float *predict(const Model &m, int label, const std::vector<float> &mode_vec,
                     PredState &st, DecoderWorkspace &ws) {
    const Hparams &hp = m.hp;
    const int D = hp.pred_hidden;
    const float *emb = &m.dec.embed[(size_t)label * D];
    for (int i = 0; i < D; ++i) ws.x[i] = emb[i] + mode_vec[i];
    for (int l = 0; l < hp.pred_layers; ++l) {
        const KDALayerWeights &L = m.dec.layers[l];
        layer_norm(ws.x.data(), ws.normed.data(), D, L.norm_w, L.norm_b, hp.pred_norm_eps);
        kda_step(hp, L, ws.normed.data(), st.layers[l], ws, ws.out.data());
        for (int i = 0; i < D; ++i) ws.x[i] += ws.out[i];
    }
    if (hp.pred_final_norm) {
        layer_norm(ws.x.data(), ws.normed.data(), D, m.dec.final_norm_w, m.dec.final_norm_b, hp.pred_norm_eps);
        return ws.normed.data();
    }
    return ws.x.data();
}

}  // namespace

std::vector<float> mode_vector(const Model &m, const std::string &mode) {
    const Hparams &hp = m.hp;
    std::vector<float> v(hp.pred_hidden, 0.0f);
    if (mode.empty() || mode == hp.default_mode) return v;
    const auto it = std::find(hp.mode_tags.begin(), hp.mode_tags.end(), mode);
    if (hp.default_mode.empty()) throw std::runtime_error("this model has no modes (asked for '" + mode + "')");
    if (it == hp.mode_tags.end()) {
        std::string names = hp.default_mode;
        for (const auto &t : hp.mode_tags) names += ", " + t;
        throw std::runtime_error("unknown mode '" + mode + "'; this model's modes: " + names);
    }
    const size_t row = it - hp.mode_tags.begin();
    std::copy_n(&m.dec.mode_term[row * hp.pred_hidden], hp.pred_hidden, v.begin());
    return v;
}

std::vector<float> film_from_embedding(const Model &m, const std::vector<float> &e) {
    const Hparams &hp = m.hp;
    if (!hp.speaker_dim) throw std::runtime_error("this model has no speaker conditioning");
    if ((int)e.size() != hp.speaker_dim)
        throw std::runtime_error("a voiceprint has " + std::to_string(hp.speaker_dim) + " values, got " +
                                 std::to_string(e.size()));
    // The model expects unit-length voiceprints and does not normalise them itself;
    // like the Python package, refuse others (an average of voiceprints needs normalising).
    double norm = 0.0;
    for (float v : e) norm += (double)v * v;
    norm = std::sqrt(norm);
    if (!(std::fabs(norm - 1.0) <= kUnitTolerance))  // also refuses NaN
        throw std::runtime_error("a voiceprint is unit length, got norm " + std::to_string(norm) +
                                 ": normalise it first");
    std::vector<float> film(2 * hp.d_model);
    matvec(m.film_w, e.data(), film.data(), 2 * hp.d_model, hp.speaker_dim, &m.film_b);
    return film;
}

struct TDTDecoder::Impl {
    const Model &m;
    std::vector<float> mode_vec;
    const BoostingTree *boost = nullptr;
    PredState state;
    DecoderWorkspace ws;
    int boost_state = BoostingTree::kRoot;
    int time_jump = 0;

    Impl(const Model &model, const std::vector<float> &mv, const BoostingTree *b)
        : m(model), mode_vec(mv), boost(b), state(initial_state(model.hp)), ws(model.hp) {
        advance(m.hp.blank_id);
    }

    void advance(int label) {
        const Hparams &hp = m.hp;
        const float *g = predict(m, label, mode_vec, state, ws);
        matvec(m.dec.joint_pred_w, g, ws.p.data(), hp.joint_hidden, hp.pred_hidden, &m.dec.joint_pred_b);
    }

    void joint(const float *projected, int frames, int t, int &label, int &duration,
               std::vector<std::vector<float>> *trace) {
        const Hparams &hp = m.hp;
        const int J = hp.joint_hidden, n_labels = hp.blank_id + 1;
        const int n_out = n_labels + (int)hp.durations.size();
        const float *f = projected + (size_t)std::min(t, frames - 1) * J;
        for (int i = 0; i < J; ++i) ws.hidden[i] = std::max(f[i] + ws.p[i], 0.0f);
        matvec(m.dec.joint_out_w, ws.hidden.data(), ws.logits.data(), n_out, J, &m.dec.joint_out_b);
        if (trace) trace->push_back(ws.logits);
        label = (int)(std::max_element(ws.logits.begin(), ws.logits.begin() + n_labels) - ws.logits.begin());
        if (boost && label != hp.blank_id) {
            const auto &adv = boost->advance(boost_state);
            const int V = boost->vocab_size();
            int best = 0;
            float best_score = ws.logits[0] + adv.scores[0];
            for (int v = 1; v < V; ++v) {
                const float s = ws.logits[v] + adv.scores[v];
                if (s > best_score) {
                    best_score = s;
                    best = v;
                }
            }
            label = best;
        }
        duration = hp.durations[std::max_element(ws.logits.begin() + n_labels, ws.logits.end()) -
                                ws.logits.begin() - n_labels];
        if (label == hp.blank_id && duration == 0) duration = 1;
    }

    void decode_chunk(const float *projected, int frames, std::vector<int> &labels,
                      std::vector<std::vector<float>> *trace) {
        if (frames <= 0) return;
        const Hparams &hp = m.hp;
        int last_time = -1, repeats = 0, t = time_jump;
        while (t < frames) {
            int label_time = t, label, duration;
            joint(projected, frames, t, label, duration, trace);
            t += duration;
            while (label == hp.blank_id && t < frames) {
                label_time = t;
                joint(projected, frames, t, label, duration, trace);
                t += duration;
            }
            if (label == hp.blank_id) continue;  // t ran past the end
            labels.push_back(label);
            repeats = last_time == label_time ? repeats + 1 : 1;
            last_time = label_time;
            if (repeats > kRunawayLabels)
                throw std::runtime_error("decoding does not advance: more than " +
                                         std::to_string(kRunawayLabels) + " labels at one frame");
            advance(label);
            if (boost) boost_state = boost->advance(boost_state).next[label];
            if (t < frames && hp.max_symbols > 0 && repeats >= hp.max_symbols && last_time == t) t += 1;
        }
        time_jump = t - frames;
    }
};

TDTDecoder::TDTDecoder(const Model &model, const std::vector<float> &mode_vec, const BoostingTree *boost)
    : impl_(std::make_unique<Impl>(model, mode_vec, boost)) {}

TDTDecoder::~TDTDecoder() = default;

void TDTDecoder::decode_chunk(const float *projected, int frames, std::vector<int> &out_tokens,
                              std::vector<std::vector<float>> *logits_trace) {
    impl_->decode_chunk(projected, frames, out_tokens, logits_trace);
}

std::vector<int> greedy_decode(const Model &m, const std::vector<float> &projected, int frames,
                               const std::vector<float> &mode_vec, const BoostingTree *boost,
                               std::vector<std::vector<float>> *trace) {
    TDTDecoder dec(m, mode_vec, boost);
    std::vector<int> labels;
    dec.decode_chunk(projected.data(), frames, labels, trace);
    return labels;
}
