// The GGUF model: hyperparameters, encoder weights on a ggml backend, and float copies
// of the small tensors the CPU code uses (frontend, prediction network, joint, FiLM).
#pragma once

#include <complex>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

// The largest streaming left context, chunk or right context, in encoder frames, that a
// model file may declare or an option may ask for.
constexpr int kMaxStreamFrames = 1 << 12;

struct Hparams {
    // preprocessor
    int sample_rate = 16000;
    int n_fft = 0, win_length = 0, hop_length = 0, n_mels = 0;
    float preemph = 0.0f, mag_power = 2.0f, log_guard = 0.0f, normalize_eps = 1e-5f;
    bool log_guard_clamp = false;  // "clamp" instead of "add"
    // encoder
    int n_layers = 0, d_model = 0, n_heads = 0, ff_dim = 0;
    int sub_stages = 0, conv_kernel = 0;
    bool xscaling = true;
    float layer_norm_eps = 1e-5f, pos_emb_base = 10000.0f;
    // prediction network (KDA)
    int pred_hidden = 0, pred_layers = 0, kda_heads = 0, kda_head_dim = 0, kda_head_v_dim = 0,
        kda_conv = 0;
    bool pred_final_norm = true;
    float pred_norm_eps = 1e-5f, qk_l2norm_eps = 1e-6f;
    // joint and decoding
    int joint_hidden = 0, vocab_size = 0, blank_id = 0;
    // Labels at one frame before time is forced on. 0 = no limit set by the model: decoding
    // then stops with an error after 65,536 labels at one frame (see decoder.cpp).
    int max_symbols = 0;
    std::vector<int> durations;
    // modes: empty default_mode = a model without modes
    std::string default_mode;
    std::vector<std::string> mode_tags;
    // speaker conditioning (FiLM on encoder layer 0): 0 = none
    int speaker_dim = 0;
    // unified streaming window (in encoder frames): has_streaming = false for offline-only models
    bool has_streaming = false;
    int stream_left = 0, stream_chunk = 0, stream_right = 0;
    std::vector<int> stream_chunks, stream_rights;
};

struct EncoderLayer {
    ggml_tensor *ff1_norm_w, *ff1_norm_b, *ff1_w1, *ff1_b1, *ff1_w2, *ff1_b2;
    ggml_tensor *att_norm_w, *att_norm_b, *qkv_w, *qkv_b, *out_w, *out_b,
        *pos_w, *pos_bias_u, *pos_bias_v;
    ggml_tensor *conv_norm_w, *conv_norm_b, *pw1_w, *pw1_b, *dw_w, *dw_w_cwhn, *dw_b, *dw_right_w, *pw2_w, *pw2_b;
    ggml_tensor *ff2_norm_w, *ff2_norm_b, *ff2_w1, *ff2_b1, *ff2_w2, *ff2_b2;
    ggml_tensor *out_norm_w, *out_norm_b;
};

struct SubsamplingStage {  // stage 0: conv only; later stages: depthwise + pointwise
    ggml_tensor *conv_w, *conv_b, *pw_w, *pw_b;
};

// One KDA layer and its pre-norm, as row-major float matrices [out][in].
// Input projections (q, k, v, f0, g0, b) are concatenated into `in_proj` so one GEMV
// computes all six from the normalized hidden vector.
struct KDALayerWeights {
    std::vector<float> norm_w, norm_b;
    std::vector<float> in_proj;                    // [2*key_dim + val_dim + 2*head_v_dim + heads][hidden]
    std::vector<float> q_conv, k_conv, v_conv;     // conv [dim][W]
    std::vector<float> f1, a_log, dt_bias;         // gate
    std::vector<float> g1, g1_bias, o_norm, o;     // output gate, norm, projection
};

struct DecoderWeights {
    std::vector<float> embed;  // [vocab + 1][pred_hidden]
    std::vector<KDALayerWeights> layers;
    std::vector<float> final_norm_w, final_norm_b;
    std::vector<float> joint_pred_w, joint_pred_b;  // [joint_hidden][pred_hidden]
    std::vector<float> joint_out_w, joint_out_b;    // [vocab + 1 + n_durations][joint_hidden]
    std::vector<float> mode_term;                   // [learned modes][pred_hidden]
};

struct Model {
    Hparams hp;
    std::string name, weight_type;

    // tokenizer
    std::vector<std::string> pieces;
    std::vector<float> token_scores;
    std::vector<int> token_types;
    int unk_token_id = 0;
    std::string no_space_before;  // UTF-8 characters with no whitespace before them
    // optional BPE normalizer metadata (for encoding custom vocabulary words)
    std::string tok_model_type;
    bool tok_add_dummy_prefix = true;
    bool tok_remove_extra_whitespaces = false;
    bool tok_escape_whitespaces = true;
    std::string tok_precompiled_charsmap;  // base64

    // frontend
    std::vector<float> window;  // [win_length]
    std::vector<float> fb;      // [n_mels][n_fft / 2 + 1]
    std::vector<int> fb_first, fb_last;  // non-zero bin range [first, last) per mel
    std::vector<std::complex<double>> fft_twiddle;  // [n_fft / 2]
    void *fft_setup = nullptr;  // cached vDSP FFTSetupD on Apple

    // encoder (on the backend)
    std::vector<SubsamplingStage> sub;
    ggml_tensor *sub_out_w = nullptr, *sub_out_b = nullptr;
    std::vector<EncoderLayer> layers;
    ggml_tensor *joint_enc_w = nullptr, *joint_enc_b = nullptr;
    std::vector<float> film_w, film_b;  // [2 * d_model][speaker_dim], [2 * d_model]

    // cached positional encoding for up to `pe_cached_T` frames
    int pe_cached_T = 0;
    std::vector<float> pe_cache;

    // cached allocated encoder graph (eliminates rebuild + alloc on repeated shapes, e.g. streaming)
    struct CachedGraph {
        int mel_frames = 0;
        int T = 0;
        bool has_film = false;
        bool has_stream = false;
        bool keep_subsampled = false;
        uint32_t conv_mask_bits = 0;
        ggml_context *ctx = nullptr;
        ggml_cgraph *gf = nullptr;
        ggml_tensor *mel_in = nullptr;
        ggml_tensor *pe_in = nullptr;
        ggml_tensor *gamma = nullptr;
        ggml_tensor *beta = nullptr;
        ggml_tensor *attn_mask = nullptr;
        std::vector<ggml_tensor *> conv_right_masks;
        ggml_tensor *sub = nullptr;
        ggml_tensor *encoded = nullptr;
        ggml_tensor *proj = nullptr;
        // last uploaded static inputs to skip redundant host->GPU copies
        bool pe_uploaded = false;
        std::vector<float> last_film;
        int last_s_left = -1, last_s_chunk = -1, last_s_right = -1, last_s_offset = -1;
    } graph_cache;

    DecoderWeights dec;

    gguf_context *gguf = nullptr;
    ggml_context *ctx = nullptr;      // tensor descriptors from the file
    ggml_context *enc_ctx = nullptr;  // encoder-only tensors (with fused QKV) on the backend
    ggml_backend_t backend = nullptr;
    ggml_backend_t cpu = nullptr;     // == backend when running on the CPU
    ggml_backend_t accel = nullptr;   // BLAS for F32 CPU matrix products, if built
    ggml_threadpool_t threadpool = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_backend_sched_t sched = nullptr;  // created by the encoder on first use

    Model() = default;
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;
    ~Model();
};

// Loads `path` onto "auto", "cpu", "metal", "vulkan", or "cuda" (GPU backends fall back
// to the CPU when unavailable). Throws std::runtime_error on a bad or unsupported file.
void load_model(Model &model, const std::string &path, const std::string &backend, int threads);
