#include "model.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "text.h"

#ifdef HAAS_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;

// Upper bounds on what a file may declare, far above any real model. With them every size
// computed from the metadata fits an int and a size_t, so a malformed file is refused
// instead of indexing out of bounds.
constexpr int64_t kMaxDim = 1 << 16;         // one dimension of a tensor, or a count
constexpr int64_t kMaxLarge = 1 << 20;       // the vocabulary size and the sample rate
constexpr int64_t kMaxProduct = 1 << 28;     // a product of two dimensions kept as an int
constexpr int kMaxDuration = 1 << 10;        // a TDT duration, in encoder frames
constexpr int64_t kMaxLayers = 256;          // encoder layers: the graph grows with them
constexpr int64_t kMaxChannels = 1 << 14;    // subsampling channels
constexpr int64_t kMaxWindow = kMaxStreamFrames;

[[noreturn]] void fail(const std::string &msg) { throw std::runtime_error(msg); }

int64_t find_key(const gguf_context *g, const std::string &key, bool required) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0 && required) fail("missing metadata key " + key);
    return id;
}

// Integer-valued keys are written as int32 or uint32; accept any integer type.
int64_t get_int(const gguf_context *g, const std::string &key, int64_t fallback = 0,
                bool required = true) {
    const int64_t id = find_key(g, key, required);
    if (id < 0) return fallback;
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_INT32: return gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT64: return gguf_get_val_i64(g, id);
        case GGUF_TYPE_UINT64: return (int64_t)gguf_get_val_u64(g, id);
        default: fail("metadata key " + key + " is not an integer");
    }
}

float get_float(const gguf_context *g, const std::string &key, float fallback = 0.0f,
                bool required = true) {
    const int64_t id = find_key(g, key, required);
    if (id < 0) return fallback;
    if (gguf_get_kv_type(g, id) == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(g, id);
    return (float)get_int(g, key);
}

bool get_bool(const gguf_context *g, const std::string &key, bool fallback = false,
              bool required = true) {
    const int64_t id = find_key(g, key, required);
    if (id < 0) return fallback;
    if (gguf_get_kv_type(g, id) != GGUF_TYPE_BOOL) fail("metadata key " + key + " is not a bool");
    return gguf_get_val_bool(g, id);
}

std::string get_str(const gguf_context *g, const std::string &key, const std::string &fallback = "",
                    bool required = true) {
    const int64_t id = find_key(g, key, required);
    if (id < 0) return fallback;
    if (gguf_get_kv_type(g, id) != GGUF_TYPE_STRING) fail("metadata key " + key + " is not a string");
    return gguf_get_val_str(g, id);
}

// A size or count: refuse zero, negative or out-of-range values, which would index out of
// bounds later.
int get_positive(const gguf_context *g, const std::string &key, int64_t max = kMaxDim) {
    const int64_t v = get_int(g, key);
    if (v <= 0 || v > max)
        fail("metadata key " + key + " must be an integer from 1 to " + std::to_string(max) + ", got " +
             std::to_string(v));
    return (int)v;
}

// An offset or count that may be zero.
int get_non_negative(const gguf_context *g, const std::string &key, int64_t max = kMaxDim) {
    const int64_t v = get_int(g, key);
    if (v < 0 || v > max)
        fail("metadata key " + key + " must be an integer from 0 to " + std::to_string(max) + ", got " +
             std::to_string(v));
    return (int)v;
}

// a * b as an int, for two bounded dimensions; refuses a product too large to size anything.
int product(int64_t a, int64_t b, const std::string &what) {
    const int64_t v = a * b;  // both are at most kMaxLarge, so this cannot overflow
    if (v <= 0 || v > kMaxProduct) fail(what + " is out of range (" + std::to_string(v) + ")");
    return (int)v;
}

std::vector<int> get_int_array(const gguf_context *g, const std::string &key, bool required = true) {
    const int64_t id = find_key(g, key, required);
    std::vector<int> out;
    if (id < 0) return out;
    if (gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, id) != GGUF_TYPE_INT32)
        fail("metadata key " + key + " is not an int32 array");
    const int32_t *data = (const int32_t *)gguf_get_arr_data(g, id);
    out.assign(data, data + gguf_get_arr_n(g, id));
    return out;
}

std::vector<float> get_float_array(const gguf_context *g, const std::string &key, bool required = true) {
    const int64_t id = find_key(g, key, required);
    std::vector<float> out;
    if (id < 0) return out;
    if (gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, id) != GGUF_TYPE_FLOAT32)
        fail("metadata key " + key + " is not a float32 array");
    const float *data = (const float *)gguf_get_arr_data(g, id);
    out.assign(data, data + gguf_get_arr_n(g, id));
    return out;
}

std::vector<std::string> get_str_array(const gguf_context *g, const std::string &key,
                                       bool required = true) {
    const int64_t id = find_key(g, key, required);
    std::vector<std::string> out;
    if (id < 0) return out;
    if (gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, id) != GGUF_TYPE_STRING)
        fail("metadata key " + key + " is not a string array");
    for (size_t i = 0; i < gguf_get_arr_n(g, id); ++i) out.push_back(gguf_get_arr_str(g, id, i));
    return out;
}

void read_hparams(Model &m) {
    const gguf_context *g = m.gguf;
    Hparams &hp = m.hp;
    if (get_str(g, "general.architecture") != "haas") fail("not a Haas GGUF file (general.architecture)");
    m.name = get_str(g, "general.name", "", false);
    m.weight_type = get_str(g, "haas.weight_type", "", false);

    hp.sample_rate = get_positive(g, "haas.sample_rate", kMaxLarge);
    const std::string p = "haas.preprocessor.";
    hp.n_fft = get_positive(g, p + "n_fft");
    hp.win_length = get_positive(g, p + "win_length");
    hp.hop_length = get_positive(g, p + "hop_length");
    hp.n_mels = get_positive(g, p + "n_mels");
    hp.preemph = get_float(g, p + "preemph");
    hp.mag_power = get_float(g, p + "mag_power");
    hp.log_guard = get_float(g, p + "log_zero_guard_value");
    hp.log_guard_clamp = get_str(g, p + "log_zero_guard_type") == "clamp";
    hp.normalize_eps = get_float(g, p + "normalize_eps");
    if (get_str(g, p + "normalize") != "per_feature" || !get_bool(g, p + "log") ||
        !get_bool(g, p + "center"))
        fail("unsupported preprocessor settings");
    if (hp.n_fft < 4 || (hp.n_fft & (hp.n_fft - 1))) fail("n_fft must be a power of two >= 4");
    if (hp.win_length > hp.n_fft) fail("win_length must not exceed n_fft");

    const std::string e = "haas.encoder.";
    hp.n_layers = get_positive(g, e + "n_layers", kMaxLayers);
    hp.d_model = get_positive(g, e + "d_model");
    hp.n_heads = get_positive(g, e + "n_heads");
    hp.ff_dim = product(hp.d_model, get_positive(g, e + "ff_expansion_factor"), "the feed-forward width");
    hp.conv_kernel = get_positive(g, e + "conv_kernel_size");
    if (hp.d_model % hp.n_heads || hp.d_model % 2)
        fail("d_model must be even and a multiple of n_heads");
    hp.xscaling = get_bool(g, e + "xscaling", true, false);
    hp.layer_norm_eps = get_float(g, e + "layer_norm_eps");
    hp.pos_emb_base = get_float(g, e + "pos_emb_base");
    const int factor = get_positive(g, e + "subsampling_factor");
    for (int f = factor; f > 1; f /= 2) hp.sub_stages++;
    if ((1 << hp.sub_stages) != factor) fail("subsampling_factor must be a power of two");
    if (get_int(g, e + "feat_in") != hp.n_mels) fail("encoder feat_in != n_mels");
    if (get_str(g, e + "subsampling") != "dw_striding" ||
        get_bool(g, e + "causal_downsampling", false, false))
        fail("only non-causal dw_striding subsampling is supported");
    if (get_str(g, e + "self_attention_model") != "rel_pos" || !get_bool(g, e + "untie_biases"))
        fail("only rel_pos attention with per-layer position biases is supported");
    const std::vector<int> ctx = get_int_array(g, e + "att_context_size", false);
    if (!ctx.empty() && (ctx.size() != 2 || ctx[0] != -1 || ctx[1] != -1))
        fail("limited attention context (streaming) is not supported yet");
    const std::vector<int> conv_ctx = get_int_array(g, e + "conv_context_size", false);
    const int half = (hp.conv_kernel - 1) / 2;
    if (!conv_ctx.empty() && (conv_ctx.size() != 2 || conv_ctx[0] != half || conv_ctx[1] != half))
        fail("only symmetric convolution context is supported");
    if (hp.conv_kernel % 2 == 0 || hp.conv_kernel >= 64)
        fail("conv_kernel_size must be odd and < 64");
    if (get_str(g, e + "conv_norm_type") != "batch_norm" || !get_bool(g, e + "batch_norm_folded"))
        fail("expected a batch-norm convolution module folded at conversion");
    if (!get_str(g, e + "reduction", "", false).empty())
        fail("time reduction inside the encoder (encoder.reduction) is not supported");

    const std::string d = "haas.prednet.";
    hp.pred_hidden = get_positive(g, d + "pred_hidden");
    hp.pred_layers = get_positive(g, d + "pred_rnn_layers");
    hp.kda_heads = get_positive(g, d + "kda_num_heads");
    hp.kda_head_dim = get_positive(g, d + "kda_head_dim");
    // int(head_dim * expand_v), truncated as flash-linear-attention does.
    const double head_v_dim = hp.kda_head_dim * (double)get_float(g, d + "kda_expand_v");
    if (!(head_v_dim >= 1.0 && head_v_dim <= (double)kMaxDim))  // also refuses NaN
        fail("kda_head_dim * kda_expand_v must be from 1 to " + std::to_string(kMaxDim));
    hp.kda_head_v_dim = (int)head_v_dim;
    product(hp.kda_heads, hp.kda_head_dim, "the KDA key size");
    product(hp.kda_heads, hp.kda_head_v_dim, "the KDA value size");
    hp.kda_conv = get_positive(g, d + "kda_conv_size");
    hp.pred_final_norm = get_bool(g, d + "kda_final_norm");
    hp.pred_norm_eps = get_float(g, d + "norm_eps");
    hp.qk_l2norm_eps = get_float(g, d + "qk_l2norm_eps");
    if (!get_bool(g, d + "blank_as_pad")) fail("expected blank_as_pad");

    hp.joint_hidden = get_positive(g, "haas.joint.joint_hidden");
    if (get_str(g, "haas.joint.activation") != "relu") fail("only a relu joint is supported");
    hp.vocab_size = get_positive(g, "haas.vocab_size", kMaxLarge);
    if (get_int(g, "haas.blank_id") != hp.vocab_size) fail("haas.blank_id must equal haas.vocab_size");
    hp.blank_id = hp.vocab_size;
    hp.durations = get_int_array(g, "haas.decoding.durations");
    if (hp.durations.empty() || (int64_t)hp.durations.size() > kMaxDim)
        fail("haas.decoding.durations must hold from 1 to " + std::to_string(kMaxDim) + " values");
    for (int duration : hp.durations)
        if (duration < 0 || duration > kMaxDuration)
            fail("a TDT duration must be from 0 to " + std::to_string(kMaxDuration) + ", got " +
                 std::to_string(duration));
    // NeMo's limit on labels emitted at one frame; 0 or less means no limit.
    hp.max_symbols = (int)std::clamp<int64_t>(get_int(g, "haas.decoding.max_symbols"), 0, INT32_MAX);

    hp.default_mode = get_str(g, "haas.modes.default", "", false);
    if (!hp.default_mode.empty()) hp.mode_tags = get_str_array(g, "haas.modes.tags");
    if ((int64_t)hp.mode_tags.size() > kMaxDim) fail("haas.modes.tags has too many entries");
    // A model has speaker conditioning when it has an embedding size; the kind defaults to
    // FiLM, as in haas_asr.
    if (find_key(g, "haas.speaker.embedding_dim", false) >= 0) {
        if (get_str(g, "haas.speaker.kind", "film", false) != "film" ||
            get_int_array(g, "haas.speaker.layers") != std::vector<int>{0})
            fail("only FiLM speaker conditioning on encoder layer 0 is supported");
        hp.speaker_dim = get_positive(g, "haas.speaker.embedding_dim");
    } else if (find_key(g, "haas.speaker.kind", false) >= 0) {
        fail("haas.speaker.kind is set but haas.speaker.embedding_dim is missing");
    }

    if (find_key(g, "haas.unified.chunk", false) >= 0) {
        hp.has_streaming = true;
        hp.stream_left = get_non_negative(g, "haas.unified.left", kMaxWindow);
        hp.stream_chunk = get_positive(g, "haas.unified.chunk", kMaxWindow);
        hp.stream_right = get_non_negative(g, "haas.unified.right", kMaxWindow);
        hp.stream_chunks = get_int_array(g, "haas.unified.chunks", false);
        hp.stream_rights = get_int_array(g, "haas.unified.rights", false);
        for (int v : hp.stream_chunks)
            if (v < 1 || v > kMaxWindow)
                fail("haas.unified.chunks must hold values from 1 to " + std::to_string(kMaxWindow));
        for (int v : hp.stream_rights)
            if (v < 0 || v > kMaxWindow)
                fail("haas.unified.rights must hold values from 0 to " + std::to_string(kMaxWindow));
    }

    m.pieces = get_str_array(g, "tokenizer.ggml.tokens");
    m.token_scores = get_float_array(g, "tokenizer.ggml.scores", false);
    m.token_types = get_int_array(g, "tokenizer.ggml.token_type");
    const int64_t unk = get_int(g, "tokenizer.ggml.unknown_token_id", 0, false);
    if (unk < 0 || unk >= hp.vocab_size) fail("tokenizer.ggml.unknown_token_id is out of range");
    m.unk_token_id = (int)unk;
    m.no_space_before = get_str(g, "haas.tokenizer.no_space_before", "", false);
    m.tok_model_type = get_str(g, "haas.tokenizer.model_type", "", false);
    m.tok_add_dummy_prefix = get_bool(g, "haas.tokenizer.add_dummy_prefix", true, false);
    m.tok_remove_extra_whitespaces = get_bool(g, "haas.tokenizer.remove_extra_whitespaces", false, false);
    m.tok_escape_whitespaces = get_bool(g, "haas.tokenizer.escape_whitespaces", true, false);
    m.tok_precompiled_charsmap = get_str(g, "haas.tokenizer.precompiled_charsmap", "", false);
    if (m.pieces.size() != (size_t)hp.vocab_size) fail("vocabulary size disagrees with haas.vocab_size");
    if (m.token_types.size() != m.pieces.size())
        fail("tokenizer.ggml.token_type has " + std::to_string(m.token_types.size()) + " entries for " +
             std::to_string(m.pieces.size()) + " tokens");
    for (size_t i = 0; i < m.pieces.size(); ++i)
        if (m.token_types[i] == txt::BYTE && !txt::is_byte_piece(m.pieces[i]))
            fail("token " + std::to_string(i) + " is a byte piece but is not written <0xNN>");
}

// Every tensor's data must lie inside the file. Checked before anything is allocated for
// the weights, so a small file cannot declare tensors that take gigabytes to hold.
void check_tensor_extents(const Model &m, uint64_t file_size) {
    const uint64_t data_offset = gguf_get_data_offset(m.gguf);
    if (data_offset > file_size) fail("truncated GGUF file: the tensor data is missing");
    const uint64_t available = file_size - data_offset;
    const int64_t n = gguf_get_n_tensors(m.gguf);
    for (int64_t i = 0; i < n; ++i) {
        const std::string name = gguf_get_tensor_name(m.gguf, i);
        const ggml_tensor *t = ggml_get_tensor(m.ctx, name.c_str());
        if (!t) fail("tensor " + name + " has no description");
        const uint64_t offset = gguf_get_tensor_offset(m.gguf, i), size = ggml_nbytes(t);
        if (offset > available || size > available - offset)
            fail("truncated GGUF file: tensor " + name + " (" + std::to_string(size) +
                 " bytes) runs past the end of the file");
    }
}

ggml_tensor *file_tensor(const Model &m, const std::string &name, bool required = true) {
    ggml_tensor *t = ggml_get_tensor(m.ctx, name.c_str());
    if (!t && required) fail("missing tensor " + name);
    return t;
}

void read_raw_bytes(std::ifstream &f, const Model &m, size_t data_offset, const std::string &name,
                    std::vector<uint8_t> &out) {
    const int64_t idx = gguf_find_tensor(m.gguf, name.c_str());
    if (idx < 0) fail("missing tensor " + name);
    ggml_tensor *t = ggml_get_tensor(m.ctx, name.c_str());
    const size_t nbytes = ggml_nbytes(t);
    out.resize(nbytes);
    f.seekg((std::streamoff)(data_offset + gguf_get_tensor_offset(m.gguf, idx)));
    if (!f.read((char *)out.data(), (std::streamsize)nbytes)) fail("truncated GGUF file reading " + name);
}

// Storage types the converter writes (its storage_type): the encoder's matrices in any of
// these, every other encoder tensor in F32, and the tensors computed on the host (front
// end, prediction network, joint, modes, speaker conditioning) in F32 or F16.
using Types = std::vector<ggml_type>;
const Types kMatrixTypes = {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K};
const Types kF32 = {GGML_TYPE_F32};
const Types kHostTypes = {GGML_TYPE_F32, GGML_TYPE_F16};  // the tensors computed on the host

void expect_type(const ggml_tensor *t, const std::string &name, const Types &types) {
    if (std::find(types.begin(), types.end(), t->type) != types.end()) return;
    std::string names;
    for (ggml_type type : types) names += std::string(names.empty() ? "" : ", ") + ggml_type_name(type);
    fail("tensor " + name + " is stored as " + ggml_type_name(t->type) + ", expected " + names);
}

// A tensor's values as floats, read directly from the file. It must hold exactly `expected`
// values, as F32 or F16.
std::vector<float> host_floats(std::ifstream &f, const Model &m, size_t data_offset,
                               const std::string &name, uint64_t expected) {
    ggml_tensor *t = file_tensor(m, name);
    const int64_t n = ggml_nelements(t);
    if (n < 0 || (uint64_t)n != expected)
        fail("tensor " + name + " has " + std::to_string(n) + " values, expected " + std::to_string(expected));
    expect_type(t, name, kHostTypes);
    std::vector<uint8_t> raw;
    read_raw_bytes(f, m, data_offset, name, raw);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        std::copy_n((const float *)raw.data(), n, out.data());
    } else {
        const auto *traits = ggml_get_type_traits(t->type);
        if (!traits->to_float) fail("tensor " + name + ": no conversion from " + ggml_type_name(t->type));
        traits->to_float(raw.data(), out.data(), n);
    }
    return out;
}

struct CopyJob {
    ggml_tensor *dst = nullptr;
    size_t offset = 0;
    std::string src_name;
};

ggml_tensor *clone_descriptor(ggml_context *enc_ctx, ggml_tensor *src) {
    return ggml_new_tensor(enc_ctx, src->type, ggml_n_dims(src), src->ne);
}

// ggml's dimension order (the reverse of NumPy's), padded with ones.
using Shape = std::array<int64_t, GGML_MAX_DIMS>;

std::string shape_text(const int64_t *ne) {
    std::string out = "[";
    for (int i = 0; i < GGML_MAX_DIMS; ++i) out += (i ? ", " : "") + std::to_string(ne[i]);
    return out + "]";
}

// The graph is built from the metadata, so a tensor of another shape is refused here
// rather than read out of bounds or left to an assertion inside ggml.
void expect_shape(const ggml_tensor *t, const std::string &name, const Shape &shape) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i)
        if (t->ne[i] != shape[i])
            fail("tensor " + name + " has shape " + shape_text(t->ne) + ", expected " +
                 shape_text(shape.data()));
}

void load_encoder_weights(Model &m, std::ifstream &f, size_t data_offset) {
    const Hparams &hp = m.hp;
    // Upper bound on encoder tensors: at most 36 per layer, 4 per subsampling stage, and
    // the subsampling output and joint projection.
    const size_t max_tensors = (size_t)hp.n_layers * 36 + (size_t)hp.sub_stages * 4 + 16;
    ggml_init_params enc_params = {ggml_tensor_overhead() * max_tensors, nullptr, /*no_alloc=*/true};
    m.enc_ctx = ggml_init(enc_params);
    if (!m.enc_ctx) fail("cannot create the encoder tensor context");

    std::vector<CopyJob> jobs;
    auto add = [&](const std::string &name, const Shape &shape, bool required = true,
                   const Types &types = kF32) -> ggml_tensor * {
        ggml_tensor *src = file_tensor(m, name, required);
        if (!src) return nullptr;
        expect_shape(src, name, shape);
        expect_type(src, name, types);
        ggml_tensor *dst = clone_descriptor(m.enc_ctx, src);
        ggml_set_name(dst, name.c_str());
        jobs.push_back({dst, 0, name});
        return dst;
    };
    const int64_t d = hp.d_model, ff = hp.ff_dim, K = hp.conv_kernel, J = hp.joint_hidden;

    // Subsampling: every stage has the first convolution's channel count, and halves the
    // number of mel bins.
    const std::string c = "encoder.pre_encode.conv.";
    const int64_t C = hp.sub_stages > 0 ? file_tensor(m, c + "0.weight")->ne[3] : 1;
    if (C <= 0 || C > kMaxChannels)
        fail("tensor " + c + "0.weight has " + std::to_string(C) + " channels, expected 1 to " +
             std::to_string(kMaxChannels));
    int64_t bins = hp.n_mels;
    for (int s = 0; s < hp.sub_stages; ++s) {
        SubsamplingStage st{};
        const int conv = s == 0 ? 0 : 3 * s - 1;
        st.conv_w = add(c + std::to_string(conv) + ".weight", {3, 3, 1, C});
        st.conv_b = add(c + std::to_string(conv) + ".bias", {C, 1, 1, 1});
        if (s > 0) {
            st.pw_w = add(c + std::to_string(conv + 1) + ".weight", {1, 1, C, C});
            st.pw_b = add(c + std::to_string(conv + 1) + ".bias", {C, 1, 1, 1});
        }
        m.sub.push_back(st);
        bins = (bins - 1) / 2 + 1;  // kernel 3, stride 2, padding 1
    }
    m.sub_out_w = add("encoder.pre_encode.out.weight", {C * bins, d, 1, 1}, true, kMatrixTypes);
    m.sub_out_b = add("encoder.pre_encode.out.bias", {d, 1, 1, 1});

    for (int i = 0; i < hp.n_layers; ++i) {
        const std::string l = "encoder.layers." + std::to_string(i) + ".";
        // A linear layer from `in` to `out` features: weight [in, out], optional bias [out].
        auto w = [&](const std::string &n, int64_t in, int64_t out) {
            return add(l + n + ".weight", {in, out, 1, 1}, true, kMatrixTypes);
        };
        auto b = [&](const std::string &n, int64_t out) { return add(l + n + ".bias", {out, 1, 1, 1}, false); };
        // A LayerNorm's scale, which the weight lambda's 2-D shape does not fit.
        auto norm = [&](const std::string &n) { return add(l + n + ".weight", {d, 1, 1, 1}); };
        EncoderLayer L{};
        L.ff1_norm_w = norm("norm_feed_forward1"), L.ff1_norm_b = b("norm_feed_forward1", d);
        L.ff1_w1 = w("feed_forward1.linear1", d, ff), L.ff1_b1 = b("feed_forward1.linear1", ff);
        L.ff1_w2 = w("feed_forward1.linear2", ff, d), L.ff1_b2 = b("feed_forward1.linear2", d);
        L.att_norm_w = norm("norm_self_att"), L.att_norm_b = b("norm_self_att", d);

        // Fuse Q, K, V into one [d_model, 3 * d_model] tensor so attention does one matmul.
        const std::string q_name = l + "self_attn.linear_q.weight";
        const std::string k_name = l + "self_attn.linear_k.weight";
        const std::string v_name = l + "self_attn.linear_v.weight";
        ggml_tensor *qw = file_tensor(m, q_name);
        ggml_tensor *kw = file_tensor(m, k_name);
        ggml_tensor *vw = file_tensor(m, v_name);
        for (const auto &[t, name] : {std::pair{qw, q_name}, std::pair{kw, k_name}, std::pair{vw, v_name}})
            expect_shape(t, name, {d, d, 1, 1}), expect_type(t, name, kMatrixTypes);
        if (qw->type != kw->type || qw->type != vw->type)
            fail(l + "self_attn.linear_{q,k,v}.weight must have one storage type");
        L.qkv_w = ggml_new_tensor_2d(m.enc_ctx, qw->type, qw->ne[0], qw->ne[1] * 3);
        const size_t part_bytes = ggml_nbytes(qw);
        jobs.push_back({L.qkv_w, 0, q_name});
        jobs.push_back({L.qkv_w, part_bytes, k_name});
        jobs.push_back({L.qkv_w, 2 * part_bytes, v_name});

        const std::string qb_name = l + "self_attn.linear_q.bias";
        const std::string kb_name = l + "self_attn.linear_k.bias";
        const std::string vb_name = l + "self_attn.linear_v.bias";
        ggml_tensor *qb = file_tensor(m, qb_name, false);
        ggml_tensor *kb = file_tensor(m, kb_name, false);
        ggml_tensor *vb = file_tensor(m, vb_name, false);
        if (qb || kb || vb) {
            if (!qb || !kb || !vb || qb->type != kb->type || qb->type != vb->type)
                fail(l + "self_attn.linear_{q,k,v}.bias must all be present with one storage type");
            for (const auto &[t, name] : {std::pair{qb, qb_name}, std::pair{kb, kb_name}, std::pair{vb, vb_name}})
                expect_shape(t, name, {d, 1, 1, 1}), expect_type(t, name, kF32);
            L.qkv_b = ggml_new_tensor_1d(m.enc_ctx, qb->type, qb->ne[0] * 3);
            const size_t b_bytes = ggml_nbytes(qb);
            jobs.push_back({L.qkv_b, 0, qb_name});
            jobs.push_back({L.qkv_b, b_bytes, kb_name});
            jobs.push_back({L.qkv_b, 2 * b_bytes, vb_name});
        }

        L.out_w = w("self_attn.linear_out", d, d), L.out_b = b("self_attn.linear_out", d);
        L.pos_w = w("self_attn.linear_pos", d, d);
        L.pos_bias_u = add(l + "self_attn.pos_bias_u", {d / hp.n_heads, hp.n_heads, 1, 1});
        L.pos_bias_v = add(l + "self_attn.pos_bias_v", {d / hp.n_heads, hp.n_heads, 1, 1});
        L.conv_norm_w = norm("norm_conv"), L.conv_norm_b = b("norm_conv", d);
        L.pw1_w = w("conv.pointwise_conv1", d, 2 * d), L.pw1_b = b("conv.pointwise_conv1", 2 * d);
        // [K, 1, d]; the converter stores a kernel of size 1 as the matrix [1, d].
        L.dw_w = add(l + "conv.depthwise_conv.weight", K == 1 ? Shape{1, d, 1, 1} : Shape{K, 1, d, 1});
        L.dw_b = add(l + "conv.depthwise_conv.bias", {d, 1, 1, 1});
        L.dw_w_cwhn = ggml_new_tensor_4d(m.enc_ctx, GGML_TYPE_F32, hp.d_model, 1, hp.conv_kernel, 1);
        const int right_pad = (hp.conv_kernel - 1) / 2;
        if (right_pad > 0) L.dw_right_w = ggml_new_tensor_2d(m.enc_ctx, GGML_TYPE_F32, hp.d_model, right_pad);
        L.pw2_w = w("conv.pointwise_conv2", d, d), L.pw2_b = b("conv.pointwise_conv2", d);
        L.ff2_norm_w = norm("norm_feed_forward2"), L.ff2_norm_b = b("norm_feed_forward2", d);
        L.ff2_w1 = w("feed_forward2.linear1", d, ff), L.ff2_b1 = b("feed_forward2.linear1", ff);
        L.ff2_w2 = w("feed_forward2.linear2", ff, d), L.ff2_b2 = b("feed_forward2.linear2", d);
        L.out_norm_w = norm("norm_out"), L.out_norm_b = b("norm_out", d);
        m.layers.push_back(L);
    }
    m.joint_enc_w = add("joint.enc.weight", {d, J, 1, 1}, true, kMatrixTypes);
    m.joint_enc_b = add("joint.enc.bias", {J, 1, 1, 1});

    m.buffer = ggml_backend_alloc_ctx_tensors(m.enc_ctx, m.backend);
    if (!m.buffer) fail("cannot allocate the weights on the backend");
    ggml_backend_buffer_set_usage(m.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<uint8_t> staging;
    for (const CopyJob &job : jobs) {
        read_raw_bytes(f, m, data_offset, job.src_name, staging);
        ggml_backend_tensor_set(job.dst, staging.data(), job.offset, staging.size());
    }
    // Prepare CWHN depthwise kernels [K][d_model] (zero-transpose conv) and right-half taps
    // [right_pad][d_model] for streaming DCC correction.
    const int right_pad = (hp.conv_kernel - 1) / 2;
    std::vector<float> cwhn_buf((size_t)hp.conv_kernel * hp.d_model);
    std::vector<float> right_buf((size_t)std::max(right_pad, 0) * hp.d_model);
    for (int i = 0; i < hp.n_layers; ++i) {
        const std::string dw_name = "encoder.layers." + std::to_string(i) + ".conv.depthwise_conv.weight";
        read_raw_bytes(f, m, data_offset, dw_name, staging);
        const float *dw = (const float *)staging.data();
        for (int k = 0; k < hp.conv_kernel; ++k)
            for (int c = 0; c < hp.d_model; ++c)
                cwhn_buf[(size_t)k * hp.d_model + c] = dw[(size_t)c * hp.conv_kernel + k];
        ggml_backend_tensor_set(m.layers[i].dw_w_cwhn, cwhn_buf.data(), 0,
                                cwhn_buf.size() * sizeof(float));
        if (right_pad > 0) {
            for (int o = 0; o < right_pad; ++o) {
                const int tap = right_pad + 1 + o;
                for (int c = 0; c < hp.d_model; ++c)
                    right_buf[(size_t)o * hp.d_model + c] = dw[(size_t)c * hp.conv_kernel + tap];
            }
            ggml_backend_tensor_set(m.layers[i].dw_right_w, right_buf.data(), 0,
                                    right_buf.size() * sizeof(float));
        }
    }
}

void load_host_weights(Model &m, std::ifstream &f, size_t data_offset) {
    const Hparams &hp = m.hp;
    // Sizes are 64-bit: each factor is bounded (see kMaxDim), so no product can overflow.
    const uint64_t n_bins = hp.n_fft / 2 + 1, H = hp.pred_hidden;
    m.window = host_floats(f, m, data_offset, "preprocessor.featurizer.window", hp.win_length);
    m.fb = host_floats(f, m, data_offset, "preprocessor.featurizer.fb", hp.n_mels * n_bins);

    // Precompute non-zero bin spans per mel filter and FFT twiddle factors.
    m.fb_first.resize(hp.n_mels);
    m.fb_last.resize(hp.n_mels);
    for (int mel = 0; mel < hp.n_mels; ++mel) {
        const float *row = &m.fb[(size_t)mel * n_bins];
        int a = 0, b = (int)n_bins;
        while (a < b && row[a] == 0.0f) ++a;
        while (b > a && row[b - 1] == 0.0f) --b;
        m.fb_first[mel] = a;
        m.fb_last[mel] = b;
    }
    m.fft_twiddle.resize(hp.n_fft / 2);
    for (int k = 0; k < hp.n_fft / 2; ++k)
        m.fft_twiddle[k] = std::polar(1.0, -2.0 * kPi * k / hp.n_fft);
#ifdef HAAS_USE_ACCELERATE
    const vDSP_Length log2n = (vDSP_Length)std::lrint(std::log2((double)hp.n_fft));
    m.fft_setup = (void *)vDSP_create_fftsetupD(log2n, kFFTRadix2);
    if (!m.fft_setup) fail("vDSP_create_fftsetupD failed");
#endif

    DecoderWeights &d = m.dec;
    const uint64_t heads = hp.kda_heads, head_v_dim = hp.kda_head_v_dim;
    const uint64_t key_dim = heads * hp.kda_head_dim, val_dim = heads * head_v_dim;
    const std::string p = "decoder.prediction.";
    d.embed = host_floats(f, m, data_offset, p + "embed.weight", ((uint64_t)hp.vocab_size + 1) * H);
    for (int i = 0; i < hp.pred_layers; ++i) {
        const std::string l = p + "dec_rnn.layers." + std::to_string(i) + ".";
        const std::string n = p + "dec_rnn.norms." + std::to_string(i) + ".";
        KDALayerWeights L;
        L.norm_w = host_floats(f, m, data_offset, n + "weight", H);
        L.norm_b = host_floats(f, m, data_offset, n + "bias", H);
        auto q = host_floats(f, m, data_offset, l + "q_proj.weight", key_dim * H);
        auto k = host_floats(f, m, data_offset, l + "k_proj.weight", key_dim * H);
        auto v = host_floats(f, m, data_offset, l + "v_proj.weight", val_dim * H);
        auto f0 = host_floats(f, m, data_offset, l + "f_proj.0.weight", head_v_dim * H);
        auto g0 = host_floats(f, m, data_offset, l + "g_proj.0.weight", head_v_dim * H);
        auto b = host_floats(f, m, data_offset, l + "b_proj.weight", heads * H);
        L.in_proj.reserve(q.size() + k.size() + v.size() + f0.size() + g0.size() + b.size());
        for (const auto *part : {&q, &k, &v, &f0, &g0, &b})
            L.in_proj.insert(L.in_proj.end(), part->begin(), part->end());

        L.q_conv = host_floats(f, m, data_offset, l + "q_conv1d.weight", key_dim * hp.kda_conv);
        L.k_conv = host_floats(f, m, data_offset, l + "k_conv1d.weight", key_dim * hp.kda_conv);
        L.v_conv = host_floats(f, m, data_offset, l + "v_conv1d.weight", val_dim * hp.kda_conv);
        L.f1 = host_floats(f, m, data_offset, l + "f_proj.1.weight", key_dim * head_v_dim);
        L.a_log = host_floats(f, m, data_offset, l + "A_log", heads);
        L.dt_bias = host_floats(f, m, data_offset, l + "dt_bias", key_dim);
        L.g1 = host_floats(f, m, data_offset, l + "g_proj.1.weight", val_dim * head_v_dim);
        L.g1_bias = host_floats(f, m, data_offset, l + "g_proj.1.bias", val_dim);
        L.o_norm = host_floats(f, m, data_offset, l + "o_norm.weight", head_v_dim);
        L.o = host_floats(f, m, data_offset, l + "o_proj.weight", H * val_dim);
        d.layers.push_back(std::move(L));
    }
    if (hp.pred_final_norm) {
        d.final_norm_w = host_floats(f, m, data_offset, p + "dec_rnn.final_norm.weight", H);
        d.final_norm_b = host_floats(f, m, data_offset, p + "dec_rnn.final_norm.bias", H);
    }
    const uint64_t J = hp.joint_hidden, n_out = (uint64_t)hp.vocab_size + 1 + hp.durations.size();
    d.joint_pred_w = host_floats(f, m, data_offset, "joint.pred.weight", J * H);
    d.joint_pred_b = host_floats(f, m, data_offset, "joint.pred.bias", J);
    d.joint_out_w = host_floats(f, m, data_offset, "joint.joint_net.2.weight", n_out * J);
    d.joint_out_b = host_floats(f, m, data_offset, "joint.joint_net.2.bias", n_out);
    if (!hp.mode_tags.empty())  // one learned row per mode other than the default
        d.mode_term = host_floats(f, m, data_offset, "mode_tags.prednet_term", hp.mode_tags.size() * H);
    if (hp.speaker_dim) {
        const uint64_t film_rows = 2 * (uint64_t)hp.d_model;
        m.film_w = host_floats(f, m, data_offset, "speaker_modulation.proj.0.weight", film_rows * hp.speaker_dim);
        m.film_b = host_floats(f, m, data_offset, "speaker_modulation.proj.0.bias", film_rows);
    }
}

std::string lower_ascii(std::string s) {
    for (char &c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

ggml_backend_t init_backend(const std::string &name) {
    if (name == "cpu") return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (name != "auto" && name != "metal" && name != "vulkan" && name != "cuda")
        fail("unknown backend " + name + " (auto, cpu, metal, vulkan, or cuda)");

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        const std::string reg = lower_ascii(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)));
        const std::string dname = lower_ascii(ggml_backend_dev_name(dev));
        const bool match = name == "auto" || reg.find(name) != std::string::npos ||
                           dname.find(name) != std::string::npos ||
                           (name == "metal" && (reg.find("mtl") != std::string::npos || dname.find("mtl") != std::string::npos));
        if (match) {
            if (ggml_backend_t b = ggml_backend_dev_init(dev, nullptr)) return b;
        }
    }
    if (name != "auto") std::fprintf(stderr, "%s is not available, using the CPU\n", name.c_str());
    return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
}

void set_threads(ggml_backend_t backend, int threads) {
    if (!backend) return;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto fn = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (fn) fn(backend, threads);
}

}  // namespace

void load_model(Model &m, const std::string &path, const std::string &backend, int threads) {
    gguf_init_params params = {/*no_alloc=*/true, /*ctx=*/&m.ctx};
    m.gguf = gguf_init_from_file(path.c_str(), params);
    if (!m.gguf) fail("cannot read GGUF file " + path);
    // std::streamoff is 64-bit everywhere (fseek's long is not): model files can pass 2 GB.
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("cannot open " + path);
    f.seekg(0, std::ios::end);
    const std::streamoff file_size = f.tellg();
    if (file_size < 0) fail("cannot read the size of " + path);
    check_tensor_extents(m, (uint64_t)file_size);
    read_hparams(m);

    m.backend = init_backend(backend);
    if (!m.backend) fail("cannot initialise the " + backend + " backend");
    const bool on_cpu = ggml_backend_dev_type(ggml_backend_get_device(m.backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
    m.cpu = on_cpu ? m.backend : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    // Persistent threadpool avoids spawning/joining worker threads on every graph split;
    // keep it paused when the encoder is idle so it does not contend with mel/decoder/GPU.
    if (on_cpu) {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(threads);
        tpp.paused = true;
        // BLAS (Accelerate AMX on Apple, OpenBLAS/MKL elsewhere) beats NEON for F32/F16,
        // while quantized Q8_0/Q4_K run faster in one split on ggml's native CPU kernels.
        const bool use_blas = m.weight_type == "f32" || m.weight_type == "f16";
        if (use_blas) tpp.poll = 0;  // avoid busy-spinning while BLAS runs
        m.threadpool = ggml_threadpool_new(&tpp);
        if (m.threadpool) ggml_backend_cpu_set_threadpool(m.cpu, m.threadpool);
        if (use_blas) m.accel = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_ACCEL, nullptr);
    }
    for (ggml_backend_t b : {m.cpu, m.accel}) set_threads(b, threads);

    const size_t data_offset = gguf_get_data_offset(m.gguf);
    load_encoder_weights(m, f, data_offset);
    load_host_weights(m, f, data_offset);
}

Model::~Model() {
#ifdef HAAS_USE_ACCELERATE
    if (fft_setup) vDSP_destroy_fftsetupD((FFTSetupD)fft_setup);
#endif
    if (graph_cache.ctx) ggml_free(graph_cache.ctx);
    if (sched) ggml_backend_sched_free(sched);
    if (buffer) ggml_backend_buffer_free(buffer);
    if (accel) ggml_backend_free(accel);
    if (cpu && cpu != backend) ggml_backend_free(cpu);
    if (backend) ggml_backend_free(backend);
    if (threadpool) ggml_threadpool_free(threadpool);
    if (enc_ctx) ggml_free(enc_ctx);
    if (ctx) ggml_free(ctx);
    if (gguf) gguf_free(gguf);
}
