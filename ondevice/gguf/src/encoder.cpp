// NeMo's ConformerEncoder (full context, batch of one) followed by the joint's encoder
// projection, built as one ggml graph per utterance. Tensors are [features, time]
// (ggml's ne0 = features). Running on exactly the valid frames needs no masks: NeMo masks
// padding before every subsampling conv, in attention and before the depthwise conv,
// which makes its valid frames equal to an unpadded run.
#include "encoder.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "ggml-alloc.h"

namespace {

// Room for the encoder graph's tensors: a layer takes fewer than 128, plus 6 for each
// convolution tap that streaming corrects (the right half of the kernel).
int graph_size(const Hparams &hp) {
    const int per_layer = 128 + 8 * ((hp.conv_kernel - 1) / 2);
    return std::max(8192, hp.n_layers * per_layer + 1024);
}

ggml_tensor *linear(ggml_context *ctx, ggml_tensor *x, ggml_tensor *w, ggml_tensor *b) {
    x = ggml_mul_mat(ctx, w, x);
    return b ? ggml_add(ctx, x, b) : x;
}

ggml_tensor *layer_norm(ggml_context *ctx, ggml_tensor *x, ggml_tensor *w, ggml_tensor *b, float eps) {
    x = ggml_mul(ctx, ggml_norm(ctx, x, eps), w);
    return b ? ggml_add(ctx, x, b) : x;
}

// Macaron half-step feed-forward: x + 0.5 * W2 silu(W1 norm(x)).
ggml_tensor *feed_forward(ggml_context *ctx, ggml_tensor *x, ggml_tensor *nw, ggml_tensor *nb,
                          ggml_tensor *w1, ggml_tensor *b1, ggml_tensor *w2, ggml_tensor *b2, float eps) {
    ggml_tensor *h = layer_norm(ctx, x, nw, nb, eps);
    h = linear(ctx, h, w1, b1);
    h = ggml_silu_inplace(ctx, h);
    h = linear(ctx, h, w2, b2);
    h = ggml_scale_inplace(ctx, h, 0.5f);
    return ggml_add(ctx, x, h);
}

// Transformer-XL attention with relative positions (NeMo's RelPositionMultiHeadAttention):
// scores = ((q + u) k^T + rel_shift((q + v) p^T)) / sqrt(d_k), p = W_pos pe.
ggml_tensor *rel_pos_attention(ggml_context *ctx, const EncoderLayer &L, ggml_tensor *h,
                               ggml_tensor *pe, ggml_tensor *attn_mask, int n_heads) {
    const int64_t d = h->ne[0], T = h->ne[1], dk = d / n_heads;
    ggml_tensor *qkv = linear(ctx, h, L.qkv_w, L.qkv_b);  // [3d, T]
    const size_t d_bytes = (size_t)d * ggml_element_size(qkv);
    ggml_tensor *q = ggml_view_3d(ctx, qkv, dk, n_heads, T, dk * ggml_element_size(qkv), qkv->nb[1], 0);
    ggml_tensor *k = ggml_view_3d(ctx, qkv, dk, n_heads, T, dk * ggml_element_size(qkv), qkv->nb[1], d_bytes);
    ggml_tensor *v = ggml_view_3d(ctx, qkv, dk, n_heads, T, dk * ggml_element_size(qkv), qkv->nb[1], 2 * d_bytes);
    ggml_tensor *p = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.pos_w, pe), dk, n_heads, 2 * T - 1);

    ggml_tensor *q_u = ggml_add(ctx, q, ggml_reshape_3d(ctx, L.pos_bias_u, dk, n_heads, 1));
    ggml_tensor *q_v = ggml_add(ctx, q, ggml_reshape_3d(ctx, L.pos_bias_v, dk, n_heads, 1));
    // [dk, time, heads] views for per-head matrix products.
    auto heads = [&](ggml_tensor *t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };
    ggml_tensor *ac = ggml_mul_mat(ctx, heads(k), heads(q_u));  // [T_k, T_q, H]
    ggml_tensor *bd = ggml_mul_mat(ctx, heads(p), heads(q_v));  // [2T-1, T_q, H]
    // Relative shift: out[j, i] = bd[j + T - 1 - i, i] (pe runs from position T-1 down to
    // -(T-1)), a strided view: row stride one element shorter, starting T-1 elements in.
    ggml_tensor *bd_shift = ggml_view_3d(ctx, bd, T, T, n_heads, bd->nb[1] - ggml_element_size(bd),
                                         bd->nb[2], (T - 1) * ggml_element_size(bd));
    ggml_tensor *scores = ggml_add_inplace(ctx, ac, bd_shift);
    ggml_tensor *attn = ggml_soft_max_ext_inplace(ctx, scores, attn_mask, 1.0f / std::sqrt((float)dk), 0.0f);

    ggml_tensor *v_t = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [T, dk, H]
    ggml_tensor *o = ggml_mul_mat(ctx, v_t, attn);                         // [dk, T, H]
    o = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));                  // [dk, H, T]
    return linear(ctx, ggml_reshape_2d(ctx, o, d, T), L.out_w, L.out_b);
}

// Pointwise conv + GLU, depthwise conv (BatchNorm folded in, with optional streaming DCC
// correction) + SiLU, pointwise conv.
ggml_tensor *conv_module(ggml_context *ctx, const EncoderLayer &L, ggml_tensor *h, int kernel,
                         const std::vector<ggml_tensor *> &conv_right_masks) {
    const int64_t d = h->ne[0], T = h->ne[1];
    ggml_tensor *pw = linear(ctx, h, L.pw1_w, L.pw1_b);  // [2d, T]
    ggml_tensor *a = ggml_view_2d(ctx, pw, d, T, pw->nb[1], 0);
    ggml_tensor *gate = ggml_view_2d(ctx, pw, d, T, pw->nb[1], d * ggml_element_size(pw));
    ggml_tensor *glu = ggml_mul(ctx, a, ggml_sigmoid(ctx, gate));
    // Depthwise conv in CWHN (channels-first) layout directly on [d, T] when T > 1:
    // zero transpose/copy before or after, uses tiled Metal kernel and SIMD CPU CWHN kernel.
    ggml_tensor *out = nullptr;
    if (T > 1) {
        ggml_tensor *img = ggml_permute(ctx, ggml_reshape_4d(ctx, glu, d, T, 1, 1), 2, 0, 1, 3);  // [T, 1, d, 1]
        ggml_tensor *w = ggml_permute(ctx, L.dw_w_cwhn, 3, 2, 0, 1);                              // [K, 1, 1, d]
        img = ggml_conv_2d_dw_direct(ctx, w, img, 1, 1, (kernel - 1) / 2, 0, 1, 1);
        out = ggml_view_2d(ctx, ggml_permute(ctx, img, 1, 2, 0, 3), d, T,
                           (size_t)d * ggml_element_size(img), 0);
    } else {
        ggml_tensor *img = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_transpose(ctx, glu)), T, 1, d, 1);
        ggml_tensor *w = ggml_reshape_4d(ctx, L.dw_w, kernel, 1, 1, d);
        img = ggml_conv_2d_dw_direct(ctx, w, img, 1, 1, (kernel - 1) / 2, 0, 1, 1);
        out = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, img, T, d)));
    }
    // Streaming DCC correction: zero out right-half conv taps past each frame's visible end.
    for (size_t idx = 0; idx < conv_right_masks.size(); ++idx) {
        ggml_tensor *mask_o = conv_right_masks[idx];
        if (!mask_o) continue;
        const int64_t o = (int64_t)idx + 1;
        ggml_tensor *glu_shift = ggml_view_2d(ctx, glu, d, T - o, glu->nb[1], (size_t)o * glu->nb[1]);
        ggml_tensor *w_o = ggml_view_2d(ctx, L.dw_right_w, d, 1, L.dw_right_w->nb[1],
                                        idx * L.dw_right_w->nb[1]);
        ggml_tensor *corr = ggml_mul(ctx, ggml_mul(ctx, glu_shift, w_o), mask_o);
        corr = ggml_pad(ctx, corr, 0, (int)o, 0, 0);
        out = ggml_sub_inplace(ctx, out, corr);
    }
    out = ggml_silu_inplace(ctx, ggml_add_inplace(ctx, out, L.dw_b));
    return linear(ctx, out, L.pw2_w, L.pw2_b);
}

// A 2-D convolution as im2col + one matrix product, so it follows the matrix product's
// precision (ggml's direct convolution kernels on Metal round their inputs to F16).
// w is [KW, KH, IC, OC] (F32), x is [W, H, IC, 1]; the result is [OW, OH, OC, 1].
ggml_tensor *conv2d(ggml_context *ctx, ggml_tensor *w, ggml_tensor *x, int stride, int pad) {
    ggml_tensor *cols = ggml_im2col(ctx, w, x, stride, stride, pad, pad, 1, 1, true, GGML_TYPE_F32);
    const int64_t K = cols->ne[0], OW = cols->ne[1], OH = cols->ne[2], OC = w->ne[3];
    ggml_tensor *y = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, cols, K, OW * OH), ggml_reshape_2d(ctx, w, K, OC));
    return ggml_reshape_4d(ctx, y, OW, OH, OC, 1);
}

// Pointwise 1x1 conv without im2col: x is [W, H, IC, 1], w is [1, 1, IC, OC] -> [W, H, OC, 1].
ggml_tensor *conv2d_1x1(ggml_context *ctx, ggml_tensor *w, ggml_tensor *x) {
    const int64_t W = x->ne[0], H = x->ne[1], IC = x->ne[2], OC = w->ne[3];
    ggml_tensor *xt = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, x, W * H, IC)));
    ggml_tensor *y = ggml_mul_mat(ctx, xt, ggml_reshape_2d(ctx, w, IC, OC));
    return ggml_reshape_4d(ctx, y, W, H, OC, 1);
}

// dw_striding: conv 3x3/2 + ReLU, then per stage depthwise 3x3/2 + pointwise 1x1 + ReLU,
// then the channels x frequencies flattened (channel-major) and projected to d_model.
ggml_tensor *subsample(ggml_context *ctx, const Model &m, ggml_tensor *mel) {
    ggml_tensor *x = ggml_reshape_4d(ctx, mel, mel->ne[0], mel->ne[1], 1, 1);  // [freq, time, 1, 1]
    for (size_t s = 0; s < m.sub.size(); ++s) {
        const SubsamplingStage &st = m.sub[s];
        x = s == 0 ? conv2d(ctx, st.conv_w, x, 2, 1) : ggml_conv_2d_dw_direct(ctx, st.conv_w, x, 2, 2, 1, 1, 1, 1);
        x = ggml_add_inplace(ctx, x, ggml_reshape_4d(ctx, st.conv_b, 1, 1, x->ne[2], 1));
        if (st.pw_w) {
            x = conv2d_1x1(ctx, st.pw_w, x);
            x = ggml_add_inplace(ctx, x, ggml_reshape_4d(ctx, st.pw_b, 1, 1, x->ne[2], 1));
        }
        x = ggml_relu_inplace(ctx, x);
    }
    // [freq, time, channels] -> [freq * channels, time]
    const int64_t F = x->ne[0], T = x->ne[1], C = x->ne[2];
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    return linear(ctx, ggml_reshape_2d(ctx, x, F * C, T), m.sub_out_w, m.sub_out_b);
}

int conv_out(int n) { return (n - 1) / 2 + 1; }  // kernel 3, stride 2, padding 1

// RelPositionalEncoding for positions T-1 .. -(T-1), cached on `m` up to the largest T seen.
const float *positional_encoding(Model &m, int T) {
    const int d = m.hp.d_model;
    if (T > m.pe_cached_T) {
        m.pe_cached_T = T;
        m.pe_cache.resize((size_t)(2 * T - 1) * d);
        const float neg_log_base = (float)(-std::log((double)m.hp.pos_emb_base) / d);
        std::vector<float> inv_freq(d / 2);
        for (int i = 0; i < d / 2; ++i) inv_freq[i] = std::exp((float)(2 * i) * neg_log_base);
        for (int r = 0; r < 2 * T - 1; ++r) {
            const float pos = (float)(T - 1 - r);
            float *row = &m.pe_cache[(size_t)r * d];
            for (int i = 0; i < d / 2; ++i) {
                const float arg = pos * inv_freq[i];
                row[2 * i] = std::sin(arg);
                row[2 * i + 1] = std::cos(arg);
            }
        }
    }
    // Rows for T are the centred slice [pe_cached_T - T, pe_cached_T + T - 1).
    return &m.pe_cache[(size_t)(m.pe_cached_T - T) * d];
}

std::vector<float> read(ggml_tensor *t) {
    std::vector<float> out(ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    return out;
}

int floor_div(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

int chunk_start_of(int t, const StreamingWindow &w) {
    const int rem = w.offset % w.chunk;
    return floor_div(t - rem, w.chunk) * w.chunk + rem;
}

int visible_end_of(int t, const StreamingWindow &w) {
    return chunk_start_of(t, w) + w.chunk - 1 + w.right;
}

}  // namespace

EncoderResult run_encoder(Model &m, const std::vector<float> &mel, int mel_frames,
                          const std::vector<float> &film, bool keep_subsampled,
                          const StreamingWindow *stream) {
    const Hparams &hp = m.hp;
    int T = mel_frames;
    for (int s = 0; s < hp.sub_stages; ++s) T = conv_out(T);

    const bool has_film = !film.empty();
    const bool has_stream = stream != nullptr;
    const int right_pad = (hp.conv_kernel - 1) / 2;

    // Precompute which streaming DCC right-tap masks are non-zero (all zero when right >= right_pad).
    uint32_t conv_mask_bits = 0;
    std::vector<std::vector<float>> conv_right_data;
    if (has_stream && stream->right < right_pad) {
        conv_right_data.resize((size_t)right_pad);
        for (int o = 1; o <= right_pad; ++o) {
            if (o >= T) continue;
            std::vector<float> past((size_t)(T - o), 0.0f);
            bool any = false;
            for (int t = 0; t < T - o; ++t) {
                if (t + o > visible_end_of(t, *stream)) {
                    past[t] = 1.0f;
                    any = true;
                }
            }
            if (any) {
                conv_mask_bits |= (1u << (o - 1));
                conv_right_data[o - 1] = std::move(past);
            }
        }
    }

    auto &gc = m.graph_cache;
    const bool cache_hit = gc.ctx != nullptr && gc.mel_frames == mel_frames && gc.has_film == has_film &&
                           gc.has_stream == has_stream && gc.keep_subsampled == keep_subsampled &&
                           gc.conv_mask_bits == conv_mask_bits;

    if (!cache_hit) {
        if (gc.ctx) {
            ggml_free(gc.ctx);
            gc = {};
        }
        // The scheduler keeps its last allocation plan while the graph still fits it, even when
        // another tensor is marked as an output, so a run that keeps `sub` plans afresh.
        if (m.sched && keep_subsampled) {
            ggml_backend_sched_free(m.sched);
            m.sched = nullptr;
        }
        if (!m.sched) {
            // In priority order; the CPU comes last as the fallback for every op.
            std::vector<ggml_backend_t> backends;
            if (m.backend != m.cpu) backends.push_back(m.backend);
            if (m.accel) backends.push_back(m.accel);
            backends.push_back(m.cpu);
            m.sched = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), graph_size(hp), false, true);
        }
        const size_t nodes = (size_t)graph_size(hp);
        ggml_init_params params = {ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false),
                                   nullptr, /*no_alloc=*/true};
        ggml_context *ctx = ggml_init(params);
        if (!ctx) throw std::runtime_error("cannot create the encoder graph context");
        ggml_cgraph *gf = ggml_new_graph_custom(ctx, nodes, false);

        ggml_tensor *mel_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_mels, mel_frames);
        ggml_tensor *pe_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.d_model, 2 * T - 1);
        ggml_set_input(mel_in);
        ggml_set_input(pe_in);
        // Flag reused static inputs as outputs as well so ggml's graph allocator does not
        // alias their buffers with intermediate activations across cached graph runs.
        ggml_set_output(pe_in);
        ggml_tensor *gamma = nullptr, *beta = nullptr;
        if (has_film) {
            gamma = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.d_model);
            beta = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.d_model);
            ggml_set_input(gamma);
            ggml_set_input(beta);
            ggml_set_output(gamma);
            ggml_set_output(beta);
        }

        ggml_tensor *attn_mask = nullptr;
        std::vector<ggml_tensor *> conv_right_masks;
        if (has_stream) {
            attn_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, T);
            ggml_set_input(attn_mask);
            ggml_set_output(attn_mask);
            conv_right_masks.assign((size_t)right_pad, nullptr);
            for (int o = 1; o <= right_pad; ++o) {
                if (conv_mask_bits & (1u << (o - 1))) {
                    conv_right_masks[o - 1] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T - o);
                    ggml_set_input(conv_right_masks[o - 1]);
                    ggml_set_output(conv_right_masks[o - 1]);
                }
            }
        }

        ggml_tensor *sub = subsample(ctx, m, mel_in);
        if (sub->ne[1] != T) {
            ggml_free(ctx);
            throw std::runtime_error("unexpected subsampled length");
        }
        if (keep_subsampled) ggml_set_output(sub);
        ggml_tensor *x = hp.xscaling ? ggml_scale(ctx, sub, std::sqrt((float)hp.d_model)) : sub;
        if (gamma) x = ggml_add(ctx, ggml_add(ctx, x, ggml_mul(ctx, x, gamma)), beta);  // FiLM

        const float eps = hp.layer_norm_eps;
        for (const EncoderLayer &L : m.layers) {
            x = feed_forward(ctx, x, L.ff1_norm_w, L.ff1_norm_b, L.ff1_w1, L.ff1_b1, L.ff1_w2, L.ff1_b2, eps);
            x = ggml_add(ctx, x,
                         rel_pos_attention(ctx, L, layer_norm(ctx, x, L.att_norm_w, L.att_norm_b, eps), pe_in,
                                           attn_mask, hp.n_heads));
            x = ggml_add(ctx, x,
                         conv_module(ctx, L, layer_norm(ctx, x, L.conv_norm_w, L.conv_norm_b, eps),
                                     hp.conv_kernel, conv_right_masks));
            x = feed_forward(ctx, x, L.ff2_norm_w, L.ff2_norm_b, L.ff2_w1, L.ff2_b1, L.ff2_w2, L.ff2_b2, eps);
            x = layer_norm(ctx, x, L.out_norm_w, L.out_norm_b, eps);
        }
        ggml_tensor *proj = linear(ctx, x, m.joint_enc_w, m.joint_enc_b);
        if (keep_subsampled) ggml_set_output(x);
        ggml_set_output(proj);
        ggml_build_forward_expand(gf, proj);
        if (keep_subsampled) {
            ggml_build_forward_expand(gf, x);
            ggml_build_forward_expand(gf, sub);
        }
        // Metal's matrix kernels round their inputs to F16 unless asked for F32. An F32 file is
        // the exact one, so it keeps F32 inputs (slower); other files take the fast path.
        if (m.weight_type == "f32")
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i)
                if (ggml_tensor *node = ggml_graph_node(gf, i); node->op == GGML_OP_MUL_MAT)
                    ggml_prec_set_src(node, GGML_PREC_F32, 1);

        ggml_backend_sched_reset(m.sched);
        if (!ggml_backend_sched_alloc_graph(m.sched, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("cannot allocate the encoder graph");
        }

        gc.mel_frames = mel_frames;
        gc.T = T;
        gc.has_film = has_film;
        gc.has_stream = has_stream;
        gc.keep_subsampled = keep_subsampled;
        gc.conv_mask_bits = conv_mask_bits;
        gc.ctx = ctx;
        gc.gf = gf;
        gc.mel_in = mel_in;
        gc.pe_in = pe_in;
        gc.gamma = gamma;
        gc.beta = beta;
        gc.attn_mask = attn_mask;
        gc.conv_right_masks = std::move(conv_right_masks);
        gc.sub = sub;
        gc.encoded = x;
        gc.proj = proj;
        gc.pe_uploaded = false;
        gc.last_film.clear();
        gc.last_s_left = gc.last_s_chunk = gc.last_s_right = gc.last_s_offset = -1;
    }

    ggml_backend_tensor_set(gc.mel_in, mel.data(), 0, ggml_nbytes(gc.mel_in));
    if (!gc.pe_uploaded) {
        const float *pe = positional_encoding(m, T);
        ggml_backend_tensor_set(gc.pe_in, pe, 0, ggml_nbytes(gc.pe_in));
        gc.pe_uploaded = true;
    }
    if (gc.gamma && gc.last_film != film) {
        ggml_backend_tensor_set(gc.gamma, film.data(), 0, ggml_nbytes(gc.gamma));
        ggml_backend_tensor_set(gc.beta, film.data() + hp.d_model, 0, ggml_nbytes(gc.beta));
        gc.last_film = film;
    }
    if (gc.attn_mask && (gc.last_s_left != stream->left || gc.last_s_chunk != stream->chunk ||
                         gc.last_s_right != stream->right || gc.last_s_offset != stream->offset)) {
        std::vector<float> attn_mask_data((size_t)T * T);
        for (int i = 0; i < T; ++i) {
            const int start = std::max(0, chunk_start_of(i, *stream) - stream->left);
            const int end = visible_end_of(i, *stream);
            for (int j = 0; j < T; ++j)
                attn_mask_data[(size_t)i * T + j] = (j >= start && j <= end) ? 0.0f : -INFINITY;
        }
        ggml_backend_tensor_set(gc.attn_mask, attn_mask_data.data(), 0, ggml_nbytes(gc.attn_mask));
        for (size_t idx = 0; idx < gc.conv_right_masks.size(); ++idx) {
            if (gc.conv_right_masks[idx])
                ggml_backend_tensor_set(gc.conv_right_masks[idx], conv_right_data[idx].data(), 0,
                                        ggml_nbytes(gc.conv_right_masks[idx]));
        }
        gc.last_s_left = stream->left;
        gc.last_s_chunk = stream->chunk;
        gc.last_s_right = stream->right;
        gc.last_s_offset = stream->offset;
    }

    if (m.threadpool) ggml_threadpool_resume(m.threadpool);
    const ggml_status status = ggml_backend_sched_graph_compute(m.sched, gc.gf);
    if (m.threadpool) ggml_threadpool_pause(m.threadpool);
    if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("encoder graph failed");

    EncoderResult r;
    r.frames = T;
    r.projected = read(gc.proj);
    if (keep_subsampled) {
        r.encoded = read(gc.encoded);
        r.subsampled = read(gc.sub);
    }
    return r;
}
