// The Conformer encoder (and the joint's encoder projection) as one ggml graph.
#pragma once

#include <vector>

#include "model.h"

// Streaming window in encoder frames (matches haas_asr.streaming.StreamingContext).
struct StreamingWindow {
    int left = 0;
    int chunk = 0;
    int right = 0;
    int offset = 0;
};

struct EncoderResult {
    int frames = 0;                  // encoder frames (mel frames / subsampling factor)
    std::vector<float> encoded;      // [frames][d_model], the encoder output (only if requested)
    std::vector<float> projected;    // [frames][joint_hidden], joint.enc applied
    std::vector<float> subsampled;   // [frames][d_model], before x-scaling (only if requested)
};

// `mel` is [mel_frames][n_mels]; `film` is empty or (gamma, beta), each [d_model].
// If `stream` is non-null, attention and depthwise convolutions are restricted to the
// streaming window (buffered streaming, as in haas_asr.streaming).
EncoderResult run_encoder(Model &model, const std::vector<float> &mel, int mel_frames,
                          const std::vector<float> &film, bool keep_subsampled,
                          const StreamingWindow *stream = nullptr);
