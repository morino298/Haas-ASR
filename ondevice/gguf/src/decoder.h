// Greedy TDT decoding with the KDA prediction network, on the CPU in plain C++.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "boosting.h"
#include "model.h"

// The mode's term added to every prediction network input: zeros for the default mode
// (or a model without modes), else the mode's learned row. Throws on an unknown mode name.
std::vector<float> mode_vector(const Model &model, const std::string &mode);

// (gamma, beta) = W e + b for FiLM, [2 * d_model], from a unit-length voiceprint e (used as
// given; a norm off 1 by more than 1e-3, or NaN, is refused).
std::vector<float> film_from_embedding(const Model &model, const std::vector<float> &voiceprint);

// Stateful greedy TDT decoder for offline (one chunk) and streaming (many chunks).
class TDTDecoder {
public:
    TDTDecoder(const Model &model, const std::vector<float> &mode_vec, const BoostingTree *boost = nullptr);
    ~TDTDecoder();

    // Decode `frames` encoder-projected frames starting at `projected` ([frames][joint_hidden]).
    // Appends emitted token ids to `out_tokens` (and optional joint logits to `logits_trace`).
    void decode_chunk(const float *projected, int frames, std::vector<int> &out_tokens,
                      std::vector<std::vector<float>> *logits_trace = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Token ids for an utterance; `projected` is the joint's encoder projection
// [frames][joint_hidden]. If `logits_trace` is given, every joint output is appended.
std::vector<int> greedy_decode(const Model &model, const std::vector<float> &projected, int frames,
                               const std::vector<float> &mode_vec,
                               const BoostingTree *boost = nullptr,
                               std::vector<std::vector<float>> *logits_trace = nullptr);
