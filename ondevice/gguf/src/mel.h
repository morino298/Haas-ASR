// Log-mel features as NeMo's AudioToMelSpectrogramPreprocessor computes them at inference.
#pragma once

#include <vector>

#include "model.h"

// Features [frames][n_mels] (time-major) of mono float audio at the model's rate; frames is
// samples / hop_length. Throws std::runtime_error when the audio is too short to normalise.
std::vector<float> log_mel(const Model &model, const std::vector<float> &audio, int &frames);
