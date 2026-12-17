// WAV input: mono, 16-bit PCM or 32-bit float, at the model's sample rate.
#pragma once

#include <string>
#include <vector>

// Samples in [-1, 1]. Throws std::runtime_error naming the problem for anything else
// (another sample rate, more channels, another encoding): resample beforehand, e.g.
// `ffmpeg -i in.flac -ac 1 -ar 16000 out.wav`.
std::vector<float> read_wav(const std::string &path, int sample_rate);
