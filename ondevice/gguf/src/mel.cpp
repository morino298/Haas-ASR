// NeMo's FilterbankFeatures.forward (eval mode) for one utterance:
//   pre-emphasis -> STFT (centre-padded with zeros, Hann window of win_length centred in
//   n_fft) -> |X|^mag_power -> mel filterbank -> log(x + guard) -> per-feature
//   normalisation over the valid frames (mean, unbiased std + eps).
// The window and filterbank come from the file, so they are NeMo's exact values. NeMo's
// last STFT frame (index samples / hop) is padding and is not computed.
#include "mel.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef HAAS_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace {

#ifndef HAAS_USE_ACCELERATE
// In-place iterative radix-2 FFT (n a power of two), double precision; `twiddle[k]` is
// exp(-2 pi i k / n) for k < n / 2.
void fft(std::vector<std::complex<double>> &a, const std::vector<std::complex<double>> &twiddle) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const size_t step = n / len;
        for (size_t i = 0; i < n; i += len) {
            for (size_t k = 0; k < len / 2; ++k) {
                const std::complex<double> u = a[i + k], v = a[i + k + len / 2] * twiddle[k * step];
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
            }
        }
    }
}
#endif

}  // namespace

std::vector<float> log_mel(const Model &model, const std::vector<float> &audio, int &frames) {
    const Hparams &hp = model.hp;
    const int n = (int)audio.size(), n_fft = hp.n_fft, n_bins = n_fft / 2 + 1, n_mels = hp.n_mels;
    frames = n / hp.hop_length;
    if (frames < 2) throw std::runtime_error("audio is too short");

    // Pre-emphasis in float, as torch does.
    std::vector<float> x(n);
    x[0] = audio[0];
    for (int i = 1; i < n; ++i) x[i] = audio[i] - hp.preemph * audio[i - 1];

    const int pad = n_fft / 2, win_offset = (n_fft - hp.win_length) / 2;
    std::vector<float> mel((size_t)frames * n_mels);
    std::vector<double> power(n_bins);

#ifdef HAAS_USE_ACCELERATE
    const vDSP_Length log2n = (vDSP_Length)std::lrint(std::log2((double)n_fft));
    FFTSetupD setup = (FFTSetupD)model.fft_setup;
    const int half = n_fft / 2;
    std::vector<double> realp(half), imagp(half), frame(n_fft);
    DSPDoubleSplitComplex split{realp.data(), imagp.data()};
#else
    std::vector<std::complex<double>> buf(n_fft);
#endif

    for (int t = 0; t < frames; ++t) {
        const int base = t * hp.hop_length - pad;
#ifdef HAAS_USE_ACCELERATE
        std::fill(frame.begin(), frame.end(), 0.0);
        const int w_start = std::max(0, -(base + win_offset));
        const int w_end = std::min(hp.win_length, n - (base + win_offset));
        for (int w = w_start; w < w_end; ++w)
            frame[win_offset + w] = (double)x[base + win_offset + w] * (double)model.window[w];
        vDSP_ctozD((const DSPDoubleComplex *)frame.data(), 2, &split, 1, half);
        vDSP_fft_zripD(setup, &split, 1, log2n, kFFTDirection_Forward);
        // vDSP_fft_zripD scales forward real FFT outputs by 2; divide power by 4.
        power[0] = 0.25 * realp[0] * realp[0];
        power[half] = 0.25 * imagp[0] * imagp[0];
        for (int k = 1; k < half; ++k) power[k] = 0.25 * (realp[k] * realp[k] + imagp[k] * imagp[k]);
        if (hp.mag_power != 2.0f) {
            const double p = 0.5 * (double)hp.mag_power;
            for (int k = 0; k < n_bins; ++k) power[k] = std::pow(power[k], p);
        }
#else
        std::fill(buf.begin(), buf.end(), std::complex<double>(0.0, 0.0));
        const int w_start = std::max(0, -(base + win_offset));
        const int w_end = std::min(hp.win_length, n - (base + win_offset));
        for (int w = w_start; w < w_end; ++w)
            buf[win_offset + w] = (double)x[base + win_offset + w] * (double)model.window[w];
        fft(buf, model.fft_twiddle);
        for (int k = 0; k < n_bins; ++k) {
            const double mag2 = std::norm(buf[k]);
            power[k] = hp.mag_power == 2.0f ? mag2 : std::pow(std::sqrt(mag2), (double)hp.mag_power);
        }
#endif
        float *mel_row = &mel[(size_t)t * n_mels];
        for (int m = 0; m < n_mels; ++m) {
            const float *f = &model.fb[(size_t)m * n_bins];
            const int k0 = model.fb_first[m], k1 = model.fb_last[m];
            double acc = 0.0;
            for (int k = k0; k < k1; ++k) acc += (double)f[k] * power[k];
            const float v = (float)acc;
            mel_row[m] = hp.log_guard_clamp ? std::log(std::max(v, hp.log_guard)) : std::log(v + hp.log_guard);
        }
    }

    // Per-feature normalisation over the valid frames (accumulated over time in cache-friendly order).
    std::vector<double> sum(n_mels, 0.0), sq(n_mels, 0.0);
    for (int t = 0; t < frames; ++t) {
        const float *row = &mel[(size_t)t * n_mels];
        for (int m = 0; m < n_mels; ++m) sum[m] += row[m];
    }
    std::vector<float> mean(n_mels);
    for (int m = 0; m < n_mels; ++m) mean[m] = (float)(sum[m] / frames);
    for (int t = 0; t < frames; ++t) {
        const float *row = &mel[(size_t)t * n_mels];
        for (int m = 0; m < n_mels; ++m) {
            const double d = (double)row[m] - sum[m] / frames;
            sq[m] += d * d;
        }
    }
    std::vector<float> inv_std(n_mels);
    for (int m = 0; m < n_mels; ++m)
        inv_std[m] = 1.0f / ((float)std::sqrt(sq[m] / (frames - 1)) + hp.normalize_eps);
    for (int t = 0; t < frames; ++t) {
        float *row = &mel[(size_t)t * n_mels];
        for (int m = 0; m < n_mels; ++m) row[m] = (row[m] - mean[m]) * inv_std[m];
    }
    return mel;
}
