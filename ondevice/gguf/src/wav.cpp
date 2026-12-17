#include "wav.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

uint16_t u16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }
uint32_t u32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }

constexpr uint16_t FORMAT_PCM = 1, FORMAT_FLOAT = 3, FORMAT_EXTENSIBLE = 0xFFFE;

}  // namespace

std::vector<float> read_wav(const std::string &path, int sample_rate) {
    auto fail = [&](const std::string &msg) { throw std::runtime_error(path + ": " + msg); };
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot open");
    const std::vector<uint8_t> file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (file.size() < 12 || std::memcmp(file.data(), "RIFF", 4) || std::memcmp(file.data() + 8, "WAVE", 4))
        fail("not a RIFF/WAVE file");

    uint16_t format = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    const uint8_t *data = nullptr;
    size_t data_size = 0;
    for (size_t pos = 12; pos + 8 <= file.size();) {
        const uint8_t *chunk = file.data() + pos;
        const size_t size = u32(chunk + 4), body = pos + 8;
        // Compared against what is left, so a huge size cannot wrap around.
        const bool truncated = size > file.size() - body;
        if (truncated && std::memcmp(chunk, "data", 4)) fail("truncated chunk");
        if (!std::memcmp(chunk, "fmt ", 4)) {
            if (size < 16) fail("bad fmt chunk");
            format = u16(chunk + 8), channels = u16(chunk + 10), rate = u32(chunk + 12), bits = u16(chunk + 22);
            if (format == FORMAT_EXTENSIBLE) {
                if (size < 40) fail("bad extensible fmt chunk");
                format = u16(chunk + 8 + 24);  // the sub-format GUID starts with the format code
            }
        } else if (!std::memcmp(chunk, "data", 4)) {
            data = chunk + 8;
            data_size = std::min(size, file.size() - body);  // tolerate a streamed (unfinished) size
        }
        if (truncated) break;  // a data chunk that runs to the end of the file
        pos = body + size + (size & 1);
    }
    if (!format) fail("no fmt chunk");
    if (!data) fail("no data chunk");
    if (channels != 1) fail(std::to_string(channels) + " channels; only mono is supported");
    if ((int)rate != sample_rate)
        fail(std::to_string(rate) + " Hz; resample to " + std::to_string(sample_rate) + " Hz first");

    std::vector<float> audio;
    if (format == FORMAT_PCM && bits == 16) {
        audio.resize(data_size / 2);
        for (size_t i = 0; i < audio.size(); ++i) audio[i] = (int16_t)u16(data + 2 * i) / 32768.0f;
    } else if (format == FORMAT_FLOAT && bits == 32) {
        audio.resize(data_size / 4);
        std::memcpy(audio.data(), data, audio.size() * 4);  // little-endian hosts only
    } else {
        fail("encoding " + std::to_string(format) + " with " + std::to_string(bits) +
             " bits; only 16-bit PCM or 32-bit float is supported");
    }
    return audio;
}
