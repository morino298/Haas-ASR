// Unit tests for the WAV reader on malformed files, and for the text helpers the loader
// uses to check the vocabulary.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "text.h"
#include "wav.h"

namespace {

int g_failed = 0;

void check(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failed;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void put_u16(std::string &out, uint16_t v) {
    out.push_back((char)(v & 0xFF));
    out.push_back((char)(v >> 8));
}

void put_u32(std::string &out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((char)((v >> (8 * i)) & 0xFF));
}

std::string chunk(const std::string &id, const std::string &body, uint32_t declared_size) {
    std::string out = id;
    put_u32(out, declared_size);
    return out + body;
}

std::string chunk(const std::string &id, const std::string &body) {
    return chunk(id, body, (uint32_t)body.size()) + (body.size() % 2 ? std::string(1, '\0') : "");
}

std::string fmt_pcm16(uint32_t rate = 16000, uint16_t channels = 1) {
    std::string body;
    put_u16(body, 1);  // PCM
    put_u16(body, channels);
    put_u32(body, rate);
    put_u32(body, rate * channels * 2);
    put_u16(body, (uint16_t)(channels * 2));
    put_u16(body, 16);
    return chunk("fmt ", body);
}

std::string riff(const std::string &chunks) {
    std::string out = "RIFF";
    put_u32(out, (uint32_t)(4 + chunks.size()));
    return out + "WAVE" + chunks;
}

std::string samples(const std::vector<int16_t> &values) {
    std::string out;
    for (int16_t v : values) put_u16(out, (uint16_t)v);
    return out;
}

struct Result {
    bool ok = false;
    std::vector<float> audio;
    std::string error;
};

Result read(const std::filesystem::path &dir, const std::string &bytes) {
    const std::string path = (dir / "case.wav").string();
    std::ofstream(path, std::ios::binary).write(bytes.data(), (std::streamsize)bytes.size());
    Result r;
    try {
        r.audio = read_wav(path, 16000);
        r.ok = true;
    } catch (const std::runtime_error &e) {
        r.error = e.what();
    }
    return r;
}

bool mentions(const Result &r, const std::string &what) {
    return !r.ok && r.error.find(what) != std::string::npos;
}

}  // namespace

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "haas_gguf_test_files";
    std::filesystem::create_directories(dir);
    const std::string pcm = samples({0, 16384, -32768, 32767});

    // A well-formed file, with an odd-sized chunk (and its padding byte) before the data.
    {
        const Result r = read(dir, riff(fmt_pcm16() + chunk("LIST", "abc") + chunk("data", pcm)));
        CHECK(r.ok && r.audio.size() == 4);
        CHECK(r.ok && r.audio[1] == 0.5f && r.audio[2] == -1.0f);
    }
    // A data chunk whose size runs past the end (a recording cut short, or a streamed file
    // that declares the largest size): what is there is read.
    {
        CHECK(read(dir, riff(fmt_pcm16() + chunk("data", pcm, 1000))).audio.size() == 4);
        CHECK(read(dir, riff(fmt_pcm16() + chunk("data", pcm, 0xFFFFFFFFu))).audio.size() == 4);
        CHECK(read(dir, riff(fmt_pcm16() + chunk("data", "", 0xFFFFFFFFu))).audio.empty());
    }
    // Any other chunk that runs past the end is refused, whatever size it declares.
    {
        CHECK(mentions(read(dir, riff(fmt_pcm16() + chunk("LIST", "abc", 1000))), "truncated chunk"));
        CHECK(mentions(read(dir, riff(fmt_pcm16() + chunk("LIST", "abc", 0xFFFFFFFFu))), "truncated chunk"));
        CHECK(mentions(read(dir, riff(fmt_pcm16() + chunk("LIST", "", 0xFFFFFFF8u))), "truncated chunk"));
        CHECK(mentions(read(dir, riff(chunk("fmt ", std::string(4, '\0'), 16))), "truncated chunk"));
    }
    // Files that are not usable input.
    {
        CHECK(mentions(read(dir, "RIFF"), "not a RIFF/WAVE file"));
        CHECK(mentions(read(dir, riff("")), "no fmt chunk"));
        CHECK(mentions(read(dir, riff(chunk("fmt ", std::string(8, '\0')))), "bad fmt chunk"));
        CHECK(mentions(read(dir, riff(fmt_pcm16())), "no data chunk"));
        CHECK(mentions(read(dir, riff(fmt_pcm16(8000) + chunk("data", pcm))), "resample"));
        CHECK(mentions(read(dir, riff(fmt_pcm16(16000, 2) + chunk("data", pcm))), "only mono"));
    }
    std::filesystem::remove_all(dir);

    // Byte pieces: exactly "<0xNN>" with two hexadecimal digits.
    {
        CHECK(txt::is_byte_piece("<0x00>") && txt::is_byte_piece("<0xE3>") && txt::is_byte_piece("<0xff>"));
        CHECK(!txt::is_byte_piece("") && !txt::is_byte_piece("<0x>") && !txt::is_byte_piece("<0xE>"));
        CHECK(!txt::is_byte_piece("<0xG0>") && !txt::is_byte_piece("<0xE3") && !txt::is_byte_piece("<0xE3>>"));
        CHECK(!txt::is_byte_piece("a") && !txt::is_byte_piece("0xE3>>"));
    }
    // UTF-8: lengths of valid sequences, 0 for what is not one; invalid bytes become U+FFFD.
    {
        CHECK(txt::utf8_char_len(std::string("a"), 0) == 1);
        CHECK(txt::utf8_char_len(std::string("\xE3\x81\x82"), 0) == 3);
        CHECK(txt::utf8_char_len(std::string("\xF0\x9F\x98\x80"), 0) == 4);
        CHECK(txt::utf8_char_len(std::string("\xE3\x81"), 0) == 0);      // truncated
        CHECK(txt::utf8_char_len(std::string("\xC0\x80"), 0) == 0);      // overlong
        CHECK(txt::utf8_char_len(std::string("\xED\xA0\x80"), 0) == 0);  // a surrogate
        CHECK(txt::utf8_char_len(std::string("\xF4\x90\x80\x80"), 0) == 0);  // past U+10FFFF
        const std::u32string u = txt::utf8_to_u32("a\xE3\x81\x82\xFF" "b");
        CHECK(u == std::u32string(U"aあ�" U"b"));
        CHECK(txt::u32_to_utf8(u) == "a\xE3\x81\x82\xEF\xBF\xBD" "b");
        CHECK(txt::is_space_cp(U' ') && txt::is_space_cp(0x3000) && !txt::is_space_cp(U'a'));
    }

    if (g_failed) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("all file and text tests passed\n");
    return 0;
}
