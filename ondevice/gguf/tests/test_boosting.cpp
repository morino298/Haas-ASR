// Unit tests for GGUF custom vocabulary, boosting guard, and StreamGuard.
// Mirrors tests/test_vocabulary.py and VocabularyTests.swift.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "boosting.h"

namespace {

int g_failed = 0;

void check(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failed;
    }
}

void check_eq(const std::string &got, const std::string &want, int line) {
    if (got != want) {
        std::fprintf(stderr, "FAIL line %d: got '%s', want '%s'\n", line, got.c_str(), want.c_str());
        ++g_failed;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)
#define CHECK_EQ(got, want) check_eq((got), (want), __LINE__)

Vocabulary make_vocab(const std::vector<std::string> &specs) { return Vocabulary::parse(specs); }

}  // namespace

int main() {
    // Parse with ASCII + Japanese IME separators
    {
        auto v = Vocabulary::parse({"Haas=ハース,はーす", "AIモデル", "Haas＝ハウス、ハス，ハァス"}, 3.0f);
        CHECK(v.alpha() == 3.0f);
        CHECK_EQ(v.format("ハース、ハウス、ハァスとai モデル"), "Haas、Haas、HaasとAIモデル");
    }

    // Size-adaptive default_alpha + validation
    {
        CHECK(Vocabulary::default_alpha(1) == 2.0f);
        CHECK(Vocabulary::default_alpha(20) == 2.0f);
        CHECK(Vocabulary::default_alpha(21) == 1.99f);
        CHECK(Vocabulary::default_alpha(100) == 1.63f);
        CHECK(Vocabulary::default_alpha(171) == 1.50f);
        CHECK(Vocabulary::default_alpha(500) == 1.25f);
        CHECK(Vocabulary::default_alpha(1000) == 1.25f);
        for (float bad : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
            bool threw = false;
            try {
                Vocabulary({{"Haas", {"ハース"}}}, bad);
            } catch (const std::runtime_error &) {
                threw = true;
            }
            CHECK(threw);
        }
    }

    // Matching: width, case, spacing, hiragana written form, katakana boundaries, filler ー
    {
        auto v = make_vocab({"Haas=ハース", "有難う=ありがとう", "AIモデル"});
        CHECK_EQ(v.format("ＨＡＡＳ、アリガトウ、ハースさん、ai モデルです"),
                 "Haas、有難う、Haasさん、AIモデルです");
        CHECK(v.find("haasten").empty());
        auto g = make_vocab({"ありがとう"});
        CHECK(g.find("アリガトウ").size() == 1);
        CHECK(make_vocab({"NeMo=ニモ", "濱田=ハマダ"}).find("間にも私はまだ").empty());
        CHECK(make_vocab({"Ruff=ラフ", "Bun=バン", "freee=フリー"})
                  .find("棒グラフとバングラデシュとフリーダイヤル")
                  .empty());
        auto haas = make_vocab({"Haas=ハース"});
        auto m1 = haas.find("えーハースです");
        CHECK(m1.size() == 1 && m1[0].start == 2 && m1[0].end == 5);
        CHECK(haas.find("あーハース").size() == 1);
        CHECK(haas.find("スーパーハース").empty());
        auto coffee = make_vocab({"コーヒー=こーひー"});
        auto m2 = coffee.find("こーひーカップ");
        CHECK(m2.size() == 1 && m2[0].start == 0 && m2[0].end == 4);
    }

    // Unfinished boundary handling
    {
        auto v = make_vocab({"Haas=ハース", "Hearst=ハースト", "AI"});
        CHECK(v.unfinished("今日も") == 3);
        CHECK(v.unfinished("今日は") == 3);
        CHECK(v.unfinished("今日はハ") == 3);
        CHECK(v.unfinished("今日はハース") == 3);
        CHECK(v.unfinished("今日はハーストです") == 9);
        CHECK(v.unfinished("my ai") == 3);
        CHECK(v.unfinished("my ai.") == 6);
    }

    // Guarded: an edit is kept whole or not at all; commas and fillers at its edges; an edit
    // that would drop or rewrite unrelated words is refused
    {
        auto haas = make_vocab({"Haas=ハース"});
        CHECK_EQ(guarded_text("はすです", "ハースです", haas), "ハースです");
        CHECK_EQ(guarded_text("ハスの最新", "ハース最新", haas), "ハース最新");
        CHECK_EQ(guarded_text("そうですね", "そうハー", haas), "そうですね");
        CHECK_EQ(guarded_text("ハスのデモです", "ハースです", haas), "ハースのデモです");
        CHECK_EQ(guarded_text("えーハスです", "えーハースです", haas), "えーハースです");
        CHECK_EQ(guarded_text("これは、はすです", "これはハースです", haas), "これはハースです");
        CHECK_EQ(guarded_text("バージョン1.5の話", "ハースの話", haas), "バージョン1.5の話");

        auto ti = make_vocab({"サードインテリジェンス"});
        CHECK_EQ(guarded_text("サートインスです", "サードインテリジェンスです", ti), "サートインスです");

        auto sky = make_vocab({"東京スカイツリー"});
        CHECK_EQ(guarded_text("東京ツリーに行く", "東京スカイツリーに行く", sky), "東京スカイツリーに行く");

        auto tp = make_vocab({"テストプログラム"});
        CHECK_EQ(guarded_text("テストで勝った", "テストプログラムで勝った", tp), "テストで勝った");
        CHECK_EQ(guarded_text("テストにで勝った", "テストプログラムで勝った", tp), "テストにで勝った");

        auto kt = make_vocab({"今日テスト"});
        CHECK_EQ(guarded_text("今日は、よい天気です", "今日テスト天気です", kt),
                 "今日は、よい天気です");

        auto st = make_vocab({"新東京"});
        CHECK_EQ(guarded_text("きょうはあさからとてもよい天気です", "新東京天気です", st),
                 "きょうはあさからとてもよい天気です");

        CHECK_EQ(guarded_text("エーダブリューエスを使う", "awsを使う", make_vocab({"AWS"})), "awsを使う");
        CHECK_EQ(guarded_text("ダブリューエイチオーの発表", "whoの発表", make_vocab({"WHO"})), "whoの発表");
        CHECK_EQ(guarded_text("じんこうちのうがっかいの人", "人工知能学会の人", make_vocab({"人工知能学会"})),
                 "人工知能学会の人");
        CHECK_EQ(guarded_text("音声認織の話", "おんせいにんしきの話", make_vocab({"音声認識=おんせいにんしき"})),
                 "おんせいにんしきの話");
        CHECK_EQ(guarded_text("gbtを使う", "ジーピーティーを使う", make_vocab({"GPT=ジーピーティー"})),
                 "ジーピーティーを使う");
    }

    // StreamGuard: monotonic settling, katakana run & filler ー
    {
        auto haas = make_vocab({"Haas=ハース"});
        StreamGuard sg(haas);
        CHECK_EQ(sg.update("これはハ", "これはハー", true), "これは");
        CHECK_EQ(sg.update("これはハスです。", "これはハースです。", true), "これはHaasです。");
        CHECK_EQ(sg.finish("これはハスです。", "これはハースです。", true), "これはHaasです。");

        auto freee = make_vocab({"freee=フリー"});
        StreamGuard sgk(freee);
        CHECK_EQ(sgk.update("フリー", "フリー", true), "");
        CHECK_EQ(sgk.finish("フリーダムです", "フリーダムです", true), "フリーダムです");

        StreamGuard sgf(haas);
        CHECK_EQ(sgf.update("えーハスです", "えーハースです", true), "えーHaasです");
        CHECK_EQ(sgf.finish("えーハスです。", "えーハースです。", true), "えーHaasです。");
    }

    if (g_failed) {
        std::fprintf(stderr, "%d test(s) FAILED\n", g_failed);
        return 1;
    }
    std::printf("test_gguf_boosting: ALL PASSED\n");
    return 0;
}
