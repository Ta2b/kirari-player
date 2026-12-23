#include "subs/text_encoding.h"

#include <optional>
#include <string>

#include <catch2/catch_test_macros.hpp>

using kirari::subs::to_utf8;

TEST_CASE("to_utf8: UTF-8 stays as is, BOM removed", "[encoding]") {
  CHECK(to_utf8("caf\xC3\xA9") == "caf\xC3\xA9");
  CHECK(to_utf8("\xEF\xBB\xBF"
                "abc") == "abc");
  CHECK(to_utf8("") == "");
}

TEST_CASE("to_utf8: UTF-16 of both endiannesses, with a surrogate pair", "[encoding]") {
  CHECK(to_utf8(std::string_view("\xFF\xFE"
                                 "a\0\xE9\0",
                                 6)) == "a\xC3\xA9");
  CHECK(to_utf8(std::string_view("\xFE\xFF\0a\0\xE9", 6)) == "a\xC3\xA9");
  CHECK(to_utf8(std::string_view("\xFF\xFE\x3D\xD8\x00\xDE", 6)) == "\xF0\x9F\x98\x80");
}

TEST_CASE("to_utf8: a text that is not UTF-8 is read as Windows-1252", "[encoding]") {
  CHECK(to_utf8("caf\xE9") == "caf\xC3\xA9");
  CHECK(to_utf8("\x93quoi\x94") == "\xE2\x80\x9Cquoi\xE2\x80\x9D");
  CHECK(to_utf8("\x80") == "\xE2\x82\xAC");
}

TEST_CASE("to_utf8: RFC 3629 and legacy encodings (P3.74)", "[encoding]") {
  // Overlong forms and half surrogates: not UTF-8, read as Windows-1252.
  CHECK(to_utf8("\xE0\x80\xAF") == "\xC3\xA0\xE2\x82\xAC\xC2\xAF");
  CHECK(to_utf8("\xED\xA0\x80") != "\xED\xA0\x80");
  // こんにちは in Shift-JIS, 你好世界 in GBK and in Big5, Привет мир in CP1251.
  const std::string japanese = "\x82\xb1\x82\xf1\x82\xc9\x82\xbf\x82\xcd";
  CHECK(to_utf8(japanese) == "\xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf");
  CHECK(to_utf8("\xc4\xe3\xba\xc3\xca\xc0\xbd\xe7", "chs") ==
        "\xe4\xbd\xa0\xe5\xa5\xbd\xe4\xb8\x96\xe7\x95\x8c");
  CHECK(to_utf8("\xa7\x41\xa6\x6e\xa5\x40\xac\xc9") == "\xe4\xbd\xa0\xe5\xa5\xbd\xe4\xb8\x96\xe7\x95\x8c");
  // CP950 ETEN extensions (碁 at F9D6, € at A3E1), decoded as Windows does.
  CHECK(to_utf8("\xa7\x41\xf9\xd6\xa3\xe1", "cht") == "\xe4\xbd\xa0\xe7\xa2\x81\xe2\x82\xac");
  CHECK(to_utf8("\xcf\xf0\xe8\xe2\xe5\xf2 \xec\xe8\xf0") ==
        "\xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82 \xd0\xbc\xd0\xb8\xd1\x80");
  CHECK(to_utf8("caf\xE9 cr\xE8me") == "caf\xC3\xA9 cr\xC3\xA8me");
  CHECK(to_utf8("l'\xE9t\xE9 dernier, d\xE9j\xE0 vu \xE0 c\xF4t\xE9") ==
        "l'\xC3\xA9t\xC3\xA9 dernier, d\xC3\xA9j\xC3\xA0 vu \xC3\xA0 c\xC3\xB4t\xC3\xA9");
}

namespace {

// 안녕하세요, 여러분. 오늘 날씨가 정말 좋네요. in EUC-KR; こんにちは、みなさん。今日はいい天気ですね。 in
// EUC-JP; 你好，我們今天去看電影吧。 in Big5. Encoded by Python ("…".encode('euc_kr'), 'euc_jp', 'big5').
const std::string kEucKr =
    "\xbe\xc8\xb3\xe7\xc7\xcf\xbc\xbc\xbf\xe4\x2c\x20\xbf\xa9\xb7\xaf\xba\xd0\x2e\x20\xbf\xc0\xb4\xc3\x20\xb3"
    "\xaf"
    "\xbe\xbe\xb0\xa1\x20\xc1\xa4\xb8\xbb\x20\xc1\xc1\xb3\xd7\xbf\xe4\x2e";
const std::string kKo =
    "\xec\x95\x88\xeb\x85\x95\xed\x95\x98\xec\x84\xb8\xec\x9a\x94\x2c\x20\xec\x97\xac\xeb\x9f\xac\xeb\xb6\x84"
    "\x2e"
    "\x20\xec\x98\xa4\xeb\x8a\x98\x20\xeb\x82\xa0\xec\x94\xa8\xea\xb0\x80\x20\xec\xa0\x95\xeb\xa7\x90\x20\xec"
    "\xa2"
    "\x8b\xeb\x84\xa4\xec\x9a\x94\x2e";
const std::string kEucJp =
    "\xa4\xb3\xa4\xf3\xa4\xcb\xa4\xc1\xa4\xcf\xa1\xa2\xa4\xdf\xa4\xca\xa4\xb5\xa4\xf3\xa1\xa3\xba\xa3\xc6\xfc"
    "\xa4"
    "\xcf\xa4\xa4\xa4\xa4\xc5\xb7\xb5\xa4\xa4\xc7\xa4\xb9\xa4\xcd\xa1\xa3";
const std::string kJa =
    "\xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf\xe3\x80\x81\xe3\x81\xbf\xe3\x81\xaa\xe3\x81"
    "\x95"
    "\xe3\x82\x93\xe3\x80\x82\xe4\xbb\x8a\xe6\x97\xa5\xe3\x81\xaf\xe3\x81\x84\xe3\x81\x84\xe5\xa4\xa9\xe6\xb0"
    "\x97"
    "\xe3\x81\xa7\xe3\x81\x99\xe3\x81\xad\xe3\x80\x82";
const std::string kBig5 =
    "\xa7\x41\xa6\x6e\xa1\x41\xa7\xda\xad\xcc\xa4\xb5\xa4\xd1\xa5\x68\xac\xdd\xb9\x71\xbc\x76\xa7\x61\xa1"
    "\x43";
const std::string kTw =
    "\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x8c\xe6\x88\x91\xe5\x80\x91\xe4\xbb\x8a\xe5\xa4\xa9\xe5\x8e\xbb\xe7\x9c"
    "\x8b"
    "\xe9\x9b\xbb\xe5\xbd\xb1\xe5\x90\xa7\xe3\x80\x82";

// A one-line SRT, in UTF-16 without BOM, from its UTF-8 (BMP only).
std::string utf16_srt(const std::string& utf8_line, bool big_endian) {
  const std::u32string line = [&] {
    std::u32string out;
    for (std::size_t i = 0; i < utf8_line.size();) {
      const auto b = static_cast<unsigned char>(utf8_line[i]);
      const std::size_t n = b < 0x80 ? 1 : b < 0xE0 ? 2 : 3;
      char32_t code = n == 1 ? b : n == 2 ? b & 0x1F : b & 0x0F;
      for (std::size_t k = 1; k < n; ++k)
        code = (code << 6) | (static_cast<unsigned char>(utf8_line[i + k]) & 0x3F);
      out.push_back(code);
      i += n;
    }
    return out;
  }();
  const std::u32string text = U"1\n00:00:01,000 --> 00:00:03,000\n" + line + U"\n";
  std::string bytes;
  for (const char32_t c : text) {
    const auto hi = static_cast<char>(c >> 8);
    const auto lo = static_cast<char>(c & 0xFF);
    bytes += big_endian ? std::string{hi, lo} : std::string{lo, hi};
  }
  return bytes;
}

}  // namespace

TEST_CASE("to_utf8: Korean EUC-KR, with or without a hint (A17-03)", "[encoding]") {
  CHECK(to_utf8(kEucKr) == kKo);
  CHECK(to_utf8(kEucKr, "ko") == kKo);
  CHECK(to_utf8(kEucKr, "kor.forced") == kKo);
}

TEST_CASE("to_utf8: Japanese EUC-JP, with or without a hint (A17-03)", "[encoding]") {
  CHECK(to_utf8(kEucJp) == kJa);
  CHECK(to_utf8(kEucJp, "ja") == kJa);  // the "ja" hint proposes Shift-JIS then EUC-JP
  CHECK(to_utf8(kEucJp, "jpn") == kJa);
}

// A circled digit is outside JIS X 0208, where EUC-JP proper stops.
TEST_CASE("to_utf8: Japanese EUC-JP with the characters of row 13", "[encoding]") {
  CHECK(to_utf8(kEucJp + "\xad\xa1", "ja") == kJa + "\xe2\x91\xa0");
  CHECK(to_utf8(kEucJp + "\xad\xa1") == kJa + "\xe2\x91\xa0");
}

TEST_CASE("to_utf8: a Big5 named .zh stays Big5 (A17-03)", "[encoding]") {
  CHECK(to_utf8(kBig5) == kTw);
  CHECK(to_utf8(kBig5, "zh") == kTw);
  CHECK(to_utf8(kBig5, "zh_TW") == kTw);
  CHECK(to_utf8(kBig5, "chs&jpn.forced") == kTw);
}

TEST_CASE("to_utf8: the hint is read in every suffix (A17-03)", "[encoding]") {
  const std::string gbk = "\xc4\xe3\xba\xc3\xca\xc0\xbd\xe7";  // 你好世界
  const std::string world = "\xe4\xbd\xa0\xe5\xa5\xbd\xe4\xb8\x96\xe7\x95\x8c";
  CHECK(to_utf8(gbk, "chs.forced") == world);
  CHECK(to_utf8(gbk, "chs&jpn") == world);
  CHECK(to_utf8(gbk, "zh_CN") == world);
}

TEST_CASE("to_utf8: a hint that does not decode lets the shape of the bytes decide (A17-03)", "[encoding]") {
  // A Shift-JIS SRT named .euc-jp: EUC-JP refuses the 0x82 leads, the shape of the bytes takes over.
  const std::string japanese = "\x82\xb1\x82\xf1\x82\xc9\x82\xbf\x82\xcd";
  CHECK(to_utf8(japanese, "euc-jp") == "\xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf");
}

TEST_CASE("to_utf8: UTF-16 without BOM, little and big endian (A17-04)", "[encoding]") {
  CHECK(to_utf8(utf16_srt(kJa, false)).find(kJa) != std::string::npos);
  CHECK(to_utf8(utf16_srt(kJa, true)).find(kJa) != std::string::npos);
  CHECK(to_utf8(utf16_srt("caf\xc3\xa9", false)) == "1\n00:00:01,000 --> 00:00:03,000\ncaf\xc3\xa9\n");
}

TEST_CASE("to_utf8: a UTF-16 half pair gives U+FFFD (A17-04)", "[encoding]") {
  const std::string lone("\xFF\xFE\x00\xD8\x41\x00", 6);  // BOM, lone D800, 'A'
  CHECK(to_utf8(lone) ==
        "\xEF\xBF\xBD"
        "A");
  const std::string low("\xFF\xFE\x00\xDC", 4);  // lone DC00
  CHECK(to_utf8(low) == "\xEF\xBF\xBD");
  const std::string cut("\xFF\xFE\x41\x00\x3D\xD8", 6);  // 'A', then a cut surrogate lead
  CHECK(to_utf8(cut) == "A\xEF\xBF\xBD");
}

// The file name names a language that does not have its Windows-125x.
TEST_CASE("to_utf8: single-language code pages, taken from the name's hint", "[encoding]") {
  CHECK(to_utf8("za\xBF\xF3\xB3\xE6", "pl") == "za\xC5\xBC\xC3\xB3\xC5\x82\xC4\x87");  // zażółć, CP1250
  CHECK(to_utf8("\xDD\xFE\xFC\xF0\xFD\xFE", "tr") ==
        "\xC4\xB0\xC5\x9F\xC3\xBC\xC4\x9F\xC4\xB1\xC5\x9F");  // CP1254
  CHECK(to_utf8("\xE1\xE2", "el") == "\xCE\xB1\xCE\xB2");     // αβ, CP1253
}

TEST_CASE("to_utf8: a byte without a character in a single-byte code page does not lose the text (C34-07)",
          "[encoding]") {
  // "Привет" in CP1251, then 0x98, an undefined CP1251 slot: before, iconv refused everything and the text
  // fell back to Windows-1252 ("Ïðèâåò˜") under Linux only.
  const std::string bytes = "\xCF\xF0\xE8\xE2\xE5\xF2\x98";
  CHECK(kirari::subs::to_utf8(bytes, "ep01.ru.srt").starts_with("Привет"));
  // Greek (CP1253, 0xAA undefined): the rest of the text is kept.
  CHECK(kirari::subs::to_utf8("\xE3\xE5\xE9\xDC\xAA", "ep01.el.srt").starts_with("γειά"));
}

// A single faulty byte does not make a UTF-8 file a legacy encoding.
TEST_CASE("to_utf8: UTF-8 with a faulty byte stays UTF-8, the byte becomes U+FFFD", "[encoding]") {
  std::string japanese;
  for (int i = 0; i < 200; ++i)
    japanese += "\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF";  // こんにちは
  std::string damaged = japanese;
  damaged[300] = '\xFF';
  const std::string repaired = to_utf8(damaged);
  CHECK(repaired.starts_with(japanese.substr(0, 300 - 3)));
  CHECK(repaired.ends_with(japanese.substr(japanese.size() - 300)));
  CHECK(repaired.find("\xEF\xBF\xBD") != std::string::npos);
  CHECK(repaired.find("\xC3\xA3") == std::string::npos);  // no "ã": this is not Windows-1252
  // A legacy file without any valid UTF-8 sequence keeps the guess.
  CHECK(to_utf8("caf\xE9 cr\xE8me") == "caf\xC3\xA9 cr\xC3\xA8me");
}

// A short file of signs or songs cut in the middle of a character: nothing else in it leaves UTF-8.
TEST_CASE("to_utf8: a short UTF-8 text with one faulty character stays UTF-8", "[encoding]") {
  const std::string cut = "D\xC3\xA9j\xC3\xA0 vu, tr\xC3\xA8s bien, \xC3";
  CHECK(to_utf8(cut) == "Déjà vu, très bien, \xEF\xBF\xBD");
  // こんにちは whose last character lost its third byte.
  const std::string japanese = "\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81";
  CHECK(to_utf8(japanese).starts_with("こんにち\xEF\xBF\xBD"));
  // A Windows-1252 text where one capital before a quotation mark reads as UTF-8 stays Windows-1252.
  CHECK(to_utf8("\xAB C'\xC9TAIT L'\xC9T\xC9\xBB, a-t-il dit") == "« C'ÉTAIT L'ÉTÉ», a-t-il dit");
}

TEST_CASE("single_byte_char: a cell without a character becomes U+FFFD on both systems (C34-07)",
          "[encoding]") {
  using kirari::subs::single_byte_char;
  CHECK(single_byte_char(0xE3, U'γ') == U'γ');  // γ in CP1253
  CHECK(single_byte_char(0x41, U'A') == U'A');
  // Refused (MB_ERR_INVALID_CHARS, iconv), in the private use area (Windows, CP1253 0xAA) or as a C1 control
  // (Windows, CP1251 0x98): U+FFFD.
  CHECK(single_byte_char(0xAA, std::nullopt) == U'�');
  CHECK(single_byte_char(0xAA, U'') == U'�');
  CHECK(single_byte_char(0x98, U'\u0098') == U'�');
  // A defined character beyond U+00FF stays itself (CP1252 0x80: €).
  CHECK(single_byte_char(0x80, U'€') == U'€');
}

TEST_CASE("to_utf8: curly apostrophes stay Windows-1252 (F32-03)", "[encoding]") {
  const std::string_view line = "I don\x92t know. It\x92s fine, we\x92re here, you\x92ll see.";
  const std::string expected =
      "I don\xE2\x80\x99t know. It\xE2\x80\x99s fine, we\xE2\x80\x99re here, "
      "you\xE2\x80\x99ll see.";
  CHECK(to_utf8(line) == expected);
  CHECK(to_utf8(line, "en") == expected);
  CHECK(to_utf8(line, "eng.forced") == expected);
}
