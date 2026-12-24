// The text of an external subtitle file brought to UTF-8 (text_encoding.h): BOM, repaired UTF-8, UTF-16
// without BOM, then the legacy encodings, chosen by the name's hint and the shape of the bytes. Code pages go
// through the system: MultiByteToWideChar under Windows, iconv elsewhere.
#include "subs/text_encoding.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <string>
#include <vector>

#include "core/text.h"
#include "core/utf8.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <iconv.h>
#endif

namespace kirari::subs {

void append_utf8(std::string& out, char32_t code) {
  if (code < 0x80) {
    out.push_back(static_cast<char>(code));
  } else if (code < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (code >> 6)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  } else if (code < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (code >> 12)));
    out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (code >> 18)));
    out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  }
}

namespace {

// --- UTF-8 ---

// A UTF-8 file that carries a few faulty bytes (cut, two sources pasted together) stays UTF-8: each invalid
// byte becomes U+FFFD. At most 1% faulty high bytes, or in a short text at least three valid sequences per
// damaged character: another encoding hardly ever makes one by chance. Otherwise the encoding guess decides.
std::optional<std::string> repaired_utf8(std::string_view bytes) {
  std::string out;
  out.reserve(bytes.size() + 8);
  std::size_t high = 0;
  std::size_t bad = 0;
  std::size_t good_multibyte = 0;
  std::size_t damaged = 0;  // characters: a cut one leaves up to three faulty bytes in a row
  std::size_t run = 0;
  for (std::size_t i = 0; i < bytes.size();) {
    const std::size_t length = core::utf8_sequence_length(bytes, i);
    if (length == 0) {
      ++high;
      ++bad;
      if (run++ % 3 == 0) ++damaged;
      out += "\xEF\xBF\xBD";
      ++i;
      continue;
    }
    run = 0;
    if (length > 1) {
      high += length;
      ++good_multibyte;
    }
    out.append(bytes.substr(i, length));
    i += length;
  }
  const bool rare = bad * 100 <= high;
  if (good_multibyte == 0 || (!rare && good_multibyte < 3 * damaged)) return std::nullopt;
  return out;
}

// --- Windows-1252 and UTF-16 ---

// Windows-1252 from 0x80 to 0x9F; the rest is Latin-1. The five undefined slots give U+FFFD.
constexpr std::array<char32_t, 32> kCp1252High = {
    0x20AC, 0xFFFD, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160,
    0x2039, 0x0152, 0xFFFD, 0x017D, 0xFFFD, 0xFFFD, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022,
    0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0xFFFD, 0x017E, 0x0178};

std::string from_cp1252(std::string_view bytes) {
  std::string out;
  out.reserve(bytes.size() + bytes.size() / 8);
  for (const char c : bytes) {
    const auto byte = static_cast<unsigned char>(c);
    append_utf8(out, byte >= 0x80 && byte <= 0x9F ? kCp1252High[byte - 0x80] : static_cast<char32_t>(byte));
  }
  return out;
}

std::string from_utf16(std::string_view bytes, bool big_endian) {
  std::string out;
  out.reserve(bytes.size());
  const auto unit = [&](std::size_t at) {
    const auto a = static_cast<unsigned char>(bytes[at]);
    const auto b = static_cast<unsigned char>(bytes[at + 1]);
    return static_cast<char16_t>(big_endian ? (a << 8) | b : (b << 8) | a);
  };
  for (std::size_t i = 0; i + 1 < bytes.size(); i += 2) {
    char32_t code = unit(i);
    if (code >= 0xD800 && code <= 0xDFFF) {
      // A lone surrogate (cut file, faulty editor) has no UTF-8: U+FFFD.
      const char32_t low = i + 3 < bytes.size() ? unit(i + 2) : 0;
      if (code <= 0xDBFF && low >= 0xDC00 && low <= 0xDFFF) {
        code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
        i += 2;
      } else {
        code = 0xFFFD;
      }
    }
    append_utf8(out, code);
  }
  return out;
}

// UTF-16 without BOM, recognized by its alternating zeros over the first 512 bytes: a subtitle text always
// has its timestamps and line breaks in ASCII, so one null byte out of two. Returns the byte order, big
// endian if true.
std::optional<bool> utf16_without_bom(std::string_view bytes) {
  const std::size_t units = std::min<std::size_t>(bytes.size(), 512) / 2;
  std::size_t zero_even = 0, zero_odd = 0;
  for (std::size_t u = 0; u < units; ++u) {
    zero_even += bytes[2 * u] == '\0' ? 1U : 0U;
    zero_odd += bytes[2 * u + 1] == '\0' ? 1U : 0U;
  }
  if (units < 4) return std::nullopt;
  if (zero_odd * 10 >= units * 3 && zero_even * 20 < units) return false;
  if (zero_even * 10 >= units * 3 && zero_odd * 20 < units) return true;
  return std::nullopt;
}

// --- Legacy encodings ---

// A double-byte or Cyrillic legacy encoding, decoded by the system (MultiByteToWideChar, iconv).
struct Legacy {
  unsigned code_page;              // Windows
  const char* name;                // iconv
  const char* fallback = nullptr;  // iconv, when the first name is missing or refuses the text
  // A single-byte page: an undefined slot (CP1251 0x98, CP1253 0xAA) becomes U+FFFD, under iconv as under
  // Windows (single_byte_char), instead of making the whole text refused.
  bool single_byte = false;
};
constexpr Legacy kShiftJis{932, "CP932"};
constexpr Legacy kGbk{936, "GBK"};
// CP950 first: Windows's table, with the ETEN extensions, to decode as it does; BIG5 when the system's iconv
// does not know CP950.
constexpr Legacy kBig5{950, "CP950", "BIG5"};
constexpr Legacy kCp1251{1251, "CP1251", nullptr, true};
constexpr Legacy kEucKr{949, "CP949"};  // CP949 contains EUC-KR
// glibc's EUC-JP stops at the JIS sets: one circled digit would have the whole text refused, then read as
// Chinese. EUC-JP-MS adds Windows's rows, as CP932 does to Shift-JIS.
constexpr Legacy kEucJp{20932, "EUC-JP", "EUC-JP-MS"};
// Single-language pages, never guessed (without a hint the fallback stays Windows-1252), taken when the file
// name names the language: "ep01.pl.srt", "ep01.tr.srt".
constexpr Legacy kCp1250{1250, "CP1250", nullptr,
                         true};  // central Europe: Polish, Czech, Hungarian, Romanian…
constexpr Legacy kCp1253{1253, "CP1253", nullptr, true};  // Greek
constexpr Legacy kCp1254{1254, "CP1254", nullptr, true};  // Turkish
constexpr Legacy kCp1255{1255, "CP1255", nullptr, true};  // Hebrew
constexpr Legacy kCp1256{1256, "CP1256", nullptr, true};  // Arabic, Persian
constexpr Legacy kCp1257{1257, "CP1257", nullptr, true};  // Baltic
constexpr Legacy kCp1258{1258, "CP1258", nullptr, true};  // Vietnamese
constexpr Legacy kCp874{874, "CP874", nullptr, true};     // Thai

bool same(Legacy a, Legacy b) {
  return a.code_page == b.code_page;
}

#ifndef _WIN32
// The text decoded by the system's iconv from encoding name, or nothing: unknown name, bytes refused.
// single_byte: a single-byte page, where a byte without a character becomes U+FFFD (three UTF-8 bytes, no
// more than a character of the page) instead of making the whole text refused. A double-byte page stays
// strict: its refusal serves to guess the encoding.
std::optional<std::string> decode_iconv(std::string_view bytes, const char* name, bool single_byte) {
  iconv_t cd = iconv_open("UTF-8", name);
  // iconv_open's failure: (iconv_t)-1.
  if (cd == reinterpret_cast<iconv_t>(-1)) return std::nullopt;  // NOLINT(performance-no-int-to-ptr)
  constexpr std::string_view kReplacement = "\xEF\xBF\xBD";
  std::string in(bytes);
  std::string out(bytes.size() * 3 + 4, '\0');
  char* src = in.data();
  char* dst = out.data();
  std::size_t left = in.size();
  std::size_t room = out.size();
  bool refused = false;
  while (left > 0) {
    if (iconv(cd, &src, &left, &dst, &room) != static_cast<std::size_t>(-1)) break;
    if (!single_byte || errno != EILSEQ || room < kReplacement.size()) {
      refused = true;
      break;
    }
    dst = std::copy(kReplacement.begin(), kReplacement.end(), dst);
    room -= kReplacement.size();
    ++src;
    --left;
  }
  iconv_close(cd);
  if (refused || left != 0) return std::nullopt;
  out.resize(out.size() - room);
  return out;
}
#endif

#ifdef _WIN32
// A single-byte page, byte by byte: with MB_ERR_INVALID_CHARS, MultiByteToWideChar refuses the whole text for
// a single undefined slot (CP1253 0xAA), and without it it returns it in the private use area or as a C1
// control depending on the page. The table of 256 bytes, built once per text, gives U+FFFD to these slots.
std::string decode_single_byte(std::string_view bytes, unsigned code_page) {
  std::array<char32_t, 256> table{};
  for (std::size_t i = 0; i < table.size(); ++i) {
    const char byte = static_cast<char>(i);
    wchar_t wide = 0;
    const bool ok = MultiByteToWideChar(code_page, MB_ERR_INVALID_CHARS, &byte, 1, &wide, 1) == 1;
    table[i] = single_byte_char(static_cast<unsigned char>(i),
                                ok ? std::optional<char32_t>(static_cast<char32_t>(wide)) : std::nullopt);
  }
  std::string out;
  out.reserve(bytes.size() * 2);
  for (const char byte : bytes) append_utf8(out, table[static_cast<unsigned char>(byte)]);
  return out;
}
#endif

}  // namespace

char32_t single_byte_char(unsigned char byte, std::optional<char32_t> decoded) {
  constexpr char32_t kReplacement = 0xFFFD;
  if (!decoded) return kReplacement;
  const char32_t c = *decoded;
  if (c >= 0xE000 && c <= 0xF8FF) return kReplacement;
  if (byte >= 0x80 && c >= 0x80 && c <= 0x9F) return kReplacement;
  return c;
}

namespace {

std::optional<std::string> decode_legacy(std::string_view bytes, Legacy legacy) {
  if (bytes.empty()) return std::string{};
#ifdef _WIN32
  if (legacy.single_byte) return decode_single_byte(bytes, legacy.code_page);
  const int size = static_cast<int>(bytes.size());
  const int wide =
      MultiByteToWideChar(legacy.code_page, MB_ERR_INVALID_CHARS, bytes.data(), size, nullptr, 0);
  if (wide <= 0) return std::nullopt;
  std::wstring w(static_cast<std::size_t>(wide), L'\0');
  MultiByteToWideChar(legacy.code_page, MB_ERR_INVALID_CHARS, bytes.data(), size, w.data(), wide);
  const int narrow = WideCharToMultiByte(CP_UTF8, 0, w.data(), wide, nullptr, 0, nullptr, nullptr);
  std::string out(static_cast<std::size_t>(narrow), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), wide, out.data(), narrow, nullptr, nullptr);
  return out;
#else
  for (const char* name : {legacy.name, legacy.fallback}) {
    if (name == nullptr) continue;
    if (auto text = decode_iconv(bytes, name, legacy.single_byte)) return text;
  }
  return std::nullopt;
#endif
}

// A legacy encoding and the text it already gave: the guess validates by decoding, the text is not redone.
struct Guess {
  Legacy legacy;
  std::string text;
};

std::optional<Guess> try_decode(std::string_view bytes, Legacy legacy) {
  if (auto text = decode_legacy(bytes, legacy)) return Guess{legacy, *std::move(text)};
  return std::nullopt;
}

// --- File name hint ---

// What a word of the file name says: "ja", "chs", "zh-tw", "cp1251". A language gives its usual encoding and,
// if there is another common one, that one too; an encoding name only gives one.
struct Hint {
  Legacy first;
  std::optional<Legacy> second;
};

// In lowercase, the accented Latin capitals too ("ESPAÑOL"), and with a dash for an underscore.
std::string lowered(std::string_view word) {
  std::string out;
  for (const char c : word) {
    const auto byte = static_cast<unsigned char>(c);
    if (!out.empty() && out.back() == '\xC3' && byte >= 0x80 && byte <= 0x9E && byte != 0x97)
      out.push_back(static_cast<char>(byte + 0x20));
    else
      out.push_back(c == '_' ? '-' : core::ascii_lower(c));
  }
  return out;
}

// The word without what a dash adds to it: "pt" of "pt-br", "french" of "FRENCH-GRP".
std::string_view base_of(std::string_view word) {
  return word.substr(0, word.find('-'));
}

std::optional<Hint> hint_word(std::string_view word) {
  const std::string h = lowered(word);
  // Behind a language spelled out, a dash brings the group ("POLISH-GRP"); "HE-AAC" is not Hebrew.
  const std::string_view spelled = base_of(h).size() > 3 ? base_of(h) : std::string_view(h);
  const auto any = [&](std::initializer_list<std::string_view> names) {
    return std::ranges::contains(names, std::string_view(h)) || std::ranges::contains(names, spelled);
  };
  if (any({"ja", "jp", "jpn", "japanese", "japonais", "japanisch", "japonés", "japones"}))
    return Hint{kShiftJis, kEucJp};
  if (any({"sjis", "shift-jis", "cp932"})) return Hint{kShiftJis, {}};
  if (any({"euc-jp", "eucjp"})) return Hint{kEucJp, {}};
  if (any({"zh-hant", "zh-tw", "zh-hk", "cht", "tc"})) return Hint{kBig5, kGbk};
  if (any({"big5", "cp950"})) return Hint{kBig5, {}};
  if (any({"zh", "zh-hans", "zh-cn", "chi", "zho", "chs", "sc", "chinese", "chinois", "mandarin"}))
    return Hint{kGbk, kBig5};
  if (any({"gbk", "gb2312", "cp936"})) return Hint{kGbk, {}};
  if (any({"ko", "kor", "kr", "euc-kr", "cp949", "uhc", "korean", "coréen", "coreen"}))
    return Hint{kEucKr, {}};
  if (any({"ru", "rus", "uk", "ukr", "bg", "bul", "sr", "be", "cp1251", "windows-1251", "russian", "russe",
           "русский", "Русский"}))
    return Hint{kCp1251, {}};
  if (any({"pl",     "pol",          "cs",     "ces",    "cze",      "hu",    "hun",      "ro",
           "ron",    "rum",          "sk",     "slk",    "hr",       "hrv",   "sl",       "slv",
           "cp1250", "windows-1250", "polish", "polski", "polonais", "czech", "hungarian"}))
    return Hint{kCp1250, {}};
  if (any({"el", "ell", "gre", "cp1253", "windows-1253"})) return Hint{kCp1253, {}};
  if (any({"tr", "tur", "cp1254", "windows-1254", "turkish"})) return Hint{kCp1254, {}};
  if (any({"he", "heb", "iw", "cp1255", "windows-1255"})) return Hint{kCp1255, {}};
  if (any({"ar", "ara", "fa", "fas", "per", "cp1256", "windows-1256", "arabic", "arabe"}))
    return Hint{kCp1256, {}};
  if (any({"et", "est", "lv", "lav", "lt", "lit", "cp1257", "windows-1257"})) return Hint{kCp1257, {}};
  if (any({"vi", "vie", "cp1258", "windows-1258"})) return Hint{kCp1258, {}};
  if (any({"th", "tha", "cp874", "windows-874"})) return Hint{kCp874, {}};
  return std::nullopt;
}

// What a word of a file name is. The languages written in Windows-1252 give no hint, that page being the
// fallback, but they end the title just as well, and media::language_from_title knows the same names.
enum class Suffix : std::uint8_t { Unknown, Mark, Language };

Suffix suffix_word(std::string_view word) {
  const std::string h = lowered(word);
  const std::string_view base = base_of(h);
  constexpr std::string_view kWestern[] = {
      "en",         "eng",       "english",    "anglais",   "englisch",   "inglés",    "ingles",     "vosta",
      "fr",         "fra",       "fre",        "french",    "français",   "francais",  "vf",         "vff",
      "vfq",        "vfi",       "vostfr",     "subfrench", "truefrench", "québécois", "quebecois",  "es",
      "spa",        "esp",       "lat",        "spanish",   "español",    "espanol",   "espagnol",   "latino",
      "castellano", "castilian", "de",         "deu",       "ger",        "german",    "deutsch",    "alemán",
      "aleman",     "allemand",  "it",         "ita",       "italian",    "italiano",  "italien",    "pt",
      "por",        "pob",       "portuguese", "português", "portugues",  "portugais", "brasileiro", "nl",
      "nld",        "dut",       "dutch",      "sv",        "swe",        "no",        "nor",        "nb",
      "nob",        "nn",        "nno",        "da",        "dan",        "fi",        "fin",        "is",
      "isl",        "ice",       "ca",         "cat",       "eu",         "eus",       "baq",        "gl",
      "glg",        "id",        "ind",        "ms",        "msa",        "may",       "und",        "mul",
      "brazilian",  "nederlands"};
  constexpr std::string_view kMarks[] = {"forced", "default", "sdh", "cc",  "hi",  "full", "signs", "songs",
                                         "utf8",   "utf-8",   "ass", "ssa", "srt", "vtt",  "vo",    "vost"};
  // Written against other characters ("日本語字幕").
  constexpr std::string_view kAnywhere[] = {"日本語", "中文", "简体", "繁體", "繁体", "한국어", "العربية"};
  if (std::ranges::any_of(kAnywhere, [&](std::string_view name) { return h.contains(name); }))
    return Suffix::Language;
  if (hint_word(h) || std::ranges::contains(kWestern, base)) return Suffix::Language;
  return std::ranges::contains(kMarks, h) ? Suffix::Mark : Suffix::Unknown;
}

// Of "chs&jpn", the words one by one.
Suffix suffix_of(std::string_view words) {
  Suffix kind = Suffix::Unknown;
  while (!words.empty()) {
    const std::size_t cut = words.find_first_of("&+,");
    kind = std::max(kind, suffix_word(words.substr(0, cut)));
    words = cut == std::string_view::npos ? std::string_view{} : words.substr(cut + 1);
  }
  return kind;
}

struct Suffixes {
  std::string_view words;
  bool language = false;  // one of them is a language or an encoding
};

// The words that end `name`. after_video: words that say nothing may follow the language.
Suffixes last_suffixes(std::string_view name, bool after_video) {
  std::size_t begin = name.size();
  bool language = false;
  // The first word is never a suffix: it has no dot before it.
  for (std::size_t end = name.size(), dot = name.rfind('.'); dot != std::string_view::npos;
       end = dot, dot = dot == 0 ? std::string_view::npos : name.rfind('.', dot - 1)) {
    const Suffix kind = suffix_of(name.substr(dot + 1, end - dot - 1));
    if (kind == Suffix::Unknown && (!after_video || language)) break;
    if (kind != Suffix::Unknown) begin = dot + 1;
    language = language || kind == Suffix::Language;
  }
  return {.words = name.substr(begin), .language = language};
}

constexpr std::string_view kDigits = "0123456789";

// What a release puts around a language: "English Subbed", "SUB ITA", "Audio Latino".
bool track_word(std::string_view word) {
  constexpr std::string_view kWords[] = {"sub", "subs", "subbed", "subtitles", "dub", "dubbed", "audio"};
  return std::ranges::contains(kWords, std::string_view(core::ascii_lower(word)));
}

// The words a release puts after the title: anything with a digit ("1080p", "x264-GRP", "v2"), a source or a
// format, alone or before a dash ("WEB-DL", "XviD-GRP").
bool release_word(std::string_view word) {
  if (word.find_first_of(kDigits) != std::string_view::npos || track_word(word)) return true;
  constexpr std::string_view kWords[] = {
      "bd",   "bdrip",  "bluray", "blu",    "brrip",   "dvd",  "dvdrip", "hdrip", "hdtv",
      "tv",   "uhd",    "web",    "webrip", "amzn",    "nf",   "cr",     "hdr",   "hevc",
      "avc",  "xvid",   "divx",   "aac",    "flac",    "opus", "dts",    "remux", "multi",
      "dual", "proper", "repack", "dl",     "episode", "ep",   "season", "saison"};
  return std::ranges::contains(kWords, std::string_view(core::ascii_lower(base_of(word))));
}

// What releases put right behind a language spelled out: "German.UNCUT.2007.ANiME", "GERMAN.ML.ANiME",
// "SPANiSH.DOC". Too common in the titles for release_word.
bool behind_language(std::string_view word) {
  constexpr std::string_view kWords[] = {
      "anime",  "uncut", "ml",   "custom",   "complete", "remastered", "internal", "fs",   "ws",
      "ld",     "dv",    "dd",   "dtsd",     "doku",     "doc",        "docu",     "pal",  "ntsc",
      "satrip", "dtv",   "pdtv", "subtitle", "softsub",  "softsubs",   "hardsub",  "bdmv", "nfofix"};
  return std::ranges::contains(kWords, std::string_view(core::ascii_lower(base_of(word))));
}

// What no title has: the marks of the releases, and a language in its own name.
bool only_in_release(std::string_view word) {
  constexpr std::string_view kWords[] = {"vostfr",     "subfrench", "vff",        "vfq",    "vfi",
                                         "truefrench", "français",  "francais",   "vosta",  "deutsch",
                                         "español",    "espanol",   "castellano", "latino", "italiano",
                                         "português",  "portugues", "nederlands", "polski"};
  return std::ranges::any_of(core::split(word, '-'), [&](std::string_view part) {
    return std::ranges::contains(kWords, std::string_view(lowered(part)));
  });
}

bool has_small_letter(std::string_view word) {
  return std::ranges::any_of(word, [](char c) { return c >= 'a' && c <= 'z'; });
}

// "ITA", and "iTA" as releases write it.
bool in_capitals(std::string_view word) {
  return !word.empty() && !has_small_letter(word.substr(1));
}

bool capitalized(std::string_view word) {
  return word.size() > 1 && core::ascii_lower(word[0]) != word[0] && core::ascii_lower(word[1]) == word[1];
}

// A season, an episode or a year ("S02", "S01E05", "Ep05", "05v2", "2010"): the title is over, but that of
// the episode can follow.
bool ends_title(std::string_view word) {
  const auto number = [&word](std::string_view mark) {  // `mark` and its digits, taken off the word
    if (!core::iequal(word.substr(0, mark.size()), mark)) return false;
    const std::string_view rest = word.substr(mark.size());
    const std::size_t digits = std::min(rest.find_first_not_of(kDigits), rest.size());
    if (digits > 0) word = rest.substr(digits);
    return digits > 0;
  };
  const bool season = number("s");
  if (season && word.empty()) return true;
  if (number("ep") || number("e")) return true;
  return !season && number("") && (word.empty() || (number("v") && word.empty()));
}

struct Word {
  std::string_view text;  // of the name, in place
  char cut = '\0';        // what separates it from the previous one
  bool grouped = false;   // in brackets or parentheses
};

// The words of a name. A dash is one of their letters, unless nothing else separates them ("show-05-french").
std::vector<Word> name_words(std::string_view name) {
  const std::string_view cuts = name.find_first_of(" ._") == std::string_view::npos ? "[]()-" : "[]() ._";
  std::vector<Word> words;
  int depth = 0;
  char cut = '\0';
  while (!name.empty()) {
    const std::size_t end = std::min(name.find_first_of(cuts), name.size());
    const std::string_view text = name.substr(0, end);
    if (!text.empty() && text != "-") words.push_back({.text = text, .cut = cut, .grouped = depth > 0});
    if (end == name.size()) break;
    cut = name[end];
    if (cut == '[' || cut == '(') ++depth;
    if ((cut == ']' || cut == ')') && depth > 0) --depth;
    name.remove_prefix(end + 1);
  }
  return words;
}

// What comes before a word that names a language.
struct Before {
  std::string_view word;    // the previous one
  bool letters = false;     // the title has small letters: capitals stand out from it
  bool numbered = false;    // the episode or the year has come
  bool in_release = false;  // the previous word is a number or a word of the release
};

// What comes after a word that names a language, and the other languages behind it.
struct After {
  std::string_view word;  // the next one, empty at the end
  std::string_view then;  // and the one that follows it
  bool last = false;      // the next one is the last, behind a dot ("pl.Group")
};

// Whether a language spelled out is the release's: "The.Title.German.DL", and the German names that put the
// year behind it ("S01E05.The.Title.German.2020", "German.2016.ANiME.DL"). A word of the title in
// "Feelings.in.Russian.S01E05", "Johnny English 2003".
bool spelled_by_release(const Before& before, const After& after) {
  if (before.in_release) return true;
  if (after.word.empty()) return false;
  return before.numbered || !ends_title(after.word) || behind_language(after.then) ||
         core::iequal(after.then, "dl");
}

// Whether the word behind a language ends the title: "GERMAN.ML.ANiME", but not "Japanese.Anime.Classic",
// unless the episode or the year has come before.
bool released_behind(const Before& before, const After& after) {
  return behind_language(after.word) &&
         (before.numbered || before.in_release || release_word(after.then) || behind_language(after.then));
}

// Whether a word that names a language is the release's, and not one of a title: among the words of the
// release, or written otherwise than the title.
bool said_by_release(std::string_view word, const Before& before, const After& after) {
  const bool ends = after.word.empty() || release_word(after.word) || suffix_of(after.word) == Suffix::Mark;
  const std::string_view base = base_of(word);
  const bool capitals = in_capitals(base);
  if (base.size() > 3)
    return ((ends || released_behind(before, after)) && spelled_by_release(before, after)) ||
           track_word(after.word) || (capitals && before.letters);
  // A code is also a word of many titles ("He", "Est", "it", "NO"), but not behind "Sub". Before it, it can
  // be one: "Dan Da Dan Dub", "Black Cat Dubbed".
  if (base.size() == 3 && track_word(before.word)) return true;
  if (before.in_release)
    return capitalized(base) ? ends && !after.word.empty() && base.size() == 3
                             : ends || (after.last && before.numbered);
  if (!ends || capitalized(base)) return false;
  return (before.numbered && capitalized(before.word)) ||
         (capitals && before.letters && (base.size() == 3 || base == "VF"));
}

// The language that the words of the release say in a name; empty without one. The titles of the video and of
// the episode are made of words that would say one, too ("The French Dispatch 2021", "S01E05.He.Came.Back",
// "S01E05.C.Est.La.Vie.1080p"). One said after the episode or the year goes before one said earlier.
std::string_view release_language(std::string_view name) {
  const std::vector<Word> words = name_words(name);
  const auto mark = std::ranges::find_if(words, only_in_release, &Word::text);
  if (mark != words.end()) return mark->text;
  Before before;
  std::string_view early;
  for (std::size_t i = 0; i < words.size(); before.word = words[i].text, ++i) {
    const std::string_view word = words[i].text;
    // "und" is German's "and" in a name, not the tag of a track without a language.
    if (const Suffix kind = suffix_of(word); kind != Suffix::Language || core::iequal(word, "und")) {
      const bool number = i > 0 && ends_title(word);  // the first word: a title ("86", "2012")
      before.numbered = before.numbered || number;
      before.in_release = number || kind == Suffix::Mark || release_word(word);
      before.letters = before.letters || (!before.in_release && !words[i].grouped && has_small_letter(word));
      continue;
    }
    std::size_t next = i + 1;
    while (next < words.size() && suffix_of(words[next].text) == Suffix::Language) ++next;
    const auto at = [&words](std::size_t w) { return w < words.size() ? words[w].text : std::string_view{}; };
    const After after{
        .word = at(next), .then = at(next + 1), .last = next + 1 == words.size() && words[next].cut == '.'};
    if (said_by_release(word, before, after)) {
      if (before.numbered) return word;
      if (early.empty()) early = word;
    }
    before.in_release = false;
  }
  return early;
}

// The name's suffixes, from last to first ("ep01.chs&jpn.forced"): the first recognized word.
std::optional<Hint> hinted(std::string_view hint) {
  while (!hint.empty()) {
    const std::size_t dot = hint.rfind('.');
    std::string_view suffix = dot == std::string_view::npos ? hint : hint.substr(dot + 1);
    hint = dot == std::string_view::npos ? std::string_view{} : hint.substr(0, dot);
    while (!suffix.empty()) {
      const std::size_t cut = suffix.find_first_of("&+,");
      if (auto found = hint_word(suffix.substr(0, cut))) return found;
      suffix = cut == std::string_view::npos ? std::string_view{} : suffix.substr(cut + 1);
    }
  }
  return std::nullopt;
}

// --- Shape of the bytes ---

// The EUC encodings, in byte pairs from 0xA1 to 0xFE: EUC-JP by its kana (rows 0xA4 and 0xA5, numerous in
// Japanese, absent from Chinese), EUC-KR by its syllables (leads from 0xB0 to 0xC8 only) separated by spaces,
// which Chinese does not have.
std::optional<Guess> guessed_euc(std::string_view bytes) {
  std::size_t pairs = 0, kana = 0, hangul = 0, spaced = 0;
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    const auto b = static_cast<unsigned char>(bytes[i]);
    if (b < 0x80) {
      if (b == ' ' && i > 0 && static_cast<unsigned char>(bytes[i - 1]) >= 0xA1) ++spaced;
      continue;
    }
    if (b < 0xA1 || b == 0xFF || i + 1 >= bytes.size()) return std::nullopt;  // not EUC
    const auto t = static_cast<unsigned char>(bytes[++i]);
    if (t < 0xA1 || t == 0xFF) return std::nullopt;
    ++pairs;
    if ((b == 0xA4 || b == 0xA5) && t <= 0xF6) ++kana;
    if (b >= 0xB0 && b <= 0xC8) ++hangul;
  }
  if (pairs < 4) return std::nullopt;
  if (kana * 10 >= pairs * 3) return try_decode(bytes, kEucJp);
  if (pairs >= 8 && hangul * 20 >= pairs * 19 && spaced * 10 >= pairs) return try_decode(bytes, kEucKr);
  return std::nullopt;
}

// The high bytes of a text, counted by their shape.
struct HighBytes {
  std::size_t high = 0, paired = 0, lower_cyr = 0, kana = 0, big5_trail = 0;
  std::size_t high_trail = 0;  // high bytes followed by a high byte: most Chinese pairs, rare in Western text
};

HighBytes count_high(std::string_view bytes) {
  HighBytes n;
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    const auto b = static_cast<unsigned char>(bytes[i]);
    if (b < 0x80) continue;
    ++n.high;
    if (b >= 0xE0) ++n.lower_cyr;
    const bool prev_high = i > 0 && static_cast<unsigned char>(bytes[i - 1]) >= 0x80;
    const bool next_high = i + 1 < bytes.size() && static_cast<unsigned char>(bytes[i + 1]) >= 0x80;
    // A lead under 0xE0 followed by an ASCII from 0x40 to 0x7E: a Shift-JIS, Big5 or GBK pair. French accents
    // (0xE0 to 0xFC) followed by a letter are not.
    const bool ascii_trail = b < 0xE0 && i + 1 < bytes.size() &&
                             static_cast<unsigned char>(bytes[i + 1]) >= 0x40 &&
                             static_cast<unsigned char>(bytes[i + 1]) <= 0x7E;
    if (prev_high || next_high || ascii_trail) ++n.paired;
    if (next_high) ++n.high_trail;
    if (i + 1 < bytes.size()) {
      const auto t = static_cast<unsigned char>(bytes[i + 1]);
      if ((b == 0x82 && t >= 0x9F && t <= 0xF1) || (b == 0x83 && t >= 0x40 && t <= 0x96)) ++n.kana;
      if (b >= 0xA1 && t >= 0x40 && t <= 0x7E) ++n.big5_trail;
    }
  }
  return n;
}

// Without a hint, the shape of the high bytes: Shift-JIS kana (leads 0x82 and 0x83), CP1251 Cyrillic (words
// of high letters, lowercase from 0xE0 to 0xFF), Chinese in whole lines of pairs. A Western European text
// (isolated high letters) stays Windows-1252.
std::optional<Guess> guessed(std::string_view bytes) {
  const HighBytes n = count_high(bytes);
  if (n.high < 4 || n.paired * 2 < n.high) return std::nullopt;  // isolated letters: Western Europe
  if (n.kana * 10 >= n.high) {
    if (auto guess = try_decode(bytes, kShiftJis)) return guess;
  }
  if (auto euc = guessed_euc(bytes)) return euc;
  if (n.lower_cyr * 10 >= n.high * 6) {
    if (auto guess = try_decode(bytes, kCp1251)) return guess;
  }
  // Chinese has pairs with a high second byte; a Western text whose high bytes are only curly quotes before a
  // letter ("don\x92t") has none, and GBK would accept it.
  if (n.high_trail * 8 < n.high) return std::nullopt;
  if (n.big5_trail > 0) {
    if (auto guess = try_decode(bytes, kBig5)) return guess;
  }
  if (auto guess = try_decode(bytes, kGbk)) return guess;
  return try_decode(bytes, kBig5);
}

// --- Choosing the encoding ---

// The hint chooses among its encodings the one the shape of the bytes suggests; a hint that does not decode
// lets the shape of the bytes decide, not Windows-1252.
std::optional<std::string> decode_guessed(std::string_view bytes, std::string_view hint) {
  std::optional<Guess> guess = guessed(bytes);
  if (const std::optional<Hint> h = hinted(hint)) {
    const bool agrees =
        guess && (same(guess->legacy, h->first) || (h->second && same(guess->legacy, *h->second)));
    if (!agrees) {
      if (auto text = decode_legacy(bytes, h->first)) return text;
      if (h->second) {
        if (auto text = decode_legacy(bytes, *h->second)) return text;
      }
    }
  }
  if (guess) return std::move(guess->text);
  return std::nullopt;
}

}  // namespace

std::string_view name_hint(std::string_view stem, std::optional<std::string_view> tags) {
  const Suffixes last = tags ? last_suffixes(*tags, true) : last_suffixes(stem, false);
  if (last.language) return last.words;
  const std::string_view release = release_language(stem);
  return release.empty() ? last.words : release;
}

std::string to_utf8(std::string_view bytes, std::string_view hint) {
  if (bytes.size() >= 2 && static_cast<unsigned char>(bytes[0]) == 0xFF &&
      static_cast<unsigned char>(bytes[1]) == 0xFE) {
    return from_utf16(bytes.substr(2), false);
  }
  if (bytes.size() >= 2 && static_cast<unsigned char>(bytes[0]) == 0xFE &&
      static_cast<unsigned char>(bytes[1]) == 0xFF) {
    return from_utf16(bytes.substr(2), true);
  }
  if (const std::optional<bool> big_endian = utf16_without_bom(bytes)) return from_utf16(bytes, *big_endian);
  if (bytes.size() >= 3 && bytes.substr(0, 3) == "\xEF\xBB\xBF") bytes.remove_prefix(3);
  if (core::is_utf8(bytes)) return std::string(bytes);
  if (auto repaired = repaired_utf8(bytes)) return *std::move(repaired);
  if (auto text = decode_guessed(bytes, hint)) return *std::move(text);
  return from_cp1252(bytes);
}

}  // namespace kirari::subs
