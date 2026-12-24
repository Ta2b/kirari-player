// The text of an external subtitle file, brought to UTF-8: libass and the SRT parser read no other.
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace kirari::subs {

// UTF-8 as is (BOM removed); UTF-16 recognized by its BOM or, without BOM, by its alternating null bytes (a
// lone surrogate gives U+FFFD). Otherwise, a legacy encoding: `hint` carries the file name's suffixes ("ja",
// "chs&jpn.forced", "zh_TW"…), read from last to first; a language proposes its encodings, among which the
// shape of the bytes chooses (Shift-JIS, EUC-JP, GBK, Big5, EUC-KR, CP1251), and a hint that does not decode
// lets the shape of the bytes decide. The fallback stays the Windows-1252 of Western European SRTs.
std::string to_utf8(std::string_view bytes, std::string_view hint = {});

// The hint of a file name (`stem`, without its extension): the words, as they are written there, that say its
// language or its encoding. A title is made of words that would say a language: "Oshi.no.Ko" is not Korean,
// "Le.Garcon.et.le.Heron.fr" not Estonian. So it is read in what the file adds to the video's name (`tags`:
// ".pl.group"), where other words may follow the language; without it, in the words behind a dot that end the
// name, up to the first that is neither a language, nor an encoding, nor a mark of the track ("forced",
// "sdh"). Neither names one: among the words of the release, wherever they are and whatever separates them
// ("Film.2010.HUN.BDRip.x264-GRP", "Show - 05 VOSTFR"). A language written like the title, at its end, is
// taken for a word of it ("Feelings in Russian - 05"). Pure.
std::string_view name_hint(std::string_view stem, std::optional<std::string_view> tags);

// Adds the UTF-8 form of a Unicode scalar value.
void append_utf8(std::string& out, char32_t code);

// The character of a byte of a single-byte page (CP125x, 874), as the system decoded it (nothing: refused). A
// slot without a character becomes U+FFFD: refused, put in the private use area (U+E000 to U+F8FF) or
// returned as a C1 control (U+0080 to U+009F) for a byte from 0x80 to 0xFF, as Windows does with its
// undefined slots. Under Linux, iconv refuses them and decoding also replaces them with U+FFFD. Pure.
char32_t single_byte_char(unsigned char byte, std::optional<char32_t> decoded);

}  // namespace kirari::subs
