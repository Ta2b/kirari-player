// Light HTML tags of text subtitles (SRT, WebVTT), translated into ASS tags.
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/text.h"
#include "subs/srt.h"
#include "subs/text_encoding.h"

namespace kirari::subs {
namespace {

// --- Colours ---

bool is_hex(char c) {
  c = core::ascii_lower(c);
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

struct NamedColor {
  std::string_view name;
  std::string_view rrggbb;
};

constexpr std::array kNamedColors{
    NamedColor{"white", "FFFFFF"},   NamedColor{"black", "000000"},   NamedColor{"red", "FF0000"},
    NamedColor{"lime", "00FF00"},    NamedColor{"green", "008000"},   NamedColor{"blue", "0000FF"},
    NamedColor{"yellow", "FFFF00"},  NamedColor{"cyan", "00FFFF"},    NamedColor{"aqua", "00FFFF"},
    NamedColor{"magenta", "FF00FF"}, NamedColor{"fuchsia", "FF00FF"}, NamedColor{"gray", "808080"},
    NamedColor{"grey", "808080"},    NamedColor{"silver", "C0C0C0"},  NamedColor{"orange", "FFA500"},
    NamedColor{"purple", "800080"},
};

// "#RRGGBB", "RRGGBB" or a basic HTML name, to the ASS color "&HBBGGRR&".
std::optional<std::string> ass_color(std::string_view value) {
  std::string rgb = core::ascii_lower(value);
  for (const NamedColor& named : kNamedColors) {
    if (rgb == named.name) rgb = named.rrggbb;
  }
  std::string_view hex = rgb;
  if (hex.starts_with('#')) hex.remove_prefix(1);
  if (hex.size() != 6) return std::nullopt;
  if (!std::ranges::all_of(hex, is_hex)) return std::nullopt;
  std::string out = "&H";
  for (const std::size_t pair : {4U, 2U, 0U}) {  // RRGGBB becomes BBGGRR
    out += core::ascii_upper(hex[pair]);
    out += core::ascii_upper(hex[pair + 1]);
  }
  out += '&';
  return out;
}

// --- The <font> tag ---

// Attributes set by a <font> tag, already in ASS format.
struct FontTag {
  std::optional<std::string> color;  // &HBBGGRR&
  std::optional<std::string> face;
  std::optional<std::string> size;
};

struct Attribute {
  std::string key;
  std::string value;
};

// key=value, key="value" or key='value', separated by spaces.
std::vector<Attribute> parse_attributes(std::string_view s) {
  std::vector<Attribute> attributes;
  while (true) {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    const std::size_t eq = s.find('=');
    if (s.empty() || eq == std::string_view::npos) return attributes;
    Attribute attribute{.key = core::ascii_lower(s.substr(0, eq)), .value = {}};
    while (!attribute.key.empty() && attribute.key.back() == ' ') attribute.key.pop_back();
    s.remove_prefix(eq + 1);
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    const char quote = (!s.empty() && (s.front() == '"' || s.front() == '\'')) ? s.front() : ' ';
    if (quote != ' ') s.remove_prefix(1);
    const std::size_t end = s.find(quote);
    attribute.value = std::string(s.substr(0, end));
    s.remove_prefix(end == std::string_view::npos ? s.size() : end + 1);
    attributes.push_back(std::move(attribute));
  }
}

// A font name that leaves the ASS tag block ("}", "\") or carries a control character would inject tags from
// the file's author: it is refused whole.
bool safe_face(std::string_view face) {
  return std::ranges::none_of(
      face, [](char c) { return c == '{' || c == '}' || c == '\\' || static_cast<unsigned char>(c) < 0x20; });
}

// The size is an integer. From 1 to 7 without a unit, it is the HTML scale around the text style's size (3:
// the Default style's 22, srt.cpp); beyond, ASS points, bounded at 200. Anything else ("+1", "big", empty,
// 0): ignored.
std::optional<std::string> font_size(std::string_view value) {
  // 22 × 0.63, 0.82, 1, 1.12, 1.5, 2, 3.
  constexpr std::array<int, 7> kHtmlSizes{14, 18, 22, 25, 33, 44, 66};
  constexpr int kMaxSize = 200;
  const bool unit = value.ends_with("px") || value.ends_with("pt");  // a unit: ASS points, not the scale
  if (unit) value.remove_suffix(2);
  if (value.empty() || value.size() > 4 ||
      !std::ranges::all_of(value, [](char c) { return c >= '0' && c <= '9'; }))
    return std::nullopt;
  int size = 0;
  for (const char c : value) size = size * 10 + (c - '0');
  if (size < 1) return std::nullopt;
  if (size <= 7 && !unit) size = kHtmlSizes[static_cast<std::size_t>(size - 1)];
  return std::to_string(std::min(size, kMaxSize));
}

FontTag parse_font(std::string_view attributes) {
  FontTag tag;
  for (const Attribute& attribute : parse_attributes(attributes)) {
    if (attribute.key == "color") tag.color = ass_color(attribute.value);
    if (attribute.key == "face" && !attribute.value.empty() && safe_face(attribute.value))
      tag.face = attribute.value;
    if (attribute.key == "size") tag.size = font_size(attribute.value);
  }
  return tag;
}

void emit_font(const FontTag& tag, std::string& out) {
  if (!tag.color && !tag.face && !tag.size) return;
  out += '{';
  if (tag.color) out += "\\c" + *tag.color;
  if (tag.face) out += "\\fn" + *tag.face;
  if (tag.size) out += "\\fs" + *tag.size;
  out += '}';
}

// A <font> tag still open: what it set, and what is active inside it, its enclosing tags included. The second
// is kept with each tag, not searched at the closing: a cue that opens thousands of them stays linear.
struct OpenFont {
  FontTag set;
  FontTag active;
};

void open_font(FontTag tag, std::vector<OpenFont>& stack, std::string& out) {
  emit_font(tag, out);
  FontTag active = stack.empty() ? FontTag{} : stack.back().active;
  if (tag.color) active.color = tag.color;
  if (tag.face) active.face = tag.face;
  if (tag.size) active.size = tag.size;
  stack.push_back({.set = std::move(tag), .active = std::move(active)});
}

// Each attribute the closed tag had set goes back to the enclosing tags' value; without one, empty, which
// gives libass back the style's.
void close_font(std::vector<OpenFont>& stack, std::string& out) {
  if (stack.empty()) return;
  const FontTag closed = std::move(stack.back().set);
  stack.pop_back();
  const FontTag outer = stack.empty() ? FontTag{} : stack.back().active;
  FontTag restore;
  if (closed.color) restore.color = outer.color.value_or("");
  if (closed.face) restore.face = outer.face.value_or("");
  if (closed.size) restore.size = outer.size.value_or("");
  emit_font(restore, out);
}

// --- WebVTT character references ---

struct NamedReference {
  std::string_view name;  // after the "&"
  char32_t code;
};

constexpr std::array kNamedReferences{
    NamedReference{"amp;", U'&'},       NamedReference{"lt;", U'<'},       NamedReference{"gt;", U'>'},
    NamedReference{"nbsp;", U'\u00A0'}, NamedReference{"lrm;", U'\u200E'}, NamedReference{"rlm;", U'\u200F'},
    NamedReference{"quot;", U'"'},      NamedReference{"apos;", U'\''},
};

struct Reference {
  char32_t code;
  std::size_t length;  // of what follows the "&", semicolon included
};

// The reference that `text`, what follows a "&", opens. Without its semicolon, unknown, or for a control
// character or a code that is not a character: nothing, it stays text.
std::optional<Reference> reference(std::string_view text) {
  for (const NamedReference& named : kNamedReferences) {
    if (text.starts_with(named.name)) return Reference{.code = named.code, .length = named.name.size()};
  }
  if (!text.starts_with('#')) return std::nullopt;
  const bool hex = text.size() > 1 && core::ascii_lower(text[1]) == 'x';
  const char* const first = text.data() + (hex ? 2 : 1);
  std::uint32_t code = 0;
  const auto [end, error] = std::from_chars(first, text.data() + text.size(), code, hex ? 16 : 10);
  if (error != std::errc{} || end == text.data() + text.size() || *end != ';') return std::nullopt;
  if (code < 0x20 || code > 0x10FFFF || (code >= 0xD800 && code <= 0xDFFF)) return std::nullopt;
  return Reference{.code = code, .length = static_cast<std::size_t>(end - text.data()) + 1};
}

// --- Translating the text ---

// The longest tag read (<font face="…" color="…" size="…"> fits easily).
constexpr std::size_t kMaxTag = 256;

// "<" opens a WebVTT tag before a letter or "/", or around a timestamp (<00:01.500>); elsewhere ("I <3 you"),
// it is text.
bool webvtt_tag(std::string_view tag) {
  if (tag.empty()) return false;
  const char first = core::ascii_lower(tag.front());
  return first == '/' || (first >= 'a' && first <= 'z') ||
         tag.find_first_not_of("0123456789:.") == std::string_view::npos;
}

// Translates a tag (without < or >); false if it is text. An unknown tag is text in an SRT; WebVTT gives it
// no place on the screen: a voice, a class, a language, a timestamp.
bool convert_tag(std::string_view tag, TextMarkup markup, std::vector<OpenFont>& fonts, std::string& out) {
  const bool webvtt = markup == TextMarkup::WebVtt;
  if (webvtt && !webvtt_tag(tag)) return false;
  const bool closing = tag.starts_with('/');
  if (closing) tag.remove_prefix(1);
  // The classes of a WebVTT tag follow its name: <i.loud>.
  const std::size_t name_end = tag.find_first_of(webvtt ? " .\t\n" : " ");
  const std::string name = core::ascii_lower(tag.substr(0, name_end));
  const std::string_view rest = name_end == std::string_view::npos ? "" : tag.substr(name_end);

  if ((name == "i" || name == "b" || name == "u" || name == "s") &&
      (webvtt || rest.find_first_not_of(' ') == std::string_view::npos)) {
    // Without a value, libass goes back to the style, which may be bold itself.
    out += "{\\" + name + (closing ? "}" : "1}");
    return true;
  }
  if (name == "br" || name == "br/") {
    out += "\\N";
    return true;
  }
  if (name == "font") {
    if (closing) {
      close_font(fonts, out);
    } else {
      open_font(parse_font(rest), fonts, out);
    }
    return true;
  }
  return webvtt;
}

std::string text_to_ass(std::string_view text, TextMarkup markup) {
  std::string out;
  out.reserve(text.size());
  std::vector<OpenFont> fonts;
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '\r') continue;
    if (c == '\n') {
      out += "\\N";
      continue;
    }
    if (c == '<') {
      // A tag fits in kMaxTag bytes: looking for the ">" beyond made a trapped file (many "<" without ">")
      // quadratic, freezing the subtitle thread for minutes.
      const std::string_view window = text.substr(i + 1, kMaxTag + 1);
      const std::size_t close = window.find('>');
      if (close != std::string_view::npos && convert_tag(window.substr(0, close), markup, fonts, out)) {
        i += close + 1;
        continue;
      }
    }
    if (c == '&' && markup == TextMarkup::WebVtt) {
      if (const std::optional<Reference> found = reference(text.substr(i + 1, kMaxTag))) {
        if (found->code == U'{') out += '\\';  // text, as below
        append_utf8(out, found->code);
        i += found->length;
        continue;
      }
    }
    // A {…} block without "\" is a comment for libass: the text would disappear. Only an ASS tag block
    // ("{\an8}") passes as is, the rest is written with an escaped brace.
    if (c == '{' && (i + 1 >= text.size() || text[i + 1] != '\\')) {
      out += "\\{";
      continue;
    }
    out += c;
  }
  return out;
}

}  // namespace

std::string srt_text_to_ass(std::string_view text) {
  return text_to_ass(text, TextMarkup::Srt);
}

std::string webvtt_text_to_ass(std::string_view text) {
  return text_to_ass(text, TextMarkup::WebVtt);
}

}  // namespace kirari::subs
