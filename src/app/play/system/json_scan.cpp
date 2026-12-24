// Minimal reading of a known JSON (json_scan.h).
#include "app/play/system/json_scan.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <system_error>
#include <utility>
#include <vector>

#include "core/charconv.h"
#include "core/utf8.h"

namespace kirari::app::play {
namespace {

// The end of the string that opens at text[open] (just past its closing quote), or npos.
std::size_t string_end(std::string_view text, std::size_t open) {
  for (std::size_t i = open + 1; i < text.size(); ++i) {
    if (text[i] == '\\')
      ++i;
    else if (text[i] == '"')
      return i + 1;
  }
  return std::string_view::npos;
}

// The position of the value of ""key":" (whitespace skipped), or npos. String by string: a value that happens
// to equal the key's name ("note":"id") is not taken for the key.
std::size_t value_of(std::string_view text, std::string_view key) {
  for (std::size_t open = text.find('"'); open != std::string_view::npos;) {
    const std::size_t end = string_end(text, open);
    if (end == std::string_view::npos) return end;
    const std::size_t after = text.find_first_not_of(" \t\r\n", end);
    const bool is_key = after != std::string_view::npos && text[after] == ':';
    if (is_key && text.substr(open + 1, end - open - 2) == key)
      return text.find_first_not_of(" \t\r\n", after + 1);
    open = text.find('"', end);
  }
  return std::string_view::npos;
}

// The code point of four hexadecimal digits, or nothing.
std::optional<char32_t> hex4(std::string_view digits) {
  if (digits.size() < 4) return std::nullopt;
  char32_t value = 0;
  for (const char c : digits.substr(0, 4)) {
    value <<= 4U;
    if (c >= '0' && c <= '9')
      value |= static_cast<char32_t>(c - '0');
    else if (c >= 'a' && c <= 'f')
      value |= static_cast<char32_t>(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F')
      value |= static_cast<char32_t>(c - 'A' + 10);
    else
      return std::nullopt;
  }
  return value;
}

void append_utf8(std::string& out, char32_t c) {
  const auto byte = [&out](char32_t b) { out.push_back(static_cast<char>(b)); };
  if (c < 0x80) {
    byte(c);
  } else if (c < 0x800) {
    byte(0xC0U | (c >> 6U));
    byte(0x80U | (c & 0x3FU));
  } else if (c < 0x10000) {
    byte(0xE0U | (c >> 12U));
    byte(0x80U | ((c >> 6U) & 0x3FU));
    byte(0x80U | (c & 0x3FU));
  } else {
    byte(0xF0U | (c >> 18U));
    byte(0x80U | ((c >> 12U) & 0x3FU));
    byte(0x80U | ((c >> 6U) & 0x3FU));
    byte(0x80U | (c & 0x3FU));
  }
}

// \uXXXX at raw[at] (after the backslash), surrogate pair included; at moves past what is read.
std::optional<char32_t> unicode_escape(std::string_view raw, std::size_t& at) {
  const auto high = hex4(raw.substr(at + 1));
  if (!high) return std::nullopt;
  at += 4;
  if (*high < 0xD800 || *high > 0xDFFF) return high;
  if (*high > 0xDBFF || raw.substr(at + 1, 2) != "\\u") return std::nullopt;
  const auto low = hex4(raw.substr(at + 3));
  if (!low || *low < 0xDC00 || *low > 0xDFFF) return std::nullopt;
  at += 6;
  return 0x10000 + ((*high - 0xD800) << 10U) + (*low - 0xDC00);
}

char simple_escape(char c) {
  switch (c) {
    case 'n':
      return '\n';
    case 't':
      return '\t';
    case 'r':
      return '\r';
    case 'b':
      return '\b';
    case 'f':
      return '\f';
    default:
      return c;  // \", \\ and \/
  }
}

// The text of a string's inside, its escapes read; nothing if one is wrong.
std::optional<std::string> unescaped(std::string_view raw) {
  std::string out;
  for (std::size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] != '\\') {
      out.push_back(raw[i]);
      continue;
    }
    if (++i == raw.size()) return std::nullopt;
    if (raw[i] != 'u') {
      out.push_back(simple_escape(raw[i]));
      continue;
    }
    const auto code = unicode_escape(raw, i);
    if (!code) return std::nullopt;
    append_utf8(out, *code);
  }
  return out;
}

}  // namespace

std::optional<double> json_number(std::string_view text, std::string_view key) {
  const std::size_t i = value_of(text, key);
  if (i == std::string_view::npos) return std::nullopt;
  double value = 0.0;
  const auto [end, ec] = core::from_chars(text.data() + i, text.data() + text.size(), value);
  // from_chars reads nan and inf, which no answer means and which every comparison would let through.
  if (ec != std::errc{} || end == text.data() + i || !std::isfinite(value)) return std::nullopt;
  return value;
}

std::optional<std::string_view> json_string(std::string_view text, std::string_view key) {
  const std::size_t i = value_of(text, key);
  if (i == std::string_view::npos || text[i] != '"') return std::nullopt;
  for (std::size_t j = i + 1; j < text.size(); ++j) {
    if (text[j] == '\\') {
      ++j;
    } else if (text[j] == '"') {
      return text.substr(i + 1, j - i - 1);
    }
  }
  return std::nullopt;
}

std::optional<bool> json_bool(std::string_view text, std::string_view key) {
  const std::size_t i = value_of(text, key);
  if (i == std::string_view::npos) return std::nullopt;
  const std::string_view value = text.substr(i);
  if (value.starts_with("true")) return true;
  if (value.starts_with("false")) return false;
  return std::nullopt;
}

std::optional<std::string> json_text(std::string_view text, std::string_view key) {
  const auto raw = json_string(text, key);
  return raw ? unescaped(*raw) : std::nullopt;
}

std::vector<std::string> json_texts(std::string_view text, std::string_view key) {
  std::vector<std::string> out;
  std::size_t at = value_of(text, key);
  if (at == std::string_view::npos || text[at] != '[') return out;
  while (true) {
    at = text.find_first_not_of(" \t\r\n,", at + 1);
    if (at == std::string_view::npos || text[at] != '"') return out;
    const std::size_t end = string_end(text, at);
    if (end == std::string_view::npos) return out;
    if (auto one = unescaped(text.substr(at + 1, end - at - 2))) out.push_back(std::move(*one));
    at = end - 1;
  }
}

std::string_view json_enclosing_object(std::string_view json, std::size_t at) {
  // Read forward up to at, strings skipped: counting braces backward took a brace inside an earlier string
  // ("A } B" in an AniList title) for the end of an object, and gave the parent object.
  std::vector<std::size_t> opens;
  bool in_string = false;
  for (std::size_t i = 0; i < std::min(at, json.size()); ++i) {
    const char c = json[i];
    if (in_string) {
      if (c == '\\')
        ++i;
      else if (c == '"')
        in_string = false;
    } else if (c == '"') {
      in_string = true;
    } else if (c == '{') {
      opens.push_back(i);
    } else if (c == '}' && !opens.empty()) {
      opens.pop_back();
    }
  }
  if (opens.empty()) return {};
  const std::size_t open = opens.back();
  int depth = 0;
  in_string = false;
  for (std::size_t i = open; i < json.size(); ++i) {
    const char c = json[i];
    if (in_string) {
      if (c == '\\')
        ++i;
      else if (c == '"')
        in_string = false;
      continue;
    }
    if (c == '"') in_string = true;
    if (c == '{') ++depth;
    if (c == '}' && --depth == 0) return json.substr(open, i - open + 1);
  }
  return {};
}

std::string json_quoted(std::string_view text) {
  std::string out = "\"";
  const auto escape = [&out](char32_t unit) { out += std::format("\\u{:04x}", static_cast<unsigned>(unit)); };
  for (std::size_t i = 0; i < text.size();) {
    const char c = text[i];
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
      ++i;
    } else if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F) {
      escape(static_cast<unsigned char>(c));
      ++i;
    } else if (static_cast<unsigned char>(c) < 0x80) {
      out.push_back(c);
      ++i;
    } else {
      // Beyond ASCII, always escaped: the request then crosses a command line or a pipe unchanged, whatever
      // the code page of the program that reads it. A byte that is not UTF-8 becomes U+FFFD.
      const std::size_t length = core::utf8_sequence_length(text, i);
      const char32_t code = length == 0 ? char32_t{0xFFFD} : core::utf8_code_point(text.substr(i, length));
      i += length == 0 ? 1 : length;
      if (code < 0x10000) {
        escape(code);
      } else {
        escape(0xD800 + ((code - 0x10000) >> 10U));
        escape(0xDC00 + ((code - 0x10000) & 0x3FFU));
      }
    }
  }
  out.push_back('"');
  return out;
}

}  // namespace kirari::app::play
