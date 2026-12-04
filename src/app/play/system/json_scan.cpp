// Lecture minimale d'un JSON connu (json_scan.h).
#include "app/play/system/json_scan.h"

#include <format>
#include <system_error>

#include "core/charconv.h"

namespace kirari::app::play {
namespace {

// La position de la valeur de « "key": » (blancs sautés), ou npos.
std::size_t value_of(std::string_view text, std::string_view key) {
  const std::string quoted = std::format("\"{}\"", key);
  const std::size_t at = text.find(quoted);
  if (at == std::string_view::npos) return at;
  const std::size_t colon = text.find_first_not_of(" \t\r\n", at + quoted.size());
  if (colon == std::string_view::npos || text[colon] != ':') return std::string_view::npos;
  return text.find_first_not_of(" \t\r\n", colon + 1);
}

}  // namespace

std::optional<double> json_number(std::string_view text, std::string_view key) {
  const std::size_t i = value_of(text, key);
  if (i == std::string_view::npos) return std::nullopt;
  double value = 0.0;
  const auto [end, ec] = core::from_chars(text.data() + i, text.data() + text.size(), value);
  if (ec != std::errc{} || end == text.data() + i) return std::nullopt;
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

std::string_view json_enclosing_object(std::string_view json, std::size_t at) {
  int depth = 0;
  std::size_t open = std::string_view::npos;
  for (std::size_t i = at; i-- > 0;) {
    if (json[i] == '}') ++depth;
    if (json[i] == '{') {
      if (depth == 0) {
        open = i;
        break;
      }
      --depth;
    }
  }
  if (open == std::string_view::npos) return {};
  depth = 0;
  bool in_string = false;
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
  for (const char c : text) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (static_cast<unsigned char>(c) < 0x20) {
      out += std::format("\\u{:04x}", static_cast<unsigned>(static_cast<unsigned char>(c)));
    } else {
      out.push_back(c);
    }
  }
  out.push_back('"');
  return out;
}

}  // namespace kirari::app::play
