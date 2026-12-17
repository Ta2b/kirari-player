// std::from_chars, floating point included where the standard library does not read it yet (Xcode 16's
// libc++, without __cpp_lib_to_chars): fallback through a stream in the "C" locale, independent of the
// process locale. Same rules as elsewhere for the caller: it checks ec and ptr.
#pragma once

#include <charconv>
#include <cstddef>
#include <ios>
#include <locale>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>

namespace kirari::core {

template <class T>
std::from_chars_result from_chars(const char* first, const char* last, T& value) {
#if defined(__cpp_lib_to_chars)
  return std::from_chars(first, last, value);
#else
  if constexpr (!std::is_floating_point_v<T>) {
    return std::from_chars(first, last, value);
  } else {
    // Like std::from_chars: no leading whitespace or "+".
    if (first == last || *first == '+' || *first == ' ' || *first == '\t') {
      return {first, std::errc::invalid_argument};
    }
    std::istringstream in(std::string(first, last));
    in.imbue(std::locale::classic());
    T parsed{};
    in >> std::noskipws >> parsed;
    if (in.fail()) return {first, std::errc::invalid_argument};
    const std::ptrdiff_t read = in.eof() ? last - first : static_cast<std::ptrdiff_t>(in.tellg());
    value = parsed;
    return {first + read, std::errc{}};
  }
#endif
}

// text read whole, nothing before or after; nothing otherwise.
inline std::optional<int> parse_int(std::string_view text) {
  int value = 0;
  const auto [stop, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || stop != text.data() + text.size()) return std::nullopt;
  return value;
}

}  // namespace kirari::core
