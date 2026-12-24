// Minimal reading of a known JSON, without a library: KWin's JSON (system_peak.cpp), the answers from AniList
// and AniSkip (aniskip.h). We look for a key and its value in it, never a whole document; an unexpected
// answer gives "nothing", not an error.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::app::play {

// The number that follows ""key":" in text (the first key with this name); nothing without the key, for null,
// or for a value that is not finite.
std::optional<double> json_number(std::string_view text, std::string_view key);

// The string that follows ""key":", without its quotes and without reading its escapes (a key or a code does
// not use them); nothing without the key or if the value is not a string.
std::optional<std::string_view> json_string(std::string_view text, std::string_view key);

// The same string, its escapes read (\n, \", \uXXXX and its pairs into UTF-8): a text to show, like an
// AniList title. Nothing without the key, if the value is not a string or if an escape is wrong.
std::optional<std::string> json_text(std::string_view text, std::string_view key);

// The strings of the array that follows ""key":", their escapes read: AniList's synonyms. Up to the first
// value that is not a string; empty without the key or for a value that is not an array.
std::vector<std::string> json_texts(std::string_view text, std::string_view key);

// The boolean that follows ""key":"; nothing without the key or if the value is not true or false.
std::optional<bool> json_bool(std::string_view text, std::string_view key);

// The JSON object that contains the position at: from the opening brace to its closing one (strings
// included); empty if there is none.
std::string_view json_enclosing_object(std::string_view json, std::size_t at);

// text in quotes, for a request: \", \\, control characters and everything beyond ASCII escaped (\uXXXX,
// surrogate pairs included), so the result is printable ASCII alone.
std::string json_quoted(std::string_view text);

}  // namespace kirari::app::play
