// The folding of repeated or too many error lines (error_folder.h).
#include "core/error_folder.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <utility>

namespace kirari {
namespace {

constexpr std::string_view kDigits = "0123456789";
constexpr std::string_view kHexDigits = "0123456789abcdefABCDEF";

// The line without its numbers: "Invalid NAL unit size (123 > 45)" and "(124 > 50)" are the same, "glyph
// 0x12000" and "glyph 0xE0A1" too.
std::string without_numbers(std::string_view line) {
  std::string key;
  key.reserve(line.size());
  for (std::size_t at = 0; at < line.size();) {
    if (!kDigits.contains(line[at])) {
      key.push_back(line[at++]);
      continue;
    }
    const std::string_view rest = line.substr(at);
    const bool hexadecimal =
        rest.size() > 2 && (rest.starts_with("0x") || rest.starts_with("0X")) && kHexDigits.contains(rest[2]);
    const std::size_t length =
        hexadecimal ? rest.find_first_not_of(kHexDigits, 2) : rest.find_first_not_of(kDigits);
    key.push_back('#');
    at = length == std::string_view::npos ? line.size() : at + length;
  }
  return key;
}

}  // namespace

std::string ErrorFolder::count_of(Written& line) const {
  return std::format("{}{} ({} more times)", prefix_, line.key, std::exchange(line.repeats, 0));
}

std::vector<std::string> ErrorFolder::push(std::string_view line, std::chrono::steady_clock::time_point now) {
  std::string key = without_numbers(line);
  if (const auto known = std::ranges::find(written_, key, &Written::key); known != written_.end()) {
    ++known->repeats;
    if (now - known->at < kCountEvery) return {};
    known->at = now;
    return {count_of(*known)};
  }
  if (now - window_start_ >= std::chrono::seconds(1)) {
    window_start_ = now;
    window_lines_ = 0;
  }
  if (window_lines_ >= kMaxLinesPerSecond) {
    ++omitted_;
    return {};
  }
  ++window_lines_;
  std::vector<std::string> out = take_counts();
  for (Written& counted : written_) counted.at = now;
  out.push_back(std::format("{}{}", prefix_, line));
  if (written_.size() == kKept) written_.erase(written_.begin());
  written_.push_back({.key = std::move(key), .at = now});
  return out;
}

std::vector<std::string> ErrorFolder::take_counts() {
  std::vector<std::string> out;
  for (Written& line : written_)
    if (line.repeats > 0) out.push_back(count_of(line));
  if (omitted_ > 0)
    out.push_back(std::format("{}{} error lines omitted (more than {} per second)", prefix_, omitted_,
                              kMaxLinesPerSecond));
  omitted_ = 0;
  return out;
}

}  // namespace kirari
