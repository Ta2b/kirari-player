// The folding of repeated or too many error lines (error_folder.h).
#include "core/error_folder.h"

#include <algorithm>
#include <format>
#include <utility>

namespace kirari {
namespace {

// The line without its numbers: "Invalid NAL unit size (123 > 45)" and "(124 > 50)" are the same.
std::string without_numbers(std::string_view line) {
  std::string key;
  key.reserve(line.size());
  for (const char c : line) {
    if (c >= '0' && c <= '9') {
      if (key.empty() || key.back() != '#') key.push_back('#');
    } else {
      key.push_back(c);
    }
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
