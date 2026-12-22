// The folding of repeated or too many error lines (error_folder.h).
#include "core/error_folder.h"

#include <format>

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

std::vector<std::string> ErrorFolder::push(std::string_view line, std::chrono::steady_clock::time_point now) {
  std::vector<std::string> out;
  const std::string key = without_numbers(line);
  if (key == last_) {
    ++(last_shown_ ? repeats_ : omitted_);
    return out;
  }
  if (now - window_start_ >= std::chrono::seconds(1)) {
    window_start_ = now;
    window_lines_ = 0;
  }
  if (repeats_ > 0) out.push_back(std::format("{}the previous line, {} more times", prefix_, repeats_));
  repeats_ = 0;
  last_ = key;
  last_shown_ = window_lines_ < kMaxLinesPerSecond;
  if (!last_shown_) {
    ++omitted_;
    return out;
  }
  ++window_lines_;
  if (omitted_ > 0)
    out.push_back(std::format("{}{} error lines omitted (more than {} per second)", prefix_, omitted_,
                              kMaxLinesPerSecond));
  omitted_ = 0;
  out.push_back(std::format("{}{}", prefix_, line));
  return out;
}

std::vector<std::string> ErrorFolder::take_counts() {
  std::vector<std::string> out;
  if (repeats_ > 0) out.push_back(std::format("{}{} ({} more times)", prefix_, last_, repeats_));
  if (omitted_ > 0)
    out.push_back(std::format("{}{} error lines omitted (more than {} per second)", prefix_, omitted_,
                              kMaxLinesPerSecond));
  repeats_ = 0;
  omitted_ = 0;
  return out;
}

}  // namespace kirari
