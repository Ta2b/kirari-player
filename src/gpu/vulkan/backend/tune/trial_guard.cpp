// The kernels on trial, on disk while a build tries them; the contract is in trial_guard.h.
#include "gpu/vulkan/backend/tune/trial_guard.h"

#include <algorithm>
#include <format>
#include <fstream>
#include <system_error>
#include <utility>

#include "core/file_sync.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/tsv.h"

namespace kirari::gpu::vk::net {

TrialGuard::TrialGuard(std::filesystem::path file, const DeviceProfile& profile)
    : file_(std::move(file)), card_(profile.stable_key), driver_(profile.driver_build) {
  for (const Line& line : read())
    if (here(line) && line.unfinished >= kMaxUnfinished) barred_.push_back(line.variant);
}

bool TrialGuard::barred(std::string_view variant) const {
  return std::ranges::contains(barred_, variant);
}

bool TrialGuard::enter(std::string_view variant) {
  if (file_.empty() || entered_.contains(variant)) return true;
  std::vector<Line> lines = read();
  const auto line =
      std::ranges::find_if(lines, [&](const Line& l) { return here(l) && l.variant == variant; });
  if (line != lines.end())
    ++line->unfinished;
  else
    lines.push_back({.card = card_,
                     .driver = driver_,
                     .lowering = kLoweringVersion,
                     .variant = std::string(variant),
                     .unfinished = 1});
  if (!write(lines)) return false;
  entered_.emplace(variant);
  return true;
}

void TrialGuard::end() {
  if (entered_.empty()) return;
  std::vector<Line> lines = read();
  std::erase_if(lines, [&](const Line& l) { return here(l) && entered_.contains(l.variant); });
  (void)write(lines);
  entered_.clear();
}

// --- File ---

std::vector<TrialGuard::Line> TrialGuard::read() const {
  std::vector<Line> lines;
  if (file_.empty()) return lines;
  std::ifstream in(file_);
  std::string text;
  while (std::getline(in, text)) {
    const std::vector<std::string_view> cells = tsv_columns(text);
    if (cells.size() != 5) continue;
    const auto lowering = tsv_number(cells[2]);
    const auto unfinished = tsv_number(cells[4]);
    if (!lowering || !unfinished) continue;
    Line line{.card = std::string(cells[0]),
              .driver = std::string(cells[1]),
              .lowering = *lowering,
              .variant = std::string(cells[3]),
              .unfinished = *unfinished};
    if (!here(line) || (line.driver == driver_ && line.lowering == kLoweringVersion))
      lines.push_back(std::move(line));
  }
  return lines;
}

bool TrialGuard::write(const std::vector<Line>& lines) const {
  if (lines.empty()) {
    std::error_code error;
    std::filesystem::remove(file_, error);
    return !error;
  }
  std::string text;
  for (const Line& l : lines)
    text += std::format("{}\t{}\t{}\t{}\t{}\n", l.card, l.driver, l.lowering, l.variant, l.unfinished);
  return core::write_text_atomically(file_, text).has_value();
}

}  // namespace kirari::gpu::vk::net
