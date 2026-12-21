// The cap on the copies of a settings file set aside; the contract is in invalid_copies.h.
#include "app/play/settings/invalid_copies.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "core/utf8_path.h"

namespace kirari::app::play {

namespace {

constexpr std::string_view kSuffix = ".invalid-";
constexpr std::string_view kOldSuffix = ".invalide-";  // the name before; still pruned

}  // namespace

std::vector<std::filesystem::path> invalid_copies(const std::filesystem::path& path) {
  const std::string name = core::to_utf8(path.filename());
  const std::filesystem::path dir = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
  // The copy with its timestamp, YYYYMMDD-HHMMSS then "-NN" for a second copy of the same second: the order
  // of the stamps is that of dates.
  std::vector<std::pair<std::string, std::filesystem::path>> copies;
  std::error_code error;
  for (std::filesystem::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
    const std::string file = core::to_utf8(it->path().filename());
    for (const std::string_view suffix : {kSuffix, kOldSuffix}) {
      const std::string prefix = name + std::string(suffix);
      if (file.starts_with(prefix)) copies.emplace_back(file.substr(prefix.size()), it->path());
    }
  }
  std::ranges::sort(copies);
  std::vector<std::filesystem::path> paths;
  paths.reserve(copies.size());
  for (auto& [stamp, copy] : copies) paths.push_back(std::move(copy));
  return paths;
}

std::filesystem::path unused_name(const std::filesystem::path& wanted) {
  std::error_code error;
  if (!std::filesystem::exists(wanted, error) && !error) return wanted;
  for (int n = 2; n < 100; ++n) {
    std::filesystem::path other = wanted;
    other += std::format("-{:02}", n);
    if (!std::filesystem::exists(other, error) && !error) return other;
  }
  // A hundred copies of the same name: the folder is not ours to fill further, the last one is replaced.
  std::filesystem::path last = wanted;
  last += "-99";
  return last;
}

std::filesystem::path invalid_copy_name(const std::filesystem::path& path) {
  const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
  std::filesystem::path aside = path;
  aside += std::format("{}{:%Y%m%d-%H%M%S}", kSuffix, now);
  return unused_name(aside);
}

void prune_invalid_copies(const std::filesystem::path& path, const std::filesystem::path& made,
                          std::size_t kept) {
  const std::vector<std::filesystem::path> copies = invalid_copies(path);
  std::size_t left = copies.size();
  for (const std::filesystem::path& copy : copies) {
    if (left <= kept) break;
    if (!made.empty() && copy == made) continue;
    std::error_code gone;
    if (std::filesystem::remove(copy, gone)) --left;
  }
}

}  // namespace kirari::app::play
