// The cap on the copies of a settings file set aside; the contract is in invalid_copies.h.
#include "app/play/settings/invalid_copies.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <string>
#include <system_error>
#include <vector>

#include "core/utf8_path.h"

namespace kirari::app::play {

std::vector<std::filesystem::path> invalid_copies(const std::filesystem::path& path) {
  const std::string prefix = core::to_utf8(path.filename()) + ".invalide-";
  const std::filesystem::path dir = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
  std::vector<std::filesystem::path> copies;
  std::error_code error;
  for (std::filesystem::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
    if (core::to_utf8(it->path().filename()).starts_with(prefix)) copies.push_back(it->path());
  }
  // YYYYMMDD-HHMMSS, then "-N" for a second copy of the same second: the order of the names is that of dates.
  std::ranges::sort(copies);
  return copies;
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
  aside += std::format(".invalide-{:%Y%m%d-%H%M%S}", now);
  return unused_name(aside);
}

void prune_invalid_copies(const std::filesystem::path& path, std::size_t kept) {
  const std::vector<std::filesystem::path> copies = invalid_copies(path);
  if (copies.size() <= kept) return;
  for (std::size_t i = 0; i + kept < copies.size(); ++i) {
    std::error_code gone;
    std::filesystem::remove(copies[i], gone);
  }
}

}  // namespace kirari::app::play
