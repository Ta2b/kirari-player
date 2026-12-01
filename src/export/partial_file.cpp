// Le temporaire d'un export et le ménage des exports interrompus (partial_file.h, P3.88).
#include "export/partial_file.h"

#include <atomic>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <system_error>

#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::exporter {
namespace {

constexpr std::string_view kPrefix = ".kirari-export-";
constexpr std::string_view kExtension = ".partial";

}  // namespace

std::filesystem::path partial_path_for(const std::filesystem::path& output) {
  static std::atomic<std::uint64_t> sequence = 0;
  const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
  return output.parent_path() / std::format("{}{:x}-{:x}{}", kPrefix, ticks,
                                            sequence.fetch_add(1, std::memory_order_relaxed), kExtension);
}

bool is_partial_file(const std::filesystem::path& path) {
  if (path.extension() != kExtension) return false;
  const std::string name = core::to_utf8(path.filename());
  return name.starts_with(kPrefix) || name.find("[kirari ") != std::string::npos;
}

int purge_stale_partials(const std::filesystem::path& dir, std::chrono::hours age) {
  int removed = 0;
  std::error_code error;
  const auto now = std::filesystem::file_time_type::clock::now();
  for (std::filesystem::directory_iterator it(dir.empty() ? "." : dir, error), end; !error && it != end;
       it.increment(error)) {
    const std::filesystem::path& path = it->path();
    if (!is_partial_file(path)) continue;
    std::error_code ignored;
    const auto written = std::filesystem::last_write_time(path, ignored);
    if (!ignored && now - written > age && std::filesystem::remove(path, ignored)) {
      ++removed;
      log_channel("export")->info("export interrompu retiré : {}", core::to_utf8(path));
    }
  }
  return removed;
}

}  // namespace kirari::exporter
