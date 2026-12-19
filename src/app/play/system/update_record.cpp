// A copy's own update record (interface in update_record.h).
#include "app/play/system/update_record.h"

#include <algorithm>
#include <charconv>
#include <format>
#include <string_view>
#include <system_error>

#include "core/file_sync.h"
#include "core/text.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

int read_count(std::string_view text) {
  int value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc() || end != text.data() + text.size()) return 0;
  return std::clamp(value, 0, 100);
}

}  // namespace

std::filesystem::path copy_record_path(const InstallPlace& place) {
  if (place.kind == InstallKind::AppImage)
    return place.target.parent_path() /
           std::format(".{}.kirari-trial", core::to_utf8(place.target.filename()));
  return place.target / ".kirari-update-trial";
}

CopyRecord read_copy_record(const InstallPlace& place) {
  CopyRecord record;
  if (place.kind == InstallKind::Elsewhere) return record;
  const auto text = core::read_text_file(copy_record_path(place));
  if (!text) return record;
  for (std::string_view line : core::split(*text, '\n')) {
    line = core::trim(line);
    const std::size_t space = line.find(' ');
    const std::string_view key = line.substr(0, space);
    const std::string_view value =
        space == std::string_view::npos ? std::string_view() : line.substr(space + 1);
    if (key == "swapping") record.swapping = value;
    if (key == "version") record.version = value;
    if (key == "previous") record.previous = value;
    if (key == "launches") record.launches = read_count(value);
    if (key == "failures") record.failures = read_count(value);
    if (key == "pending") record.pending = value == "1";
    if (key == "did_not_start") record.did_not_start = value == "1";
  }
  return record;
}

std::expected<void, Refusal> write_copy_record(const InstallPlace& place, const CopyRecord& record) {
  const std::filesystem::path file = copy_record_path(place);
  if (record.empty()) {
    std::error_code error;
    std::filesystem::remove(file, error);
    if (error)
      return refuse(RefusalCode::IoFailed,
                    std::format("cannot remove {}: {}", core::to_utf8(file), error.message()));
    return {};
  }
  return core::write_text_atomically(
      file, std::format("swapping {}\nversion {}\nprevious {}\nlaunches {}\nfailures {}\npending {}\n"
                        "did_not_start {}\n",
                        record.swapping, record.version, record.previous, record.launches, record.failures,
                        record.pending ? 1 : 0, record.did_not_start ? 1 : 0));
}

}  // namespace kirari::app::play
