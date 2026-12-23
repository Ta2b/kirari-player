// Reading and writing notices.toml (notices.h).
#include "app/play/settings/notices.h"

#include <sstream>
#include <utility>

#include "core/file_sync.h"
#include "core/text_file.h"

namespace kirari::app::play {

std::expected<toml::table, Refusal> read_notices(const std::filesystem::path& file) {
  auto text = core::read_text_file_if_present(file);
  if (!text) return std::unexpected(std::move(text.error()));
  if (!*text) return toml::table{};
  toml::parse_result parsed = toml::parse(**text);
  if (!parsed) return toml::table{};
  return std::move(parsed.table());
}

std::expected<void, Refusal> write_notices(const std::filesystem::path& file, const toml::table& notices) {
  std::ostringstream out;
  out << notices << '\n';
  return core::write_text_atomically(file, out.str());
}

toml::table& notice_section(toml::table& notices, std::string_view name) {
  toml::table* section = notices[name].as_table();
  if (section == nullptr) section = notices.insert_or_assign(name, toml::table{}).first->second.as_table();
  return *section;
}

}  // namespace kirari::app::play
