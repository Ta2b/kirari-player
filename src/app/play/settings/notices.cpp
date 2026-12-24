// Reading and writing notices.toml (notices.h).
#include "app/play/settings/notices.h"

#include <algorithm>
#include <sstream>
#include <string>
#include <utility>

#include "core/file_sync.h"
#include "core/log.h"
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

bool first_notice(const std::filesystem::path& file, std::string_view section, std::string_view key,
                  std::string_view value) {
  auto seen = read_notices(file);
  if (!seen) {
    log_channel("app")->warn("{}", seen.error().detail);
    return false;
  }
  toml::table& table = notice_section(*seen, section);
  if (!table[key].is_array()) table.insert_or_assign(key, toml::array{});
  toml::array& said = *table[key].as_array();
  if (std::ranges::any_of(said, [&](const toml::node& one) { return one.value<std::string>() == value; }))
    return false;
  said.push_back(value);
  if (auto written = write_notices(file, *seen); !written)
    log_channel("app")->warn("{}", written.error().detail);
  return true;
}

}  // namespace kirari::app::play
