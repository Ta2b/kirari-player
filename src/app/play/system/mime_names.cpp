// The system's names of a file type (interface in mime_names.h).
#include "app/play/system/mime_names.h"

#include <algorithm>

#include "core/text.h"
#include "core/text_file.h"

namespace kirari::app::play {

std::string_view MimeNames::canonical(std::string_view name) const {
  const auto known = aliases.find(name);
  return known == aliases.end() ? name : std::string_view(known->second);
}

MimeNames read_mime_names(std::span<const std::filesystem::path> data_dirs) {
  MimeNames names;
  for (const std::filesystem::path& dir : data_dirs) {
    const std::string types = core::read_text_file(dir / "mime" / "types").value_or(std::string());
    for (const std::string_view line : core::split(types, '\n'))
      if (const std::string_view type = core::trim(line); !type.empty()) names.types.emplace(type);
    // "video/x-m4v video/mp4": the other name, then the canonical one.
    const std::string aliases = core::read_text_file(dir / "mime" / "aliases").value_or(std::string());
    for (const std::string_view line : core::split(aliases, '\n')) {
      const std::size_t space = line.find(' ');
      if (space == std::string_view::npos) continue;
      names.aliases.emplace(core::trim(line.substr(0, space)), core::trim(line.substr(space + 1)));
    }
  }
  return names;
}

std::vector<std::string_view> system_types(std::span<const std::string_view> types, const MimeNames& names) {
  std::vector<std::string_view> system;
  for (const std::string_view type : types) {
    const std::string_view name = names.canonical(type);
    if (names.types.contains(name) && !std::ranges::contains(system, name)) system.push_back(name);
  }
  if (system.empty()) system.assign(types.begin(), types.end());
  return system;
}

}  // namespace kirari::app::play
