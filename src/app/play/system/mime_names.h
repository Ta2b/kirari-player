// The names this system gives to a file type (shared-mime-info: mime/types and mime/aliases of each data
// folder). A type has one canonical name and other names, which change from one version to the next: Matroska
// was video/x-matroska until shared-mime-info 2.5 made video/matroska the canonical one. Desktops record the
// user's choices under the canonical name only.
#pragma once

#include <filesystem>
#include <functional>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::app::play {

struct MimeNames {
  std::set<std::string, std::less<>> types;                 // the canonical names
  std::map<std::string, std::string, std::less<>> aliases;  // another name: the canonical one

  // The canonical name of a type; the name itself when it is one, or when the system does not know it.
  std::string_view canonical(std::string_view name) const;
};

// What the data folders say, the first folder first. Empty without shared-mime-info.
MimeNames read_mime_names(std::span<const std::filesystem::path> data_dirs);

// The canonical names of these types, once each, in their order; the ones the system does not know are left
// out. All of them as they are when it knows none. Views into types and names.
std::vector<std::string_view> system_types(std::span<const std::string_view> types, const MimeNames& names);

}  // namespace kirari::app::play
