// The text of mimeapps.list (interface in mimeapps.h).
#include "app/play/system/mimeapps.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "core/text.h"

namespace kirari::app::play {

namespace {

constexpr std::string_view kDefaultsSection = "[Default Applications]";
constexpr std::string_view kAddedSection = "[Added Associations]";

// One line of mimeapps.list, "video/mp4=kirari.desktop;vlc.desktop;"; no type for the others.
struct AssociationLine {
  std::string_view type;
  std::vector<std::string_view> applications;
};

AssociationLine association_line(std::string_view line) {
  const std::size_t equal = line.find('=');
  if (equal == std::string_view::npos || line.starts_with('#')) return {};
  AssociationLine read{.type = core::trim(line.substr(0, equal))};
  for (const std::string_view value : core::split(line.substr(equal + 1), ';'))
    if (const std::string_view application = core::trim(value); !application.empty())
      read.applications.push_back(application);
  return read;
}

// The line without the application id, as it is when it does not name it; nothing when no other is left.
std::optional<std::string> without_application(std::string_view line, std::string_view id) {
  const AssociationLine read = association_line(line);
  if (!std::ranges::contains(read.applications, id)) return std::string(line);
  std::string kept;
  for (const std::string_view application : read.applications)
    if (application != id) kept += std::format("{};", application);
  if (kept.empty()) return std::nullopt;
  return std::string(line.substr(0, line.find('=') + 1)) + kept;
}

// The text with change(section, line) in place of each line, without the ones it returns nothing for.
template <class Change>
std::string changed_lines(std::string_view text, Change change) {
  std::string out;
  out.reserve(text.size());
  std::string_view section;
  while (!text.empty()) {
    const std::size_t end = text.find('\n');
    const std::string_view line = text.substr(0, end);
    text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
    if (core::trim(line).starts_with('[')) section = core::trim(line);
    const std::optional<std::string> kept = change(section, line);
    if (!kept) continue;
    out += *kept;
    if (end != std::string_view::npos) out += '\n';
  }
  return out;
}

}  // namespace

std::string without_desktop_id(std::string_view mimeapps, std::string_view id) {
  return changed_lines(
      mimeapps, [id](std::string_view, std::string_view line) { return without_application(line, id); });
}

std::string under_canonical_names(std::string_view mimeapps, std::string_view id, const MimeNames& names) {
  // The types each section names, its name in front.
  std::set<std::string> named;
  std::string_view section;
  for (const std::string_view line : core::split(mimeapps, '\n')) {
    if (core::trim(line).starts_with('[')) section = core::trim(line);
    if (const AssociationLine read = association_line(line); !read.type.empty())
      named.insert(std::format("{}{}", section, read.type));
  }
  return changed_lines(mimeapps,
                       [&](std::string_view in, std::string_view line) -> std::optional<std::string> {
                         const AssociationLine read = association_line(line);
                         const std::string_view canonical = names.canonical(read.type);
                         if ((in != kDefaultsSection && in != kAddedSection) || canonical == read.type ||
                             !std::ranges::contains(read.applications, id))
                           return std::string(line);
                         if (!named.insert(std::format("{}{}", in, canonical)).second)
                           return without_application(line, id);
                         return std::format("{}{}", canonical, line.substr(line.find('=')));
                       });
}

std::string without_other_names(std::string_view mimeapps, std::span<const std::string_view> types,
                                const MimeNames& names) {
  return changed_lines(
      mimeapps, [&](std::string_view section, std::string_view line) -> std::optional<std::string> {
        const std::string_view type = association_line(line).type;
        const std::string_view canonical = names.canonical(type);
        if (section == kDefaultsSection && canonical != type && std::ranges::contains(types, canonical))
          return std::nullopt;
        return std::string(line);
      });
}

std::string default_application(std::string_view mimeapps, std::span<const std::string_view> types) {
  std::vector<std::string> found(types.size());
  bool defaults = false;
  for (std::string_view line : core::split(mimeapps, '\n')) {
    line = core::trim(line);
    if (line.starts_with('[')) defaults = line == kDefaultsSection;
    if (!defaults) continue;
    const AssociationLine read = association_line(line);
    const auto type = std::ranges::find(types, read.type);
    if (type != types.end() && !read.applications.empty())
      found[static_cast<std::size_t>(type - types.begin())] = std::string(read.applications.front());
  }
  const auto first = std::ranges::find_if(found, [](const std::string& one) { return !one.empty(); });
  return first == found.end() ? std::string() : *first;
}

std::string with_default_id(std::string_view mimeapps, std::string_view id,
                            std::span<const std::string_view> types) {
  std::vector<std::string> lines;
  if (!mimeapps.empty() && mimeapps.back() == '\n') mimeapps.remove_suffix(1);
  if (!mimeapps.empty())
    for (const std::string_view line : core::split(mimeapps, '\n')) lines.emplace_back(line);
  auto section =
      std::ranges::find_if(lines, [](const std::string& l) { return core::trim(l) == kDefaultsSection; });
  if (section == lines.end()) section = lines.insert(lines.end(), std::string(kDefaultsSection));
  auto at = section + 1;
  std::vector<std::string_view> missing(types.begin(), types.end());
  // The types are added after the last line of the section, before the blank line that follows it.
  auto last = at;
  for (; at != lines.end() && !at->starts_with('['); ++at) {
    const AssociationLine read = association_line(*at);
    if (!core::trim(*at).empty()) last = at + 1;
    if (std::erase(missing, read.type) == 0) continue;
    std::string line = std::format("{}={};", read.type, id);
    for (const std::string_view application : read.applications)
      if (application != id) line += std::format("{};", application);
    *at = std::move(line);
  }
  std::vector<std::string> added;
  added.reserve(missing.size());
  for (const std::string_view type : missing) added.push_back(std::format("{}={};", type, id));
  lines.insert(last, added.begin(), added.end());
  std::string text;
  for (const std::string& line : lines) text += line + '\n';
  return text;
}

}  // namespace kirari::app::play
