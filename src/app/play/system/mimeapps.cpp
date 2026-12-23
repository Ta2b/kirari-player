// The text of mimeapps.list (interface in mimeapps.h).
#include "app/play/system/mimeapps.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <utility>
#include <vector>

#include "core/text.h"

namespace kirari::app::play {

std::string without_desktop_id(std::string_view mimeapps, std::string_view id) {
  std::string out;
  out.reserve(mimeapps.size());
  while (!mimeapps.empty()) {
    const std::size_t end = mimeapps.find('\n');
    std::string_view line = mimeapps.substr(0, end);
    mimeapps.remove_prefix(end == std::string_view::npos ? mimeapps.size() : end + 1);
    const std::size_t equal = line.find('=');
    if (equal == std::string_view::npos || line.starts_with('[') || line.starts_with('#')) {
      out.append(line);
      if (end != std::string_view::npos) out += '\n';
      continue;
    }
    // "video/x-matroska=kirari.desktop;vlc.desktop;": the list without the player's entry.
    std::string kept;
    std::string_view values = line.substr(equal + 1);
    bool removed = false;
    while (!values.empty()) {
      const std::size_t semi = values.find(';');
      const std::string_view value = core::trim(values.substr(0, semi));
      values.remove_prefix(semi == std::string_view::npos ? values.size() : semi + 1);
      if (value == id) {
        removed = true;
      } else if (!value.empty()) {
        kept.append(value);
        kept += ';';
      }
    }
    if (!removed) {
      out.append(line);
    } else if (!kept.empty()) {
      out.append(line.substr(0, equal + 1));
      out += kept;
    } else {
      continue;  // nothing left for this type: the line goes
    }
    if (end != std::string_view::npos) out += '\n';
  }
  return out;
}

namespace {

constexpr std::string_view kDefaultsSection = "[Default Applications]";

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

}  // namespace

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
