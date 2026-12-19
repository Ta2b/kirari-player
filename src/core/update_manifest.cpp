// Reading the update manifest and comparing versions (update_manifest.h, SemVer for pre-releases).
#include "core/update_manifest.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <optional>
#include <vector>

#include "core/text.h"
#include "core/toml_fields.h"

namespace kirari::core {
namespace {

struct Version {
  std::array<std::uint64_t, 3> parts{};
  std::string pre;  // "preview.1"; empty: final version
};

std::optional<Version> parse_version(std::string_view text) {
  Version out;
  const std::size_t dash = text.find('-');
  if (dash != std::string_view::npos) {
    out.pre = std::string(text.substr(dash + 1));
    // Pre-release in the SemVer sense: letters, digits, "." and "-", bounded; a line break or a text of a
    // thousand characters is not shown in the notification.
    const auto semver = [](char c) {
      return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '.' || c == '-';
    };
    if (out.pre.empty() || out.pre.size() > 64 || !std::ranges::all_of(out.pre, semver)) return std::nullopt;
    text = text.substr(0, dash);
  }
  for (std::size_t i = 0; i < 3; ++i) {
    const std::size_t dot = text.find('.');
    const std::string_view part = text.substr(0, dot);
    if (part.empty()) return std::nullopt;
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(part.data(), part.data() + part.size(), value);
    if (error != std::errc{} || end != part.data() + part.size()) return std::nullopt;
    out.parts[i] = value;
    if (dot == std::string_view::npos) {
      if (i != 2) return std::nullopt;
      return out;
    }
    text = text.substr(dot + 1);
  }
  return std::nullopt;  // a fourth number
}

// "2027-02-27": a calendar day; nothing if the text or the date is wrong.
std::optional<std::chrono::sys_days> parse_day(std::string_view text) {
  int parts[3] = {};
  if (text.size() != 10 || text[4] != '-' || text[7] != '-') return std::nullopt;
  const std::string_view fields[3] = {text.substr(0, 4), text.substr(5, 2), text.substr(8, 2)};
  for (std::size_t i = 0; i < 3; ++i) {
    const auto [end, error] =
        std::from_chars(fields[i].data(), fields[i].data() + fields[i].size(), parts[i]);
    if (error != std::errc{} || end != fields[i].data() + fields[i].size()) return std::nullopt;
  }
  const std::chrono::year_month_day day{std::chrono::year{parts[0]},
                                        std::chrono::month{static_cast<unsigned>(parts[1])},
                                        std::chrono::day{static_cast<unsigned>(parts[2])}};
  if (!day.ok()) return std::nullopt;
  return std::chrono::sys_days{day};
}

// A file section: an https address, 64 hexadecimal digits and a positive size; nothing otherwise.
std::optional<UpdatePackage> parse_package(std::string_view section, const toml::table& table) {
  UpdatePackage out{.section = std::string(section),
                    .url = table["url"].value_or(std::string()),
                    .sha256 = ascii_lower(table["sha256"].value_or(std::string())),
                    .size = table["size"].value_or(std::int64_t{0})};
  if (!out.url.starts_with("https://") || !is_sha256_hex(out.sha256) || out.size <= 0) return std::nullopt;
  return out;
}

}  // namespace

const UpdatePackage* find_package(const UpdateManifest& manifest, std::string_view section) {
  const auto found = std::ranges::find(manifest.packages, section, &UpdatePackage::section);
  return found == manifest.packages.end() ? nullptr : &*found;
}

std::expected<UpdateManifest, Refusal> parse_update_manifest(std::string_view toml_text) {
  auto root = fields::parse(toml_text, RefusalCode::FileUnreadable, "manifest");
  if (!root) return std::unexpected(root.error());
  UpdateManifest out;
  out.version = (*root)["version"].value_or(std::string());
  out.notes_url = (*root)["notes_url"].value_or(std::string());
  const auto expires = parse_day((*root)["expires"].value_or(std::string()));
  if (!expires)
    return refuse(RefusalCode::FieldMissing, "manifest: expires (YYYY-MM-DD) missing or unreadable");
  out.expires = *expires;
  if (const toml::node* revoked = root->get("revoked_keys")) {
    const toml::array* keys = revoked->as_array();
    if (keys == nullptr) return refuse(RefusalCode::FieldOutOfRange, "manifest: revoked_keys must be a list");
    for (const toml::node& key : *keys) {
      std::string hex = key.value_or(std::string());
      hex = ascii_lower(hex);
      if (!is_sha256_hex(hex))  // same form: 64 hexadecimal digits
        return refuse(RefusalCode::FieldOutOfRange, "manifest: revoked_keys expects keys of 64 digits");
      out.revoked_keys.push_back(std::move(hex));
    }
  }
  for (auto&& [key, node] : *root)
    if (const toml::table* section = node.as_table())
      if (auto package = parse_package(key.str(), *section)) out.packages.push_back(std::move(*package));
  if (!parse_version(out.version))
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("manifest: version \"{}\" unreadable", out.version));
  if (!out.notes_url.empty() && !out.notes_url.starts_with("https://"))
    return refuse(RefusalCode::FieldOutOfRange, "manifest: notes_url must use https");
  return out;
}

std::optional<int> compare_versions(std::string_view a, std::string_view b) {
  const auto left = parse_version(a);
  const auto right = parse_version(b);
  if (!left || !right) return std::nullopt;
  if (left->parts != right->parts) return left->parts < right->parts ? -1 : 1;
  if (left->pre.empty() != right->pre.empty())
    return left->pre.empty() ? 1 : -1;  // the final release follows its pre-releases
  if (left->pre == right->pre) return 0;
  // "rc.2" against "rc.10", "rc2" against "rc10": by number when both end with a number after the same start.
  const auto split = [](const std::string& pre) -> std::pair<std::string_view, std::optional<std::uint64_t>> {
    std::size_t start = pre.size();
    while (start > 0 && pre[start - 1] >= '0' && pre[start - 1] <= '9') --start;
    if (start == pre.size() || pre.size() - start > 18) return {pre, std::nullopt};
    std::uint64_t value = 0;
    std::from_chars(pre.data() + start, pre.data() + pre.size(), value);
    return {std::string_view(pre).substr(0, start), value};
  };
  const auto [left_head, x] = split(left->pre);
  const auto [right_head, y] = split(right->pre);
  if (x && y && left_head == right_head) return *x < *y ? -1 : (*x > *y ? 1 : 0);
  return left->pre < right->pre ? -1 : 1;
}

}  // namespace kirari::core
