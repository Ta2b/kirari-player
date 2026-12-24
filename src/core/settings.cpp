// Application settings (settings.h): tolerant reading of settings.toml, validation, and a rewrite that keeps
// unknown keys and engines.
#include "core/settings.h"

#include <algorithm>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>

#include "core/engine_names.h"
#include "core/text_file.h"
#include "core/toml_fields.h"
#include "core/utf8_path.h"

namespace kirari::core {

// --- Tolerant reading ---

namespace {

constexpr std::array<std::string_view, kUsageCount> kUsageNames{"upscale", "interpolate"};

template <class T>
std::expected<void, Refusal> no_duplicate(const std::vector<T>& values, std::string_view where) {
  for (std::size_t i = 0; i < values.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      if (values[j] == values[i])
        return refuse(RefusalCode::FieldOutOfRange, std::format("{}[{}] (duplicate)", where, i));
    }
  }
  return {};
}

// The reading is tolerant, like that of play.toml. A wrong value (type, unknown name, out of range) is
// dropped alone, and named in skipped; the rest of the file holds.
struct Reader {
  std::vector<std::string>* skipped;
  void skip(std::string where) const {
    if (skipped != nullptr) skipped->push_back(std::move(where));
  }
  // The value read, or nothing (dropped and named) if it is wrong.
  template <class T>
  std::optional<T> take(std::expected<T, Refusal> read) const {
    if (read) return std::move(*read);
    skip(std::move(read.error().detail));
    return std::nullopt;
  }
};

std::optional<std::vector<std::string>> strings(const toml::table& table, std::string_view key,
                                                std::string_view where, const Reader& reader) {
  auto array = reader.take(fields::array(table, key, where));
  if (!array) return std::nullopt;
  std::vector<std::string> values;
  for (std::size_t i = 0; i < (*array)->size(); ++i) {
    if (std::optional<std::string> value = (*array)->get(i)->value_exact<std::string>())
      values.push_back(std::move(*value));
    else
      reader.skip(std::format("{}.{}[{}]", where, key, i));
  }
  return values;
}

std::optional<EngineId> engine(const std::string& name, const std::string& where, const Reader& reader) {
  const std::optional<EngineId> id = parse_engine(name);
  if (!id) reader.skip(std::format("{} = \"{}\"", where, name));
  return id;
}

std::optional<std::vector<EngineId>> engines(const toml::table& table, std::string_view key,
                                             const Reader& reader) {
  auto names = strings(table, key, "engines", reader);
  if (!names) return std::nullopt;
  std::vector<EngineId> ids;
  for (std::size_t i = 0; i < names->size(); ++i) {
    if (retired_engine((*names)[i])) continue;
    const auto id = engine((*names)[i], std::format("engines.{}[{}]", key, i), reader);
    if (id && !std::ranges::contains(ids, *id)) ids.push_back(*id);
  }
  return ids;
}

void read_engines(const toml::table& root, Settings& settings, const Reader& reader) {
  auto table = reader.take(fields::table(root, "engines", "settings"));
  if (!table) return;
  if ((*table)->contains("chosen")) {
    if (auto chosen = engines(**table, "chosen", reader)) settings.chosen_engines = std::move(*chosen);
  }
  if ((*table)->contains("installed")) {
    if (auto installed = engines(**table, "installed", reader))
      settings.installed_engines = std::move(*installed);
  }
  // Vulkan ships everywhere and cannot be uninstalled.
  for (std::vector<EngineId>* list : {&settings.chosen_engines, &settings.installed_engines})
    if (!std::ranges::contains(*list, EngineId::Vulkan)) list->insert(list->begin(), EngineId::Vulkan);
  auto preferred = reader.take(fields::table(**table, "preferred", "engines"));
  if (!preferred) return;
  if ((*table)->contains("preferred")) settings.preferred = {};
  for (std::size_t i = 0; i < kUsageCount; ++i) {
    auto name = reader.take(fields::optional<std::string>(**preferred, kUsageNames[i], "engines.preferred"));
    if (!name || !*name || retired_engine(**name)) continue;
    const std::string where = std::format("engines.preferred.{}", kUsageNames[i]);
    const auto id = engine(**name, where, reader);
    if (!id) continue;
    if (std::ranges::contains(settings.installed_engines, *id))
      settings.preferred[i] = id;
    else
      reader.skip(where + ": engine not installed");
  }
}

void read_rest(const toml::table& root, Settings& settings, const Reader& reader) {
  if (auto first_run = reader.take(fields::optional<bool>(root, "first_run_done", "settings")))
    settings.first_run_done = first_run->value_or(false);
  if (auto step = reader.take(fields::optional<std::int64_t>(root, "first_run_step", "settings")))
    settings.first_run_step = static_cast<int>(std::clamp<std::int64_t>(step->value_or(0), 0, 8));
  if (auto registered = reader.take(fields::optional<bool>(root, "open_with_registered", "settings")))
    settings.open_with_registered = registered->value_or(false);

  if (auto playback = reader.take(fields::table(root, "playback", "settings"))) {
    if (auto resume = reader.take(fields::optional<bool>(**playback, "resume_position", "playback")))
      settings.resume_position = resume->value_or(true);
  }
}

// --- Unknown engines on rewrite ---

// The engine names, followed by those of the file that this version does not know: the engine of a newer
// version stays on rewrite.
toml::array names_of(const std::vector<EngineId>& engines, const toml::array* on_disk = nullptr) {
  toml::array names;
  for (const EngineId id : engines) names.push_back(std::string(engine_name(id)));
  if (on_disk == nullptr) return names;
  for (const toml::node& item : *on_disk) {
    const std::optional<std::string> name = item.value_exact<std::string>();
    if (!name || parse_engine(*name) || retired_engine(*name)) continue;
    const bool known = std::ranges::any_of(
        names, [&](const toml::node& other) { return other.value_exact<std::string>() == name; });
    if (!known) names.push_back(*name);
  }
  return names;
}

}  // namespace

// --- Validation and reading ---

std::expected<void, Refusal> validate_settings(const Settings& settings) {
  if (auto r = no_duplicate(settings.chosen_engines, "engines.chosen"); !r) return r;
  if (auto r = no_duplicate(settings.installed_engines, "engines.installed"); !r) return r;
  // Vulkan ships everywhere and cannot be uninstalled.
  for (const auto& [where, list] : {std::pair{"engines.chosen", &settings.chosen_engines},
                                    std::pair{"engines.installed", &settings.installed_engines}}) {
    if (!std::ranges::contains(*list, EngineId::Vulkan)) {
      return refuse(RefusalCode::FieldOutOfRange,
                    std::format("{}: vulkan, shipped with the player, is listed", where));
    }
  }
  for (std::size_t i = 0; i < kUsageCount; ++i) {
    const std::optional<EngineId>& id = settings.preferred[i];
    if (!id) continue;
    const std::string where = std::format("engines.preferred.{} = \"{}\"", kUsageNames[i], engine_name(*id));
    if (!std::ranges::contains(settings.installed_engines, *id)) {
      return refuse(RefusalCode::FieldOutOfRange, where + ": engine not installed");
    }
  }
  return {};
}

std::expected<Settings, Refusal> parse_settings(std::string_view toml_text,
                                                std::vector<std::string>* skipped) {
  // Invalid TOML is a file read but not understood (ProfileUnreadable, like play.toml): the player sets it
  // aside and starts again from the defaults, instead of never being able to write it again.
  auto root = fields::parse(toml_text, RefusalCode::ProfileUnreadable, "settings.toml");
  if (!root) return std::unexpected(root.error());
  // A newer version is read with what this one knows of it: the player does not lose its chosen engines over
  // a number; its unknown keys stay on rewrite. A missing version or one below 1 stays refused.
  const auto version = fields::required<std::int64_t>(*root, "version", "settings.toml");
  if (!version) return std::unexpected(version.error());
  if (*version < kSettingsVersion)
    return std::unexpected(
        refuse(RefusalCode::FormatVersion, std::format("settings.toml version = {}", *version)));
  if (*version > kSettingsVersion && skipped != nullptr)
    skipped->push_back(
        std::format("version = {}: newer than {}, read with the known keys", *version, kSettingsVersion));
  Settings settings;
  const Reader reader{.skipped = skipped};
  read_engines(*root, settings, reader);
  read_rest(*root, settings, reader);
  if (auto r = validate_settings(settings); !r) return std::unexpected(r.error());  // should no longer happen
  return settings;
}

std::expected<Settings, Refusal> load_settings(const std::filesystem::path& path,
                                               std::vector<std::string>* skipped) {
  auto text = read_text_file_if_present(path);
  if (!text) return std::unexpected(text.error());
  // Blank (cut to 0 bytes by a power cut, emptied by hand): nothing to keep, read as absent like play.toml.
  if (!*text || (*text)->find_first_not_of(" \t\r\n") == std::string::npos) return Settings{};
  return parse_settings(**text, skipped);
}

// --- Writing ---

std::expected<std::string, Refusal> format_settings(const Settings& settings,
                                                    std::string_view existing_toml) {
  if (auto r = validate_settings(settings); !r) return std::unexpected(r.error());
  auto root = fields::parse(existing_toml, RefusalCode::ProfileUnreadable, "settings.toml");
  if (!root) return std::unexpected(root.error());

  // Never lowered: the newer version, relaunched, knows that an older player went by.
  const std::int64_t on_disk = root->contains("version") ? (*root)["version"].value_or<std::int64_t>(0) : 0;
  root->insert_or_assign("version", std::max<std::int64_t>(kSettingsVersion, on_disk));
  root->insert_or_assign("first_run_done", settings.first_run_done);
  root->insert_or_assign("first_run_step", settings.first_run_step);
  root->insert_or_assign("open_with_registered", settings.open_with_registered);
  toml::table& engines_table = fields::child(*root, "engines");
  // The lists of the file, read before being replaced: their unknown entries come back.
  const toml::array chosen_on_disk = engines_table.get_as<toml::array>("chosen") != nullptr
                                         ? *engines_table.get_as<toml::array>("chosen")
                                         : toml::array{};
  const toml::array installed_on_disk = engines_table.get_as<toml::array>("installed") != nullptr
                                            ? *engines_table.get_as<toml::array>("installed")
                                            : toml::array{};
  engines_table.insert_or_assign("chosen", names_of(settings.chosen_engines, &chosen_on_disk));
  engines_table.insert_or_assign("installed", names_of(settings.installed_engines, &installed_on_disk));
  toml::table& preferred = fields::child(engines_table, "preferred");
  preferred.erase("truehdr");  // RTX HDR, retired
  for (std::size_t i = 0; i < kUsageCount; ++i) {
    if (const std::optional<EngineId>& engine = settings.preferred[i]) {
      preferred.insert_or_assign(kUsageNames[i], std::string(engine_name(*engine)));
    } else if (const std::optional<std::string> stored =
                   preferred.contains(kUsageNames[i]) ? preferred[kUsageNames[i]].value_exact<std::string>()
                                                      : std::nullopt;
               !stored || parse_engine(*stored) || retired_engine(*stored)) {
      // An engine that a newer version chose (a name unknown here) stays in the file.
      preferred.erase(kUsageNames[i]);
    }
  }
  toml::table& playback = fields::child(*root, "playback");
  playback.insert_or_assign("resume_position", settings.resume_position);
  return fields::format(*root);
}

std::expected<void, Refusal> save_settings(const std::filesystem::path& path, const Settings& settings) {
  auto existing = read_text_file_if_present(path);
  if (!existing) return std::unexpected(existing.error());
  auto text = format_settings(settings, existing->value_or(""));
  // A hand edit left the file invalid during the session: refusing every write would forget the engine the
  // user just chose at the next launch. The file is kept aside, then written from these settings alone.
  if (!text && text.error().code == RefusalCode::ProfileUnreadable && existing->has_value()) {
    std::filesystem::path aside = path;
    aside += ".invalid";
    std::error_code error;
    std::filesystem::copy_file(path, aside, std::filesystem::copy_options::overwrite_existing, error);
    if (error)
      return refuse(RefusalCode::FileUnwritable, std::format("{}: cannot keep the invalid file aside ({})",
                                                             to_utf8(path), error.message()));
    text = format_settings(settings, "");
  }
  if (!text) return std::unexpected(text.error());
  return write_text_atomically(path, *text);
}

}  // namespace kirari::core
