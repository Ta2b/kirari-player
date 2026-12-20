// The model files of a playback; the contract is in model_lookup.h.
#include "app/play/player/model_lookup.h"

#include <algorithm>
#include <string>
#include <system_error>
#include <utility>

#include "app/play/player/player.h"
#include "app/play/settings/paths.h"
#include "chain/plan/interp_retired.h"
#include "core/dir_entries.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

// The default found, the list of its folder (files that start with prefix), and the file chosen in the menu
// if it exists next to it.
ModelChoice choose_in(const std::filesystem::path& found, std::string_view prefix,
                      const std::string& chosen_name, bool option_given) {
  ModelChoice choice{.path = found, .default_name = core::to_utf8(found.filename())};
  std::error_code error;
  for (const auto& entry : core::dir_entries(found.parent_path(), error)) {
    const std::string name = core::to_utf8(entry.path().filename());
    if (name.starts_with(prefix) && name.ends_with(".onnx") && entry.is_regular_file(error))
      choice.available.push_back(name);
  }
  std::ranges::sort(choice.available);
  if (!option_given && !chosen_name.empty()) {
    const std::filesystem::path chosen = found.parent_path() / chosen_name;
    if (std::filesystem::is_regular_file(chosen, error)) {
      choice.path = chosen;
    } else {
      log_channel("app")->warn("model {} not found: {}", chosen_name, choice.default_name);
    }
  }
  return choice;
}

// A model taken outside the package (a development folder) is logged: image quality and the built
// engine then depend on a file the player does not check.
void note_outside_bundle(const std::filesystem::path& found, const std::filesystem::path& bundled_dir,
                         bool option_given) {
  if (option_given || bundled_dir.empty() || found.parent_path() == bundled_dir) return;
  log_channel("app")->info("model taken outside the package: {} (folder {})", core::to_utf8(found.filename()),
                           core::to_utf8(found.parent_path().filename()));
}

}  // namespace

std::expected<ModelChoice, Refusal> choose_model(const PlayOptions& options,
                                                 const std::filesystem::path& home,
                                                 const PlaySettings& settings,
                                                 const std::filesystem::path& bundled) {
  PlayOptions defaults = options;
  if (!options.was_given("--model")) defaults.model.reset();
  auto found = find_model(defaults, default_model_candidates(home, bundled));
  if (!found) return std::unexpected(std::move(found.error()));
  note_outside_bundle(*found, bundled.empty() ? bundled : bundled / "onnx", options.was_given("--model"));
  // The reduced catalogue: a model outside the catalogue (legacy) cannot be chosen and does not enter the
  // menu; --model stays free.
  const std::string chosen = std::ranges::contains(kSpanCatalogue, settings.model) ? settings.model : "";
  ModelChoice choice = choose_in(*found, "2x_", chosen, options.was_given("--model"));
  std::erase_if(choice.available,
                [](const std::string& name) { return !std::ranges::contains(kSpanCatalogue, name); });
  return choice;
}

std::expected<ModelChoice, Refusal> choose_rife_model(const PlayOptions& options,
                                                      const std::filesystem::path& home,
                                                      const PlaySettings& settings,
                                                      std::span<const std::string_view> preference,
                                                      const std::filesystem::path& bundled) {
  auto found = find_rife_model(options, default_rife_candidates(home, preference, bundled));
  if (!found) return std::unexpected(std::move(found.error()));
  note_outside_bundle(*found, bundled.empty() ? bundled : bundled / "rife",
                      options.was_given("--rife-model"));
  const std::string_view wanted = nearest_rife_model(settings.rife_model);
  const std::string chosen = std::ranges::contains(kRifeForRtx, wanted) ? std::string(wanted) : "";
  ModelChoice choice = choose_in(*found, "rife_v", chosen, options.was_given("--rife-model"));
  // Like SPAN: a model of the folder outside the catalogue would be offered, then silently replaced.
  std::erase_if(choice.available, [](const std::string& name) {
    return !std::ranges::contains(kRifeForRtx, std::string_view(name));
  });
  return choice;
}

std::vector<std::filesystem::path> motion_model_dirs(const PlayerPaths& paths,
                                                     const std::optional<ModelChoice>& rife,
                                                     const std::optional<std::filesystem::path>& given) {
  std::vector<std::filesystem::path> dirs;
  const auto add = [&dirs](const std::filesystem::path& dir) {
    if (!dir.empty() && std::ranges::find(dirs, dir) == dirs.end()) dirs.push_back(dir);
  };
  if (given) add(*given);
  if (rife) add(rife->path.parent_path());
  if (!paths.models.empty()) add(paths.models / "rife");
  // Outside the package: the models kept in the data folder (~/.local/share/kirari/models/rife), then the
  // folder tools/release/fetch-models.sh fills for the engine tests (~/kirari/models/rife,
  // tests/CMakeLists.txt). A player run from the build tree has no models/ next to it: without them, it would
  // never find DistilDRBA.
  if (const std::filesystem::path data = paths::data_root(paths); !data.empty()) {
    add(data / "models" / "rife");
    add(data / "rife");
  }
  if (!paths.home.empty()) add(paths.home / kDevModelsDir / "rife");
  return dirs;
}

}  // namespace kirari::app::play
