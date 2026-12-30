// The player's locations, in a single place: each folder and each file is computed here, not where it is
// used. Three roots: the data folder (paths.heavy: engine packages, downloaded models, LUTs), the folder of
// caches that rebuild themselves (paths.cache: built engines, derived models, plans, shader cache), and the
// settings folder (play.toml's, which --data-dir can move). Tests: tests/unit/app/paths_test.cpp.
#pragma once

#include <filesystem>
#include <string>

#include "app/play/player/player.h"
#include "media/bench_clip.h"

namespace kirari::app::play::paths {

// The data folder: paths.heavy, otherwise the parent of the built engines.
inline std::filesystem::path data_root(const PlayerPaths& p) {
  return p.heavy.empty() ? p.engines.parent_path() : p.heavy;
}
// The folder of caches that rebuild themselves: paths.cache, otherwise the data folder.
inline std::filesystem::path cache_root(const PlayerPaths& p) {
  return p.cache.empty() ? data_root(p) : p.cache;
}
// The derived models (native SPAN, fused RIFE and DistilDRBA): "modeles".
inline std::filesystem::path derived_models(const PlayerPaths& p) {
  return cache_root(p) / "modeles";
}
// The grade's LUTs, copied at the first launch.
inline std::filesystem::path luts(const PlayerPaths& p) {
  return data_root(p) / "luts";
}
// libplacebo's shader cache and that of the plan pre-analysis.
inline std::filesystem::path shader_cache(const PlayerPaths& p) {
  return cache_root(p) / "shaders.cache";
}
inline std::filesystem::path shot_cache(const PlayerPaths& p) {
  return cache_root(p) / "plans";
}
// The subtitles downloaded from a link (session/subtitle_link.h), removed after some weeks.
inline std::filesystem::path linked_subtitles(const PlayerPaths& p) {
  return cache_root(p) / "linked-subtitles";
}
// The bench sequence (media/bench_clip.h), written at the first bench: in the local folder, it does not
// travel with the roaming profile.
inline std::filesystem::path bench_clip(const PlayerPaths& p) {
  return data_root(p) / std::string(media::kBenchClipName);
}
// The settings folder: paths.settings, or the data folder without --data-dir.
inline std::filesystem::path settings_dir(const PlayerPaths& p) {
  return p.settings.empty() ? data_root(p) : p.settings;
}

// The files of the settings folder.
inline std::filesystem::path play_settings(const std::filesystem::path& dir) {
  return dir / "play.toml";
}
// play.toml as it was when the assistant started: "Restore the settings from before the wizard".
inline std::filesystem::path play_before_wizard(const std::filesystem::path& dir) {
  return dir / "play.avant-assistant.toml";
}
inline std::filesystem::path engine_settings(const std::filesystem::path& dir) {
  return dir / "settings.toml";
}
inline std::filesystem::path user_keys(const std::filesystem::path& dir) {
  return dir / "user.toml";
}
inline std::filesystem::path bench(const std::filesystem::path& dir) {
  return dir / "bench.toml";
}
inline std::filesystem::path resume(const std::filesystem::path& dir) {
  return dir / "resume.tsv";
}
// What the player has already announced once (notices.h), next to play.toml.
inline std::filesystem::path notices(const std::filesystem::path& dir) {
  return dir / "notices.toml";
}
// update.toml: the update state, in the player's folder (paths.data).
inline std::filesystem::path update_state(const std::filesystem::path& app_data) {
  return app_data / "update.toml";
}

}  // namespace kirari::app::play::paths
