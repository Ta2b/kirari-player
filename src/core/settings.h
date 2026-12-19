// Application settings, outside the profile: settings.toml, in the user's data directory. Missing at first
// launch: the defaults hold.
//
//   version = 1
//   first_run_done = true
//   first_run_step = 8
//   open_with_registered = true
//   calibration_postponed = 20441
//   calibration_span = true
//   calibration_rife = false
//   [engines]
//   chosen = ["vulkan", "cuda"]
//   installed = ["vulkan", "cuda"]
//   preferred = { upscale = "cuda", interpolate = "cuda" }
//   [playback]
//   resume_position = true
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/engines.h"
#include "core/profile.h"
#include "core/types.h"

namespace kirari::core {

// What an engine is preferred for. The old "truehdr" use (RTX HDR, retired) is ignored on reading.
enum class Usage : std::uint8_t { Upscale, Interpolate };
inline constexpr std::size_t kUsageCount = 2;

inline constexpr int kSettingsVersion = 1;

struct Settings {
  bool first_run_done = false;
  int first_run_step = 0;             // the last wizard screen seen (0: none), to resume midway
  bool open_with_registered = false;  // the "Open with" registration was done once: no re-registration
  std::vector<EngineId> chosen_engines{EngineId::Vulkan};     // checked in the "Engines" screen
  std::vector<EngineId> installed_engines{EngineId::Vulkan};  // present and verified
  std::array<std::optional<EngineId>, kUsageCount> preferred{EngineId::Vulkan, EngineId::Vulkan};
  bool resume_position = true;  // resume a video where it stopped
  // The day (since 1970-01-01) the automatic calibration was cancelled or failed; 0: never
  // (app/play/bench/auto_calibration.h).
  std::int64_t calibration_postponed = 0;
  // The stages the wizard's tastes keep, which Auto's own calibration measures again on another display or
  // card: SPAN (a sharper picture) and RIFE (smoother motion). Unset: never chosen, every stage.
  std::optional<bool> calibration_span;
  std::optional<bool> calibration_rife;
  friend bool operator==(const Settings&, const Settings&) = default;
};

// Ranges and consistency: no duplicate, Vulkan always chosen and installed, preferred engine installed and
// suited to its use.
std::expected<void, Refusal> validate_settings(const Settings& settings);

// Tolerant reading: a wrong value (type, unknown engine, out of range, duplicate) is dropped alone and named
// in skipped; the rest holds. Refusal only for the whole file: TOML syntax, missing or newer version.
std::expected<Settings, Refusal> parse_settings(std::string_view toml_text,
                                                std::vector<std::string>* skipped = nullptr);
// Missing file: default settings. Unreadable file: refusal, never a silent default.
std::expected<Settings, Refusal> load_settings(const std::filesystem::path& path,
                                               std::vector<std::string>* skipped = nullptr);

// Text of settings, merged into existing_toml whose unknown keys remain.
std::expected<std::string, Refusal> format_settings(const Settings& settings,
                                                    std::string_view existing_toml = "");
// Atomic write, after validation; keeps the file's unknown keys in place.
std::expected<void, Refusal> save_settings(const std::filesystem::path& path, const Settings& settings);

}  // namespace kirari::core
