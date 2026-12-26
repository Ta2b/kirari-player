// The settings of a playback against the command-line options: what they replace and what play.toml keeps;
// the contract is in settings_options.h.
#include "app/play/settings/settings_options.h"

#include <algorithm>
#include <array>
#include <string_view>

#include "app/play/settings/settings.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

template <auto... Members>
bool moved(const PlaySettings& running, const PlaySettings& started) {
  return ((running.*Members != started.*Members) || ...);
}
template <auto Member>
bool grade_moved(const PlaySettings& running, const PlaySettings& started) {
  return running.grade_values.*Member != started.grade_values.*Member;
}

// The options that give a setting (settings_for), and whether the player has changed it since: only what the
// option gives, as a preset built again for another machine changes the rest.
struct SettingOption {
  std::string_view name;
  bool (*changed)(const PlaySettings& running, const PlaySettings& started);
};
constexpr std::array kSettingOptions{
    SettingOption{"--mute", &moved<&PlaySettings::volume>},
    SettingOption{"--no-upscale", &moved<&PlaySettings::upscale>},
    SettingOption{"--no-restore-lines", &moved<&PlaySettings::restore_lines>},
    SettingOption{"--model", &moved<&PlaySettings::model>},
    SettingOption{"--work-height", &moved<&PlaySettings::work_height, &PlaySettings::work_height_off>},
    SettingOption{"--rife-model", &moved<&PlaySettings::rife_model, &PlaySettings::motion_engine>},
    SettingOption{"--motion", &moved<&PlaySettings::motion_engine>},
    SettingOption{
        "--rife",
        &moved<&PlaySettings::rife_factor, &PlaySettings::rife_factor_den, &PlaySettings::rife_auto>},
    SettingOption{"--truehdr-peak", &moved<&PlaySettings::true_hdr_peak>},
    SettingOption{"--smooth-drawings", &moved<&PlaySettings::smooth_drawings>},
    SettingOption{"--no-emitters", &grade_moved<&render::GradeSettings::emitters>},
    SettingOption{"--anime-contrast", &grade_moved<&render::GradeSettings::anime_contrast>},
    SettingOption{"--anime-saturation", &grade_moved<&render::GradeSettings::anime_saturation>},
};

// Two of them are flags, missing from `given`.
bool gives(const PlayOptions& options, std::string_view name) {
  if (name == "--smooth-drawings") return options.smooth_drawings;
  if (name == "--no-emitters") return options.no_emitters;
  return options.was_given(name);
}

}  // namespace

PlaySettings settings_for(const PlaySettings& saved, const PlayOptions& options) {
  PlaySettings s = saved;
  if (options.mute) s.volume = 0.0F;
  if (options.was_given("--no-upscale")) s.upscale = false;
  if (options.was_given("--no-restore-lines")) s.restore_lines = false;
  if (options.was_given("--model") && options.model) s.model = core::to_utf8(options.model->filename());
  if (options.was_given("--work-height")) s.work_height = s.work_height_off = options.work_height;
  // The loaded RIFE is the one the menu shows and --bench-out records.
  if (options.was_given("--rife-model") && options.rife_model) {
    s.rife_model = core::to_utf8(options.rife_model->filename());
    s.motion_engine = MotionEngine::Rife;
  }
  // --motion=gmfss: GMFSS Union alone, with or without --gmfss-native (the comparison of the two).
  if (options.motion) {
    constexpr std::array kEngines{MotionEngine::Rife, MotionEngine::DistilDrba, MotionEngine::Gmfss};
    s.motion_engine = kEngines[static_cast<std::size_t>(*options.motion)];
  }
  if (options.was_given("--rife")) {
    s.rife_factor = options.rife_factor;
    s.rife_factor_den = options.rife_factor_den;
    s.rife_auto = false;  // a multiplier given by hand turns off auto mode, as in the menu
  }
  if (options.was_given("--truehdr-peak")) s.true_hdr_peak = options.true_hdr_peak;
  if (options.smooth_drawings) s.smooth_drawings = true;
  if (options.was_given("--anime-contrast")) s.grade_values.anime_contrast = options.anime_contrast;
  if (options.was_given("--anime-saturation")) s.grade_values.anime_saturation = options.anime_saturation;
  if (options.no_emitters) s.grade_values.emitters = false;
  if (options.emitters_mask) s.grade_values.emitters_mask = true;
  return s;
}

PlaySettings settings_to_save(const PlaySettings& running, const PlaySettings& from_file,
                              const PlaySettings& started, const PlayOptions& options) {
  PlaySettings out = running;
  // with: the other fields of the same choice in the menu. One of them changed there makes this one a choice
  // too: x4 chosen over --rife=2 also leaves Auto.
  const auto keep = [&](std::string_view option, auto member, auto... with) {
    if (options.was_given(option) && running.*member == started.*member &&
        ((running.*with == started.*with) && ...))
      out.*member = from_file.*member;
  };
  keep("--mute", &PlaySettings::volume);
  keep("--no-upscale", &PlaySettings::upscale);
  keep("--no-restore-lines", &PlaySettings::restore_lines);
  keep("--model", &PlaySettings::model);
  keep("--work-height", &PlaySettings::work_height);
  keep("--work-height", &PlaySettings::work_height_off);
  keep("--rife-model", &PlaySettings::rife_model);
  keep("--rife-model", &PlaySettings::motion_engine, &PlaySettings::rife_model);
  keep("--motion", &PlaySettings::motion_engine, &PlaySettings::rife_model, &PlaySettings::gmfss_version);
  keep("--rife", &PlaySettings::rife_factor, &PlaySettings::rife_factor_den, &PlaySettings::rife_auto);
  keep("--rife", &PlaySettings::rife_factor_den, &PlaySettings::rife_factor, &PlaySettings::rife_auto);
  // The option turns Auto off for this playback only.
  keep("--rife", &PlaySettings::rife_auto, &PlaySettings::rife_factor, &PlaySettings::rife_factor_den);
  keep("--truehdr-peak", &PlaySettings::true_hdr_peak);
  // --smooth-drawings is a flag (missing from `given`): the command-line trial is not saved.
  if (options.smooth_drawings && running.smooth_drawings == started.smooth_drawings)
    out.smooth_drawings = from_file.smooth_drawings;
  // The anime boosts live in grade_values: an option given by hand is not saved.
  const auto keep_grade = [&](std::string_view option, int render::GradeSettings::* member) {
    if (options.was_given(option) && running.grade_values.*member == started.grade_values.*member)
      out.grade_values.*member = from_file.grade_values.*member;
  };
  // --no-emitters turns off the bright lights for this playback only: the menu's setting stays the file's.
  if (options.no_emitters && running.grade_values.emitters == started.grade_values.emitters)
    out.grade_values.emitters = from_file.grade_values.emitters;
  keep_grade("--anime-contrast", &render::GradeSettings::anime_contrast);
  keep_grade("--anime-saturation", &render::GradeSettings::anime_saturation);
  return out;
}

std::vector<std::string> options_left(const PlaySettings& running, const PlaySettings& started,
                                      const PlayOptions& options) {
  std::vector<std::string> left = options.left;
  for (const SettingOption& option : kSettingOptions)
    if (gives(options, option.name) && option.changed(running, started)) left.emplace_back(option.name);
  return left;
}

PlayOptions without_options(PlayOptions options, std::span<const std::string> left) {
  const PlayOptions none;
  for (const std::string& name : left) {
    if (!gives(options, name)) continue;
    std::erase(options.given, name);
    options.left.push_back(name);
    // The others are only read when `given` names them.
    if (name == "--mute") options.mute = none.mute;
    if (name == "--no-upscale") options.upscale = none.upscale;
    if (name == "--model") options.model.reset();
    if (name == "--rife-model") options.rife_model.reset();
    if (name == "--motion") options.motion.reset();
    if (name == "--smooth-drawings") options.smooth_drawings = none.smooth_drawings;
    if (name == "--no-emitters") options.no_emitters = none.no_emitters;
  }
  return options;
}

PlayOptions options_for(const PlayOptions& options, const PlaySettings& s) {
  PlayOptions out = options;
  out.upscale = s.upscale;
  // --model gives a full path: it stays as it is; otherwise the name chosen in the models folder (the player
  // looks for it next to the default model).
  if (!options.was_given("--model")) out.model.reset();
  out.work_height = work_height_of(s);
  out.rife_factor = s.rife_factor;
  out.rife_factor_den = s.rife_factor_den;
  out.true_hdr_peak = s.true_hdr_peak;
  return out;
}

}  // namespace kirari::app::play
