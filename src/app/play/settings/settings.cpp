// The names and labels of the choices, the validation of the settings and what a change costs (live_part,
// change_between); the contract is in settings.h, reading and writing play.toml in settings_toml.cpp and
// settings_schema.cpp.
#include "app/play/settings/settings.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <format>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "app/play/settings/settings_refuse.h"
#include "app/play/settings/settings_schema.h"
#include "app/play/ui/ui_scale.h"
#include "chain/plan/anime4k_choice.h"
#include "chain/plan/chain_shape.h"
#include "core/utf8_path.h"
#include "render/cube_lut.h"

namespace kirari::app::play {

// --- Names and labels of the choices ---

namespace {

struct DownscaleName {
  Downscale filter;
  std::string_view key;
  std::string_view label;
};
// In the order of core::DownscaleFilter's values.
constexpr std::array<DownscaleName, kDownscaleCount> kDownscales{{
    {Downscale::Area, "area", "Area"},
    {Downscale::Spline36, "spline36", "Spline36"},
    {Downscale::Bilinear, "bilinear", "Bilinear"},
    {Downscale::Bicubic, "bicubic", "Bicubic"},
    {Downscale::Mitchell, "mitchell", "Mitchell"},
    {Downscale::CatmullRom, "catmull-rom", "Catmull-Rom"},
    {Downscale::Hermite, "hermite", "Hermite"},
}};

template <class T>
std::expected<void, Refusal> check(std::string_view key, T value, core::Range<T> range) {
  if (range.contains(value)) return {};
  return refuse_key(RefusalCode::FieldOutOfRange, std::string(key),
                    std::format(": {} outside {} to {}", value, range.lo, range.hi));
}

// The interface size: 0 (automatic) or kUiScalePercent.
std::expected<void, Refusal> check_ui_scale(int percent) {
  if (percent == 0) return {};
  return check("general.interface_size", percent, kUiScalePercent);
}

// Language tags: letters and hyphens ("fre", "en-US").
std::expected<void, Refusal> check_languages(std::string_view key,
                                             const std::vector<std::string>& languages) {
  for (const std::string& tag : languages) {
    const bool letters = !tag.empty() && tag.size() <= 16 && std::ranges::all_of(tag, [](char c) {
      return std::isalpha(static_cast<unsigned char>(c)) != 0 || c == '-';
    });
    if (!letters)
      return refuse_key(RefusalCode::FieldOutOfRange, std::string(key),
                        std::format(": \"{}\" is not a language tag", tag));
  }
  return {};
}

bool is_noise(std::string_view token) {
  // b5f48, SPANF3, unshuffle, fp16, 1x3xHxW, dyn-HW, op21, dynamo: how the model was made.
  if (token.starts_with("SPAN") || token == "unshuffle" || token == "fp16" || token == "rgb" ||
      token == "dynamo" || token.starts_with("dyn-") || token.starts_with("1x3x"))
    return true;
  if (token.size() >= 3 && token.starts_with("op") && std::isdigit(static_cast<unsigned char>(token[2])))
    return true;
  if (token.size() >= 4 && token[0] == 'b' && std::isdigit(static_cast<unsigned char>(token[1])) &&
      token.find('f') != std::string_view::npos)
    return true;
  return false;
}

}  // namespace

std::string model_label(const std::string& file) {
  if (const auto size = anime4k_size(file)) return anime4k_label(*size);
  std::string_view name = file;
  if (name.ends_with(".onnx")) name.remove_suffix(5);
  if (name.starts_with("2x_")) name.remove_prefix(3);
  if (name.starts_with("AnimeJaNai_")) name.remove_prefix(11);
  std::string out;
  while (!name.empty()) {
    const std::size_t cut = name.find('_');
    const std::string_view token = name.substr(0, cut);
    if (!is_noise(token)) {
      std::string word(token);
      // "V3.1Sharp1": "V3.1 Sharp1".
      if (const std::size_t sharp = word.find("Sharp"); sharp != std::string::npos && sharp > 0)
        word.insert(sharp, " ");
      out += out.empty() ? word : " " + word;
    }
    if (cut == std::string_view::npos) break;
    name.remove_prefix(cut + 1);
  }
  return out.empty() ? file : out;
}

std::string rife_label(const std::string& file) {
  std::string_view name = file;
  if (name.ends_with(".onnx")) name.remove_suffix(5);
  if (!name.starts_with("rife_v")) return file;
  name.remove_prefix(6);
  std::string out = "RIFE ";
  for (const char c : name) out += c == '_' ? ' ' : c;
  return out;
}

std::string_view name(MotionEngine engine) {
  switch (engine) {
    case MotionEngine::Rife:
      return "rife";
    case MotionEngine::DistilDrba:
      return "distil_drba";
    case MotionEngine::Apple:
      return "apple";
    case MotionEngine::Gmfss:
      return "gmfss_union";
  }
  return "rife";
}

std::string_view label(MotionEngine engine) {
  switch (engine) {
    case MotionEngine::Rife:
      return "RIFE";
    case MotionEngine::DistilDrba:
      return "DistilDRBA";
    case MotionEngine::Apple:
      return "Apple (retired)";
    case MotionEngine::Gmfss:
      return "GMFSS";
  }
  return "RIFE";
}

std::string_view name(GmfssVersion version) {
  switch (version) {
    case GmfssVersion::FortunaUnion:
      return "fortuna_union";
    case GmfssVersion::AnimeRun:
      return "animerun";
    case GmfssVersion::NeuFlow:
      return "neuflow_v2";
  }
  return "fortuna_union";
}

std::string_view label(GmfssVersion version) {
  switch (version) {
    case GmfssVersion::FortunaUnion:
      return "Fortuna Union";
    case GmfssVersion::AnimeRun:
      return "AnimeRun";
    case GmfssVersion::NeuFlow:
      return "NeuFlow v2";
  }
  return "Fortuna Union";
}

std::string_view name(SpanOrder order) {
  switch (order) {
    case SpanOrder::Auto:
      return "auto";
    case SpanOrder::Before:
      return "before";
    case SpanOrder::After:
      return "after";
  }
  return "auto";
}

std::string_view name(FinalScaler scaler) {
  switch (scaler) {
    case FinalScaler::Default:
      return "default";
    case FinalScaler::EwaLanczos:
      return "ewa_lanczos";
    case FinalScaler::EwaLanczosSharp:
      return "ewa_lanczos_sharp";
  }
  return "default";
}

std::string_view label(FinalScaler scaler) {
  switch (scaler) {
    case FinalScaler::Default:
      return i18n::tr("libplacebo default");
    case FinalScaler::EwaLanczos:
      return i18n::tr("EWA Lanczos");
    case FinalScaler::EwaLanczosSharp:
      return i18n::tr("EWA Lanczos sharp");
  }
  return i18n::tr("libplacebo default");
}

std::string_view name(HdrMode mode) {
  switch (mode) {
    case HdrMode::Auto:
      return "auto";
    case HdrMode::On:
      return "on";
    case HdrMode::Off:
      return "off";
  }
  return "auto";
}

std::string_view name(UiTheme theme) {
  switch (theme) {
    case UiTheme::Classic:
      return "classic";
    case UiTheme::Fluent:
      return "fluent";
    case UiTheme::Material:
      return "material";
    case UiTheme::Minimal:
      return "minimal";
    case UiTheme::Adwaita:
      return "adwaita";
    case UiTheme::Salon:
      return "salon";
    case UiTheme::Breeze:
      return "breeze";
    case UiTheme::MacOS:
      return "macos";
    case UiTheme::Glass:
      return "glass";
  }
  return "classic";
}

std::string_view label(UiTheme theme) {
  switch (theme) {
    case UiTheme::Classic:
      return i18n::tr("Classic");
    case UiTheme::Fluent:
      return "Fluent";
    case UiTheme::Material:
      return "Material";
    case UiTheme::Minimal:
      return i18n::tr("Minimal");
    case UiTheme::Adwaita:
      return "Adwaita";
    case UiTheme::Salon:
      return i18n::tr("Living room");
    case UiTheme::Breeze:
      return "Breeze";
    case UiTheme::MacOS:
      return "macOS";
    case UiTheme::Glass:
      return "Liquid Glass";
  }
  return {};
}

std::string_view name(AccentColor color) {
  switch (color) {
    case AccentColor::Theme:
      return "theme";
    case AccentColor::Cyan:
      return "cyan";
    case AccentColor::Blue:
      return "blue";
    case AccentColor::Violet:
      return "violet";
    case AccentColor::Sakura:
      return "sakura";
  }
  return "theme";
}

std::string_view label(AccentColor color) {
  switch (color) {
    case AccentColor::Theme:
      return i18n::tr("The theme's");
    case AccentColor::Cyan:
      return i18n::tr("Cyan");
    case AccentColor::Blue:
      return i18n::tr("Blue");
    case AccentColor::Violet:
      return i18n::tr("Violet");
    case AccentColor::Sakura:
      return i18n::tr("Sakura pink");
  }
  return {};
}

std::string_view name(OledBlack mode) {
  switch (mode) {
    case OledBlack::Auto:
      return "auto";
    case OledBlack::On:
      return "on";
    case OledBlack::Off:
      return "off";
  }
  return "auto";
}

std::string_view label(OledBlack mode) {
  switch (mode) {
    case OledBlack::Auto:
      return i18n::tr("Auto (from the display)");
    case OledBlack::On:
      return i18n::tr("On");
    case OledBlack::Off:
      return i18n::tr("Off");
  }
  return i18n::tr("Auto (from the display)");
}

std::string_view name(Downscale filter) {
  return kDownscales[static_cast<std::size_t>(filter)].key;
}

std::string_view label(Downscale filter) {
  return kDownscales[static_cast<std::size_t>(filter)].label;
}

std::string_view badge_text(Badge badge) {
  switch (badge) {
    case Badge::Recommended:
      return i18n::tr("Recommended");
    case Badge::Fastest:
      return i18n::tr("Fastest");
    case Badge::Finest:
      return i18n::tr("Finest");
    case Badge::Experimental:
      return i18n::tr("Experimental");
  }
  return {};
}

std::optional<Badge> badge_of(Downscale filter) {
  switch (filter) {
    case Downscale::Hermite:
      return Badge::Recommended;
    case Downscale::Bilinear:
      return Badge::Fastest;
    case Downscale::Spline36:
      return Badge::Finest;
    default:
      return std::nullopt;
  }
}

std::string resolution_text(int height) {
  return std::format("{}p", height);
}

// --- Validation ---

namespace {

// Languages: number of presets and language tags.
std::expected<void, Refusal> check_language_settings(const PlaySettings& s) {
  if (s.language_presets.size() > limits::kLanguagePresets)
    return refuse_key(
        RefusalCode::FieldOutOfRange, "languages.presets",
        std::format(": {} presets, {} at most", s.language_presets.size(), limits::kLanguagePresets));
  // A faulty language only sets aside the list of preferences (tolerant reading): the language and the
  // version stay.
  if (auto ok = check_languages("languages.own", {s.own_language}); !ok) return std::unexpected(ok.error());
  for (std::size_t i = 0; i < s.language_presets.size(); ++i) {
    const media::LanguagePreset& preset = s.language_presets[i];
    const auto tags = [](const std::string& tag) {
      return tag.empty() ? std::vector<std::string>{} : std::vector{tag};
    };
    if (auto ok = check_languages("languages.presets", tags(preset.audio)); !ok)
      return std::unexpected(ok.error());
    if (auto ok = check_languages("languages.presets", tags(preset.subtitles)); !ok)
      return std::unexpected(ok.error());
  }
  return {};
}

// The grade, the LUT and HDR: each slider within its bounds.
std::expected<void, Refusal> check_color_settings(const PlaySettings& s) {
  if (s.true_hdr_peak != 0) {
    if (auto peak = check("hdr.peak", s.true_hdr_peak, limits::kTrueHdrPeak); !peak)
      return std::unexpected(peak.error());
  }
  for (const auto& [field, value] : {std::pair{"colors.contrast", s.grade_values.anime_contrast},
                                     std::pair{"colors.saturation", s.grade_values.anime_saturation}}) {
    if (auto in = check(field, value, render::grade_limits::kAnimePercent); !in)
      return std::unexpected(in.error());
  }
  // Contrast and saturation checked, play.toml only holds the deep blacks among what render checks (its
  // margin for a slider's float included). Its refusal names no key: save_settings would take it for a file
  // that cannot be written.
  if (auto grade = render::check_grade_settings(s.grade_values); !grade)
    return refuse_key(grade.error().code, "colors.deep_blacks", std::format(": {}", grade.error().detail));
  if (auto steps = check("video.true_black_threshold", s.oled_black_steps, render::grade_limits::kBlackSteps);
      !steps)
    return std::unexpected(steps.error());
  constexpr core::Range<int> kLookSlider{-100, 100};
  for (const auto& [field, value, range] : {std::tuple{"colors.lut_contrast", s.look_contrast, kLookSlider},
                                            {"colors.lut_highlights", s.look_highlight, kLookSlider},
                                            {"hdr.white_level", s.white_level, kWhiteLevel}}) {
    if (auto in = check(field, value, range); !in) return std::unexpected(in.error());
  }
  return {};
}

bool has_control(std::string_view text) {
  return std::ranges::any_of(text, [](char c) { return static_cast<unsigned char>(c) < 0x20 || c == 0x7f; });
}

// A card or device name as the system gives it: a few dozen characters, a few hundred at most.
bool device_name(std::string_view name) {
  constexpr std::size_t kMaxNameBytes = 512;
  return name.size() <= kMaxNameBytes && !has_control(name);
}

}  // namespace

std::expected<PlaySettings, Refusal> validate(const PlaySettings& s) {
  if (!valid_factor(factor_of(s))) {
    return refuse_key(RefusalCode::FieldOutOfRange, "interpolation.factor",
                      std::format(": {}/{} outside 0 to {} (integer or half)", s.rife_factor,
                                  s.rife_factor_den, limits::kRifeFactor.hi));
  }
  const std::array<std::expected<void, Refusal>, 13> checks{
      check("upscaling.work_height", s.work_height, limits::kWorkHeight),
      check("upscaling.work_height_off", s.work_height_off, limits::kWorkHeight),
      check("audio.delay_ms", s.audio_delay_ms, limits::kAudioDelayMs),
      check("audio.display_latency_ms", s.video_latency_ms, limits::kVideoLatencyMs),
      check("audio.volume", s.volume, limits::kVolume),
      check("languages.subtitle_size", s.subtitle_scale, limits::kSubtitleScale),
      check("languages.subtitle_position", s.subtitle_position, limits::kSubtitlePosition),
      check("languages.subtitle_outline", s.subtitle_style.outline, limits::kSubtitleEdge),
      check("languages.subtitle_shadow", s.subtitle_style.shadow, limits::kSubtitleEdge),
      check("upscaling.sharpness", s.sharpness, limits::kSharpness),
      check("upscaling.film_grain", s.grain, limits::kGrain),
      check_ui_scale(s.ui_scale),
      check("general.auto_skip_delay", s.auto_skip_delay_s, limits::kAutoSkipDelayS),
  };
  for (const auto& checked : checks) {
    if (!checked) return std::unexpected(checked.error());
  }
  if (s.auto_cap != 0 && (s.auto_cap < kAutoCapMin || s.auto_cap > kAutoCapMax))
    return refuse_key(
        RefusalCode::FieldOutOfRange, "interpolation.fps_limit",
        std::format(": {} outside {} to {} (0: the screen)", s.auto_cap, kAutoCapMin, kAutoCapMax));
  if (auto ok = check_language_settings(s); !ok) return std::unexpected(ok.error());
  if (auto ok = check_color_settings(s); !ok) return std::unexpected(ok.error());
  // A folder without line breaks or null bytes, of a path's length.
  // Absolute: a relative folder would depend on the folder the player was started from (a file association,
  // a shortcut). Empty: the default folder.
  if (s.screenshot_dir.size() > kMaxFolderBytes || has_control(s.screenshot_dir) ||
      (!s.screenshot_dir.empty() && !core::path_from_utf8(s.screenshot_dir).is_absolute()))
    return refuse_key(RefusalCode::FieldOutOfRange, "general.screenshot_folder", ": not a full folder path");
  // A file name in the models folder: no folder, no way out of it, no Windows drive ("C:x").
  if (s.model.find_first_of("/\\:") != std::string::npos || s.model.find("..") != std::string::npos ||
      has_control(s.model))
    return refuse_key(RefusalCode::FieldOutOfRange, "upscaling.model",
                      std::format(": \"{}\" is not a file name", s.model));
  // Names given by the system (cards, fonts, audio devices): a name's length, without control characters.
  if (!device_name(s.gpu))
    return refuse_key(RefusalCode::FieldOutOfRange, "video.gpu", ": not a graphics card name");
  if (!device_name(s.ui_font))
    return refuse_key(RefusalCode::FieldOutOfRange, "general.interface_font", ": not a font name");
  if (!device_name(s.subtitle_style.font))
    return refuse_key(RefusalCode::FieldOutOfRange, "languages.subtitle_font", ": not a font name");
  if (!device_name(s.audio_device))
    return refuse_key(RefusalCode::FieldOutOfRange, "audio.device", ": not an audio device name");
  for (const auto& [device, ms] : s.audio_device_delays_ms)
    if (!device_name(device))
      return refuse_key(RefusalCode::FieldOutOfRange, "audio.device_delays", ": not an audio device name");
  return s;
}

std::string ignored_values_note(const std::vector<std::string>& ignored) {
  if (ignored.size() == 1 && ignored.front().starts_with(kSetAsidePrefix))
    return i18n::tr_format(
        "play.toml was written by an older version: the settings went back to their default, the old file is "
        "kept as {}",
        ignored.front().substr(kSetAsidePrefix.size()));
  constexpr std::size_t kShown = 3;
  std::string keys;
  for (std::size_t i = 0; i < ignored.size() && i < kShown; ++i) {
    // "section.key (reason)" or "[section] (reason)": the key alone.
    const std::string& entry = ignored[i];
    const std::string key = entry.substr(0, entry.find(" ("));
    keys += keys.empty() ? key : ", " + key;
  }
  if (keys.empty()) return {};
  if (ignored.size() > kShown) keys += ", …";
  return i18n::tr_format("Invalid settings in play.toml went back to their default: {}", keys);
}

// --- Live settings ---

PlaySettings idle_part(const PlaySettings& running, const PlaySettings& wanted) {
  PlaySettings s = wanted;
  s.gpu = running.gpu;  // the fields of restart_reasons, and only them
  s.fast_precision = running.fast_precision;
  return s;
}

namespace {

// What the wanted interpolation has to load (below, with the other costs); empty: nothing, it is off or the
// loaded engine plays it as it is. live_part and change_between both ask it: a choice that this list holds
// back is the one the panel announces.
std::vector<std::string> engine_reasons(const PlaySettings& running, const PlaySettings& wanted,
                                        bool rife_loaded, const OpenedChain* opened);

}  // namespace

namespace {

void take_interface(PlaySettings& s, const PlaySettings& wanted) {
  s.ui_scale = wanted.ui_scale;
  s.ui_font = wanted.ui_font;
  s.theme = wanted.theme;
  s.accent = wanted.accent;
  s.reduce_motion = wanted.reduce_motion;
}

void take_subtitles(PlaySettings& s, const PlaySettings& wanted) {
  s.subtitle_scale = wanted.subtitle_scale;
  s.subtitle_position = wanted.subtitle_position;
  s.subtitle_style = wanted.subtitle_style;
  s.subtitle_delay_ms = wanted.subtitle_delay_ms;
}

}  // namespace

PlaySettings live_part(const PlaySettings& running, const PlaySettings& wanted, bool rife_loaded,
                       const OpenedChain* opened) {
  PlaySettings s = running;
  s.preset = wanted.preset;
  // The Auto tastes: the menu applies them through the chain fields they change, which announce their cost.
  s.auto_sharper = wanted.auto_sharper;
  s.auto_smoother = wanted.auto_smoother;
  s.downscale = wanted.downscale;
  s.auto_cap = wanted.auto_cap;
  s.auto_off = wanted.auto_off;
  if (!wanted.upscale) s.span_precision = wanted.span_precision;  // without SPAN, nothing to reload
  if (!running.upscale && !wanted.upscale) {  // likewise for the model, the lines and the working height
    s.model = wanted.model;
    s.work_height = wanted.work_height;
    s.restore_lines = wanted.restore_lines;
    s.natural_lines = wanted.natural_lines;
  }
  if (running.upscale && wanted.upscale) s.work_height_off = wanted.work_height_off;  // it waits for the off
  // Stabilisation off on both sides: its size waits until it is turned on (settle announces nothing).
  if (running.temporal_fix == TemporalFix::Off && wanted.temporal_fix == TemporalFix::Off)
    s.temporal_fix_full = wanted.temporal_fix_full;
  // The engine goes through when it has nothing to load, with the settings another engine alone would read.
  const bool engine_ready = engine_reasons(running, wanted, rife_loaded, opened).empty();
  if (engine_ready) {
    s.motion_engine = wanted.motion_engine;
    s.rife_model = wanted.rife_model;
    s.gmfss_version = wanted.gmfss_version;
    s.span_order = wanted.span_order;
    s.rife_fused = wanted.rife_fused;
    s.drba_fused = wanted.drba_fused;
    s.smooth_drawings = wanted.smooth_drawings;
    s.cubic_warp = wanted.cubic_warp;
  }
  // The multiplier too, and on its own while the interpolation runs. Turned on for an engine to load, it
  // waits with it: the loaded engine would play in its place.
  if (engine_ready || running.rife_factor >= 2) {
    s.rife_auto = wanted.rife_auto;
    s.rife_factor = wanted.rife_factor;
    s.rife_factor_den = wanted.rife_factor_den;
  }
  s.true_hdr_peak = wanted.true_hdr_peak;  // hdr_native stays the output's (it follows the system)
  s.hdr_mode = wanted.hdr_mode;            // the player's loop derives hdr_native from it
                                           // (display_follow.cpp)
  s.final_scaler = wanted.final_scaler;
  s.deband = wanted.deband;
  s.trim_bars = wanted.trim_bars;
  s.sharpness = wanted.sharpness;
  s.grain = wanted.grain;
  s.autoplay_next = wanted.autoplay_next;
  s.remaining_time = wanted.remaining_time;
  s.skip_button = wanted.skip_button;
  s.auto_skip = wanted.auto_skip;
  s.auto_skip_delay_s = wanted.auto_skip_delay_s;
  s.online_themes = wanted.online_themes;
  s.animethemes = wanted.animethemes;
  s.screenshot_dir = wanted.screenshot_dir;
  s.discord = wanted.discord;
  s.anilist_list = wanted.anilist_list;
  s.mal_list = wanted.mal_list;
  s.seek_previews = wanted.seek_previews;
  s.update_mode = wanted.update_mode;
  s.update_frequency = wanted.update_frequency;
  s.language = wanted.language;
  // "My language" and the version wait with the choices they made; alone (choices set one by one), they
  // change no track.
  if (!languages_changed(running, wanted)) {
    s.own_language = wanted.own_language;
    s.language_version = wanted.language_version;
  }
  take_interface(s, wanted);
  s.system_hdr = wanted.system_hdr;
  // Another device's delay only holds at reopening: live, the current device's sound is not shifted, and this
  // delay is not saved for it.
  if (wanted.audio_device == running.audio_device) s.audio_delay_ms = wanted.audio_delay_ms;
  s.display_sync = wanted.display_sync;
  s.video_latency_ms = wanted.video_latency_ms;
  s.volume = wanted.volume;
  take_subtitles(s, wanted);
  s.grade = wanted.grade;
  s.grade_values = wanted.grade_values;
  s.look_contrast = wanted.look_contrast;
  s.look_highlight = wanted.look_highlight;
  s.white_level = wanted.white_level;
  s.flash_guard = wanted.flash_guard;
  s.oled_black = wanted.oled_black;
  s.oled_black_steps = wanted.oled_black_steps;
  s.keep_poses = wanted.keep_poses;
  s.steady_pacing = wanted.steady_pacing;
  s.strong_middle = wanted.strong_middle;
  s.oled_care = wanted.oled_care;
  s.steady_cadence = wanted.steady_cadence;
  s.card_clock = wanted.card_clock;
  s.stats = wanted.stats;
  // The card and the precision of the engines: set at launch, they wait for "Apply", which
  // restarts the player (change_between: Restart). What requires another ring or another warp order waits
  // for the reopening, all at once: the current cadence stays the one the chain was opened for.
  if (opened != nullptr && !fits(*opened, s)) {
    s.rife_auto = running.rife_auto;
    s.auto_cap = running.auto_cap;
    s.rife_factor = running.rife_factor;
    s.rife_factor_den = running.rife_factor_den;
  }
  // A preset chosen, a stage of the Auto ticked or unticked, or Custom reached, by a gesture whose chain
  // waits for "Apply" (another model, a working height, a preset that reloads SPAN): the whole gesture waits
  // with it, preset and stages included, so that "Discard changes" or closing the panel leaves them and the
  // chain as they were.
  const bool rebuilds = wanted.preset != running.preset || wanted.auto_sharper != running.auto_sharper ||
                        wanted.auto_smoother != running.auto_smoother;
  if (rebuilds && change_between(s, with_chain(s, wanted), rife_loaded, opened).cost > ChangeCost::Live) {
    ChainSettings held = static_cast<const ChainSettings&>(running);
    held.true_hdr_peak = s.true_hdr_peak;
    held.hdr_mode = s.hdr_mode;
    held.hdr_native = s.hdr_native;
    held.steady_pacing = s.steady_pacing;
    static_cast<ChainSettings&>(s) = held;
  }
  return s;
}

int playing_delay_ms(const PlaySettings& shown, const std::string& playing_device) {
  if (shown.audio_device != playing_device)
    if (const auto aside = shown.audio_device_delays_ms.find(playing_device);
        aside != shown.audio_device_delays_ms.end())
      return aside->second;
  return shown.audio_delay_ms;
}

void take_playing_delay(PlaySettings& shown, const PlaySettings& running) {
  if (shown.audio_device != running.audio_device)
    if (const auto aside = shown.audio_device_delays_ms.find(running.audio_device);
        aside != shown.audio_device_delays_ms.end()) {
      aside->second = running.audio_delay_ms;
      return;
    }
  shown.audio_delay_ms = running.audio_delay_ms;
}

PlaySettings follow_running(const PlaySettings& draft, const PlaySettings& seen,
                            const PlaySettings& running) {
  // A three-way merge: what running changed since seen comes from elsewhere (the keys, the assistant, the
  // calibration, the preset of another display) and replaces the draft's value; the rest keeps the draft's,
  // choices waiting for "Apply" included. What the panel does not edit follows running.
  PlaySettings s = running;
  for (const SettingKey& key : setting_keys())
    if (!setting_differs(key, seen, running)) copy_setting(key, draft, s);
  // Another device chosen in the draft keeps its own delay.
  if (running.audio_delay_ms != seen.audio_delay_ms) {
    s.audio_delay_ms = draft.audio_delay_ms;
    take_playing_delay(s, running);
  }
  // The panel's settings outside play.toml.
  if (running.subtitle_delay_ms == seen.subtitle_delay_ms) s.subtitle_delay_ms = draft.subtitle_delay_ms;
  if (running.stats.pairs == seen.stats.pairs) s.stats.pairs = draft.stats.pairs;
  return s;
}

// --- Cost of a change ---

namespace {

// The shape drawn at opening: what wanted asks for and the open chain does not have. The warp order is only
// mentioned if the span_order setting does not already say it. opened nullptr: no chain.
void add_shape_reasons(std::vector<std::string>& reopen, const PlaySettings& running,
                       const PlaySettings& wanted, const OpenedChain* opened) {
  if (opened == nullptr || fits(*opened, wanted)) return;
  const ChainShape shape = chain_shape(wanted, *opened);
  if (shape.ring > opened->shape.ring)
    reopen.emplace_back(i18n::tr("the frame ring grows for this interpolation"));
  if (shape.warp_after_span != opened->shape.warp_after_span && running.span_order == wanted.span_order)
    reopen.emplace_back(shape.warp_after_span ? i18n::tr("warp runs after SPAN")
                                              : i18n::tr("warp runs before SPAN"));
}

// The options of the RIFE stage changed along with RIFE: "Smooth held drawings" (the stage reads five frames
// ahead, or more) and the Catmull-Rom warp.
void add_rife_option_reasons(std::vector<std::string>& reopen, const PlaySettings& base,
                             const PlaySettings& wanted) {
  if (wanted.rife_factor < 2 || wanted.motion_engine != MotionEngine::Rife) return;
  if (base.smooth_drawings != wanted.smooth_drawings) {
    reopen.emplace_back(wanted.smooth_drawings ? i18n::tr("held drawings are smoothed (frames read ahead)")
                                               : i18n::tr("held drawings keep their rhythm"));
  }
  if (base.cubic_warp != wanted.cubic_warp) {
    reopen.emplace_back(wanted.cubic_warp ? i18n::tr("the interpolation warp turns Catmull-Rom")
                                          : i18n::tr("the interpolation warp turns bilinear"));
  }
}

void add_warp_order_reason(std::vector<std::string>& reopen, const PlaySettings& base,
                           const PlaySettings& wanted) {
  if (wanted.rife_factor >= 2 && base.span_order != wanted.span_order)
    reopen.emplace_back(wanted.span_order == SpanOrder::Before  ? i18n::tr("warp runs before SPAN")
                        : wanted.span_order == SpanOrder::After ? i18n::tr("warp runs after SPAN")
                                                                : i18n::tr("warp order follows the output"));
}

// What a changed upscaling reloads: SPAN, or Anime4K, which has nothing to build.
std::string upscale_reason(const PlaySettings& wanted) {
  if (wanted.upscale && anime4k_size(wanted.model)) return i18n::tr("the upscaler changes to Anime4K");
  return i18n::tr("SPAN reloads (prepared the first time for this size)");
}

// The reopening and its reasons, joined for the panel's box.
Change reopen_for(const std::vector<std::string>& reasons) {
  std::string reason;
  for (const std::string& part : reasons) reason += std::format("{}{}", reason.empty() ? "" : " ; ", part);
  return Change{.cost = ChangeCost::Reopen,
                .reason = reason + i18n::tr(" ; playback resumes at the same spot")};
}

// Sound and subtitles: the device, night mode, and the languages, which choose the tracks again when the
// video opens (player/pipeline.cpp).
void add_track_reasons(std::vector<std::string>& reopen, const PlaySettings& running,
                       const PlaySettings& wanted) {
  if (running.audio_device != wanted.audio_device) reopen.emplace_back(i18n::tr("the output device changes"));
  if (running.audio_night != wanted.audio_night) reopen.emplace_back(i18n::tr("night mode changes"));
  if (languages_changed(running, wanted))
    reopen.emplace_back(i18n::tr("the audio and subtitle tracks are chosen again"));
}

// Fused on or off for the requested interpolation: RIFE (six engines) or DistilDRBA (four).
void add_fused_reasons(std::vector<std::string>& reopen, const PlaySettings& base,
                       const PlaySettings& wanted) {
  if (wanted.rife_factor < 2) return;
  const bool rife = wanted.motion_engine == MotionEngine::Rife || wanted.motion_engine == MotionEngine::Gmfss;
  if (rife && base.rife_fused != wanted.rife_fused)
    reopen.emplace_back(wanted.rife_fused ? i18n::tr("fused RIFE (prepared the first time for this size)")
                                          : i18n::tr("whole RIFE instead of fused RIFE"));
  if (wanted.motion_engine == MotionEngine::DistilDrba && base.drba_fused != wanted.drba_fused)
    reopen.emplace_back(wanted.drba_fused
                            ? i18n::tr("fused DistilDRBA (prepared the first time for this size)")
                            : i18n::tr("whole DistilDRBA instead of fused DistilDRBA"));
}

// The loaded interpolation engine: the one from the opening, not the current setting. With interpolation cut,
// a choice of engine, model, precision, fusion or order goes live (live_part) without reloading anything:
// when it comes back, it is the loaded chain that must be compared with the choice.
PlaySettings loaded_base(const PlaySettings& running, bool rife_loaded, const OpenedChain* opened) {
  PlaySettings base = running;
  if (!rife_loaded || opened == nullptr || !opened->loaded) return base;
  base.motion_engine = opened->loaded->motion_engine;
  base.rife_model = opened->loaded->rife_model;
  base.gmfss_version = opened->loaded->gmfss_version;
  base.span_order = opened->loaded->span_order;
  base.rife_fused = opened->loaded->rife_fused;
  base.drba_fused = opened->loaded->drba_fused;
  base.smooth_drawings = opened->loaded->smooth_drawings;
  base.cubic_warp = opened->loaded->cubic_warp;
  return base;
}

std::vector<std::string> engine_reasons(const PlaySettings& running, const PlaySettings& wanted,
                                        bool rife_loaded, const OpenedChain* opened) {
  std::vector<std::string> reopen;
  if (wanted.rife_factor < 2) return reopen;
  const PlaySettings base = loaded_base(running, rife_loaded, opened);
  if (running.rife_factor < 2 && !rife_loaded)
    reopen.emplace_back(i18n::tr("the interpolation engine loads (prepared the first time for this size)"));
  if (base.motion_engine != wanted.motion_engine)
    reopen.emplace_back(i18n::tr("the interpolation engine changes"));
  add_fused_reasons(reopen, base, wanted);
  add_rife_option_reasons(reopen, base, wanted);
  if (wanted.motion_engine == MotionEngine::Rife && base.rife_model != wanted.rife_model)
    reopen.emplace_back(i18n::tr("the RIFE model loads (prepared the first time for this size)"));
  if (wanted.motion_engine == MotionEngine::Gmfss && base.motion_engine == MotionEngine::Gmfss &&
      base.gmfss_version != wanted.gmfss_version)
    reopen.emplace_back(i18n::tr("the GMFSS version changes (prepared the first time for this size)"));
  add_warp_order_reason(reopen, base, wanted);
  return reopen;
}

// What only a new launch takes (ChangeCost::Restart).
std::vector<std::string> restart_reasons(const PlaySettings& running, const PlaySettings& wanted) {
  std::vector<std::string> out;
  if (running.gpu != wanted.gpu) out.emplace_back(i18n::tr("the graphics card changes"));
  if (running.fast_precision != wanted.fast_precision)
    out.emplace_back(i18n::tr("Vulkan engines are built again with the new precision"));
  return out;
}

// The end of change_between: stabilisation, faces, then restart, reload, live or nothing.
Change settle(const PlaySettings& running, const PlaySettings& wanted, std::vector<std::string> reopen) {
  if (running.temporal_fix != wanted.temporal_fix) {
    reopen.emplace_back(
        wanted.temporal_fix == TemporalFix::Off
            ? i18n::tr("temporal stabilization turns off")
            : i18n::tr("temporal stabilization loads (prepared the first time for this size)"));
  } else if (wanted.temporal_fix != TemporalFix::Off &&
             running.temporal_fix_full != wanted.temporal_fix_full) {
    reopen.emplace_back(
        i18n::tr("temporal stabilization changes size (prepared the first time for this size)"));
  }
  if (running.kernel_check != wanted.kernel_check)
    reopen.emplace_back(wanted.kernel_check ? i18n::tr("the kernels are checked")
                                            : i18n::tr("the kernels serve without their check"));
  if (running.experimental != wanted.experimental)
    reopen.emplace_back(i18n::tr("experimental settings change"));
  std::vector<std::string> all = restart_reasons(running, wanted);
  if (!all.empty()) {
    all.insert(all.end(), reopen.begin(), reopen.end());
    std::string reason;
    for (const std::string& part : all) reason += std::format("{}{}", reason.empty() ? "" : " ; ", part);
    return Change{.cost = ChangeCost::Restart,
                  .reason = reason + i18n::tr(" ; the player restarts on this video, at the same spot")};
  }
  if (!reopen.empty()) return reopen_for(reopen);
  if (running == wanted) return {};
  return Change{.cost = ChangeCost::Live};
}

}  // namespace

bool languages_changed(const PlaySettings& running, const PlaySettings& wanted) {
  return running.language_presets != wanted.language_presets;
}

Change change_between(const PlaySettings& running, const PlaySettings& wanted, bool rife_loaded,
                      const OpenedChain* opened) {
  std::vector<std::string> reopen;
  const PlaySettings base = loaded_base(running, rife_loaded, opened);
  // Upscaling off on both sides: the model, the lines and its working height reload nothing (live_part takes
  // them), the chain works on the source, reduced to the height asked for without upscaling
  // (chain_work_size).
  const bool upscaling = running.upscale || wanted.upscale;
  if (running.upscale != wanted.upscale ||
      (upscaling &&
       (running.model != wanted.model || running.restore_lines != wanted.restore_lines ||
        running.natural_lines != wanted.natural_lines || running.work_height != wanted.work_height)))
    reopen.emplace_back(upscale_reason(wanted));
  if (!upscaling && running.work_height_off != wanted.work_height_off)
    reopen.emplace_back(i18n::tr("the working resolution changes"));
  add_track_reasons(reopen, running, wanted);
  for (std::string& reason : engine_reasons(running, wanted, rife_loaded, opened))
    reopen.push_back(std::move(reason));
  if (wanted.upscale && running.span_precision != wanted.span_precision)
    reopen.emplace_back(
        i18n::tr_format("the precision switches to {} (prepared the first time for this size)",
                        i18n::tr_view(precision_text(wanted.span_precision))));
  add_shape_reasons(reopen, base, wanted, opened);
  return settle(running, wanted, std::move(reopen));
}

// --- Fallback audio delay ---

std::optional<std::int64_t> audio_fallback_delay_us(const PlaySettings& settings) {
  if (settings.audio_device.empty()) return std::nullopt;
  const auto known = settings.audio_device_delays_ms.find("");
  return std::int64_t{known != settings.audio_device_delays_ms.end() ? known->second : 0} * 1000;
}

}  // namespace kirari::app::play
