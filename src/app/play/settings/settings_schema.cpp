// The play.toml table: the contract is in settings_schema.h and settings_schema_toml.h. The sections follow
// the menu's pages (General, Video, Upscaling, Interpolation, HDR, Audio, Languages), then the statistics and
// the trials.
#include "app/play/settings/settings_schema.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <format>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "app/play/settings/settings_refuse.h"
#include "app/play/settings/settings_schema_toml.h"
#include "app/play/settings/settings_toml_lenient.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/interp_retired.h"

namespace kirari::app::play {
namespace {

// --- One entry ---

using Read = std::function<std::expected<void, Refusal>(const toml::node&, PlaySettings&)>;
using Write = std::function<void(const PlaySettings&, toml::table&)>;
using Same = std::function<bool(const PlaySettings&, const PlaySettings&)>;
using Copy = std::function<void(const PlaySettings&, PlaySettings&)>;

struct Entry {
  SettingKey key;
  Read read;
  Write write;
  Same same;
  Copy copy;
  std::vector<std::string> names;  // an enum: the names it writes, in order; empty otherwise
};

std::string path_of(const SettingKey& key) {
  return std::format("{}.{}", key.section, key.name);
}

// The field of a setting, from PlaySettings or one of its bases (ChainSettings), or from a member structure.
template <class C, class T>
auto field(T C::* member) {
  return [member](PlaySettings& s) -> T& { return static_cast<C&>(s).*member; };
}
template <class C, class M, class T>
auto field(M C::* outer, T M::* inner) {
  return [outer, inner](PlaySettings& s) -> T& { return (static_cast<C&>(s).*outer).*inner; };
}

template <class At>
auto& at_const(const At& at, const PlaySettings& s) {
  return at(const_cast<PlaySettings&>(s));  // read only: the field is not modified
}

template <class At>
Entry with_value_ops(SettingKey key, const At& at, const Read& read, const Write& write) {
  return {.key = key,
          .read = read,
          .write = write,
          .same = [at](const PlaySettings& a,
                       const PlaySettings& b) { return at_const(at, a) == at_const(at, b); },
          .copy = [at](const PlaySettings& from, PlaySettings& to) { at(to) = at_const(at, from); }};
}

double rounded(double v, int decimals) {
  if (decimals < 0) return v;
  const double scale = std::pow(10.0, decimals);
  return std::round(v * scale) / scale;
}

// A boolean, an integer, a real or a text. decimals: reals written rounded (the volume to the hundredth).
template <class At>
Entry value(std::string_view section, std::string_view name, SettingApply apply, At at, int decimals = -1) {
  using T = std::remove_reference_t<decltype(at(std::declval<PlaySettings&>()))>;
  const SettingKey key{.section = section, .name = name, .apply = apply};
  Read read = [at, key, decimals](const toml::node& node, PlaySettings& s) -> std::expected<void, Refusal> {
    static_cast<void>(decimals);  // only reals use it
    if constexpr (std::is_same_v<T, bool>) {
      if (auto v = node.value_exact<bool>()) {
        at(s) = *v;
        return {};
      }
    } else if constexpr (std::is_same_v<T, int>) {
      if (auto v = node.value_exact<std::int64_t>(); v && *v >= INT32_MIN && *v <= INT32_MAX) {
        at(s) = static_cast<int>(*v);
        return {};
      }
    } else if constexpr (std::is_floating_point_v<T>) {
      if (auto v = node.value<double>()) {
        at(s) = static_cast<T>(rounded(*v, decimals));
        return {};
      }
    } else {
      if (auto v = node.value_exact<std::string>()) {
        at(s) = *v;
        return {};
      }
    }
    return refuse_key(RefusalCode::FieldType, path_of(key));
  };
  Write write = [at, name, decimals](const PlaySettings& s, toml::table& out) {
    static_cast<void>(decimals);  // only reals use it
    const T& v = at_const(at, s);
    if constexpr (std::is_floating_point_v<T>)
      out.insert(name, rounded(static_cast<double>(v), decimals));
    else
      out.insert(name, v);
  };
  return with_value_ops(key, at, read, write);
}

// An enum written by its name; another name is refused.
template <class At, class Name>
Entry choice(std::string_view section, std::string_view name, SettingApply apply, At at, int count,
             Name name_of) {
  using E = std::remove_reference_t<decltype(at(std::declval<PlaySettings&>()))>;
  const SettingKey key{.section = section, .name = name, .apply = apply};
  Read read = [at, key, count, name_of](const toml::node& node,
                                        PlaySettings& s) -> std::expected<void, Refusal> {
    const auto text = node.value_exact<std::string>();
    if (!text) return refuse_key(RefusalCode::FieldType, path_of(key));
    for (int i = 0; i < count; ++i) {
      if (name_of(static_cast<E>(i)) == *text) {
        at(s) = static_cast<E>(i);
        return {};
      }
    }
    return refuse_key(RefusalCode::FieldOutOfRange, path_of(key), std::format(": \"{}\"", *text));
  };
  Write write = [at, name, name_of](const PlaySettings& s, toml::table& out) {
    out.insert(name, std::string(name_of(at_const(at, s))));
  };
  Entry entry = with_value_ops(key, at, read, write);
  for (int i = 0; i < count; ++i) entry.names.emplace_back(name_of(static_cast<E>(i)));
  return entry;
}

template <class At>
Entry named(std::string_view section, std::string_view name, SettingApply apply, At at, int count) {
  using E = std::remove_reference_t<decltype(at(std::declval<PlaySettings&>()))>;
  return choice(section, name, apply, at, count, [](E v) { return play::name(v); });
}

// --- Special entries ---

// The multiplier: an integer (3, ×3), or a real in halves (1.5, ×1.5).
Entry factor_entry() {
  const SettingKey key{.section = "interpolation", .name = "factor", .apply = SettingApply::Varies};
  Read read = [key](const toml::node& node, PlaySettings& s) -> std::expected<void, Refusal> {
    if (auto whole = node.value_exact<std::int64_t>(); whole && *whole >= INT32_MIN && *whole <= INT32_MAX) {
      s.rife_factor = static_cast<int>(*whole);
      s.rife_factor_den = 1;
      return {};
    }
    if (auto real = node.value_exact<double>()) {
      const double halves = *real * 2.0;
      if (halves != std::floor(halves) || halves < 0.0 || halves > 1000.0)
        return refuse_key(RefusalCode::FieldOutOfRange, path_of(key),
                          std::format(": {} is not a half", *real));
      const int count = static_cast<int>(halves);
      s.rife_factor = count % 2 == 0 ? count / 2 : count;
      s.rife_factor_den = count % 2 == 0 ? 1 : 2;
      return {};
    }
    return refuse_key(RefusalCode::FieldType, path_of(key));
  };
  Write write = [](const PlaySettings& s, toml::table& out) {
    if (s.rife_factor_den == 2)
      out.insert("factor", static_cast<double>(s.rife_factor) / 2.0);
    else
      out.insert("factor", s.rife_factor);
  };
  return {.key = key,
          .read = std::move(read),
          .write = std::move(write),
          .same = [](const PlaySettings& a, const PlaySettings& b) { return factor_of(a) == factor_of(b); },
          .copy =
              [](const PlaySettings& from, PlaySettings& to) {
                to.rife_factor = from.rife_factor;
                to.rife_factor_den = from.rife_factor_den;
              }};
}

// SPAN's precision notch. "performance", the retired INT8 notch, reads as Balanced: a v2 file that chose it
// stays readable.
Entry precision_entry(SettingApply apply) {
  Entry entry =
      named("upscaling", "precision", apply, field(&ChainSettings::span_precision), kPrecisionTierCount);
  entry.read = [inner = std::move(entry.read)](const toml::node& node,
                                               PlaySettings& s) -> std::expected<void, Refusal> {
    if (node.value_exact<std::string>() == "performance") {
      s.span_precision = PrecisionTier::Balanced;
      return {};
    }
    return inner(node, s);
  };
  return entry;
}

// The remembered delay of each other audio output: a "device = ms" table; a faulty entry is set aside alone.
Entry delays_entry() {
  const SettingKey key{.section = "audio", .name = "device_delays", .apply = SettingApply::Live};
  Read read = [key](const toml::node& node, PlaySettings& s) -> std::expected<void, Refusal> {
    const toml::table* table = node.as_table();
    if (table == nullptr) return refuse_key(RefusalCode::FieldType, path_of(key));
    for (const auto& [device, value] : *table) {
      const auto ms = value.value_exact<std::int64_t>();
      if (ms && *ms >= limits::kAudioDelayMs.lo && *ms <= limits::kAudioDelayMs.hi)
        s.audio_device_delays_ms[std::string(device.str())] = static_cast<int>(*ms);
    }
    return {};
  };
  Write write = [](const PlaySettings& s, toml::table& out) {
    toml::table delays;
    for (const auto& [device, ms] : s.audio_device_delays_ms) {
      if (device != s.audio_device) delays.insert(device, ms);
    }
    out.insert("device_delays", std::move(delays));
  };
  return with_value_ops(key, field(&PlaySettings::audio_device_delays_ms), read, write);
}

// The language preferences: an array of { audio, subtitles }, from the most wanted to the least wanted.
// Outside Custom, they are rebuilt from own and version (finish_languages).
Entry presets_entry() {
  const SettingKey key{.section = "languages", .name = "presets", .apply = SettingApply::Reload};
  Read read = [key](const toml::node& node, PlaySettings& s) -> std::expected<void, Refusal> {
    const toml::array* list = node.as_array();
    if (list == nullptr || list->size() > limits::kLanguagePresets)
      return refuse_key(RefusalCode::FieldType, path_of(key));
    std::vector<media::LanguagePreset> presets;
    for (const toml::node& item : *list) {
      const toml::table* preset = item.as_table();
      if (preset == nullptr) return refuse_key(RefusalCode::FieldType, path_of(key));
      presets.push_back({.audio = (*preset)["audio"].value_or(std::string()),
                         .subtitles = (*preset)["subtitles"].value_or(std::string())});
    }
    s.language_presets = std::move(presets);
    return {};
  };
  Write write = [](const PlaySettings& s, toml::table& out) {
    toml::array list;
    for (const media::LanguagePreset& preset : s.language_presets)
      list.push_back(toml::table{{"audio", preset.audio}, {"subtitles", preset.subtitles}});
    out.insert("presets", std::move(list));
  };
  return with_value_ops(key, field(&PlaySettings::language_presets), read, write);
}

// A color written "#RRGGBB", as pages and pickers write it.
template <class At>
Entry color_entry(std::string_view section, std::string_view name, SettingApply apply, At at) {
  const SettingKey key{.section = section, .name = name, .apply = apply};
  Read read = [at, key](const toml::node& node, PlaySettings& s) -> std::expected<void, Refusal> {
    const auto text = node.value_exact<std::string>();
    if (!text) return refuse_key(RefusalCode::FieldType, path_of(key));
    std::uint32_t rgb = 0;
    const char* const first = text->data() + 1;
    const char* const last = text->data() + text->size();
    if (text->size() != 7 || text->front() != '#' || std::from_chars(first, last, rgb, 16).ptr != last)
      return refuse_key(RefusalCode::FieldOutOfRange, path_of(key),
                        std::format(": \"{}\" is not \"#RRGGBB\"", *text));
    at(s) = rgb;
    return {};
  };
  Write write = [at, name](const PlaySettings& s, toml::table& out) {
    out.insert(name, std::format("#{:06X}", at_const(at, s)));
  };
  return with_value_ops(key, at, read, write);
}

// --- The table ---

// [languages]: the preferred languages and tracks, then the subtitles.
std::vector<Entry> language_entries() {
  using A = SettingApply;
  using P = PlaySettings;
  using SS = subs::SubtitleStyle;
  return {
      value("languages", "own", A::Reload, field(&P::own_language)),
      choice("languages", "version", A::Reload, field(&P::language_version), 3,
             [](LanguageVersion v) { return version_name(v); }),
      presets_entry(),
      value("languages", "subtitle_size", A::Live, field(&P::subtitle_scale), 2),
      value("languages", "subtitle_position", A::Live, field(&P::subtitle_position)),
      value("languages", "subtitle_font", A::Live, field(&P::subtitle_style, &SS::font)),
      value("languages", "subtitle_bold", A::Live, field(&P::subtitle_style, &SS::bold)),
      color_entry("languages", "subtitle_color", A::Live, field(&P::subtitle_style, &SS::text_color)),
      value("languages", "subtitle_box", A::Live, field(&P::subtitle_style, &SS::box)),
      color_entry("languages", "subtitle_outline_color", A::Live,
                  field(&P::subtitle_style, &SS::outline_color)),
      value("languages", "subtitle_outline", A::Live, field(&P::subtitle_style, &SS::outline)),
      value("languages", "subtitle_shadow", A::Live, field(&P::subtitle_style, &SS::shadow)),
      value("languages", "subtitle_style_on_ass", A::Live, field(&P::subtitle_style, &SS::on_styled)),
  };
}

// NOLINTNEXTLINE(readability-function-size): one line per setting, in menu order
std::vector<Entry> make_schema() {
  using A = SettingApply;
  using P = PlaySettings;
  using C = ChainSettings;
  using X = ExperimentalSettings;
  using G = render::GradeSettings;
  using St = StatsSettings;
  std::vector<Entry> table{
      // General > Application (general.theme_search, removed, is ignored)
      value("general", "interface_language", A::Live, field(&P::language)),
      value("general", "interface_size", A::Live, field(&P::ui_scale)),
      named("general", "theme", A::Live, field(&P::theme), kUiThemeCount),
      value("general", "interface_font", A::Live, field(&P::ui_font)),
      named("general", "accent_color", A::Live, field(&P::accent), kAccentColorCount),
      value("general", "reduce_animations", A::Live, field(&P::reduce_motion)),
      value("general", "next_episode", A::Live, field(&P::autoplay_next)),
      value("general", "skip_button", A::Live, field(&P::skip_button)),
      named("general", "update_mode", A::Live, field(&P::update_mode), 3),
      named("general", "update_frequency", A::Live, field(&P::update_frequency), 3),
      named("general", "update_channel", A::Live, field(&P::update_channel), 2),
      // General > Application > Advanced
      value("general", "auto_skip", A::Live, field(&P::auto_skip)),
      value("general", "auto_skip_delay", A::Live, field(&P::auto_skip_delay_s)),
      value("general", "online_themes", A::Live, field(&P::online_themes)),
      value("general", "animethemes", A::Live, field(&P::animethemes)),
      value("general", "discord_activity", A::Live, field(&P::discord)),
      value("general", "anilist_list", A::Live, field(&P::anilist_list)),
      value("general", "mal_list", A::Live, field(&P::mal_list)),
      value("general", "screenshot_folder", A::Live, field(&P::screenshot_dir)),
      // General > On screen (remaining time is chosen with a click on the bar)
      value("general", "seek_previews", A::Live, field(&P::seek_previews)),
      value("general", "remaining_time", A::Live, field(&P::remaining_time)),
      // On-screen statistics
      value("stats", "all", A::Live, field(&P::stats, &St::all)),
      value("stats", "fps", A::Live, field(&P::stats, &St::fps)),
      value("stats", "chain", A::Live, field(&P::stats, &St::chain)),
      value("stats", "frames", A::Live, field(&P::stats, &St::frames)),
      value("stats", "interpolation", A::Live, field(&P::stats, &St::rife)),
      value("stats", "tracks", A::Live, field(&P::stats, &St::tracks)),
      value("stats", "output", A::Live, field(&P::stats, &St::output)),
      value("stats", "position", A::Live, field(&P::stats, &St::position)),
      value("stats", "memory", A::Live, field(&P::stats, &St::memory)),
      // Video > General
      choice("video", "preset", A::Varies, field(&C::preset), kPresetCount, [](Preset p) { return key(p); }),
      value("video", "auto_sharper", A::Live, field(&C::auto_sharper)),
      value("video", "auto_smoother", A::Live, field(&C::auto_smoother)),
      named("video", "hdr_output", A::Live, field(&C::hdr_mode), kHdrModeCount),
      value("video", "system_hdr", A::Live, field(&P::system_hdr)),
      value("video", "speed_before_precision", A::Restart, field(&P::fast_precision)),
      value("video", "kernel_check", A::Reload, field(&P::kernel_check)),
      value("video", "gpu", A::Restart, field(&P::gpu)),
      value("video", "raise_card_clock", A::Live, field(&P::card_clock)),
      named("video", "scaler", A::Live, field(&P::final_scaler), kFinalScalerCount),
      value("video", "deband", A::Live, field(&P::deband)),
      value("video", "trim_black_bars", A::Live, field(&P::trim_bars)),
      named("video", "true_black", A::Live, field(&P::oled_black), kOledBlackCount),
      value("video", "true_black_threshold", A::Live, field(&P::oled_black_steps), 2),
      value("video", "hide_bar_when_paused", A::Live, field(&P::oled_care)),
      value("video", "steady_frame_rate", A::Live, field(&P::steady_cadence)),
      // Video > General, the colours
      value("colors", "grade", A::Live, field(&P::grade)),
      value("colors", "saturation", A::Live, field(&P::grade_values, &G::anime_saturation)),
      value("colors", "contrast", A::Live, field(&P::grade_values, &G::anime_contrast)),
      value("colors", "deep_blacks", A::Live, field(&P::grade_values, &G::shadows), 2),
      value("colors", "lut_contrast", A::Live, field(&P::look_contrast)),
      value("colors", "lut_highlights", A::Live, field(&P::look_highlight)),
      // Upscaling
      value("upscaling", "enabled", A::Reload, field(&C::upscale)),
      value("upscaling", "model", A::Reload, field(&C::model)),
      precision_entry(A::Reload),
      value("upscaling", "restore_lines", A::Reload, field(&C::restore_lines)),
      value("upscaling", "natural_lines", A::Reload, field(&C::natural_lines)),
      named("upscaling", "stabilization", A::Reload, field(&C::temporal_fix), kTemporalFixCount),
      value("upscaling", "stabilization_full_size", A::Varies, field(&C::temporal_fix_full)),
      value("upscaling", "work_height", A::Reload, field(&C::work_height)),
      value("upscaling", "work_height_off", A::Varies, field(&C::work_height_off)),
      named("upscaling", "downscaler", A::Live, field(&C::downscale), kDownscaleCount),
      value("upscaling", "sharpness", A::Live, field(&P::sharpness)),
      value("upscaling", "film_grain", A::Live, field(&P::grain)),
      // Interpolation
      factor_entry(),
      value("interpolation", "auto", A::Varies, field(&C::rife_auto)),
      value("interpolation", "fps_limit", A::Varies, field(&C::auto_cap)),
      value("interpolation", "turn_off_if_behind", A::Live, field(&C::auto_off)),
      value("interpolation", "steady_pacing", A::Live, field(&C::steady_pacing)),
      named("interpolation", "engine", A::Varies, field(&C::motion_engine), kMotionEngineCount),
      value("interpolation", "rife_model", A::Varies, field(&C::rife_model)),
      named("interpolation", "gmfss_version", A::Varies, field(&C::gmfss_version), kGmfssVersionCount),
      value("interpolation", "keep_poses", A::Live, field(&C::keep_poses)),
      value("interpolation", "smooth_held_drawings", A::Reload, field(&C::smooth_drawings)),
      // (interpolation.steady_slow_pans, removed: global motion is always there, is ignored)
      value("interpolation", "sharper_warp", A::Reload, field(&C::cubic_warp)),
      // (interpolation.motion_at_720p, removed: gain never measured, GMFSS unjudged; is ignored)
      // (interpolation.lighter_fast_pairs, the per-pair scale, removed: rejected by eye in playback, gain
      // never
      // measured; is ignored)
      value("interpolation", "fewer_fast_passes", A::Live, field(&C::strong_middle)),
      // HDR
      value("hdr", "peak", A::Live, field(&C::true_hdr_peak)),
      value("hdr", "white_level", A::Live, field(&P::white_level)),
      value("hdr", "limit_rapid_flashes", A::Live, field(&P::flash_guard)),
      // The old hdr.emitters key (on by default, written in every file) is ignored: the bright lights, now
      // experimental, start off for everyone; turning them back on writes hdr.bright_lights.
      value("hdr", "bright_lights", A::Live, field(&P::grade_values, &G::emitters)),
      // Audio
      value("audio", "device", A::Reload, field(&P::audio_device)),
      value("audio", "night", A::Reload, field(&P::audio_night)),
      value("audio", "volume", A::Live, field(&P::volume), 2),
      value("audio", "delay_ms", A::Live, field(&P::audio_delay_ms)),
      delays_entry(),
      value("audio", "sync_to_display", A::Live, field(&P::display_sync)),
      value("audio", "display_latency_ms", A::Live, field(&P::video_latency_ms)),
  };
  std::ranges::move(language_entries(), std::back_inserter(table));
  // Trials and fallbacks (player/trial_options.h)
  table.push_back(
      value("experimental", "sharp1_winograd", A::Reload, field(&C::experimental, &X::sharp1_winograd)));
  return table;
}

const std::vector<Entry>& schema() {
  static const std::vector<Entry> table = make_schema();
  return table;
}

const Entry* entry_of(const SettingKey& key) {
  for (const Entry& e : schema()) {
    if (e.key.section == key.section && e.key.name == key.name) return &e;
  }
  return nullptr;
}

// Outside Custom, the language preferences are rebuilt from the language and the version.
void finish_languages(PlaySettings& s) {
  if (s.language_version != LanguageVersion::Custom)
    s.language_presets = language_presets_for(s.own_language, s.language_version);
}

}  // namespace

// --- Keys ---

std::vector<SettingKey> setting_keys() {
  std::vector<SettingKey> keys;
  for (const Entry& e : schema()) keys.push_back(e.key);
  return keys;
}

bool setting_differs(const SettingKey& key, const PlaySettings& a, const PlaySettings& b) {
  const Entry* e = entry_of(key);
  return e != nullptr && !e->same(a, b);
}

void copy_setting(const SettingKey& key, const PlaySettings& from, PlaySettings& to) {
  if (const Entry* e = entry_of(key)) e->copy(from, to);
}

std::vector<std::string> setting_names(const SettingKey& key) {
  const Entry* e = entry_of(key);
  return e != nullptr ? e->names : std::vector<std::string>{};
}

// --- Reading and writing ---

std::expected<PlaySettings, Refusal> settings_from_table(const toml::table& root) {
  PlaySettings s;
  for (const Entry& e : schema()) {
    const toml::table* section = root[e.key.section].as_table();
    const toml::node* node = section != nullptr ? section->get(e.key.name) : nullptr;
    if (node == nullptr) continue;
    if (auto ok = e.read(*node, s); !ok) return std::unexpected(ok.error());
  }
  if (!known_interface_language(s.language))
    return refuse_key(RefusalCode::FieldOutOfRange, "general.interface_language",
                      std::format(": \"{}\"", s.language));
  // A file without the theme's key dates from the single interface, whose cyan was the default: it becomes
  // the theme's own accent, which is that cyan in Classic. A hue chosen by hand stays.
  if (const toml::table* general = root["general"].as_table();
      (general == nullptr || !general->contains("theme")) && s.accent == AccentColor::Cyan)
    s.accent = AccentColor::Theme;
  finish_languages(s);
  retire_interpolation(s);  // a choice removed from the menu falls back to the closest one
  return validate(s);
}

toml::table settings_table(const PlaySettings& settings) {
  toml::table root;
  root.insert("version", kSettingsVersion);
  for (const Entry& e : schema()) {
    toml::table* section = root[e.key.section].as_table();
    if (section == nullptr) section = root.insert(e.key.section, toml::table{}).first->second.as_table();
    e.write(settings, *section);
  }
  return root;
}

namespace {

// A value of a section, written on its line: a table or an array of tables goes inline, otherwise toml++
// would open a header ([x] or [[x]]) outside the section, and the following keys would fall into it.
toml::table line_of(std::string_view key, const toml::node& node) {
  toml::table line;
  node.visit([&](const auto& value) {
    using T = std::remove_cvref_t<decltype(value)>;
    if constexpr (std::is_same_v<T, toml::table>) {
      toml::table copy = value;
      copy.is_inline(true);
      line.insert(key, std::move(copy));
    } else if constexpr (std::is_same_v<T, toml::array>) {
      toml::array copy = value;
      copy.for_each([](auto& item) {
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(item)>, toml::table>) item.is_inline(true);
      });
      line.insert(key, std::move(copy));
    } else {
      line.insert(key, value);
    }
  });
  return line;
}

// A section name as a TOML header writes it: bare when it can be ("[video]"), quoted otherwise ("["my
// section"]"). Written bare, a name a newer version or a hand edit gave was invalid TOML at the next reading,
// and the whole file went back to the defaults.
std::string header_key(std::string_view name) {
  const bool bare = !name.empty() && std::ranges::all_of(name, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
  });
  if (bare) return std::string(name);
  std::string quoted = "\"";
  for (const char c : name) {
    if (c == '"' || c == '\\') {
      quoted += '\\';
      quoted += c;
    } else if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F) {
      quoted += std::format("\\u{:04X}", static_cast<unsigned>(static_cast<unsigned char>(c)));
    } else {
      quoted += c;
    }
  }
  return quoted + '"';
}

}  // namespace

std::string ordered_text(const toml::table& root) {
  // The rank of each section and each key in the table; an unknown key comes after.
  std::vector<std::string_view> sections;
  std::map<std::string_view, std::vector<std::string_view>, std::less<>> keys;
  for (const Entry& e : schema()) {
    if (!keys.contains(e.key.section)) sections.push_back(e.key.section);
    keys[e.key.section].push_back(e.key.name);
  }
  std::ostringstream out;
  out << "# Settings of \"kirari play\", written by the settings menu. Comments added by hand are not "
         "kept.\n";
  // The values outside sections (the version) first, then the sections.
  for (const auto& [name, node] : root) {
    if (node.is_table()) continue;
    out << line_of(name.str(), node) << '\n';
  }
  const auto write_section = [&](std::string_view name, const toml::table& table) {
    out << "\n[" << header_key(name) << "]\n";
    std::set<std::string_view> done;
    for (const std::string_view key : keys[name]) {
      if (const toml::node* node = table.get(key)) {
        out << line_of(key, *node) << '\n';
        done.insert(key);
      }
    }
    for (const auto& [key, node] : table) {
      if (!done.contains(key.str())) out << line_of(key.str(), node) << '\n';
    }
  };
  std::set<std::string_view> written;
  for (const std::string_view name : sections) {
    if (const toml::table* table = root[name].as_table()) {
      write_section(name, *table);
      written.insert(name);
    }
  }
  for (const auto& [name, node] : root) {
    if (const toml::table* table = node.as_table(); table != nullptr && !written.contains(name.str()))
      write_section(name.str(), *table);
  }
  return out.str();
}

std::string format_settings(const PlaySettings& settings) {
  return ordered_text(settings_table(settings));
}

}  // namespace kirari::app::play
