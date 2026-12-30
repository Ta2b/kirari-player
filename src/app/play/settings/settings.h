// Settings of "kirari play" that the settings menu changes, kept in play.toml (the player's data folder) from
// one playback to the next; an option given on the command line replaces them for this playback only.
//
// Each setting has its range; an out-of-range value is refused by naming it, never corrected. A change
// applies live (HDR settings, RIFE factor, reduction, sound, statistics), requires reopening the chain at the
// same position (model, working height, RIFE without a loaded engine) or restarting the player (card,
// engines): the menu says so before applying.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/i18n/system_language.h"
#include "app/play/screen/final_scaler.h"
#include "app/play/system/update_choice.h"
#include "chain/plan/chain_settings.h"
#include "core/profile.h"
#include "core/settings.h"
#include "core/types.h"
#include "media/selection.h"
#include "render/grade_params.h"
#include "subs/subtitle_style.h"

namespace kirari::app::play {

// --- Choices and their names ---

inline constexpr int kDownscaleCount = 7;
std::string_view name(Downscale filter);  // "area", the play.toml key
// Readable label of an AnimeJaNai model: "HD V3.1 Sharp1 Performance".
std::string model_label(const std::string& file);
std::string_view label(Downscale filter);  // "Area", for the menu
// Readable label of a RIFE model: "rife_v4.22_lite.onnx" becomes "RIFE 4.22 lite".
std::string rife_label(const std::string& file);

std::string_view name(MotionEngine engine);    // "rife", the play.toml key
std::string_view label(MotionEngine engine);   // "RIFE", for the menu
std::string_view name(GmfssVersion version);   // "fortuna_union", the play.toml key
std::string_view label(GmfssVersion version);  // "Fortuna Union", for the menu

// The list markers (docs/ARCHITECTURE.md): a badge next to the choice, the detail in a tooltip.
enum class Badge : std::uint8_t { Recommended, Fastest, Finest, Experimental };
std::string_view badge_text(Badge badge);  // "Recommended", "Fastest", "Finest", "Experimental"
std::optional<Badge> badge_of(Downscale filter);
// "720p"; the image height in everyday language, never "lines".
std::string resolution_text(int height);

std::string_view name(SpanOrder order);  // "auto", the play.toml key

inline constexpr int kHdrModeCount = 3;
std::string_view name(HdrMode mode);  // "auto", the play.toml key

// The interface's theme (theme.h): the colours, the shapes, the font and the layout of the playback bar, of
// the menu and of the screens around them.
enum class UiTheme : std::uint8_t {
  Classic,
  Fluent,
  Material,
  Minimal,
  Adwaita,
  Salon,
  Breeze,
  MacOS,
  Glass
};
inline constexpr int kUiThemeCount = 9;
std::string_view name(UiTheme theme);   // "classic", the play.toml key
std::string_view label(UiTheme theme);  // "Classic", for the menu

// The interface's accent colour (theme.h): the theme's own by default, or a hue every theme has. Neither
// green (the recommended), nor amber (warnings), nor red (an error).
enum class AccentColor : std::uint8_t { Theme, Cyan, Blue, Violet, Sakura };
inline constexpr int kAccentColorCount = 5;
std::string_view name(AccentColor color);   // "cyan", the play.toml key
std::string_view label(AccentColor color);  // "Cyan", for the menu

enum class OledBlack : std::uint8_t { Auto, On, Off };
inline constexpr int kOledBlackCount = 3;
std::string_view name(OledBlack mode);  // "auto", the play.toml key

// On-screen statistics: all (Tab), or measurement by measurement.
struct StatsSettings {
  bool all = false;
  bool fps = false;       // the cadence shown alone, at the top left (General > On screen)
  bool chain = false;     // models, sizes, engine
  bool frames = false;    // time per frame, σ, composition, skipped frames
  bool rife = false;      // interpolated pairs, held drawings, cuts
  bool tracks = false;    // video, audio, subtitle tracks
  bool output = false;    // HDR10 or SDR output
  bool position = false;  // position to the millisecond
  bool memory = false;    // video memory
  // Debugging: each pair judged held or cut tints the screen and goes to the log (pair_marks.h). For the
  // session's duration only: neither play.toml nor any() know it.
  bool pairs = false;
  bool any() const { return all || fps || chain || frames || rife || tracks || output || position || memory; }
  friend bool operator==(const StatsSettings&, const StatsSettings&) = default;
};

// --- Defaults, write pace and trials ---

// A LUT of the look stack beyond the first: its name (like PlaySettings::look) and its strength from 0 to 1.
struct LookLayer {
  std::string key;
  double mix = 1.0;
  friend bool operator==(const LookLayer&, const LookLayer&) = default;
};

// play.toml is rewritten at most once per second while adjusting (home screen and playback).
inline constexpr std::int64_t kSettingsSaveEveryUs = 1'000'000;
// After a refused write of play.toml: the next attempt, slower so as not to fill the log.
inline constexpr std::int64_t kSettingsRetryUs = 10'000'000;

// --- PlaySettings ---

struct PlaySettings : ChainSettings {
  // libplacebo's final composition (all routes): filter that stretches the chain to the window (not for the
  // export), and debanding of flat areas and gradients (the export too); live.
  FinalScaler final_scaler = FinalScaler::Default;
  bool deband = false;
  // The black bars encoded in the picture left out on screen (live/bar_trim.h), not in the export; live.
  bool trim_bars = false;
  // Sharpness after SPAN (render/sharpen.h), from 0 to 100 %; 0: the image is not touched. Live, [upscaling]
  // sharpness in play.toml.
  int sharpness = 0;
  // The sources' AV1 grain (docs/av1-grain.md), from 0 to 100 %. It is always removed at decoding, the chain
  // works on the clean image; the screen puts it back at this strength (render/film_grain.h). 0: no grain;
  // 100: the encoder's, the default. [upscaling] film_grain in play.toml, live.
  int grain = 100;
  // Player updates (update_choice.h, update_screen.h): "notify" (Ask me, the default), "auto" or "never"; the
  // frequency of the check "launch" (the default), "daily", "weekly"; the versions offered "stable" (the
  // default) or "test" (the pre-releases too).
  UpdateMode update_mode = UpdateMode::Ask;
  UpdateFrequency update_frequency = UpdateFrequency::Launch;
  UpdateChannel update_channel = UpdateChannel::Stable;
  // Interface language: "system" (the default, the system's if the interface has it, English otherwise:
  // interface_language), "en" or "fr"; taken live, on the home screen as during playback
  // (app/play/i18n/i18n.h).
  std::string language = std::string(kSystemInterfaceLanguage);
  // Interface size in percent (kUiScalePercent, ui_scale.h); 0: automatic, the desktop's scale, larger on a
  // big screen that Linux leaves at 100 %. Taken live.
  int ui_scale = 0;
  // The interface font, a family of the system; empty: the theme's, embedded (ui_fonts.h). Taken live.
  std::string ui_font;
  UiTheme theme = UiTheme::Classic;         // live
  AccentColor accent = AccentColor::Theme;  // live
  bool system_hdr = false;                  // the system's HDR turned on for the duration of playback
                                            // (playback_hdr.h)
  bool reduce_motion = false;               // "Reduce animations": instant fades and slides (motion.h)
  // The graphics card for playback (laptops with two cards): its Vulkan name; empty, libplacebo's choice (the
  // dedicated card first). Changing it restarts the player.
  std::string gpu;
  // The Precision list (Video > Upscaling) off "Quality · FP32": the Vulkan engine keeps its sums in float16
  // when the loss cannot be seen (above 60 dB against the float computation, gpu/vulkan/backend/tune/gate.h),
  // instead of the strict 0.5 dB rule that makes SPAN twice as slow on an Ada GeForce. "Quality · FP32": the
  // strict rule (gpu::kStrictPrecision). Changing it restarts the player; the engines are rebuilt.
  bool fast_precision = true;
  // "Check kernels" at the first opening of a model and a size: under CUDA, the native kernels' verdict
  // (live/chain_verdict.h); under Vulkan, each layer against its direct kernel and the end-to-end gate
  // (gpu::BackendInit::kernel_check). Unticked (Video > General > Advanced), like --no-kernel-check, the
  // kernels serve without being judged, and Vulkan keeps float sums for interpolation and TemporalFix.
  bool kernel_check = true;
  // "Raise the card's clock in motion" (Video > General > Advanced): a Radeon under Linux is asked for its
  // steady high clock while interpolation runs short of it (player/card_clock.h). Applies live.
  bool card_clock = true;
  // At the end of the video, play the next one in the folder (natural order of names) while it goes on with
  // the series (EpisodesBeside), whether the video was opened from the home screen or not; applies live, with
  // the end card.
  bool autoplay_next = true;    // the next episode at the end, as the README promises
  bool seek_previews = false;   // thumbnails when hovering over the bar (seek_previews.h): one more decoder
  bool remaining_time = false;  // the bar's time as remaining time ("−22:08"): click on the duration
  // "Skip opening" / "Skip ending" during a theme; without chapters, the themes are then searched by
  // comparing episodes (theme_finder.h). The old general.theme_search key is ignored.
  bool skip_button = true;
  bool auto_skip = false;      // the theme skipped on its own, auto_skip_delay_s after its start
  int auto_skip_delay_s = 3;   // limits::kAutoSkipDelayS; 0: from the start
  bool online_themes = false;  // what is missing asked from AniSkip (aniskip.h): the title goes over the
                               // network
  bool animethemes = false;    // then found with AnimeThemes' audio (animethemes.h)
  std::string screenshot_dir;  // the screenshot folder (UTF-8, absolute); empty: Pictures/Kirari
  bool discord = false;        // the episode being watched shown on Discord (discord_presence.h)
  bool anilist_list = false;   // the AniList list moved forward at each watched episode (list_tracker.h)
  bool mal_list = false;       // the MyAnimeList list, likewise
  int audio_delay_ms = 0;
  // Subtitle offset, for the session: z and x, or the menu; never written to play.toml.
  int subtitle_delay_ms = 0;
  // The audio output device (empty: the system's, followed when it changes).
  std::string audio_device;
  bool audio_night = false;  // night mode: louder voices, lower bursts (audio/shaper.h)
  // The delay of each other device, taken back when returning to it: a Bluetooth headset keeps its own, which
  // SDL does not measure. Empty key: the system's output. audio_device's is audio_delay_ms.
  std::map<std::string, int> audio_device_delays_ms;
  // Display sync (SessionConfig::display_sync), live; video display delay in ms, 0: estimated
  // (SessionConfig::video_latency_us).
  bool display_sync = true;
  int video_latency_ms = 0;
  float volume = 1.0F;
  float subtitle_scale = 1.0F;  // subtitle size
  // The bottom dialogue above (> 0) or under (< 0) its place, in percent of the height
  // (limits::kSubtitlePosition, subs::RenderTarget::line_position).
  int subtitle_position = 0;
  subs::SubtitleStyle subtitle_style;  // font, colors, outline, shadow, box (subs/subtitle_style.h); live
  // Languages wanted when opening a file, from the most wanted to the least wanted (ISO 639 tags: "jpn",
  // "fre"); empty: the file's flags. A track without a tag follows its title ("VOSTFR", "Japanese"). A change
  // reopens the video with them; the bar changes the current track. Audio and subtitles wanted together, from
  // the preferred preset to the next: the first whose audio and subtitles exist in the file is taken
  // (media/selection.h). Empty audio: "as in the file"; empty subtitles: none.
  std::vector<media::LanguagePreset> language_presets = default_language_presets();
  // The simple choice that gave these preferences (language_presets_for): the user's language and the
  // version; Custom when they were set one by one in Advanced.
  std::string own_language = std::string(system_language());
  LanguageVersion language_version = LanguageVersion::Original;
  // HDR grade on the PQ output (render/grade_params.h), on both routes; live.
  bool grade = true;
  render::GradeSettings grade_values;
  // The look of the anime HDR method: the base LUT and "skin fix", fixed, and two sliders from -100 to 100 on
  // the contrast and bright-light LUTs; 0: the reference stack (contrast ×7, bright lights ×1.5), the
  // default. -100: the LUT removed; 100: its strength doubled. The look, look_mix, looks and looks_mix keys
  // of an old play.toml are ignored.
  int look_contrast = 0;
  int look_highlight = 0;
  // The white of surfaces in HDR, in % of the screen's peak. 40, the default (the level of the old Auto): at
  // equal saturation, higher whites wash out the image (the Oklab chroma / lightness ratio drops by 20 %
  // between 400 and 690 nits); the top of the peak stays for bright lights and future detected lights
  // (docs/anime-hdr.md). Never under the reference white (output_tune). Higher, whites take this margin, and
  // the top of the bright lights clips at the peak. To watch: the average luminance limiter of OLEDs on large
  // bright flat areas. white_level key of play.toml; the old surface_level (in % of the stack) and
  // surface_white keys are ignored.
  int white_level = 40;
  // Flash limiter (docs/flash-limiter.md): during a sequence of dangerous flashes (IRIS rules), the whole
  // image is attenuated at display, on any source and any output. Off, nothing changes.
  bool flash_guard = true;
  // True OLED black (last pass of the grade): according to the detected screen (display_edid.h), forced or
  // off; the toe ends `oled_black_steps` code steps above the source's black.
  OledBlack oled_black = OledBlack::Auto;
  double oled_black_steps = 8.0;
  // OLED care, on a screen detected as OLED (or a forced true black): while paused, the bar fades out after
  // 20 s without activity. Fixed cadence: the image is presented again at each screen period, for a VRR at
  // constant frequency (no flicker in dark scenes), at the cost of one composition per period.
  bool oled_care = true;
  bool steady_cadence = false;
  StatsSettings stats;
  friend bool operator==(const PlaySettings&, const PlaySettings&) = default;
};

// --- Ranges and derived readings ---

// The settings s, the part of the chain replaced by chain (apply_preset, auto_config.h).
inline PlaySettings with_chain(PlaySettings s, const ChainSettings& chain) {
  static_cast<ChainSettings&>(s) = chain;
  return s;
}

// Precision asked for (gpu::kStrictPrecision), for the networks that Vulkan runs: "Quality · FP32" in the
// Vulkan Precision list, or the Quality notch of SPAN (the CUDA Precision list, where the former does not
// show).
inline bool strict_precision(const PlaySettings& s) {
  return !s.fast_precision || s.span_precision == PrecisionTier::Quality;
}

// The "Surface white" slider, in % of the screen's peak (PlaySettings::white_level).
inline constexpr core::Range<int> kWhiteLevel{20, 100};

// The length of a folder path (screenshots) the menu and play.toml accept.
inline constexpr std::size_t kMaxFolderBytes = 4096;

namespace limits {
inline constexpr core::Range<int> kAudioDelayMs{-5000, 5000};
// The audio delay slider goes less far than keyboard input (Ctrl+click), which goes up to kAudioDelayMs.
inline constexpr core::Range<int> kAudioDelaySlider{-1000, 1000};
inline constexpr core::Range<int> kSubtitleDelaySlider{-5000, 5000};
inline constexpr core::Range<int> kVideoLatencyMs{0, 250};
inline constexpr core::Range<float> kVolume{0.0F, 1.5F};
inline constexpr core::Range<float> kSubtitleScale{0.5F, 2.0F};
inline constexpr core::Range<int> kSubtitlePosition{-10, 50};
inline constexpr core::Range<int> kSubtitleEdge{0, 300};  // outline and shadow, percent of the default
inline constexpr std::size_t kLanguagePresets = 5;        // language presets
inline constexpr core::Range<int> kSubtitleDelayMs{-30'000, 30'000};
inline constexpr core::Range<int> kSharpness{0, 100};
inline constexpr core::Range<int> kGrain{0, 100};
inline constexpr core::Range<int> kAutoSkipDelayS{0, 10};
}  // namespace limits

// --- Validation, play.toml and options ---

// Refuses (FieldOutOfRange) the first out-of-range setting, naming it.
std::expected<PlaySettings, Refusal> validate(const PlaySettings& settings);

// play.toml: a missing key keeps its default value, an unknown key is ignored; a wrong type (FieldType) or an
// out-of-range value (FieldOutOfRange) is refused, invalid TOML (ProfileUnreadable) too.
std::expected<PlaySettings, Refusal> parse_settings(std::string_view toml_text);
// Like parse_settings, but a faulty value only invalidates its key: it is set aside (the default replaces
// it), reported in `dropped` ("section.key (reason)"), and the rest of the file stays in force. Invalid TOML:
// refused.
std::expected<PlaySettings, Refusal> parse_settings_lenient(std::string_view toml_text,
                                                            std::vector<std::string>* dropped = nullptr);
std::string format_settings(const PlaySettings& settings);
// The settings that differ from the default, by section, one "key = value" line each: what the "Report a
// problem" report attaches (a trial option turned on shows there). "(none)" if everything is at the default.
std::string settings_changes_text(const PlaySettings& settings);
// Sets the "Preset" and "Changed settings" facts for the report.
void note_preset_facts(const PlaySettings& settings);

// Missing file: the default settings. A file that exists without being readable (transient lock retried,
// permissions, folder) is refused (FileUnreadable), and this process no longer rewrites it until it reads
// again. A file this process already read or wrote is not refused: the settings it last knew come back. What
// a refused write (disk full, file held) could not put in the file comes back in any case, over what it says.
// ignored receives the faulty values set aside ("section.key (reason)"), the default replaces them: the
// caller reports them.
std::expected<PlaySettings, Refusal> load_settings(const std::filesystem::path& path,
                                                   std::vector<std::string>* ignored = nullptr);
// A write of this file was refused and none has gone through since: the caller writes the settings again.
bool settings_unwritten(const std::filesystem::path& path);
// Like load_settings, without logging anything or touching save_settings's merge base: for a thread that
// reads a setting again without taking the others back (the updates thread). An edit of the file made while
// the player is running thus stays protected.
std::expected<PlaySettings, Refusal> peek_settings(const std::filesystem::path& path);
// The file has this key in this section (a setting written by the version that knows it); false if the
// file is missing or does not read.
bool names_key(const std::filesystem::path& path, std::string_view section, std::string_view key);
// The file exists, reads, and is of a version load_settings reads (not set aside as play.toml.v<N>).
bool current_settings_file(const std::filesystem::path& path);
// settings.toml (the chosen and installed engines) read like play.toml: a transient lock (antivirus under
// Windows) is retried before refusing, so that the assistant does not open on defaults.
std::expected<core::Settings, Refusal> load_engine_settings(const std::filesystem::path& path,
                                                            std::vector<std::string>* skipped = nullptr);
// settings.toml could not be read at launch: the session runs on the defaults, which are nobody's choice.
// save_engine_settings then writes what the session changes over what the file says once it reads again.
void note_engines_unread(const std::filesystem::path& path);
// core::save_settings for the player's settings.toml. A file that still cannot be read is refused.
std::expected<void, Refusal> save_engine_settings(const std::filesystem::path& path,
                                                  const core::Settings& settings);
// The settings a video opens with, after the preset and the options. As long as play.toml could not be read,
// the merge base is not the file but what nobody chose: the defaults, from the refused reading on, then this,
// so that the chain Auto chose for this screen does not count as a change of the user once the file reads
// again. What the user changed before (a refused write) still does. No effect on a file that was read.
// started: what play.toml would keep of them (settings_to_save), without the options of this launch.
void note_session_start(const std::filesystem::path& path, const PlaySettings& started);
// Writes alongside then replaces (FileUnwritable if impossible): never a half-written file. An existing file
// that cannot be read is not overwritten (FileUnreadable); an invalid TOML is kept as a copy first. A value
// validate() refuses keeps the file's, everything else is written, and the refusal is returned
// (refused_value).
std::expected<void, Refusal> save_settings(const std::filesystem::path& path, const PlaySettings& settings);
// The refusal of a value (its key names it) and not of the file: the other settings are written, and writing
// this one again would refuse it again.
inline bool refused_value(const Refusal& refusal) {
  return refusal.code == RefusalCode::FieldOutOfRange && !refusal.key.empty();
}
// The number of a snapshot, taken when the write is decided (when a deferred write is posted): a write that
// arrives after a more recent one of the same file is skipped.
std::uint64_t settings_ticket();
std::expected<void, Refusal> save_settings(const std::filesystem::path& path, const PlaySettings& settings,
                                           std::uint64_t ticket);

// load_settings's ignored for a file of an older version, set aside whole: this prefix, then the copy's name
// ("play.toml.v1").
inline constexpr std::string_view kSetAsidePrefix = "set aside as ";
// The notice of the faulty values load_settings set aside: the keys ("work_height, peak"), or the copy of a
// file of an older version, for the home screen. Empty if there are none.
std::string ignored_values_note(const std::vector<std::string>& ignored);

// --- Cost of a change ---

// What a change of settings requires: nothing, live, reopening the video at the same place, or restarting the
// player on the video at the same place (the card, the folder or the precision of the engines: set at
// launch). The panel says it the same way for all of them, before applying.
enum class ChangeCost : std::uint8_t { None, Live, Reopen, Restart };
struct Change {
  ChangeCost cost = ChangeCost::None;
  std::string reason;  // for Reopen and Restart: what will be rebuilt or reloaded, shown before applying
};
struct OpenedChain;  // chain_shape.h
// The language choices changed: the reopened video chooses its audio and subtitle tracks again. "My language"
// and the version only count through the choices they make.
bool languages_changed(const PlaySettings& running, const PlaySettings& wanted);
// rife_loaded: a RIFE engine is loaded (going from 0 to ×N is then live). opened: the open chain; a factor,
// Auto, Fast or cap that requires a deeper ring or another warp order reopens it. nullptr: no open chain,
// nothing to compare.
Change change_between(const PlaySettings& running, const PlaySettings& wanted, bool rife_loaded,
                      const OpenedChain* opened = nullptr);
// Without an open video (the home screen): nothing to reload, all of wanted goes through, except what only a
// new launch takes (the graphics card, the precision of the Vulkan engines: restart_reasons).
PlaySettings idle_part(const PlaySettings& running, const PlaySettings& wanted);
// The part of wanted that applies live: running, with wanted's direct settings. With opened, wanted's factor,
// Auto, Fast and cap only go through if the open chain suits them. What it leaves out is what change_between
// announces: an interpolation turned on again for another engine than the loaded one stays off until then.
PlaySettings live_part(const PlaySettings& running, const PlaySettings& wanted, bool rife_loaded,
                       const OpenedChain* opened = nullptr);
// The panel's draft when running changed elsewhere (seen: running as seen before): each setting running
// changed since seen takes running's value, the others keep the draft's, so that a choice waiting for "Apply"
// (×8 chosen without RIFE loaded, another model) stays, and a change from elsewhere (the keys, the assistant,
// the calibration) is not undone by the panel.
PlaySettings follow_running(const PlaySettings& draft, const PlaySettings& seen, const PlaySettings& running);

// The delay of the device that plays in a state of the panel, which may show another device waiting for
// "Apply": the playing one's was then put aside (switch_device_delay). Not aside, both names are the same
// card. take_playing_delay: running's put there.
int playing_delay_ms(const PlaySettings& shown, const std::string& playing_device);
void take_playing_delay(PlaySettings& shown, const PlaySettings& running);

// The delay the system output takes back when the chosen device disappears: the one remembered for it, 0
// without a memory. Nothing when already following the system: its delay is the session's.
std::optional<std::int64_t> audio_fallback_delay_us(const PlaySettings& settings);

}  // namespace kirari::app::play
