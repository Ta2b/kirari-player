// The chain opened by "kirari play" and what the user's actions change in it: keys, live settings menu,
// tracks, HDR grade and OLED true black, OLED care. Only the main thread touches it (player.cpp opens the
// chain and holds the loop).
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "app/play/live/chain_shots.h"
#include "app/play/live/stage_fallback.h"
#include "app/play/player/episode_search.h"
#include "app/play/player/pipeline.h"
#include "app/play/player/player.h"
#include "app/play/player/subtitle_add.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/session/input.h"
#include "app/play/session/session.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/ui.h"
#include "chain/plan/anime_shots.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/chain_shape.h"
#include "chain/run/live_settings.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"
#include "media/demuxer.h"
#include "render/grade_params.h"

namespace kirari::app::play {

struct ShotWork;      // chain_shots.h
struct MotionMemory;  // motion_cut.h
struct PlayOptions;   // options.h

// --- Looks ---

// A look's LUTs, read. A file repeated in the stack (the contrast is there seven times) is kept only once,
// shared.
struct LoadedLooks {
  std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> luts;
  std::vector<std::string> failed;  // the unreadable keys
};

// --- Session shortcuts ---

// The interpolation's multiplier, 0 when it is off, and whether the Auto follows the screen instead of it.
struct MotionRate {
  int factor = 0;
  int den = 1;
  bool automatic = false;
  friend bool operator==(const MotionRate&, const MotionRate&) = default;
};

MotionRate motion_rate(const PlaySettings& settings);
void set_motion_rate(PlaySettings& settings, const MotionRate& rate);

// What the shortcuts turned on or off against play.toml; nothing: as it says. The videos that follow keep it,
// until the home screen.
struct ShortcutChoices {
  std::optional<bool> grade;
  std::optional<bool> motion;
  friend bool operator==(const ShortcutChoices&, const ShortcutChoices&) = default;
};

// The play.toml values that a session shortcut (Ctrl+G, interpolation, turn everything off) replaced in the
// chain; nothing: the chain follows the file. They survive the reopenings of a video's chain (Player::kept).
struct KeptChoices {
  std::optional<bool> grade;
  std::optional<MotionRate> rife;
  ShortcutChoices shortcuts;
  // The preset this video's chain was last derived from, even once an edit has made it Custom: play.toml does
  // not keep what it fitted to this video (without_source_fit).
  std::optional<PresetFit> fit;
};

// The interpolation after Ctrl+I: off if it was running; otherwise as the session had it (×2 or ×5/2),
// failing that the Auto, as the menu turns it on: a fixed multiplier takes the frame pacing away.
MotionRate toggled_interpolation(const MotionRate& now, const std::optional<MotionRate>& kept);

// What the gpu thread reads of these settings from its first frame, in playback as in the export: the
// reduction, the Debanding box (before SPAN where the engine does it, otherwise at render) and the
// interpolation choices.
void set_live_picture(LiveSettings& live, const PlaySettings& settings);

// --- The open chain ---

// The connector of a screen whose EDID was read.
std::optional<std::string> connector_of(const std::optional<DisplayFacts>& display);

// What lives for one opening of the chain, and what the actions change in it.
struct Chain {
  Session& session;
  PlaceboScreen& screen;
  PlayerUi& ui;
  Pipeline& pipeline;
  LiveSettings& live;
  PlaySettings& running;  // current settings, kept in play.toml
  // The shape of this opening and its measurements (chain_shape.h): a setting that goes beyond it reopens;
  // opened.rife_loaded: an interpolation engine is loaded.
  OpenedChain opened;
  int auto_peak = 0;   // the screen's automatic peak, in nits
  bool dirty = false;  // play.toml to rewrite
  // Keyboard shortcuts (Ctrl+G, interpolation, turn everything off): valid for the session, not written to
  // play.toml. Each field keeps the file's value until the menu changes that setting.
  KeptChoices kept;
  std::optional<PlaySettings> reopen;        // requested by the settings menu
  std::optional<std::int64_t> reopen_at_us;  // where it reopens, if not where playback is (a change of size)
  std::optional<EngineChange> engines;       // Engines tab: to do before reopening
  std::optional<ExportJob> export_job;       // Export tab: to do before reopening
  bool calibrate = false;                    // "Calibrate now": to do before reopening
  bool restart = false;  // a setting applied at launch: the player restarts (RestartPlayer)
  std::vector<std::filesystem::path>* dropped_subtitles = nullptr;  // Player::dropped_subtitles
  StageMemory* stages = nullptr;   // the session's refused stages, forgotten by "Retry"
  std::string library;             // the engines' module (library_name), which the refusals name
  MotionMemory* motion = nullptr;  // the video's cut interpolation (motion_cut.h), forgotten by it too
  // CUDA set aside by the kernel verdict or a kept crash (Player::cuda_set_aside): forgets what was kept, and
  // "Retry" reopens CUDA. Null otherwise.
  std::function<void()> retry_cuda;
  ManualTracks* manual_tracks = nullptr;           // the tracks chosen by hand, for the next videos
  std::optional<std::filesystem::path> next_file;  // dropped on the window, or the neighbouring episode
  EpisodeSearch* episodes = nullptr;       // Player::episodes, which a step to a neighbouring episode asks
  SubtitleAdd* subtitle_add = nullptr;     // Player::subtitle_add
  std::filesystem::path linked_subtitles;  // paths::linked_subtitles
  bool rederive = false;                   // another screen or source size, the preset rebuilds the chain
  std::filesystem::path luts_dir;          // paths::luts, for an output that turns to HDR (apply_looks)
  std::filesystem::path file;              // the current video
  const media::TrackInfo& video;           // and its track, as the probe left it (Player::video)
  const std::optional<DisplayFacts>& display;
  // OLED true black: the current thresholds, and the requested readjustment (at most 5 times per second).
  std::optional<render::BlackThresholds> black;
  bool black_dirty = true;
  // The connector of the screen the chain follows (follow_display), the opening's first; nothing: its EDID
  // did not read.
  std::optional<std::string> display_seen = connector_of(display);
  std::int64_t black_at_us = 0;
  // The chain for these settings, recomputed at each live change: in one line for the report, and in the
  // statistics; empty: the opening's stay.
  std::function<std::string(const PlaySettings&)> header_text;
  std::function<ChainLines(const PlaySettings&)> osd_lines;
  bool source_hdr = false;  // the video is PQ or HLG: the grade does not retouch it like SDR
  gpu::KernelOps* kernels = nullptr;
  // Shot pre-analysis (chain_shots.h): the grade reads the light of the upcoming frame's shot instead of the
  // live measurement, as soon as it is analysed. Null: none.
  ShotWork* shots = nullptr;
  bool shot_plan = false;  // --shot-plan: the shot-by-shot Auto (shot_plan.h) reads the shots
  // --anime-shots: the "anime HDR" method decides per shot (anime_shots.h); anime_glide, what it shows,
  // anime_series_apl the median of the APLs of the known shots.
  bool anime_shots = false;
  AnimeGlide anime_glide;
  double anime_series_apl = 0.0;
  std::uint64_t shot_serial = 0;  // the analysed shot the grade follows; 0: the live measurement
  std::int64_t shot_end_us = -1;  // its end, if it comes from the pre-analysis; -1 otherwise
  double series_apl_shown = 0.0;  // the series the grade receives, taken back at a cut (series_at_cut)
  // The scene light the three-pass grade receives (render::SceneLight); kept as is as long as no analysis
  // says better (a jump does not lose it). scene_light_at_us: its last send.
  std::optional<render::SceneLight> scene_light;
  std::int64_t scene_light_at_us = 0;
  std::int64_t shots_seek_us = 0;
  ComingFrame coming;
  std::uint64_t plan_shots_seen = 0;  // feed_plan_shots: the shots already past on screen
  bool flash_noted = false;           // a sequence of dangerous flashes reported to the log (next_flashing)
};

// --- Grade and looks ---

// The settings play.toml keeps: the grade and interpolation chosen in the menu, not those of a session
// shortcut (Chain::kept).
PlaySettings with_kept_choices(const KeptChoices& kept, PlaySettings settings);
// A shortcut asks for wanted: what play.toml keeps, and what the next videos take of it. grade, motion: what
// the shortcut is about.
void keep_shortcut(KeptChoices& kept, const PlaySettings& running, const PlaySettings& wanted, bool grade,
                   bool motion);
// The settings a video opens with, under the shortcuts of the one before it.
PlaySettings with_shortcuts(KeptChoices& kept, const ShortcutChoices& shortcuts, PlaySettings settings);
// What the menu changes in the choices play.toml must keep.
void follow_menu(KeptChoices& kept, const PlaySettings& running, const PlaySettings& wanted);
// The options the user has gone against (settings_options.h): neither a session shortcut nor what the preset
// fits to the video counts.
std::vector<std::string> options_left(const KeptChoices& kept, PlaySettings running,
                                      const PlaySettings& started, const PlayOptions& options);

// Once per round: reads the analysed shot of the upcoming frame (chain_shots.h), otherwise the scene seen
// live, and sends its light to the grade when it changes.
void grade_tick(Chain& to, std::int64_t now_us);

// Reads the look's LUTs (one log line for each that is missing or does not read; the stack is then empty).
LoadedLooks load_looks(const PlaySettings& s, const std::filesystem::path& luts_dir);
// The same, into the screen's grade, for an HDR output (an SDR one cuts the stack, render::sdr_tonemap). Read
// once, the screen keeps them from one video to the next: the sliders only change intensities, never the
// files (look_catalog.h). An incomplete stack is read again at the next opening.
void apply_looks(PlaceboScreen& screen, const PlaySettings& s, const std::filesystem::path& luts_dir);

// The chain's grade for each output: in PQ, native route if native HDR is chosen, none otherwise; in SDR, on
// all routes. Nothing where it is neutral.
render::GradeChoice grade_of(const PlaySettings& s, int auto_peak,
                             const std::optional<DisplayFacts>& display = {},
                             const std::optional<render::BlackThresholds>& black = {},
                             bool source_hdr = false);
// The screen's output, the "Output" line of the controls and the log; an HDR source without "grading of HDR
// sources" says so: the ticked grade does nothing there (Neutral mode).
std::string output_text(const PlaceboScreen& screen, const PlaySettings& s, bool source_hdr = false);
double fps_of(const media::Rational& rate);

// --- Screen, OLED care and actions ---

// OLED care, grade with the true black thresholds, and readjustment of these thresholds on the measured ramp.
void apply_oled_care(Chain& to, const PlaySettings& s);
// from_measured_frame: the grade, applied from the frame following the last one received from the GPU, or
// from the start of its shot (PlaceboScreen::set_grade_after).
void set_grade(Chain& to, const PlaySettings& s, bool from_measured_frame = false,
               std::int64_t shot_start_us = kNoPts);
void refresh_black(Chain& to);
// The screen has changed, its EDID has read at last, or its peak has changed: the automatic peak, OLED care
// and true black follow the current screen (Chain::display) and this peak, without reopening the chain.
void follow_display(Chain& to, int peak_nits);
// A file dropped during playback: a video (once DropCheck has said it replaces it), subtitles are added as an
// external track and chosen, the rest is refused with a message.
void take_drop(Chain& to, const Dropped& drop, std::int64_t now_us);
// The subtitles asked for from the bar's menu (SubtitleAdd): added like dropped ones, or why there are none.
void land_subtitles(Chain& to, const SubtitleAdd::File& added, std::int64_t now_us);
// The folder answered a step to a neighbouring episode (EpisodeSearch): the chain closes for it, or the
// screen says why it does not.
void land_step(Chain& to, const EpisodeSearch::Step& step, std::int64_t now_us);
// A user action (key, bar, menu) on the chain.
void apply(const Input& input, Chain& to, std::int64_t now_us);

// --stats: the end summary in the log (the lines: StatsSink, present_stats.h).
void log_summary(const Session& session);

// What the session keeps from one chain to the next: the refused stages (stages) and the subtitles dropped
// during the video (dropped), added back to the reopened chain; wanted: the track chosen before the
// reopening, taken back if it is one of them; manual: the tracks chosen by hand in the session.
void carry_session(Chain& to, StageMemory* stages, std::vector<std::filesystem::path>& dropped,
                   std::optional<std::optional<int>> wanted, ManualTracks* manual);

}  // namespace kirari::app::play
