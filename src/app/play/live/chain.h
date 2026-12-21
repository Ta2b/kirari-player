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
#include <thread>
#include <utility>
#include <vector>

#include "app/play/live/stage_fallback.h"
#include "app/play/player/pipeline.h"
#include "app/play/player/player.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/session/input.h"
#include "app/play/session/session.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/ui.h"
#include "chain/plan/anime_shots.h"
#include "chain/plan/chain_shape.h"
#include "chain/run/live_settings.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"
#include "media/demuxer.h"
#include "render/grade_params.h"

namespace kirari::app::play {

struct ShotWork;  // chain_shots.h

// --- Looks read in the background ---

// A look's LUTs read on a background thread: the result, applied to the screen on the next round. A file
// repeated in the stack (the contrast is there seven times) is kept only once, shared.
struct LoadedLooks {
  std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> luts;
  std::vector<std::string> failed;  // the unreadable keys
};
// A single LUT reading thread, which only keeps the last request: a hundred back-and-forths of the slider do
// not start a hundred threads. Destruction joins it: a reading in progress, bounded, finishes before.
class LookLoader {
 public:
  LookLoader() = default;
  ~LookLoader();
  LookLoader(const LookLoader&) = delete;
  LookLoader& operator=(const LookLoader&) = delete;
  LookLoader(LookLoader&&) = delete;
  LookLoader& operator=(LookLoader&&) = delete;

  // Replaces the request not yet started; starts the thread on the first one.
  void request(const PlaySettings& s, const std::filesystem::path& luts_dir);
  // The result of the last request, once; nothing as long as it is not read.
  std::optional<LoadedLooks> take();

  struct State;  // shared with the thread

 private:
  std::shared_ptr<State> state_;
  std::jthread thread_;
};

// --- Session shortcuts ---

// The play.toml values that a session shortcut (Ctrl+G, interpolation, turn everything off) replaced in the
// chain; nothing: the chain follows the file. They survive the reopenings of a video's chain (Player::kept).
struct KeptChoices {
  std::optional<bool> grade;
  std::optional<std::pair<int, int>> rife;  // factor, denominator
};

// The factor (and its denominator) after Ctrl+I: off if it was running; otherwise the one the session had
// kept (×2 or ×5/2 and not ×3), failing that kDefaultRifeFactor.
std::pair<int, int> toggled_interpolation(int factor, int den,
                                          const std::optional<std::pair<int, int>>& kept);

// --- The open chain ---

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
  std::optional<PlaySettings> reopen;   // requested by the settings menu
  std::optional<EngineChange> engines;  // Engines tab: to do before reopening
  std::optional<ExportJob> export_job;  // Export tab: to do before reopening
  bool calibrate = false;               // "Calibrate now": to do before reopening
  bool restart = false;                 // a setting applied at launch: the player restarts (RestartPlayer)
  std::vector<std::filesystem::path>* dropped_subtitles = nullptr;  // Player::dropped_subtitles
  StageMemory* stages = nullptr;  // the session's refused stages, forgotten by "Retry"
  // CUDA set aside by the kernel verdict or a kept crash (Player::cuda_set_aside): forgets what was kept, and
  // "Retry" reopens CUDA. Null otherwise.
  std::function<void()> retry_cuda;
  ManualTracks* manual_tracks = nullptr;           // the tracks chosen by hand, for the next videos
  std::optional<std::filesystem::path> next_file;  // dropped on the window, or the neighbouring episode
  std::optional<std::int64_t> next_start_us;       // PlayFile: the next file's instant (otherwise the resume
                                                   // point)
  bool next_paused = false;                        // PlayFile: the next file opens paused
  bool rederive = false;                           // another screen, the preset rebuilds the chain
  std::filesystem::path file;                      // the current video
  const std::optional<DisplayFacts>& display;
  // OLED true black: the current thresholds, and the requested readjustment (at most 5 times per second).
  std::optional<render::BlackThresholds> black;
  bool black_dirty = true;
  std::string display_seen;  // the screen connector the chain follows (follow_display)
  std::int64_t black_at_us = 0;
  // The OSD's "chain" header for these settings, recomputed when the factor, the reduction or the HDR engine
  // change on the fly; empty: the header stays the opening's.
  std::function<std::string(const PlaySettings&)> header_text;
  std::filesystem::path luts_dir;  // the user's .cube files (look_catalog.h)
  bool source_hdr = false;         // the video is PQ or HLG: the grade does not retouch it like SDR
  gpu::KernelOps* kernels = nullptr;
  // Shot pre-analysis (chain_shots.h): the grade reads the light of the upcoming frame's shot instead of the
  // live measurement, as soon as it is analysed. Null: none.
  ShotWork* shots = nullptr;
  bool shot_cuts = false;  // --shot-cuts: the shots also give the interpolation's cuts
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
  std::int64_t shots_newest_pts = kNoPts;
  std::int64_t shots_step_us = 41'667;
  std::uint64_t plan_shots_seen = 0;  // feed_plan_shots: the shots already past on screen
  bool flash_noted = false;           // a sequence of dangerous flashes reported to the log (next_flashing)
  // The LUT reading in progress (start_looks); only the last request will be applied.
  LookLoader looks;
};

// --- Grade and looks ---

// The settings play.toml keeps: the grade and interpolation chosen in the menu, not those of a session
// shortcut (Chain::kept).
PlaySettings with_kept_choices(const KeptChoices& kept, PlaySettings settings);
PlaySettings with_kept_choices(const Chain& to, PlaySettings settings);

// Once per round: applies the look read on a background thread, reads the analysed shot of the upcoming frame
// (chain_shots.h), otherwise the scene seen live, and sends its light to the grade when it changes.
void grade_tick(Chain& to, std::int64_t now_us);

// Loads the look's LUTs (up to three, chained) into the screen's grade. Returns the names of those that are
// missing or do not read (one log line each); they are then skipped.
std::vector<std::string> apply_looks(PlaceboScreen& screen, const PlaySettings& s,
                                     const std::filesystem::path& luts_dir);
// The same, read on a background thread (a look change during playback): tend_looks, on each round, applies
// the last requested one once read and tells the OSD those that do not read.
LoadedLooks load_looks(const PlaySettings& s, const std::filesystem::path& luts_dir);
std::vector<std::string> show_looks(PlaceboScreen& screen, LoadedLooks& looks);
void start_looks(Chain& to, const PlaySettings& s);
void tend_looks(Chain& to, std::int64_t now_us);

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
// from_measured_frame: the grade, applied from the frame following the last one received from the GPU.
void set_grade(Chain& to, const PlaySettings& s, bool from_measured_frame = false);
void refresh_black(Chain& to);
// The screen has changed, or its peak: the automatic peak, OLED care and true black follow the current screen
// (Chain::display) and the peak read again, without reopening the chain.
void follow_display(Chain& to, std::optional<double> peak_nits);
// A file dropped during playback: a video replaces it, subtitles are added as an external track and chosen,
// the rest is refused with a message.
void take_drop(Chain& to, const Dropped& drop, std::int64_t now_us);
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
