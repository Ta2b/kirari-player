// A playback's engines: built (or read from the cache) then loaded, the preparation on screen, and what
// survives a reopening of the chain (Player), which the chain, the home screen, the engines and the export
// also read.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include "app/play/engines/backend_library.h"
#include "app/play/engines/drba_model.h"
#include "app/play/engines/span_variants.h"
#include "app/play/export/screenshot_saver.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/bar_trim.h"
#include "app/play/live/chain.h"
#include "app/play/live/chain_shots.h"
#include "app/play/live/motion_cut.h"
#include "app/play/live/stage_fallback.h"
#include "app/play/player/drop_check.h"
#include "app/play/player/episode_search.h"
#include "app/play/player/pipeline.h"
#include "app/play/player/player.h"
#include "app/play/player/player_machine.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/player/subtitle_add.h"
#include "app/play/player/told_once.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/screen/playback_hdr.h"
#include "app/play/session/discord_presence.h"
#include "app/play/session/list_tracker.h"
#include "app/play/session/played_time.h"
#include "app/play/session/theme_finder.h"
#include "app/play/settings/settings.h"
#include "app/play/system/update_thread.h"
#include "app/play/ui/build_progress.h"
#include "app/play/ui/chain_notices.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/loading_settings.h"
#include "app/play/ui/ui.h"
#include "chain/plan/model_choice.h"
#include "core/clock.h"
#include "core/settings.h"
#include "gpu/backend.h"
#include "media/demuxer.h"
#include "onnx/rife_split.h"

namespace kirari::app::play {

// --- Player state (Player) ---

// An engine to build, as the preparation shows it. A preparation finished during the chain's opening: the
// preparation screen shows the earlier ones, step by step, during the next one.
struct PreparedStep {
  std::string name;  // "SPAN"
  double seconds = 0.0;
};

struct EngineLabel {
  std::string name;     // "SPAN", "RIFE"
  std::string model;    // model name
  std::string backend;  // "cuda", "vulkan"
  gpu::EngineRole role = gpu::EngineRole::Upscale;
  int width = 0;  // engine input
  int height = 0;
  double expected_s = kDefaultBuildSeconds;
  // Without a measured preparation of the same model, what the bar advances on until the builder reports its
  // steps (expected_build_seconds); never announced.
  double first_build_s = kDefaultBuildSeconds;
  // expected_s comes from a measured preparation of this model on this machine (build_history.h): the
  // remaining time is said; otherwise, the screen announces a first preparation and the time elapsed.
  bool expected_known = false;
};

// The preparation screen's title. After a measured preparation, with a countdown
// (BuildProgress::remaining_seconds) that corrects itself on the observed speed when the builder reports its
// steps; exhausted: "finishing" if the steps still advance, otherwise the elapsed time rather than an
// invented figure. The first time, the elapsed time too: nothing measured says how long it lasts.
i18n::Translated preparation_text(const EngineLabel& engine, const BuildProgress& progress, std::int64_t now);

// Requested snapshot (--snapshot): taken during the first engine build that lasts until at_us, otherwise
// during playback.
struct SnapshotPlan {
  std::optional<std::filesystem::path> path;
  std::int64_t at_us = 0;
  int frames = 1;
  // Requests the snapshot from the screen if since_us goes back to at_us; true if it has just been requested
  // (a presentation must follow, even while paused).
  bool maybe(PlaceboScreen& screen, std::int64_t since_us) {
    if (!path || host_now_us() - since_us < at_us) return false;
    screen.snapshot_next(*path, frames);
    path.reset();
    return true;
  }
  // --pause-at: true once, when playback reaches its frame (pause_reached); the caller pauses it.
  std::optional<std::int64_t> pause_at_us;
  bool pause_due(const ControlsView& view) {
    if (!pause_at_us || !pause_reached(view, *pause_at_us)) return false;
    pause_at_us.reset();
    return true;
  }
};

// What survives a reopening of the chain: the window, the interface, the backend library (which the Engines
// tab can change), the keys and the trial snapshot, the chosen tracks.
struct Player {
  const PlayOptions& options;
  const PlayerPaths& paths;
  PlaceboScreen& screen;
  PlayerUi& ui;
  std::shared_ptr<BackendLibrary> library;
  media::TrackInfo video;
  std::filesystem::path settings_path;
  PlaySettings from_file;  // play.toml at launch
  PlaySettings started;    // settings at the start of playback (options included)
  SnapshotPlan snapshot;
  bool details = false;  // Tab during a preparation
  std::size_t next_key = 0;
  std::int64_t began_us = 0;
  std::optional<int> audio_track;
  std::optional<std::optional<int>> subtitle_track;
  // The subtitles dropped on the window during this video: added back at each reopening of the chain, in the
  // same order, hence at the same numbers.
  std::vector<std::filesystem::path> dropped_subtitles;
  // The three above and the session's choices, for a relaunch on this video (relaunch_target.h).
  RelaunchTracks relaunch_tracks() const {
    return {.audio = audio_track,
            .subtitle = subtitle_track,
            .dropped_subtitles = dropped_subtitles,
            .subtitle_delay_ms = subtitle_delay_ms,
            .manual = manual_tracks != nullptr ? *manual_tracks : ManualTracks{},
            .muted = ui.controls().muted()};
  }
  // One more notice for the next opening, after those already waiting.
  void add_notice(const i18n::Translated& said) { notice = joined_notices(notice, said); }
  // The tracks the next opening takes (tracks_for_settings), the session's choices included.
  void keep_tracks(const RelaunchTracks& tracks) {
    audio_track = tracks.audio;
    subtitle_track = tracks.subtitle;
    if (manual_tracks != nullptr) *manual_tracks = tracks.manual;
  }
  core::Settings engines;               // settings.toml: the engines chosen on the welcome screen
  std::optional<DisplayFacts> display;  // the screen according to its EDID (OLED or not)
  std::uint32_t display_of = 0;         // the SDL_DisplayID display was read on (follow_window_display)
  std::filesystem::path resume_path;    // playback memory (resume.h); empty: none
  bool resumed = false;                 // playback resumes where it had stopped: to announce
  i18n::Translated notice;              // to announce at the next opening (engine changed)
  std::vector<PreparedStep> prepared;   // engines built for the current opening; emptied at playback
  UpdateNews* update_news = nullptr;    // the version notice, announced when the check answers
  bool quit = false;                    // the last opening was closed by q or the window
  bool back_home = false;               // the end of the video brings back to the home screen
  int subtitle_delay_ms = 0;            // "This session only": the last opening's, for the next videos
  // Settings of a requested reopening: written to play.toml once the chain is open, not before (a chain that
  // does not open must not become the next launch's), or when the user closes the window meanwhile.
  std::optional<PlaySettings> unsaved;
  // Session shortcuts (Chain::kept): they survive the reopenings of this video's chain, and everything
  // playback writes to play.toml goes through with_kept_choices.
  KeptChoices kept;
  BarTrim bars;         // the encoded black bars of the video, measured once for all its chains
  MotionMemory motion;  // interpolation cut for lack of a card, for this video (motion_cut.h)
  // Shot pre-analysis (chain_shots.h): the player's, which survives the chain's reopenings and the following
  // videos.
  ShotWork* shots = nullptr;
  // A source that changes size, for this video only (both survive its chain's reopenings, not the next
  // video): the last reopenings, and the frame that gave the current size, which video follows and which
  // every reading of the file must be told (PipelineConfig::resized).
  std::deque<std::int64_t> resizes;
  std::optional<DecodedFrame> resized;
  bool ordered_edition = false;  // the last opening plays the file's parts in another order (PlayPart)
  // The timestamps started over at the change: where the next opening reads from (source_resize.h).
  std::optional<std::int64_t> start_byte;
  i18n::Translated cut_short;  // the file ended before the duration it announces: said on what follows
  ToldOnce told;               // what this video already told on screen, kept through its chain's reopenings
  // The session's refused or cancelled stages (stage_fallback.h): the player's, which survive the following
  // videos. Null: no fallback, a refusal stops playback.
  StageMemory* stages = nullptr;
  ManualTracks* manual_tracks = nullptr;  // play(): the tracks chosen by hand in the session
  // A video dropped on the window during an engine build: the preparation stops and playback moves to it.
  std::optional<std::filesystem::path> dropped_video;
  // The other files dropped during it: the chain takes them once it is open.
  std::vector<Dropped> waiting_drops;
  // A video dropped during playback or a build, while the disk has not said yet whether it is one: it
  // survives the chain's reopenings, the current playback goes on meanwhile.
  DropCheck drop_check;
  SubtitleAdd subtitle_add;  // subtitles asked for from the bar's menu, the answer still to come
  // The settings menu opened during the preparation (loading_settings.h): what it requested.
  LoadingChange loading;
  // Where the last opening of the chain was when it closed: the relaunch after a GPU loss resumes there.
  std::int64_t stopped_at_us = 0;
  bool stopped_paused = false;  // and whether it was paused
  // An instant without a value (kNoPts, the smallest int64) keeps the previous one; a negative instant counts
  // as 0.
  void stop_at(std::int64_t at_us, bool paused) {
    if (at_us != std::numeric_limits<std::int64_t>::min()) stopped_at_us = at_us < 0 ? 0 : at_us;
    stopped_paused = paused;
  }
  // Whether a GPU loss relaunches the player; the relaunch is then requested before the teardown, which the
  // closing guard can cut short.
  LossRight loss_right;
  // The last waking from a sleep (suspend_aware_now_us, 0: none): a GPU loss soon after is the sleep's, not
  // our CUDA kernels' (keep_cuda_loss). It survives the chain reopened on waking.
  std::int64_t woke_us = 0;
  // The kernel verdict or a kept crash moved the chain to Vulkan (move_chain_to_vulkan): the panel offers
  // "Retry", which forgets what was kept and reopens CUDA. It follows the library to the next videos.
  bool cuda_set_aside = false;
  // The build instance for one opening's engines (EngineRequest::builder), set by prepare_chain and returned
  // at its end: it does not keep a CUDA context during playback.
  std::shared_ptr<BackendLibrary::Instance> builder;
  // The backend of a prepare_chain round that failed (a refused stage), taken up by the next round instead of
  // a new CUDA context; returned at the end of prepare_chain.
  BackendLibrary::Instance spare_backend;
  // The current video's series on AniList (series_lookup.h), shared by online credits, Discord and list
  // tracking: replaced at the next video; null when none wants it.
  std::shared_ptr<SeriesLookup> series;
  // The opening and ending of the current video searched in the background (theme_finder.h): survives its
  // chain's reopenings, replaced at the next video. Null: nothing to search (credits chapters, setting turned
  // off).
  ThemeFinderPtr themes;
  std::optional<std::filesystem::path>
      theme_neighbour;          // the episode to compare: the next one, otherwise the previous one
  EpisodeSearch episodes;       // the folder's neighbours, asked once per video, and again by a step to them
  bool episodes_shown = false;  // the bar has them
  std::uint64_t videos_received = 0;  // when the folder was asked (opened_together.h)
  // The episode shown on Discord, if the setting wants it: play()'s, so that the activity goes from one
  // episode to the next without leaving the profile.
  DiscordPresence& discord;
  // The time of the current video really played, for the lists: counted with the lists off too, so turning
  // them on before the end of an episode still counts it.
  PlayedTime played;
  // The tracking of AniList and MyAnimeList lists (list_tracker.h): play()'s, created when the first setting
  // is turned on and shared with the interface (its card and the menu). The episodes it could not send yet
  // wait from one video to the next.
  std::shared_ptr<ListTracker>& lists;
  // When the online services were last followed (poll_chain_inputs): at most every kServicesPeriodUs, not at
  // every round of the loop.
  std::int64_t services_at_us = 0;
  ScreenshotSaver screenshots;  // the screenshots written in the background (s key)
  // The system's HDR turned on for the duration of playback: play()'s, which keeps it from one episode to the
  // next and restores it on the home screen or at closing.
  PlaybackHdr& playback_hdr;
};

// --- Backend, loading screen and preparation refusals ---

// The backends' messages, on the log's "backend" channel.
gpu::BackendLog backend_log();
gpu::BackendInit chain_backend_init(Player& p, const PlaySettings& settings);

// One overlay frame before a blocking step (loading an engine): the window says what it is waiting for
// instead of staying black.
void show_loading(PlaceboScreen& screen, PlayerUi& ui, i18n::Translated label);

// The refusal key of a build cancelled by "Cancel and watch": the video reopens without upscaling or
// interpolation.
inline constexpr std::string_view kWatchNowKey = "engine.watch-now";
// The refusal key of a preparation stopped by a dropped video (Player::dropped_video).
inline constexpr std::string_view kDroppedVideoKey = "engine.dropped-video";
Refusal dropped_video_refusal();
// A preparation stopped without a stage refusal: a dropped video, or a menu setting that reopens the video
// (kSettingsChangedKey). Nothing is held against the engine.
inline bool preparation_stopped(const Refusal& refusal) {
  return refusal.key == kDroppedVideoKey || refusal.key == kSettingsChangedKey;
}
Refusal settings_changed_refusal();

// Cutting a model (onnx::derive_*), the window pumped meanwhile: a cut waits for the lock of its folder, held
// by another instance that cuts there too. derive captures by value. Cancelled if the window closes.
std::expected<std::filesystem::path, Refusal> derive_pumped(
    std::function<std::expected<std::filesystem::path, Refusal>()> derive);

// --- Preparing the engines: SPAN, RIFE, DistilDRBA ---

// Builds (or reads from the cache) then loads an engine, the preparation on screen. Nothing if the user
// closes the window. lane: the lane where the engine will run (its activations are placed there,
// gpu/lanes.h); the backend then comes back to Upscale.
std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_engine(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend, const std::filesystem::path& onnx,
    const gpu::Shape& shape, EngineLabel label, gpu::Lane lane);

// The SPAN paths really offered by this card, this source and this model.
SpanVariantCaps span_loading_caps(const gpu::BackendCaps& caps, const ModelChoice& model, WorkSize work);

// Fused RIFE (kernels/spec/rife_fused.h) for the rife_onnx model at the padded size of geometry: the model
// split into six pieces (derived in models_dir, a ".rifefused" manifest names them), their six engines built
// then loaded as one, which is enqueued like the whole RIFE engine. output: the image (bilinear or
// Catmull-Rom warp) or the motion variant (flow and mask). Nothing if the user closes the window. Refusals:
// the split (unrecognized structure, a size the kernels do not take), the build, the load or the chain's
// check; the caller then keeps the whole RIFE. lane: as for prepare_engine.
std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_rife_fused(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend, const std::filesystem::path& rife_onnx,
    const std::filesystem::path& models_dir, const kernels::RifeGeometry& geometry,
    onnx::RifeFusedOutput output, gpu::Lane lane);
// The fused one's output: the flow and mask for the motion variant (its warp is the stage's), otherwise the
// image, its warp in Catmull-Rom if cubic_warp (PlaySettings).
constexpr onnx::RifeFusedOutput rife_fused_output(bool motion, bool cubic_warp) {
  if (motion) return onnx::RifeFusedOutput::Motion;
  return cubic_warp ? onnx::RifeFusedOutput::ImageCubic : onnx::RifeFusedOutput::Image;
}

// Fused DistilDRBA (kernels/spec/drba_fused.h): if fused is not null, prepare_distil_drba first tries the
// graph split into four small engines (derived in the models folder, a ".drbafused" manifest names them,
// their four engines built then loaded as one, which is enqueued like the whole engine); any refusal
// (unrecognized structure, a size the kernels do not take, build, load, the chain's check) is noted in
// fused->declined and keeps the whole DistilDRBA. fused->used: the returned engine is the fused one.
struct DrbaFusedUse {
  bool used = false;
  std::string declined;
  std::optional<RefusalCode> refused;  // the fused one was tried and refused: the code of that refusal
};
// DistilDRBA for work frames of work_width × work_height: its graph, found in the first of dirs that has it,
// fixed to RIFE's padded size, built then loaded. Nothing if the user closes the window. Refusals:
// FieldMissing (missing graph), and those of the derivation and the backend. motion: requested, the "motion"
// variant (flow and mask, warp after SPAN): the fused one knows it, the whole graph derives it
// (drba_motion_model); on output, true if the returned engine serves it. A cancelled build ("Cancel and
// watch") is returned as is, without another attempt. lane: as for prepare_engine.
std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_distil_drba(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend,
    std::span<const std::filesystem::path> dirs, int work_width, int work_height, gpu::Lane lane,
    DrbaFusedUse* fused = nullptr, bool* motion = nullptr);

// --- Reading the file ---

// Reading the file: the engine's decoder, languages, audio output and tracks kept from a reopening, and where
// it starts (start_us, or Player::start_byte).
struct ChainEngines;
PipelineConfig pipeline_config(Player& p, const PlaySettings& settings, const std::filesystem::path& file,
                               const ChainEngines& engines, std::int64_t start_us);

}  // namespace kirari::app::play
