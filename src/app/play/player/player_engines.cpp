// A playback's engines: the contract is in player_engines.h; here, waiting for a build with the window alive,
// loading and its fallbacks, the SPAN variants, fused RIFE and DistilDRBA.
#include "app/play/player/player_engines.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <format>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_timer.h>

#include "app/play/engines/derived_model.h"
#include "app/play/engines/engine_build.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain_setup.h"
#include "app/play/player/crash_dump.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/sleep_watch.h"
#include "app/play/session/input.h"
#include "app/play/session/loop_wait.h"
#include "app/play/session/resume.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/build_history.h"
#include "app/play/ui/build_progress.h"
#include "app/play/ui/chain_notices.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/home_screen.h"
#include "chain/plan/chain_shape.h"
#include "chain/plan/fused_choice.h"
#include "chain/plan/hdr_output.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "gpu/gmfss_trials.h"
#include "gpu/rife_trials.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/rife.h"
#include "onnx/drba_split.h"
#include "onnx/rife_split.h"
#include "onnx/sha256.h"

namespace kirari::app::play {

// --- Waiting for a build ---

namespace {

// A precision loss measured at this PSNR or more against the float computation is not visible: less than half
// a step of an 8-bit code on average.
constexpr double kInvisibleLossDb = 60.0;

// A shorter build shows nothing: an engine from the cache comes back at once.
constexpr std::int64_t kQuietBuildUs = 250'000;
// During a build, the overlay is redrawn 10 times per second at most: the GPU is busy measuring tactics.
constexpr std::int32_t kBuildFrameMs = 100;

// A video dropped during a preparation: kept for playback, which moves to it. True if it is one; subtitles or
// anything else are set aside in the log, the chain is not open yet.
bool keep_drop(const SDL_Event& event, std::optional<std::filesystem::path>& dropped_video,
               const std::filesystem::path& current) {
  const std::optional<Dropped> drop = dropped(event);
  if (!drop) return false;
  // The video already being prepared (an impatient second double-click): nothing to change, the build in
  // progress, minutes of work, must not be destroyed to start again on the same file.
  if (drop->kind == DropKind::Video && same_video_file(drop->path, current)) {
    log_channel("app")->info("dropped video already being prepared, ignored: {}",
                             core::to_utf8(drop->path.filename()));
    return false;
  }
  if (drop->kind != DropKind::Video) {
    log_channel("app")->info("file dropped during a build, set aside: {}",
                             core::to_utf8(drop->path.filename()));
    return false;
  }
  log_channel("app")->info("video dropped during a build: {}", core::to_utf8(drop->path.filename()));
  dropped_video = drop->path;
  return true;
}

// A shorter preparation is not measured: an engine taken back as is, whose duration would say nothing about
// the next build.
constexpr double kMeasuredBuildS = 3.0;

// The preparation screen's title, with a countdown (BuildProgress::remaining_seconds): it corrects itself on
// the observed speed when the builder reports its steps. Countdown exhausted: "finalizing" if the steps still
// advance, otherwise the elapsed time rather than an invented figure.
i18n::Translated preparation_text(const EngineLabel& engine, const BuildProgress& progress,
                                  std::int64_t now) {
  const auto clock = [](std::int64_t s) { return format_clock(s * 1'000'000, 0); };
  const std::int64_t left = shown_remaining_seconds(progress.remaining_seconds(now));
  if (left <= 0 && progress.stepped())
    return i18n::ui_tr_format("Preparing engine {} · finishing", engine.name);
  if (left <= 0)
    return i18n::ui_tr_format("Preparing engine {} · taking longer than usual, {} elapsed", engine.name,
                              clock(static_cast<std::int64_t>(progress.elapsed_seconds(now))));
  if (!engine.expected_known)
    return i18n::ui_tr_format("Preparing engine {} · first time, about {} left", engine.name, clock(left));
  return i18n::ui_tr_format("Preparing engine {} · about {} left", engine.name, clock(left));
}

// A step after others: its number in front, so that a second bar does not appear to start again.
i18n::Translated preparation_label(const EngineLabel& engine, const BuildProgress& progress, std::int64_t now,
                                   std::size_t step) {
  const i18n::Translated text = preparation_text(engine, progress, now);
  return step > 1 ? i18n::ui_tr_format("Step {} · {}", step, text.str()) : text;
}

// The finished preparations of this opening, on one line: "Ready: SPAN 0:42 · TemporalFix 0:10".
std::string prepared_line(const std::vector<PreparedStep>& done) {
  if (done.empty()) return {};
  std::string names;
  for (const PreparedStep& step : done) {
    if (!names.empty()) names += " · ";
    names += step.name + " " + format_clock(static_cast<std::int64_t>(step.seconds * 1e6), 0);
  }
  return i18n::tr_format("Ready: {}", names);
}

// The build estimate in the log, made for Vulkan's plans: under CUDA, nothing is built.
std::string planned_build(const EngineLabel& engine) {
  if (engine.backend == "cuda") return {};
  return std::format(" (build planned {:.0f} s)", engine.expected_s);
}

// Main's waiting rounds during an engine build: the window stays alive and the overlay shows the preparation.
// Nothing if the user closes the window or quits (q); Tab shows the details (details, taken up afterwards by
// the playback's statistics).
std::expected<std::optional<gpu::Artifact>, Refusal> wait_engine(
    EngineBuild& build, PlaceboScreen& screen, PlayerUi& ui, const EngineLabel& engine, bool& details,
    SnapshotPlan& snapshot, std::optional<std::filesystem::path>& dropped_video,
    const std::filesystem::path& current, LoadingChange& loading, std::optional<double>& built_s,
    const std::vector<PreparedStep>& done) {
  const core::KeyMap& keys = configured_keys();
  const std::int64_t started = host_now_us();
  BuildProgress progress(engine.expected_s, started);
  const AwakeWhile awake;  // a build lasts minutes without a key press
  std::vector<Input> actions;
  bool watch_now = false;
  bool open_settings = false;  // the "Settings" button of the preparation screen
  bool show_failed = false;    // one log line, not one every 100 ms
  while (true) {
    if (std::exchange(open_settings, false)) actions.emplace_back(ToggleSettings{});
    if (watch_now) {
      log_channel("app")->info("build of {} cancelled: the video starts without this engine", engine.name);
      return std::unexpected(Refusal{.code = RefusalCode::Cancelled,
                                     .detail = i18n::tr("engine build cancelled"),
                                     .key = std::string(kWatchNowKey)});
    }
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (keep_drop(event, dropped_video, current)) return std::unexpected(dropped_video_refusal());
      if (ui.handle(event, host_now_us(), actions)) continue;
      if (auto input = input_of(event, keys)) actions.push_back(*input);
    }
    take_loading_inputs(ui, actions, loading);
    if (loading.stops()) return std::unexpected(settings_changed_refusal());
    for (const Input& input : actions) {
      if (const auto* command = std::get_if<Command>(&input)) {
        if (std::holds_alternative<cmd::Quit>(*command)) return std::nullopt;
        if (std::holds_alternative<cmd::ToggleOsd>(*command)) details = !details;
      } else if (std::holds_alternative<ToggleFullscreen>(input)) {
        screen.set_fullscreen(!screen.fullscreen());
      } else if (std::holds_alternative<LeaveFullscreen>(input)) {
        screen.set_fullscreen(false);
      }
    }
    actions.clear();
    if (auto result = build.result()) {
      if (!*result) return std::unexpected(std::move(result->error()));
      const double took = progress.elapsed_seconds(host_now_us());
      log_channel("app")->info("engine {} ready in {:.1f} s{}", engine.name, took, planned_build(engine));
      if (took >= kMeasuredBuildS && !(*result)->reused) built_s = took;  // a reread is not measured
      return std::optional(std::move(**result));
    }
    const EngineBuild::Status status = build.status();
    progress.marker(status.fraction, status.stage);
    const std::int64_t now = host_now_us();
    if (now - started >= kQuietBuildUs) {
      snapshot.maybe(screen, started);
      const auto seconds = [](double s) { return format_clock(static_cast<std::int64_t>(s * 1e6), 0); };
      const PrepareView view{
          .label = preparation_label(engine, progress, now, done.size() + 1),
          .fraction = progress.overdue(now) ? std::nullopt : std::optional(progress.fraction(now)),
          .steps = prepared_line(done),
          .details = {build_stage_text(status.stage),
                      i18n::tr_format("elapsed {} · expected ~{}", seconds(progress.elapsed_seconds(now)),
                                      seconds(progress.expected_seconds())),
                      i18n::tr_format("{} · input {}x{} · {}", engine.model, engine.width, engine.height,
                                      engine.backend)},
          .show_details = details,
          .watch_now = &watch_now,
          .open_settings = &open_settings};
      // A surface lost during the build (system HDR toggled, screen unplugged) is not an engine refusal:
      // remembered under the stage's signature, it would turn it off for the session. The log says so and the
      // build goes on; only a lost device stops everything.
      if (auto shown = screen.show(ShowRequest{.ui = ui.preparation(now, view, &actions)}); !shown) {
        if (shown.error().code == RefusalCode::DeviceLost) return std::unexpected(std::move(shown.error()));
        if (!show_failed)
          log_channel("app")->warn("preparing {}: frame not presented ({})", engine.name,
                                   shown.error().detail);
        show_failed = true;
      }
    }
    // One frame every 100 ms, earlier if an event arrives (the engine's result pushes one).
    (void)SDL_WaitEventTimeout(nullptr, kBuildFrameMs);
  }
}

}  // namespace

// --- Refusals, backend log, loading screen ---

Refusal dropped_video_refusal() {
  return Refusal{.code = RefusalCode::Cancelled,
                 .detail = "preparation stopped: another video was dropped",
                 .key = std::string(kDroppedVideoKey)};
}

Refusal settings_changed_refusal() {
  return Refusal{.code = RefusalCode::Cancelled,
                 .detail = "preparation stopped: a menu setting reopens the video",
                 .key = std::string(kSettingsChangedKey)};
}

namespace {

// CUDA opened with a single compute lane, for lack of free video memory: said on screen once, at the start of
// the next playback. Process state, atomic: set by a preparation.
std::atomic<bool> g_single_lane{false};  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

}  // namespace

bool take_single_lane_notice() {
  return g_single_lane.exchange(false);
}

gpu::BackendLog backend_log() {
  return [channel = log_channel("backend")](gpu::BackendLogLevel level, std::string_view message) {
    switch (level) {
      case gpu::BackendLogLevel::Debug:
        channel->debug("{}", message);
        break;
      case gpu::BackendLogLevel::Info:
        channel->info("{}", message);
        // The start of lanes.cpp's sentence (create_lanes): in the report and on screen.
        if (message.starts_with("a single compute lane")) {
          note_report_fact("CUDA lanes", message);
          g_single_lane = true;
        }
        break;
      case gpu::BackendLogLevel::Warn:
        channel->warn("{}", message);
        break;
      case gpu::BackendLogLevel::Error:
        channel->error("{}", message);
        break;
    }
  };
}

void show_loading(PlaceboScreen& screen, PlayerUi& ui, i18n::Translated label) {
  const PrepareView view{.label = std::move(label)};
  if (auto shown = screen.show(ShowRequest{.ui = ui.preparation(host_now_us(), view)}); !shown)
    log_channel("app")->warn("preparation: {}", shown.error().detail);
}

// --- Building and loading an engine ---

std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_engine(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend, const std::filesystem::path& onnx,
    const gpu::Shape& shape, EngineLabel label, gpu::Lane lane) {
  // Hashing an ONNX (the first time in the launch) and loading an engine take hundreds of ms to several
  // seconds; the window is pumped meanwhile.
  auto sha256 = run_pumped<std::string>(
      "sha256", [onnx = std::filesystem::path(onnx)] { return onnx::sha256_file_known(onnx); });
  if (!sha256) return std::unexpected(std::move(sha256.error()));
  label.backend = backend.capabilities().name;
  label.expected_s = expected_build_seconds(std::int64_t{label.width} * label.height, label.first_build_s);
  const BuildKey key{.model = core::to_utf8(onnx.filename()),
                     .width = label.width,
                     .height = label.height,
                     .backend = label.backend};
  if (const auto measured = recorded_build_seconds(read_build_history(p.paths.engines), key)) {
    label.expected_s = *measured;
    label.expected_known = true;
  }
  LoopWake ready{.event = loop_wake_event()};  // the result wakes the wait; lives after build
  auto build = EngineBuild::start(
      EngineRequest{.library = p.library,
                    .init = init,
                    .model = {.id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha256},
                    .shapes = {.min = shape, .opt = shape, .max = shape},
                    .builder = p.builder,
                    .wake = &LoopWake::push,
                    .wake_context = &ready});
  if (!build) return std::unexpected(std::move(build.error()));
  note_crash_stage(std::format("building engine {} ({})", label.name, label.backend));
  std::optional<double> built_s;
  auto artifact = wait_engine(**build, p.screen, p.ui, label, p.details, p.snapshot, p.dropped_video,
                              p.options.file, p.loading, built_s, p.prepared);
  if (artifact && *artifact && built_s) {
    record_build(p.paths.engines, key, *built_s);
    p.prepared.push_back(PreparedStep{.name = label.name, .seconds = *built_s});
  }
  if (!artifact) return std::unexpected(std::move(artifact.error()));
  if (!*artifact) return std::nullopt;  // window closed during the build
  log_channel("app")->info("engine {} {}", label.name, core::to_utf8((*artifact)->path.filename()));
  // A precision loss accepted for speed (Vulkan fallback) is said on screen, not only in the log, except when
  // it is measured below what the eye can see (60 dB and more, under the step of an 8-bit code): the log is
  // then enough, the screen keeps its notices for what can be seen.
  const gpu::PrecisionNotice& precision = (*artifact)->reduced;
  if (const i18n::Translated reduced = reduced_precision_notice(label.name, precision); !reduced.empty()) {
    if (precision.loss_measured && precision.loss_db >= kInvisibleLossDb)
      log_channel("app")->info(
          "engine {}: reduced precision on {} layer(s), {:.1f} dB against the computation in "
          "float, no notice on screen",
          label.name, precision.layers, precision.loss_db);
    else
      p.notice = p.notice.empty() ? reduced : p.notice + i18n::Translated::data(" · ") + reduced;
  }
  show_loading(p.screen, p.ui, i18n::ui_tr("Loading the engines"));
  backend.use_lane(lane);
  note_crash_stage(std::format("loading engine {} ({})", label.name, label.backend));
  // backend and artifact belong to the caller: the close button waits for the load to finish (a few seconds)
  // instead of letting the thread read them destroyed.
  auto loaded = run_pumped_borrowing<std::unique_ptr<gpu::Engine>>(
      "engine-load", [&backend, &artifact] { return backend.load(**artifact); });
  backend.use_lane(gpu::Lane::Upscale);
  if (!loaded) return std::unexpected(std::move(loaded.error()));
  return std::optional(std::move(*loaded));
}

// --- SPAN: variants offered ---

SpanVariantCaps span_loading_caps(const gpu::BackendCaps& caps, const ModelChoice& model, WorkSize work) {
  // The native SPAN quantizes nothing: an HDR source does not exclude it. Native ArtCNN on the whole CUDA
  // backend (Turing and later, judged at load time), the native SPAN on the cards of its kernels.
  const bool artcnn = !span_native_model(model.path);
  const bool native =
      even_dimensions(work.width, work.height) && (artcnn ? caps.name == "cuda" : caps.span_fp16_cutlass);
  if (!native && caps.name == "cuda")
    log_channel("app")->info("native SPAN: not on this card or this model, the stage runs without it");
  // INT8 under Vulkan only: native CUDA is already faster in FP16 (docs/engines.md).
  const bool int8 = caps.name == "vulkan" && caps.int8;
  return {.native16 = native, .int8 = int8};
}

// --- Fused RIFE and DistilDRBA ---

std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_rife_fused(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend, const std::filesystem::path& rife_onnx,
    const std::filesystem::path& models_dir, const kernels::RifeGeometry& geometry,
    onnx::RifeFusedOutput output) {
  auto manifest =
      onnx::derive_rife_fused(rife_onnx, models_dir, geometry.padded_height, geometry.padded_width, output);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  // Six pieces per size, shared by the outputs: only the last sizes served stay. The manifest's name ends
  // with its output, the fingerprint is given.
  if (const auto sha = onnx::sha256_file_known(rife_onnx))
    purge_sized_derivatives(models_dir, onnx::rife_fused_family(rife_onnx), *manifest, kDerivedSizesKept,
                            std::string_view(*sha).substr(0, 16));
  return prepare_engine(
      p, init, backend, *manifest,
      gpu::Shape{.dims = {1, kernels::kRifeInputChannels, geometry.padded_height, geometry.padded_width}},
      EngineLabel{.name = i18n::tr("Fused RIFE"),
                  .model = core::to_utf8(rife_onnx.stem()),
                  .width = geometry.padded_width,
                  .height = geometry.padded_height},
      gpu::Lane::Interpolate);
}

namespace {

// The fallback between full flow and half flow is said, in both directions. Half flow in place of full
// estimates the motion at half the height; full in place of half flow costs more.
void note_drba_fallback(const std::optional<DrbaModel>& found, int work_height) {
  if (!found || !found->fallback) return;
  const bool half = found->align == kDistilDrbaHalfAlign;
  log_channel("app")->warn("DistilDRBA at {} lines: {} missing, {} instead ({})", work_height,
                           half ? kDistilDrbaFile : kDistilDrbaHalfFile,
                           half ? kDistilDrbaHalfFile : kDistilDrbaFile,
                           half ? "motion estimated less finely" : "slower");
}

// The flow at half scale is a precision given up for speed (drba_model.h): said on screen and in the log,
// with its measured loss and the gain measured only on the processor.
void note_drba_half_flow(Player& p, const std::optional<DrbaModel>& found) {
  if (!found || found->align != kDistilDrbaHalfAlign) return;
  log_channel("app")->info(
      "DistilDRBA: flow estimated at half scale (3.8 to 4.4 dB less on a simple motion; "
      "34 to 41 % less time on the processor, GPU gain not measured)");
  const i18n::Translated half = i18n::ui_tr(
      "DistilDRBA: motion estimated at half scale for speed (up to 4.4 dB less on a simple motion, GPU gain "
      "not measured)");
  p.notice = p.notice.empty() ? half : p.notice + i18n::Translated::data(" · ") + half;
}

std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_distil_cuda(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend, const std::optional<DrbaModel>& found,
    int work_width, int work_height, int& align, DrbaFusedUse* fused) {
  // All sizes and all levels: the dedicated kernels at 1920×1088, the shared engine elsewhere, their sums
  // fixed (the precision level changes nothing there).
  if (!found)
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "direct CUDA DistilDRBA: weights not found"});
  align = found->align;
  const auto g = kernels::rife_geometry(work_width, work_height, align);
  const gpu::Shape shape{.dims = {1, kernels::kDistilDrbaInputPlanes, g.padded_height, g.padded_width}};
  auto manifest =
      onnx::derive_drba_fused(found->path, paths::derived_models(p.paths), g.padded_height, g.padded_width);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  // As under Vulkan: only the last sizes served stay.
  purge_sized_derivatives(paths::derived_models(p.paths), onnx::drba_fused_family(found->path), *manifest);
  auto engine = prepare_engine(p, init, backend, *manifest, shape,
                               EngineLabel{.name = "DistilDRBA CUDA",
                                           .model = core::to_utf8(found->path.stem()),
                                           .width = g.padded_width,
                                           .height = g.padded_height,
                                           .first_build_s = 1.0},
                               gpu::Lane::Interpolate);
  if (engine && *engine && fused) fused->used = true;
  return engine;
}

}  // namespace

std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_distil_drba(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend,
    std::span<const std::filesystem::path> dirs, int work_width, int work_height, int& align,
    DrbaFusedUse* fused, bool* motion, bool image_elsewhere) {
  std::optional<DrbaModel> found = find_distil_drba(dirs, drba_half_flow(work_height));
  note_drba_fallback(found, work_height);
  note_drba_half_flow(p, found);
  if (backend.capabilities().name == "cuda")
    return prepare_distil_cuda(p, init, backend, found, work_width, work_height, align, fused);
  if (!found) {
    std::string tried;
    for (const std::filesystem::path& dir : dirs)
      tried += std::format("{}{}", tried.empty() ? "" : ", ", core::to_utf8(dir));
    return std::unexpected(
        Refusal{RefusalCode::FieldMissing,
                i18n::tr_format("DistilDRBA: {} not found ({})",
                                std::format("{}, {}", kDistilDrbaFile, kDistilDrbaHalfFile), tried)});
  }
  align = found->align;
  const kernels::RifeGeometry g = kernels::rife_geometry(work_width, work_height, found->align);
  const gpu::Shape shape{.dims = {1, kernels::kDistilDrbaInputPlanes, g.padded_height, g.padded_width}};
  // The duration announced at the first build of the whole graph, as long as no past build gives it: 147 s
  // measured at 1920x1088 on an RTX 4070 Ti (motion variant), brought down to 1280x720.
  constexpr double kDrbaFirstBuildS = 76.0;
  const EngineLabel label{.name = "DistilDRBA",
                          .model = core::to_utf8(found->path.stem()),
                          .width = g.padded_width,
                          .height = g.padded_height,
                          .first_build_s = kDrbaFirstBuildS};
  // The split graph first: a refusal of the split, the build or the load keeps the whole one.
  if (fused != nullptr) {
    auto manifest =
        onnx::derive_drba_fused(found->path, paths::derived_models(p.paths), g.padded_height, g.padded_width);
    if (!manifest) {
      if (!engine_may_retry(manifest.error())) return std::unexpected(std::move(manifest.error()));
      fused->declined = manifest.error().detail;
      fused->refused = manifest.error().code;
    } else {
      auto engine = prepare_engine(p, init, backend, *manifest, shape,
                                   EngineLabel{.name = i18n::tr("Fused DistilDRBA"),
                                               .model = label.model,
                                               .width = g.padded_width,
                                               .height = g.padded_height},
                                   gpu::Lane::Interpolate);
      if (!engine && !engine_may_retry(engine.error())) return engine;  // no fallback to the whole one
      if (!engine) {
        fused->declined = engine.error().detail;
        fused->refused = engine.error().code;
      } else if (!*engine) {
        return std::nullopt;  // window closed during the build
      } else {
        fused->used = true;
        // Five files per size: only the last sizes served stay.
        purge_sized_derivatives(paths::derived_models(p.paths), onnx::drba_fused_family(found->path),
                                *manifest);
        return engine;
      }
    }
  }
  // The whole graph in the motion variant: its outputs changed, then its size fixed; a refusal keeps the
  // image.
  std::filesystem::path source = found->path;
  if (motion != nullptr && *motion) {
    auto derived = drba_motion_model(found->path, paths::derived_models(p.paths));
    if (derived) {
      source = *derived;
    } else {
      if (!engine_may_retry(derived.error())) return std::unexpected(std::move(derived.error()));
      *motion = false;
      log_channel("app")->warn("DistilDRBA motion unavailable ({}): the graph's frame",
                               derived.error().detail);
      if (image_elsewhere) {
        Refusal elsewhere{RefusalCode::FeatureUnavailable, derived.error().detail};
        elsewhere.key = std::string(kDrbaImageElsewhereKey);
        return std::unexpected(std::move(elsewhere));
      }
    }
  }
  auto fixed = static_distil_drba(source, g.padded_width, g.padded_height, paths::derived_models(p.paths));
  if (!fixed) return std::unexpected(std::move(fixed.error()));
  return prepare_engine(p, init, backend, *fixed, shape, label, gpu::Lane::Interpolate);
}

// --- Reading the file and initializing the backend ---

// Reading the file: the engine's decoder, languages, audio output and tracks kept from a reopening.
PipelineConfig pipeline_config(Player& p, const PlaySettings& settings, const std::filesystem::path& file,
                               const ChainEngines& engines) {
  media::DecoderOptions decoder = decoder_options(engines.backend_name, p.screen.device(),
                                                  p.screen.shared_devices(), engines.held_extras());
  // AV1 grain always removed at decode time: the chain works on the clean frame, the screen puts it back at
  // the Grain setting (docs/av1-grain.md).
  decoder.grain_split = true;
  PipelineConfig config{.file = file,
                        .decoder = std::move(decoder),
                        .languages = {.presets = settings.language_presets},
                        .audio_device = settings.audio_device,
                        .audio_night = settings.audio_night,
                        .audio_fallback_delay_us = audio_fallback_delay_us(settings),
                        .audio_track = p.audio_track,
                        .subtitle_track = p.subtitle_track,
                        .manual = p.manual_tracks != nullptr ? *p.manual_tracks : ManualTracks{}};
  config.subs.text_look = settings.subtitle_box ? subs::TextLook::Box : subs::TextLook::Outline;
  return config;
}

namespace {

// The compact warp: reserved for the RTX 4070 Ti (chain/plan/reference_card.h).
std::uint32_t warp_trials(const PlaySettings& settings, int order_factor, bool reference_card) {
  const bool packed_warp =
      reference_card && settings.motion_engine == MotionEngine::Rife && order_factor >= 3;
  // The instant of the poses on the flow, under RIFE (gpu::kTrialPoseField).
  const bool pose_field = settings.motion_engine == MotionEngine::Rife;
  return (packed_warp ? gpu::kTrialPackedWarp : 0U) | (pose_field ? gpu::kTrialPoseField : 0U);
}

}  // namespace

// What the chain's backend receives from the player, trial options included (--profile-dispatches…).
gpu::BackendInit chain_backend_init(Player& p, const PlaySettings& settings, int order_factor,
                                    bool reference_card) {
  const ExperimentalSettings& trials = settings.experimental;
  return {.render = &p.screen.device(),
          .cache_dir = p.paths.engines,
          .log = backend_log(),
          .profile_dispatches = p.options.profile_dispatches,
          .trials = warp_trials(settings, order_factor, reference_card) |
                    (p.options.gmfss_feature_reuse ? gpu::kTrialGmfssFeatureReuse : 0U) |
                    (reference_card ? gpu::kTrialGmfssDirectSplats : 0U) |
                    (trials.sharp1_winograd ? 0U : gpu::kDisableSharp1Winograd) |
                    (p.options.vk_no_matrix ? gpu::kTrialVkNoMatrix : 0U) |
                    (p.options.vk_autotune ? gpu::kTrialVkAutotune : 0U) |
                    (p.options.vk_int8_dot4 ? gpu::kTrialVkInt8Dot4 : 0U) |
                    (p.options.vk_coopmat_m8 ? gpu::kTrialVkCoopmatM8 : 0U) |
                    (p.options.vk_weights_columns ? gpu::kTrialVkWeightsColumns : 0U) |
                    (settings.fast_precision ? 0U : gpu::kStrictPrecision),
          .kernel_check = p.options.kernel_check && settings.kernel_check};
}

}  // namespace kirari::app::play
