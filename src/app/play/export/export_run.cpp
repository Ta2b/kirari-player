// Export through the playback chain; the contract is in export_run.h.
#include "app/play/export/export_run.h"

#include <algorithm>
#include <array>
#include <deque>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <SDL3/SDL_messagebox.h>
#include <SDL3/SDL_timer.h>

#include "app/play/engines/temporal_fix_model.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/visible_error.h"

extern "C" {
#include <libavutil/frame.h>
}

#include "app/play/export/export_checks.h"
#include "app/play/export/export_depth.h"
#include "app/play/export/export_events.h"
#include "app/play/export/export_grade.h"
#include "app/play/export/export_job.h"
#include "app/play/export/export_sink.h"
#include "app/play/export/placebo_export.h"
#include "app/play/live/chain.h"
#include "app/play/live/chain_setup.h"
#include "app/play/live/chain_shots.h"
#include "app/play/player/chain_end.h"
#include "app/play/player/chain_teardown.h"
#include "app/play/player/close_watch.h"
#include "app/play/player/drop_check.h"
#include "app/play/player/loop_watch.h"
#include "app/play/player/pipeline.h"
#include "app/play/player/player_probe.h"
#include "app/play/player/pumped_task.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/session/pixel_shape.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/first_run.h"
#include "chain/plan/anime_shots.h"
#include "chain/plan/source_fit.h"
#include "chain/run/live_settings.h"
#include "chain/run/upscale_stage.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "export/export_writer.h"
#include "media/signalled_color.h"
#include "media/track.h"

namespace kirari::app::play {
namespace {

// The progress is redrawn 4 times per second: presentation (FIFO) does not slow the export down.
constexpr std::int64_t kProgressEveryUs = 250'000;

std::string seconds_text(double seconds) {
  return format_clock(static_cast<std::int64_t>(seconds * 1e6), 0);
}

// --- Window events ---

// Closing the window during the export: a box asks whether to stop everything (true) or carry on.
bool confirm_quit(PlaceboScreen& screen) {
  const std::string text = i18n::tr("Stop the export? The file being written will be deleted.");
  const std::string stop = i18n::tr("Stop the export");
  const std::string keep = i18n::tr("Continue");
  const std::array<SDL_MessageBoxButtonData, 2> buttons{{
      {.flags = SDL_MESSAGEBOX_BUTTON_ESCAPEKEY_DEFAULT, .buttonID = 0, .text = keep.c_str()},
      {.flags = 0, .buttonID = 1, .text = stop.c_str()},
  }};
  const SDL_MessageBoxData data{.flags = SDL_MESSAGEBOX_WARNING,
                                .window = screen.window(),
                                .title = "Kirari Player",
                                .message = text.c_str(),
                                .numbuttons = static_cast<int>(buttons.size()),
                                .buttons = buttons.data()};
  int chosen = 0;
  const LoopPause waits_for_user;
  return SDL_ShowMessageBox(&data, &chosen) && chosen == 1;
}

ExportEventHooks event_hooks(Player& p) {
  return {
      .confirm_quit = [&p] { return confirm_quit(p.screen); },
      .toggle_fullscreen = [&p] { p.screen.set_fullscreen(!p.screen.fullscreen()); },
      .keep_drop =
          [&p](Dropped drop) { keep_drop(std::move(drop), p.drop_check, p.options.file, p.waiting_drops); }};
}

// --- Output and sink ---

// The chain's output before the encoded size: the ring (the work image, doubled by SPAN), or twice that when
// Anime4K enlarges it at render time (FrameExport). The ring then keeps the work image, without Anime4K: the
// CUDA sink, which writes the ring as is into the encoder, refuses it whatever the size (sink_blocker).
ExportSize shaded_output(const ChainEngines& c) {
  const int factor = c.anime4k ? 2 : c.factor;
  return {.width = c.work.width * factor, .height = c.work.height * factor};
}

// Reading the file for the export, without sound or subtitles. AV1 grain is always set aside at decode time,
// as in playback (docs/av1-grain.md): the chain works on the clean picture. libplacebo puts it back at the
// Grain setting like the screen does (FrameExportSetup::grain_percent); the CUDA sink (export_sink.h), which
// has no libplacebo, only takes a source whose grain stays out (Grain at 0, av1_grain_to_restore).
PipelineConfig export_pipeline(const Player& p, const ChainEngines& c) {
  media::DecoderOptions decoder =
      decoder_options(c.backend_name, p.screen.device(), p.screen.shared_devices(), c.held_extras());
  decoder.grain_split = true;
  return {.file = p.options.file,
          .decoder = std::move(decoder),
          .audio = false,
          .subtitles = false,
          .measure_all = true,  // export_cut_short
          .resized = p.resized,
          .probed = p.video};
}

// --- The disks, off the window's thread ---

// What the name offered by the Export tab says of the file.
struct NamedOutput {
  ExportSize size;
  media::Rational rate;
};

// Where the file goes, checked: the offered name (planned) follows what the engines really do (made: without
// a missing engine, neither ×2 nor 4K). Bounded like the probe: a disk that wakes up or a share that goes
// silent does not freeze the window.
std::expected<std::filesystem::path, Refusal> checked_output(const ExportJob& job,
                                                             const std::filesystem::path& source,
                                                             std::int64_t duration_us,
                                                             const NamedOutput& planned,
                                                             const NamedOutput& made) {
  return run_pumped_for<std::filesystem::path>(
      "export-output", kProbeLimit, true,
      [output = job.output, codec = job.codec, source, duration_us, planned,
       made]() -> std::expected<std::filesystem::path, Refusal> {
        std::filesystem::path out = output;
        const bool renamed = planned.size.width != made.size.width ||
                             planned.rate.num * made.rate.den != made.rate.num * planned.rate.den;
        if (renamed && out == default_export_path(source, planned.size, planned.rate)) {
          out = default_export_path(source, made.size, made.rate);
          log_channel("app")->info("export: renamed {} (what the engines do)", core::to_utf8(out.filename()));
        }
        if (auto problem = destination_problem(out, source,
                                               export_bytes_floor(made.size, made.rate, duration_us, codec)))
          return std::unexpected(std::move(*problem));
        return out;
      });
}

// The source as Pipeline::open takes it.
std::expected<Pipeline::SourceRead, Refusal> read_source(const PipelineConfig& config) {
  return run_pumped_for<Pipeline::SourceRead>("export-source", kProbeLimit, true,
                                              [config] { return Pipeline::read_source(config); });
}

// The source's colour. An HDR10 whose container gives no metadata (a transport stream) takes those of its
// first image: the exported file keeps them.
ColorInfo color_of_source(const std::filesystem::path& file, const media::TrackInfo& video) {
  ColorInfo color = media::track_color(video).value_or(ColorInfo{});
  if (color.transfer != Transfer::Pq || color.hdr) return color;
  auto found = run_pumped_for<std::optional<HdrMetadata>>(
      "export-metadata", kProbeLimit, true,
      [file, index = video.index]() -> std::expected<std::optional<HdrMetadata>, Refusal> {
        auto demuxer = media::Demuxer::open(file);
        if (!demuxer) return std::unexpected(std::move(demuxer.error()));
        return media::image_hdr_metadata(*demuxer, index);
      });
  if (found)
    color.hdr = *found;
  else
    log_channel("app")->warn("export: HDR10 metadata not read: {}", found.error().detail);
  return color;
}

// vulkan_frames: the Vulkan Video path, under trial (--export-vulkan-frames, docs/ARCHITECTURE.md).
FrameExportSetup frame_setup(exporter::ExportWriter& writer, ExportSize size, const ExportDepth& depth,
                             const ExportGraded& graded, const PlaySettings& settings, bool vulkan_frames) {
  return FrameExportSetup{.width = size.width,
                          .height = size.height,
                          .layout = writer.layout(),
                          .color = writer.color(),
                          .cuda_frames = writer.cuda_frames(),
                          .vulkan_frames = vulkan_frames ? writer.vulkan_frames() : nullptr,
                          .buffers = depth.buffers,
                          .grade = graded.params,
                          .grade_pq = graded.look == ExportGrade::Hdr10,
                          .looks = graded.looks,
                          .grain_percent = settings.grain,
                          .deband = settings.deband,
                          .sharpness = settings.sharpness};
}

// An AV1 source whose grain must come back (Grain setting above 0) goes through libplacebo, which puts it
// back.
bool av1_grain_to_restore(const media::TrackInfo& video, int grain) {
  return video.codec == "av1" && grain > 0;
}

// What this export leaves to libplacebo. misplaced: a first attempt met frames to place.
RenderPasses render_passes(const PlaySettings& settings, const ChainEngines& c, const ExportGraded& graded,
                           const media::TrackInfo& video, bool misplaced) {
  return {.graded = graded.params.has_value(),
          .anime4k = c.anime4k.has_value(),
          .av1_grain = av1_grain_to_restore(video, settings.grain),
          .sharpened = settings.sharpness > 0,
          .deband = settings.deband,
          .placed = misplaced};
}

// Under CUDA with NVENC at the chain's size, the gpu stage writes the encoder's frames itself
// (export_sink.h); otherwise the ring, rendered by libplacebo (placebo_export.h).
std::shared_ptr<ExportSink> try_export_sink(exporter::ExportWriter& writer, bool yuv_targets, ExportSize size,
                                            ExportSize chain_size, const ExportDepth& depth,
                                            const RenderPasses& passes) {
  const auto log = log_channel("app");
  if (const auto blocker = sink_blocker(yuv_targets, writer.cuda_frames() != nullptr, writer.layout(),
                                        writer.color().matrix, size, chain_size, passes)) {
    if (yuv_targets) log->info("export: rendered by libplacebo, {}", *blocker);
  } else if (auto made = ExportSink::open(sink_setup(pool_frames(writer.cuda_frames()), size, writer.layout(),
                                                     writer.color(), depth.ring_slots))) {
    log->info("export: frames written in YUV into the encoder's frames, without ring or libplacebo");
    return std::move(*made);
  } else {
    log->warn("export: CUDA sink refused ({}), rendered by libplacebo", made.error().detail);
  }
  return {};
}

// --- The export loop ---

// What moves between the gpu thread, the conversion (libplacebo or the CUDA sink) and the writing.
struct Flow {
  Pipeline& pipeline;
  exporter::ExportWriter& writer;
  FrameExport* frames = nullptr;  // libplacebo, or
  ExportSink* sink = nullptr;     // the CUDA sink
  PixelShape shape{0.0};          // of the frames, as playback follows it
  bool misplaced = false;         // sink: a frame of another shape than the file's, which it cannot place
  std::deque<RingFrame> waiting;  // received from the gpu thread, not yet converted
  std::optional<exporter::Picture> held;  // sink: taken at the slot, refused by the full queue
  std::int64_t head_since = 0;            // sink: since when the first frame waits with no signal received
  std::uint64_t signals_seen = 0;         // sink: ExportSink::signalled() at head_since
  std::optional<StreamEnded> ended;
  std::optional<Refusal> failure;
  std::int64_t converted = 0;
  std::int64_t last_pts = 0;

  bool idle() const { return waiting.empty() && (frames != nullptr ? frames->idle() : !held); }
};

// The pixel shape of the frame about to be converted, over the file's.
double follow_shape(Flow& f, const RingFrame& frame) {
  f.shape.follow(frame.sample_aspect);
  return f.shape.shown() / f.writer.pixel_shape();
}

// The converted frames handed to the writing, in order, as long as it accepts them.
bool deliver_converted(Flow& f) {
  if (f.frames == nullptr) return false;
  bool moved = false;
  const std::function<bool(exporter::Picture&&)> push = [&](exporter::Picture&& picture) {
    return f.writer.try_push(std::move(picture));
  };
  while (true) {
    auto delivered = f.frames->deliver(push);
    if (!delivered) {
      f.failure = std::move(delivered.error());
      return moved;
    }
    if (!*delivered) return moved;
    moved = true;
  }
}

// The gpu thread's mailbox: ring frames, end of the stream, refusals.
void take_messages(Flow& f) {
  f.pipeline.pump();
  while (auto message = try_take(f.pipeline.inbox()))
    take_export_message(*message, f.waiting, f.ended, f.failure);
}

// Sink: each finished frame goes to writing in order, its slot leaves again with a new frame.
bool pump_sink(Flow& f) {
  bool moved = false;
  while (f.sink != nullptr) {
    if (!f.held) {
      if (f.waiting.empty()) break;
      if (!f.sink->ready(f.waiting.front())) {
        // A stuck GPU stops the export instead of waiting forever; a slow one, whose other writes finish,
        // does not. A lost context is reported sooner by the gpu stage (DeviceLost).
        const std::int64_t now = host_now_us();
        if (const std::uint64_t signals = f.sink->signalled();
            f.head_since == 0 || signals != f.signals_seen) {
          f.head_since = now;
          f.signals_seen = signals;
        }
        if (now - f.head_since >= ExportSink::kStallTimeoutUs) {
          f.failure = Refusal{RefusalCode::EncodeFailed,
                              std::format("export: no YUV write signalled by the GPU for {} s",
                                          ExportSink::kStallTimeoutUs / 1'000'000)};
          f.sink->lose_writes();
        }
        break;
      }
      f.head_since = 0;
      const RingFrame frame = f.waiting.front();
      if (!PixelShape::same(follow_shape(f, frame), 1.0)) {
        f.misplaced = true;
        f.failure =
            Refusal{RefusalCode::ShapeInvalid, "export: the pixel shape changes, the sink fills the picture"};
        break;
      }
      auto taken = f.sink->take(frame.slot);
      if (!taken) {
        f.failure = std::move(taken.error());
        break;
      }
      f.waiting.pop_front();
      static_cast<void>(f.pipeline.stages().slot_free(release_of(frame)));
      f.held = exporter::Picture{.pts_us = frame.pts_us, .frame = std::move(*taken)};
      f.last_pts = frame.pts_us;
      ++f.converted;
      moved = true;
    }
    if (!f.writer.try_push(std::move(*f.held))) break;  // refused: the frame stays in held
    f.held.reset();
  }
  return moved;
}

// libplacebo: each ring frame rendered into a free buffer, its slot returned at once.
bool pump_frames(Flow& f) {
  bool moved = false;
  while (f.frames != nullptr && !f.waiting.empty() && f.frames->has_room()) {
    const RingFrame frame = f.waiting.front();
    f.waiting.pop_front();
    FrameExport::Converted done = f.frames->convert(frame, follow_shape(f, frame));
    static_cast<void>(f.pipeline.stages().slot_free(done.freed));
    if (done.failure) {
      f.failure = std::move(done.failure);
      break;
    }
    f.last_pts = frame.pts_us;
    ++f.converted;
    moved = true;
  }
  return moved;
}

// --- Progress ---

struct ProgressText {
  ExportSize size;
  media::Rational rate;
  std::string chain;
  std::filesystem::path output;
  std::int64_t duration_us = 0;
  std::int64_t started_us = 0;
};

void draw_progress(Player& p, const Flow& f, const ProgressText& text, bool armed, bool details,
                   std::int64_t now) {
  const double elapsed = static_cast<double>(now - text.started_us) / 1e6;
  const float fraction =
      text.duration_us > 0
          ? std::clamp(static_cast<float>(f.last_pts) / static_cast<float>(text.duration_us), 0.0F, 1.0F)
          : 0.0F;
  const std::string left =
      fraction > 0.01F ? seconds_text(elapsed * (1.0 - fraction) / fraction) : std::string("…");
  const PrepareView view{
      .label = armed ? i18n::ui_tr("Press Esc again to cancel the export and delete the file")
                     : i18n::ui_tr("Exporting · Esc to cancel"),
      .fraction = text.duration_us > 0 ? std::optional(fraction) : std::nullopt,
      .steps = held_drop_text(p.drop_check),
      .details = {i18n::tr_format("{} frames · {:.1f} fps · elapsed {} · left ~{}", f.converted,
                                  elapsed > 0.0 ? static_cast<double>(f.converted) / elapsed : 0.0,
                                  seconds_text(elapsed), left),
                  i18n::tr_format("{}x{} at {} fps · {}", text.size.width, text.size.height,
                                  export_rate_text(text.rate), f.writer.encoder()),
                  text.chain,
                  i18n::tr_format("{} · {:.0f} MB", core::to_utf8(text.output),
                                  static_cast<double>(f.writer.progress().bytes) / 1e6)},
      .show_details = details};
  if (auto shown = p.screen.show(ShowRequest{.ui = p.ui.preparation(now, view)}); !shown)
    log_channel("app")->warn("export: {}", shown.error().detail);
}

// --- Waits with the window alive ---

// Shows view until done: Escape twice or closing the window end the wait.
std::optional<ExportEnd> wait_alive(Player& p, const std::function<bool()>& done,
                                    const std::function<PrepareView(bool armed)>& view, bool& details,
                                    std::optional<std::int64_t>& armed_at) {
  const ExportEventHooks hooks = event_hooks(p);
  std::int64_t shown_at = 0;
  bool was_armed = armed_at.has_value();
  while (!done()) {
    const std::int64_t now = host_now_us();
    if (auto end = poll_export_events(hooks, now, details, armed_at)) return end;
    if (was_armed != armed_at.has_value()) shown_at = 0;
    was_armed = armed_at.has_value();
    if (now - shown_at >= kProgressEveryUs) {
      shown_at = now;
      PrepareView shown_view = view(was_armed);
      shown_view.show_details = details;
      shown_view.steps = held_drop_text(p.drop_check);
      if (auto shown = p.screen.show(ShowRequest{.ui = p.ui.preparation(now, shown_view)}); !shown)
        log_channel("app")->warn("export: {}", shown.error().detail);
    }
    SDL_Delay(10);
  }
  return std::nullopt;
}

// The end of the writing (encoder flush, rest of the tracks, MP4 index moved to the head: seconds on a slow
// disk): abandoned, the partial file is deleted.
std::optional<ExportEnd> wait_finish(Player& p, exporter::ExportWriter& writer, bool& details,
                                     std::optional<std::int64_t>& armed_at) {
  writer.begin_finish();
  return wait_alive(
      p, [&writer] { return writer.done(); },
      [&writer](bool armed) {
        return PrepareView{
            .label = armed ? i18n::ui_tr("Press Esc again to cancel the export and delete the file")
                           : i18n::ui_tr("Finishing the export"),
            .details = {i18n::tr_format("{:.0f} MB", static_cast<double>(writer.progress().bytes) / 1e6)}};
      },
      details, armed_at);
}

// The outcome of an export the user left.
ExportOutcome left_early(ExportEnd end) {
  if (end == ExportEnd::Quit) return {.end = end};
  return {.end = end, .notice = i18n::ui_tr("Export cancelled")};
}

// The rest of the shot pre-analysis (open_whole_shots), before the first frame: an export ahead of it would
// not know the shots it reads, and the file would depend on the speed of both. Nothing to wait for a video
// already in the cache.
std::optional<ExportEnd> wait_shots(Player& p, ShotWork& shots, bool& details) {
  std::optional<std::int64_t> armed_at;
  const std::int64_t from = host_now_us();
  auto left = wait_alive(
      p, [&shots] { return shots_settled(shots); },
      [&shots](bool armed) {
        return PrepareView{.label = armed ? i18n::ui_tr("Press Esc again to cancel the export")
                                          : i18n::ui_tr("Analyzing the shots · Esc to cancel"),
                           .fraction = shots_share(shots)};
      },
      details, armed_at);
  if (!left)
    log_channel("app")->info("export: shots known, their analysis awaited {:.1f} s",
                             static_cast<double>(host_now_us() - from) / 1e6);
  return left;
}

// --- The chain asked for and the source, against what they gave ---

// interpolated: the source's rate allows an interpolation.
PreparedStages prepared_stages(const PlaySettings& settings, const ChainEngines& c, bool interpolated) {
  return PreparedStages{.temporal_fix_wanted = settings.temporal_fix != TemporalFix::Off,
                        .temporal_fix = c.temporal_fix != nullptr,
                        .gmfss_wanted = interpolated && gmfss_wanted(settings) == GmfssUse::Only,
                        .gmfss = c.gmfss_use == GmfssUse::Only,
                        .drba_wanted = interpolated && settings.motion_engine == MotionEngine::DistilDrba,
                        .drba = c.use_drba(),
                        .notes = c.stage_notes};
}

i18n::Translated cut_short_notice(const Flow& flow, const SessionConfig& source) {
  if (!flow.ended) return {};
  i18n::Translated cut = export_cut_short(*flow.ended, source.duration_us, source.played_duration_us);
  if (!cut.empty()) log_channel("app")->warn("export: a shorter file than announced{}", cut.str());
  return cut;
}

// --- The settings the gpu thread reads ---

// shots: the video's, null without a pre-analysis; RIFE's own measurement then decides the cuts alone.
std::shared_ptr<LiveSettings> export_live(const PlaySettings& settings, Factor factor,
                                          std::shared_ptr<const std::vector<media::Shot>> shots,
                                          bool shot_plan) {
  auto live = std::make_shared<LiveSettings>();
  live->set_rife_factor(factor);
  set_live_picture(*live, settings);
  if (shots) give_shots(*live, std::move(shots), shot_plan);
  return live;
}

// --- Closing ---

// What an export keeps open, from what closes last to what closes first.
struct OpenExport {
  std::optional<ChainEngines>& engines;
  std::shared_ptr<ExportSink>& sink;
  std::unique_ptr<FrameExport>& frames;
  std::unique_ptr<exporter::ExportWriter>& writer;  // returns its frames to the conversion buffers
  std::unique_ptr<Pipeline>& pipeline;
};

struct ClosedExport {
  bool placed = false;  // stopped too late: the file had already taken its place
  exporter::WriterProgress written;
  std::string left_out;  // the source's tracks the container does not carry
};

// The threads joined, the engines destroyed, on the window's thread: guarded like the end of playback, since
// the writing and the reading both wait for a source that may no longer answer. A forced exit leaves the
// partial file, which a later export removes (partial_file.h).
ClosedExport close_export(Player& p, Flow& flow, const OpenExport& open, std::optional<ExportEnd> interrupted,
                          std::optional<CloseWatch>& guard) {
  p.quit = interrupted == ExportEnd::Quit;
  const auto [after, reopen] = export_closing(p.quit, p.drop_check.held_video());
  guard_teardown(guard, p, after, reopen);
  if (interrupted) {
    log_channel("app")->info(
        "export: stopping; the partial file is deleted at the end, a forced exit would leave it");
    mask_before_teardown(p, after);
  }
  ClosedExport closed;
  // Cancelled or quit while the end was written: abandoned there, unless the file had already taken its
  // place, which is then reported as it is.
  if (interrupted) closed.placed = open.writer->abandon();
  guard_teardown(guard, p, after, reopen);  // the writing did stop: what follows has its own minute
  closed.written = open.writer->progress();
  for (const std::string& track : open.writer->left_out())
    closed.left_out += closed.left_out.empty() ? track : ", " + track;
  // Shutdown order: the slots returned, the threads stopped, the writing (abandoned if it is not finished:
  // the partial file is deleted), the conversion, then the engines before their backend.
  for (const RingFrame& frame : flow.waiting)
    static_cast<void>(
        open.pipeline->stages().slot_free(open.sink ? release_of(frame) : p.screen.retire(frame)));
  flow.waiting.clear();
  flow.held.reset();
  if (open.sink && flow.failure && flow.failure->code == RefusalCode::DeviceLost) open.sink->lose_writes();
  open.pipeline->stages().quit();
  open.pipeline.reset();
  open.writer.reset();
  open.frames.reset();
  open.sink.reset();  // waits for the YUV writes in flight: the backend is still alive
  open.engines.reset();
  return closed;
}

// --- Export ---

// One attempt. misplaced: set when the CUDA sink met a frame it cannot place; given set, no sink.
// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
ExportOutcome run_export(Player& p, const ExportJob& job, bool& misplaced) {
  const auto log = log_channel("app");
  const auto stopped = [&](const Refusal& refusal) {
    log->warn("export: {} {}", name(refusal.code), refusal.detail);
    if (refusal.key == kWindowClosedKey) return ExportOutcome{.end = ExportEnd::Quit};
    if (refusal.key == exporter::kKeptFileKey) {
      return ExportOutcome{
          .end = ExportEnd::Failed,
          .notice = i18n::ui_tr_format(
              "Export finished, but the existing file could not be replaced: the export is saved as {}",
              refusal.detail)};
    }
    return ExportOutcome{.end = ExportEnd::Failed,
                         .notice = i18n::ui_tr_format("Export stopped: {}", visible_error(refusal))};
  };
  const media::TrackInfo& video = p.video;
  const ExportSize source_size{video.width, video.height};
  // Before the engines, the encoder or any file creation, even for an even output or one without SPAN.
  if (const auto problem = export_source_problem(source_size)) return stopped(*problem);
  // The chain is replayed whole or not at all (export_checks.h): its notice says what is missing.
  const auto incomplete = [&](i18n::Translated notice) {
    log->warn("export: {}", notice.str());
    return ExportOutcome{.end = ExportEnd::Failed, .notice = std::move(notice)};
  };
  // An ordered edition plays its parts in their order (edition_plan.h); the export reads the file straight
  // through, which would give another film.
  if (p.ordered_edition)
    return incomplete(
        i18n::ui_tr("Export stopped: this file plays an ordered edition, which the export does not follow"));
  // Anime4K asked for on an HDR source: left out, as in playback, and the final notice says so.
  const bool anime4k_set_aside =
      anime4k_off_for_hdr(job.chain, hdr_source(video)) && span_runs(job.chain, video.height);
  const PlaySettings wanted = fit_upscaling(job.chain, hdr_source(video));
  const NamedOutput planned{
      .size = export_size(chain_output(wanted, video.width, video.height), source_size, job.height),
      .rate = export_rate(video.frame_rate, export_factor(job.chain, fps_of(video.frame_rate)))};
  // The destination folder before preparing the engines, which takes time: a late refusal would waste it.
  if (auto output = checked_output(job, p.options.file, video.duration_us, planned, planned); !output)
    return stopped(output.error());
  std::vector<std::string> unavailable;
  const PlaySettings settings = within_engines(export_chain(wanted), p.engines, unavailable);
  if (auto gap = export_chain_gap(PreparedStages{.left_out = unavailable}))
    return incomplete(std::move(*gap));
  if (const auto problem = export_size_problem(
          export_size(chain_output(settings, video.width, video.height), source_size, job.height)))
    return stopped(*problem);
  const WorkSize work = chain_work_size(settings, video.width, video.height);
  if (settings.temporal_fix != TemporalFix::Off &&
      !temporal_fix_fits(work.width, work.height, !settings.temporal_fix_full))
    return stopped(Refusal{.code = RefusalCode::ShapeInvalid,
                           .detail = std::format("export: stabilization requested but work size {}x{} "
                                                 "incompatible, no implicit fallback",
                                                 work.width, work.height),
                           .key = std::string(kTemporalFixSizeKey)});
  // The ring's RGB keeps the source's transfer and primaries. libplacebo needs them for rendering and
  // resizing, even when the grade is off (an HDR source, for instance).
  const ColorInfo source_color = color_of_source(p.options.file, video);
  // The interpolation takes its cuts from the shots, the grade its series, as in playback: their analysis
  // goes on while the engines open.
  const Factor allowed = export_factor(job.chain, fps_of(video.frame_rate));
  ShotWork* const analysis =
      export_reads_shots(job, source_color, allowed, p.options.shot_plan) ? p.shots : nullptr;
  if (analysis != nullptr) open_whole_shots(*analysis, p.options.file, video);
  std::optional<CloseWatch> teardown;                   // set at the end, over the destructors too
  const RingRelease ring_release(p.screen);             // after the export's backend
  auto prepared = prepare_chain(p, settings, nullptr);  // the export replays the requested chain, or nothing
  if (!prepared) return stopped(prepared.error());
  if (!*prepared) return {.end = ExportEnd::Quit};
  ChainEngines& c = **prepared;
  if (auto gap = export_chain_gap(prepared_stages(settings, c, allowed.num > allowed.den)))
    return incomplete(std::move(*gap));
  const i18n::Translated fallbacks = export_fallbacks(c.stage_notes);
  const ExportSize chain_size{.width = c.work.width * c.factor, .height = c.work.height * c.factor};
  const ExportSize size = export_size(shaded_output(c), source_size, job.height);
  if (const auto problem = export_size_problem(size)) return stopped(*problem);
  const Factor factor = c.interpolates() ? factor_of(settings) : Factor{};
  media::Rational rate = export_rate(video.frame_rate, factor);
  // Unknown frame rate: 23.976 only guides the rate control; the frames keep their own instants, without
  // repeats inserted for a grid the source may not have (variable rate, long held frames).
  const bool rate_known = rate.num > 0;
  if (!rate_known) rate = export_rate({.num = 24'000, .den = 1'001}, factor);
  bool details = true;
  std::shared_ptr<const std::vector<media::Shot>> shots;
  if (analysis != nullptr) {
    if (const auto left = wait_shots(p, *analysis, details)) return left_early(*left);
    shots = known_shots(*analysis, p.options.file);
  }
  p.screen.set_source_color(source_color);
  ExportGraded graded =
      graded_export(job, source_color, shots ? series_apl_of(*shots) : 0.0, paths::luts(p.paths));
  // A grade that would not open (hooks, look LUT) is known before the writer tags the file for it.
  if (auto problem = FrameExport::grade_problem(
          p.screen, FrameExportSetup{.grade = graded.params, .looks = graded.looks}))
    graded = ExportGraded{.refused = std::move(problem)};
  if (graded.refused)
    log->warn("export: grade refused ({}), the file is exported without it", graded.refused->detail);
  // The ring, the conversion and the write queue: two pairs in flight if the lanes allow it.
  const ExportDepth depth = export_depth(c.one_lane ? 1 : c.backend->capabilities().lanes);
  show_loading(p.screen, p.ui, i18n::ui_tr("Opening the export"));
  // Again after the engines, which can take minutes. The writer then opens on two disks that answer, and on
  // the thread that closes it: FFmpeg's Media Foundation encoder opens COM on one and closes it on the other.
  const auto destination = checked_output(job, p.options.file, video.duration_us, planned, {size, rate});
  if (!destination) return stopped(destination.error());
  const std::filesystem::path& out_path = *destination;
  const PipelineConfig reading = export_pipeline(p, c);
  auto read = read_source(reading);
  if (!read) return stopped(read.error());

  // Declaration order = reverse destruction order: the writer, which returns its frames to the conversion
  // buffers, goes before it; the engines (prepared) go last.
  std::unique_ptr<FrameExport> frames;
  auto writer = exporter::ExportWriter::open(exporter::WriterConfig{
      .source = p.options.file,
      .source_video = video.index,
      .copies = job.copies,
      .output = out_path,
      .width = size.width,
      .height = size.height,
      .fps_num = rate.num,
      .fps_den = rate.den,
      // Without a grade, the colour the render read (track_color): an HDR10 that has no matrix
      // stays in BT.2020, as on screen: the writer does not look at the source's own tags.
      .color = export_color(graded.look).value_or(source_color),
      .codec = job.codec,
      .quality = job.quality,
      .vendor = exporter::vendor_of(p.screen.device_facts().pci_vendor),
      .cuda_ordinal = export_cuda_ordinal(p.screen.device()),
      .vulkan_device = p.screen.vulkan_device(),
      .queue_depth = depth.queue,
      .caller_frames = depth.buffers,
      .constant_rate = job.constant_rate && rate_known});
  if (!writer) return stopped(writer.error());
  auto sink = try_export_sink(**writer, c.backend->capabilities().yuv_targets, size, chain_size, depth,
                              render_passes(settings, c, graded, video, misplaced));
  if (!sink) {
    auto opened = FrameExport::open(
        p.screen, frame_setup(**writer, size, depth, graded, settings, p.options.export_vulkan_frames));
    if (!opened) return stopped(opened.error());
    frames = std::move(*opened);
  }

  const auto live = export_live(settings, factor, shots, p.options.shot_plan);
  auto pipeline = Pipeline::open(
      reading,
      [&](VideoStageInit stage) -> std::expected<std::unique_ptr<VideoStage>, Refusal> {
        const int width = stage.track->decoded_width();
        const int height = stage.track->decoded_height();
        const WorkSize sized = chain_work_size(settings, width, height);
        const ExportSize output{.width = sized.width * c.factor, .height = sized.height * c.factor};
        std::vector<RingSlotDesc> slots;
        if (sink) {
          if (output != size) {
            return std::unexpected(Refusal{RefusalCode::ShapeInvalid,
                                           std::format("export: output {}x{} instead of {}x{}", output.width,
                                                       output.height, size.width, size.height)});
          }
          slots = sink->slots();
        } else {
          auto ring =
              p.screen.create_ring(output.width, output.height, depth.ring_slots, c.backend_name == "cuda");
          if (!ring) return std::unexpected(std::move(ring.error()));
          slots = std::move(*ring);
        }
        // Without a clock: no pair skipped for lateness, each intermediate frame is made.
        UpscaleSetup setup = c.upscale(settings, live, nullptr, width, height, std::move(slots));
        setup.yuv_slots = sink;
        return UpscaleStage::start(std::move(stage), std::move(setup));
      },
      std::move(*read));
  if (!pipeline) return stopped(pipeline.error());
  const SessionConfig source = (*pipeline)->session_config();

  const ProgressText progress{
      .size = size,
      .rate = rate,
      .chain = std::format("{}{}{}", c.motion_label(settings), graded.label(), c.span_label(settings)),
      .output = out_path,
      .duration_us = source.duration_us,
      .started_us = host_now_us()};
  log->info("export: {} → {}; {}x{} at {} fps · {}; {}", core::to_utf8(p.options.file.filename()),
            core::to_utf8(out_path.filename()), size.width, size.height, export_rate_text(rate),
            (*writer)->encoder(), progress.chain);
  log->info("export: profile {}: {} slots, {} conversion buffers, write queue of {}",
            depth.throughput ? "throughput" : "memory", depth.ring_slots, depth.buffers, depth.queue);

  Flow flow{.pipeline = **pipeline, .writer = **writer, .frames = frames.get(), .sink = sink.get()};
  flow.shape = PixelShape(source.video_sar, source.stream_sar);
  const ExportEventHooks hooks = event_hooks(p);
  std::optional<ExportEnd> interrupted;
  std::optional<std::int64_t> cancel_armed_at;
  std::int64_t shown_at = 0;
  while (true) {
    const bool was_armed = cancel_armed_at.has_value();
    interrupted = poll_export_events(hooks, host_now_us(), details, cancel_armed_at);
    if (was_armed != cancel_armed_at.has_value()) shown_at = 0;  // the label changes at once
    if (interrupted) break;
    if (auto refused = (*writer)->failure()) {
      flow.failure = std::move(*refused);
      break;
    }
    bool moved = deliver_converted(flow);
    if (flow.failure) break;
    // Read before emptying the mailbox: the gpu thread posts its RingFrames before reporting itself idle.
    const bool drained = flow.ended && (*pipeline)->video_idle();
    take_messages(flow);
    if (flow.failure) break;
    moved = pump_sink(flow) || moved;
    if (flow.failure) break;
    moved = pump_frames(flow) || moved;
    if (flow.failure) break;
    if (drained && flow.idle()) break;
    const std::int64_t now = host_now_us();
    if (now - shown_at >= kProgressEveryUs) {
      shown_at = now;
      draw_progress(p, flow, progress, cancel_armed_at.has_value(), details, now);
    }
    if (!moved) SDL_Delay(1);
  }

  std::string truncated;  // the source could not be read to the end for the copied tracks
  if (!interrupted && !flow.failure) {
    interrupted = wait_finish(p, **writer, details, cancel_armed_at);
    if (!interrupted) {
      if (auto finished = (*writer)->finish(); !finished)
        flow.failure = std::move(finished.error());
      else
        truncated = (*writer)->warning();
    }
  }
  const double elapsed = static_cast<double>(host_now_us() - progress.started_us) / 1e6;
  const auto [placed_anyway, written, left_out] = close_export(
      p, flow,
      {.engines = *prepared, .sink = sink, .frames = frames, .writer = *writer, .pipeline = *pipeline},
      interrupted, teardown);

  if (interrupted == ExportEnd::Quit) return left_early(*interrupted);
  if (interrupted == ExportEnd::Cancelled && placed_anyway) {
    log->info("export cancelled too late: the file was already complete");
    interrupted.reset();
  }
  if (interrupted == ExportEnd::Cancelled) {
    log->info("export cancelled after {} frames", flow.converted);
    return left_early(*interrupted);
  }
  misplaced = flow.misplaced;
  if (flow.failure) return stopped(*flow.failure);
  log->info("export done: {} frames, {} bytes, {:.1f} s", written.frames, written.bytes, elapsed);
  i18n::Translated notice =
      i18n::ui_tr_format("Export done: {} ({} frames, {:.0f} MB, {})", core::to_utf8(out_path.filename()),
                         written.frames, static_cast<double>(written.bytes) / 1e6, seconds_text(elapsed));
  notice = notice + cut_short_notice(flow, source);
  if (graded.refused)
    notice = notice + i18n::ui_tr_format(" — without the anime grade ({})", visible_error(*graded.refused));
  if (anime4k_set_aside)
    notice = notice + i18n::ui_tr(" — without Anime4K, which only applies to SDR sources");
  notice = notice + fallbacks;
  if (!truncated.empty())
    notice =
        notice +
        i18n::ui_tr_format(
            " — warning: audio and subtitles stop early, the source could not be read again ({})", truncated);
  if (!left_out.empty()) notice = notice + i18n::ui_tr_format(" — not copied: {}", left_out);
  return {.end = ExportEnd::Done, .notice = std::move(notice)};
}

}  // namespace

ExportOutcome run_export(Player& p, const ExportJob& job) {
  bool misplaced = false;
  ExportOutcome outcome = run_export(p, job, misplaced);
  if (!misplaced) return outcome;
  // The part already written came from the sink: a file begun again whole has a single conversion.
  log_channel("app")->info("export: started again through libplacebo, which places the frames");
  return run_export(p, job, misplaced);
}

}  // namespace kirari::app::play
