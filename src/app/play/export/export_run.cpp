// Export through the playback chain; the contract is in export_run.h.
#include "app/play/export/export_run.h"

#include <algorithm>
#include <array>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_keycode.h>
#include <SDL3/SDL_messagebox.h>
#include <SDL3/SDL_timer.h>

#include "app/play/engines/temporal_fix_model.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/visible_error.h"

extern "C" {
#include <libavutil/frame.h>
}

#include "app/play/export/export_depth.h"
#include "app/play/export/export_job.h"
#include "app/play/export/export_sink.h"
#include "app/play/export/placebo_export.h"
#include "app/play/live/chain.h"
#include "app/play/live/chain_setup.h"
#include "app/play/player/pipeline.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/first_run.h"
#include "chain/run/live_settings.h"
#include "chain/run/upscale_stage.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/overloaded.h"
#include "core/utf8_path.h"
#include "export/export_writer.h"
#include "media/track.h"
#include "render/grade_params.h"

namespace kirari::app::play {
namespace {

// The progress is redrawn 4 times per second: presentation (FIFO) does not slow the export down.
constexpr std::int64_t kProgressEveryUs = 250'000;
// A YUV write never signalled after this time: the CUDA context is lost (the signal will not come any more),
// the export stops instead of waiting forever. Last resort: the gpu stage sees a lost context in 0.2 to 0.3 s
// (KernelOps::health), this delay covers what it would not see.
constexpr std::int64_t kYuvSignalTimeoutUs = 2'000'000;

using core::Overloaded;

std::string seconds_text(double seconds) {
  return format_clock(static_cast<std::int64_t>(seconds * 1e6), 0);
}

// --- Window events ---

// A cancellation asks for confirmation: an export may last hours, and cancelling it deletes the file. Escape
// or q a first time arms the cancellation, a second within 5 s does it.
constexpr std::int64_t kCancelConfirmUs = 5'000'000;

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
  return SDL_ShowMessageBox(&data, &chosen) && chosen == 1;
}

// A key or the window during the export: cancel, quit, full screen, details (Tab). armed_at: instant of the
// first cancellation request, awaiting its confirmation.
std::optional<ExportEnd> poll_export_events(PlaceboScreen& screen, bool& details,
                                            std::optional<std::int64_t>& armed_at) {
  std::optional<ExportEnd> end;
  const std::int64_t now = host_now_us();
  if (armed_at && now - *armed_at > kCancelConfirmUs) armed_at.reset();
  SDL_Event event;
  while (SDL_PollEvent(&event)) {
    if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
      if (confirm_quit(screen)) end = ExportEnd::Quit;
    } else if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
      if (event.key.key == SDLK_ESCAPE || event.key.key == SDLK_Q) {
        if (!armed_at) {
          armed_at = now;
        } else if (!end) {
          end = ExportEnd::Cancelled;
        }
      } else if (event.key.key == SDLK_TAB) {
        details = !details;
      } else if (event.key.key == SDLK_F) {
        screen.set_fullscreen(!screen.fullscreen());
      }
    }
  }
  return end;
}

// --- Destination ---

// The destination before preparing the engines: it can be written, there is room left (at least 512 MiB, and
// the source's size preferably), and a FAT32 (4 GiB per file) is flagged.
std::optional<Refusal> destination_problem(const std::filesystem::path& output,
                                           const std::filesystem::path& source) {
  std::error_code error;
  if (output.empty() || std::filesystem::equivalent(output, source, error))
    return Refusal{RefusalCode::FileUnwritable, "le fichier exporté remplacerait la source"};
  const auto parent = output.parent_path();
  if (!parent.empty() && !std::filesystem::is_directory(parent, error))
    return Refusal{RefusalCode::FileUnwritable,
                   std::format("dossier introuvable : {}", core::to_utf8(parent))};
  const std::filesystem::path dir = parent.empty() ? "." : parent;
  const std::filesystem::path probe = dir / ".kirari-write-probe";
  {
    std::ofstream file(probe, std::ios::binary);
    if (!(file << 'x'))
      return Refusal{RefusalCode::FileUnwritable, std::format("écriture refusée : {}", core::to_utf8(dir))};
  }
  std::filesystem::remove(probe, error);
  // Two error codes: a source without a size (a stream) must not skip the room check.
  std::error_code space_error;
  std::error_code size_error;
  const auto space = std::filesystem::space(dir, space_error);
  const std::uintmax_t source_bytes = std::filesystem::file_size(source, size_error);
  constexpr std::uintmax_t kMinFree = 512ULL << 20;
  if (!space_error && space.available < kMinFree)
    return Refusal{RefusalCode::FileUnwritable,
                   std::format("{} Mio libres dans {}", space.available >> 20, core::to_utf8(dir))};
  if (!space_error && !size_error && space.available < source_bytes)
    log_channel("app")->warn("export : {} Mio libres, la source en fait {}", space.available >> 20,
                             source_bytes >> 20);
  if (on_fat32(dir))
    log_channel("app")->warn("export : FAT32, un fichier s'arrête à 4 Gio ({})", core::to_utf8(dir));
  return std::nullopt;
}

// --- Output, grade and sink ---

// The chain's output before the encoded size: the ring (the work image, doubled by SPAN), or twice that when
// Anime4K enlarges it at render time (FrameExport). The ring then keeps the work image: the CUDA sink, which
// writes the ring as is into the encoder, refuses itself (other size, sink_blocker).
ExportSize shaded_output(const ChainEngines& c) {
  const int factor = c.anime4k ? 2 : c.factor;
  return {.width = c.work.width * factor, .height = c.work.height * factor};
}

// The export's anime HDR grade (export_grade): its parameters for the target, and the look's LUT stack in
// HDR10. At peak kExportPeakNits, without true black (the file's screen is not known); in SDR, BT.1886's
// exponent, as on an SDR screen.
struct ExportGraded {
  ExportGrade look = ExportGrade::None;
  std::optional<render::GradeParams> params;
  std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> looks{};
  std::string_view label() const { return look == ExportGrade::Hdr10 ? "HDR · " : ""; }
};

ExportGraded graded_export(const Player& p, const ExportJob& job, const ColorInfo& source) {
  const bool source_hdr = source.transfer == Transfer::Pq || source.transfer == Transfer::Hlg;
  ExportGraded out{.look = export_grade(job.chain, source_hdr, job.codec, job.range)};
  if (out.look == ExportGrade::None) return out;
  PlaySettings s = job.chain;
  s.hdr_native = out.look == ExportGrade::Hdr10;
  s.true_hdr_peak = 0;
  const render::GradeChoice choice = grade_of(s, kExportPeakNits, std::nullopt, std::nullopt, source_hdr);
  if (out.look == ExportGrade::Hdr10) {
    out.params = choice.pq;
  } else if (choice.sdr_anime) {
    out.params = *choice.sdr_anime;
    out.params->sdr_gamma = 2.4;
  }
  if (!out.params) {
    log_channel("app")->warn("export : grade refusé, image de la chaîne telle quelle");
    return ExportGraded{};
  }
  if (out.look == ExportGrade::Hdr10)
    out.looks = load_looks(s, paths::luts(p.paths)).luts;  // SDR turns it off
  return out;
}

// The conversion by libplacebo to the open encoder, with the export's grade. Reading the file for the export,
// without sound or subtitles. AV1 grain is removed at decode time when libplacebo renders the export (without
// a sink): it puts it back like the screen does (FrameExportSetup::grain_percent). Direct writing by the gpu
// stage (export_sink.h) has no libplacebo: it only writes a source without grain to put back (AV1 with the
// Grain setting at 0, or another codec), where the decoder removes nothing.
PipelineConfig export_pipeline(const Player& p, const ChainEngines& c, bool sink) {
  media::DecoderOptions decoder =
      decoder_options(c.backend_name, p.screen.device(), p.screen.shared_devices(), c.held_extras());
  decoder.grain_split = !sink;
  return {.file = p.options.file, .decoder = std::move(decoder), .audio = false, .subtitles = false};
}

FrameExportSetup frame_setup(exporter::ExportWriter& writer, ExportSize size, const ExportDepth& depth,
                             const ExportGraded& graded, int grain) {
  return FrameExportSetup{.width = size.width,
                          .height = size.height,
                          .layout = writer.layout(),
                          .color = writer.color(),
                          .cuda_frames = writer.cuda_frames(),
                          .buffers = depth.buffers,
                          .grade = graded.params,
                          .grade_pq = graded.look == ExportGrade::Hdr10,
                          .looks = graded.looks,
                          .grain_percent = grain};
}

// An AV1 source whose grain must come back (Grain setting above 0) goes through libplacebo, which puts it
// back.
bool av1_grain_to_restore(const media::TrackInfo& video, int grain) {
  return video.codec == "av1" && grain > 0;
}

// Under CUDA with NVENC at the chain's size, the gpu stage writes the encoder's frames itself
// (export_sink.h); otherwise the ring, rendered by libplacebo (placebo_export.h).
std::shared_ptr<ExportSink> try_export_sink(exporter::ExportWriter& writer, bool yuv_targets, ExportSize size,
                                            ExportSize chain_size, const ExportDepth& depth,
                                            const ExportGraded& graded, bool av1_grain) {
  const auto log = log_channel("app");
  if (const auto blocker =
          sink_blocker(yuv_targets, writer.cuda_frames() != nullptr, writer.layout(), writer.color().matrix,
                       size, chain_size, graded.params.has_value(), av1_grain)) {
    if (yuv_targets) log->info("export : rendu par libplacebo, {}", *blocker);
  } else if (auto made = ExportSink::open(sink_setup(pool_frames(writer.cuda_frames()), size, writer.layout(),
                                                     writer.color(), depth.ring_slots))) {
    log->info("export : images écrites en YUV dans celles de l'encodeur, sans ring ni libplacebo");
    return std::move(*made);
  } else {
    log->warn("export : puits CUDA refusé ({}), rendu par libplacebo", made.error().detail);
  }
  return {};
}

}  // namespace

// --- Export ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
ExportOutcome run_export(Player& p, const ExportJob& job) {
  const auto log = log_channel("app");
  const auto stopped = [&](const Refusal& refusal) {
    log->warn("export : {} {}", name(refusal.code), refusal.detail);
    return ExportOutcome{.end = ExportEnd::Failed,
                         .notice = i18n::ui_tr_format("Export stopped: {}", visible_error(refusal))};
  };
  const media::TrackInfo& video = p.video;
  const ExportSize source_size{video.width, video.height};
  // Before the engines, the encoder or any file creation, even for an even output or one without SPAN.
  if (const auto problem = export_source_problem(source_size)) return stopped(*problem);
  // The destination folder before preparing the engines, which takes time: a late refusal would waste it.
  if (auto problem = destination_problem(job.output, p.options.file)) return stopped(*problem);
  std::vector<std::string> unavailable;
  const PlaySettings settings = within_engines(export_chain(job.chain), p.engines, unavailable);
  for (const std::string& line : unavailable) log->warn("{}", line);
  if (const auto problem = export_size_problem(
          export_size(chain_output(settings, video.width, video.height), source_size, job.height)))
    return stopped(*problem);
  const WorkSize work = chain_work_size(settings, video.width, video.height);
  if (settings.temporal_fix != TemporalFix::Off &&
      !temporal_fix_fits(work.width, work.height, !settings.temporal_fix_full))
    return stopped(Refusal{.code = RefusalCode::ShapeInvalid,
                           .detail = std::format("export : stabilisation demandée mais travail {}x{} "
                                                 "incompatible, pas de repli implicite",
                                                 work.width, work.height),
                           .key = std::string(kTemporalFixSizeKey)});
  const RingRelease ring_release(p.screen);             // after the export's backend
  auto prepared = prepare_chain(p, settings, nullptr);  // the export replays the requested chain, or nothing
  if (!prepared) return stopped(prepared.error());
  if (!*prepared) return {.end = ExportEnd::Quit};
  ChainEngines& c = **prepared;
  const ExportSize chain_size{.width = c.work.width * c.factor, .height = c.work.height * c.factor};
  const ExportSize size = export_size(shaded_output(c), source_size, job.height);
  if (const auto problem = export_size_problem(size)) return stopped(*problem);
  const Factor factor = c.interpolates() ? factor_of(settings) : Factor{};
  media::Rational rate = export_rate(video.frame_rate, factor);
  if (rate.num <= 0) rate = export_rate({.num = 24'000, .den = 1'001}, factor);  // unknown frame rate
  // The offered name follows what the engines really do (a missing engine: neither ×2 nor 4K).
  std::filesystem::path out_path = job.output;
  const ExportSize planned_size = export_size(chain_output(job.chain, video.width, video.height),
                                              {.width = video.width, .height = video.height}, job.height);
  const media::Rational planned_rate =
      export_rate(video.frame_rate, export_factor(job.chain, fps_of(video.frame_rate)));
  if (out_path == default_export_path(p.options.file, planned_size, planned_rate) &&
      (planned_size.width != size.width || planned_rate.num * rate.den != rate.num * planned_rate.den)) {
    out_path = default_export_path(p.options.file, size, rate);
    log->info("export : renommé {} (ce que les moteurs font)", core::to_utf8(out_path.filename()));
  }
  // The ring's RGB keeps the source's transfer and primaries. libplacebo needs them for rendering and
  // resizing, even when the grade is off (an HDR source, for instance).
  const ColorInfo source_color = media::track_color(video).value_or(ColorInfo{});
  p.screen.set_source_color(source_color);
  const ExportGraded graded = graded_export(p, job, source_color);
  // The ring, the conversion and the write queue: two pairs in flight if the lanes allow it.
  const ExportDepth depth = export_depth(c.one_lane ? 1 : c.backend->capabilities().lanes);
  show_loading(p.screen, p.ui, i18n::ui_tr("Opening the export"));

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
      // stays in BT.2020, instead of the muxer's BT.709 assumption (color_of).
      .color = export_color(graded.look).value_or(source_color),
      .codec = job.codec,
      .quality = job.quality,
      .vendor = exporter::vendor_of(p.screen.device_facts().pci_vendor),
      .cuda_ordinal = export_cuda_ordinal(p.screen.device()),
      .vulkan_device = p.screen.vulkan_device(),
      .queue_depth = depth.queue,
      .caller_frames = depth.buffers,
      .constant_rate = job.constant_rate});
  if (!writer) return stopped(writer.error());
  auto sink = try_export_sink(**writer, c.backend->capabilities().yuv_targets, size, chain_size, depth,
                              graded, av1_grain_to_restore(video, settings.grain));
  if (!sink) {
    auto opened = FrameExport::open(p.screen, frame_setup(**writer, size, depth, graded, settings.grain));
    if (!opened) return stopped(opened.error());
    frames = std::move(*opened);
  }

  auto live = std::make_shared<LiveSettings>();
  live->set_rife_factor(factor);
  live->set_reduction(reduction_of(settings.downscale));
  set_live_motion(*live, settings);
  const PipelineConfig config = export_pipeline(p, c, sink != nullptr);
  auto pipeline = Pipeline::open(
      config, [&](VideoStageInit stage) -> std::expected<std::unique_ptr<VideoStage>, Refusal> {
        const int width = stage.track->decoded_width();
        const int height = stage.track->decoded_height();
        const WorkSize sized = chain_work_size(settings, width, height);
        const ExportSize output{.width = sized.width * c.factor, .height = sized.height * c.factor};
        std::vector<RingSlotDesc> slots;
        if (sink) {
          if (output != size) {
            return std::unexpected(Refusal{RefusalCode::ShapeInvalid,
                                           std::format("export : sortie {}x{} au lieu de {}x{}", output.width,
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
      });
  if (!pipeline) return stopped(pipeline.error());

  const std::int64_t duration_us = (*pipeline)->session_config().duration_us;
  const std::string chain_text =
      std::format("{}{}{}", c.motion_label(settings), graded.label(), c.span_label());
  log->info("export : {} → {} ; {}x{} à {} i/s · {} ; {}", core::to_utf8(p.options.file.filename()),
            core::to_utf8(out_path.filename()), size.width, size.height, export_rate_text(rate),
            (*writer)->encoder(), chain_text);
  log->info("export : profil {} : {} slots, {} tampons de conversion, file d'écriture de {}",
            depth.throughput ? "débit" : "mémoire", depth.ring_slots, depth.buffers, depth.queue);

  std::deque<RingFrame> waiting;          // received from the gpu thread, not yet converted
  std::optional<exporter::Picture> held;  // sink: taken at the slot, refused by the full queue
  std::int64_t head_since = 0;            // sink: since when the first frame has been waiting for its signal
  bool ended = false;                     // StreamEnded vu
  std::optional<Refusal> failure;
  std::optional<ExportEnd> interrupted;
  std::int64_t converted = 0;
  std::int64_t last_pts = 0;
  bool details = true;
  std::optional<std::int64_t> cancel_armed_at;
  const std::int64_t started = host_now_us();
  std::int64_t shown_at = 0;
  const std::function<bool(exporter::Picture&&)> push = [&](exporter::Picture&& picture) {
    return (*writer)->try_push(std::move(picture));
  };
  while (true) {
    const bool was_armed = cancel_armed_at.has_value();
    interrupted = poll_export_events(p.screen, details, cancel_armed_at);
    if (was_armed != cancel_armed_at.has_value()) shown_at = 0;  // the label changes at once
    if (interrupted) break;
    if (auto refused = (*writer)->failure()) {
      failure = std::move(*refused);
      break;
    }
    bool moved = false;
    while (frames) {
      auto delivered = frames->deliver(push);
      if (!delivered) {
        failure = std::move(delivered.error());
        break;
      }
      if (!*delivered) break;
      moved = true;
    }
    if (failure) break;
    // Read before emptying the mailbox: the gpu thread posts its RingFrames before reporting itself idle.
    const bool drained = ended && (*pipeline)->video_idle();
    (*pipeline)->pump();
    while (auto message = try_take((*pipeline)->inbox())) {
      std::visit(Overloaded{[&](RingFrame& frame) { waiting.push_back(frame); }, [](subs::SubtitleFrame&) {},
                            [&](const StreamEnded&) { ended = true; },
                            [&](const StageRefusal& refusal) {
                              if (refusal.fatal || refusal.stage == "gpu") {
                                if (!failure) failure = refusal.refusal;
                              } else {
                                log->warn("export : {} : {}", refusal.stage, refusal.refusal.detail);
                              }
                            }},
                 *message);
    }
    if (failure) break;
    // Sink: each finished frame goes to writing in order, its slot leaves again with a new frame.
    while (sink) {
      if (!held) {
        if (waiting.empty()) break;
        if (!sink->ready(waiting.front())) {
          const std::int64_t now = host_now_us();
          if (head_since == 0) head_since = now;
          if (now - head_since >= kYuvSignalTimeoutUs)
            failure = Refusal{RefusalCode::EncodeFailed, "export : écriture YUV jamais signalée par le GPU"};
          break;
        }
        head_since = 0;
        const RingFrame frame = waiting.front();
        auto taken = sink->take(frame.slot);
        if (!taken) {
          failure = std::move(taken.error());
          break;
        }
        waiting.pop_front();
        static_cast<void>((*pipeline)->stages().slot_free(release_of(frame)));
        held = exporter::Picture{.pts_us = frame.pts_us, .frame = std::move(*taken)};
        last_pts = frame.pts_us;
        ++converted;
        moved = true;
      }
      if (!(*writer)->try_push(std::move(*held))) break;  // refused: the frame stays in held
      held.reset();
    }
    if (failure) break;
    while (frames && !waiting.empty() && frames->has_room()) {
      const RingFrame frame = waiting.front();
      waiting.pop_front();
      FrameExport::Converted done = frames->convert(frame);
      static_cast<void>((*pipeline)->stages().slot_free(done.freed));
      if (done.failure) {
        failure = std::move(done.failure);
        break;
      }
      last_pts = frame.pts_us;
      ++converted;
      moved = true;
    }
    if (failure) break;
    if (drained && waiting.empty() && (frames ? frames->idle() : !held)) break;

    const std::int64_t now = host_now_us();
    if (now - shown_at >= kProgressEveryUs) {
      shown_at = now;
      const double elapsed = static_cast<double>(now - started) / 1e6;
      const float fraction =
          duration_us > 0
              ? std::clamp(static_cast<float>(last_pts) / static_cast<float>(duration_us), 0.0F, 1.0F)
              : 0.0F;
      const std::string left =
          fraction > 0.01F ? seconds_text(elapsed * (1.0 - fraction) / fraction) : std::string("…");
      const PrepareView view{
          .label = cancel_armed_at ? i18n::ui_tr("Press Esc again to cancel the export and delete the file")
                                   : i18n::ui_tr("Exporting · Esc to cancel"),
          .fraction = duration_us > 0 ? std::optional(fraction) : std::nullopt,
          .details = {i18n::tr_format("{} frames · {:.1f} fps · elapsed {} · left ~{}", converted,
                                      elapsed > 0.0 ? static_cast<double>(converted) / elapsed : 0.0,
                                      seconds_text(elapsed), left),
                      i18n::tr_format("{}x{} at {} fps · {}", size.width, size.height, export_rate_text(rate),
                                      (*writer)->encoder()),
                      chain_text,
                      std::format("{} · {:.0f} Mo", core::to_utf8(out_path),
                                  static_cast<double>((*writer)->progress().bytes) / 1e6)},
          .show_details = details};
      if (auto shown = p.screen.show(ShowRequest{.ui = p.ui.preparation(now, view)}); !shown)
        log->warn("export : {}", shown.error().detail);
    }
    if (!moved) SDL_Delay(1);
  }

  std::string truncated;  // the source could not be read to the end for the copied tracks
  if (!interrupted && !failure) {
    show_loading(p.screen, p.ui, i18n::ui_tr("Finishing the export"));
    if (auto finished = (*writer)->finish(); !finished)
      failure = std::move(finished.error());
    else
      truncated = (*writer)->warning();
  }
  const double elapsed = static_cast<double>(host_now_us() - started) / 1e6;
  const exporter::WriterProgress written = (*writer)->progress();
  // Shutdown order: the slots returned, the threads stopped, the writing (abandoned if it is not finished:
  // the partial file is deleted), the conversion, then the engines before their backend.
  for (const RingFrame& frame : waiting)
    static_cast<void>((*pipeline)->stages().slot_free(sink ? release_of(frame) : p.screen.retire(frame)));
  waiting.clear();
  held.reset();
  (*pipeline)->stages().quit();
  pipeline->reset();
  writer->reset();
  frames.reset();
  sink.reset();  // waits for the YUV writes in flight: the backend is still alive
  prepared->reset();

  if (interrupted == ExportEnd::Quit) return {.end = ExportEnd::Quit};
  if (interrupted == ExportEnd::Cancelled) {
    log->info("export annulé après {} images", converted);
    return {.end = ExportEnd::Cancelled, .notice = i18n::ui_tr("Export cancelled")};
  }
  if (failure) return stopped(*failure);
  log->info("export terminé : {} images, {} octets, {:.1f} s", written.frames, written.bytes, elapsed);
  i18n::Translated notice =
      i18n::ui_tr_format("Export done: {} ({} frames, {:.0f} MB, {})", core::to_utf8(out_path.filename()),
                         written.frames, static_cast<double>(written.bytes) / 1e6, seconds_text(elapsed));
  if (!truncated.empty())
    notice =
        notice +
        i18n::ui_tr_format(
            " — warning: audio and subtitles stop early, the source could not be read again ({})", truncated);
  return {.end = ExportEnd::Done, .notice = std::move(notice)};
}

}  // namespace kirari::app::play
