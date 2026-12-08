// L'export par la chaîne de la lecture ; le contrat est dans export_run.h.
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
#include "export/export_writer.h"
#include "media/track.h"
#include "onnx/utf8.h"
#include "render/grade_params.h"

namespace kirari::app::play {
namespace {

// La progression est redessinée 4 fois par seconde : la présentation (FIFO) ne freine pas l'export.
constexpr std::int64_t kProgressEveryUs = 250'000;
// Une écriture YUV jamais signalée au bout de ce temps : le contexte CUDA est perdu (le signal ne viendra
// plus), l'export s'arrête au lieu d'attendre à jamais. Dernier recours (étape 11.5) : l'étage gpu voit un
// contexte perdu en 0,2 à 0,3 s (KernelOps::health), ce délai couvre ce qu'il ne verrait pas.
constexpr std::int64_t kYuvSignalTimeoutUs = 2'000'000;

template <class... F>
struct Overloaded : F... {
  using F::operator()...;
};

std::string rate_text(media::Rational rate) {
  return std::format("{:.3f}", static_cast<double>(rate.num) / static_cast<double>(rate.den));
}

std::string seconds_text(double seconds) {
  return format_clock(static_cast<std::int64_t>(seconds * 1e6), 0);
}

// --- Événements de la fenêtre ---

// Une annulation demande confirmation : un export peut durer des heures, et l'annuler efface le fichier.
// Échap ou q une première fois arme l'annulation, une seconde dans les 5 s la fait.
constexpr std::int64_t kCancelConfirmUs = 5'000'000;

// Fermer la fenêtre pendant l'export : une boîte demande s'il faut tout arrêter (vrai) ou continuer.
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

// Une touche ou la fenêtre pendant l'export : annuler, quitter, plein écran, détails (Tab).
// armed_at : instant de la première demande d'annulation, en attente de sa confirmation.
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

// P3.89 : la destination avant la préparation des moteurs : on y écrit, il y reste de la place (au moins
// 512 Mio, et la taille de la source de préférence), et un FAT32 (4 Gio par fichier) est signalé.
std::optional<Refusal> destination_problem(const std::filesystem::path& output,
                                           const std::filesystem::path& source) {
  std::error_code error;
  if (output.empty() || std::filesystem::equivalent(output, source, error))
    return Refusal{RefusalCode::FileUnwritable, "le fichier exporté remplacerait la source"};
  const auto parent = output.parent_path();
  if (!parent.empty() && !std::filesystem::is_directory(parent, error))
    return Refusal{RefusalCode::FileUnwritable,
                   std::format("dossier introuvable : {}", onnx::utf8_path(parent))};
  const std::filesystem::path dir = parent.empty() ? "." : parent;
  const std::filesystem::path probe = dir / ".kirari-write-probe";
  {
    std::ofstream file(probe, std::ios::binary);
    if (!(file << 'x'))
      return Refusal{RefusalCode::FileUnwritable, std::format("écriture refusée : {}", onnx::utf8_path(dir))};
  }
  std::filesystem::remove(probe, error);
  // Deux codes d'erreur : une source sans taille (flux) ne doit pas faire sauter le contrôle de la place.
  std::error_code space_error;
  std::error_code size_error;
  const auto space = std::filesystem::space(dir, space_error);
  const std::uintmax_t source_bytes = std::filesystem::file_size(source, size_error);
  constexpr std::uintmax_t kMinFree = 512ULL << 20;
  if (!space_error && space.available < kMinFree)
    return Refusal{RefusalCode::FileUnwritable,
                   std::format("{} Mio libres dans {}", space.available >> 20, onnx::utf8_path(dir))};
  if (!space_error && !size_error && space.available < source_bytes)
    log_channel("app")->warn("export : {} Mio libres, la source en fait {}", space.available >> 20,
                             source_bytes >> 20);
  if (on_fat32(dir))
    log_channel("app")->warn("export : FAT32, un fichier s'arrête à 4 Gio ({})", onnx::utf8_path(dir));
  return std::nullopt;
}

// --- Sortie, grade et puits ---

// La sortie de la chaîne avant la taille encodée : l'anneau (l'image de travail, doublée par SPAN), ou son
// double quand Anime4K l'agrandit au rendu (FrameExport). L'anneau garde alors l'image de travail : le puits
// CUDA, qui écrit l'anneau tel quel dans l'encodeur, se refuse de lui-même (taille autre, sink_blocker).
ExportSize shaded_output(const ChainEngines& c) {
  const int factor = c.anime4k ? 2 : c.factor;
  return {.width = c.work.width * factor, .height = c.work.height * factor};
}

// Le grade HDR anime de l'export (export_grade) : ses paramètres pour la cible, et la pile de LUT du look en
// HDR10. Au pic kExportPeakNits, sans vrai noir (l'écran du fichier n'est pas connu) ; en SDR, l'exposant de
// BT.1886, comme sur un écran SDR.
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
  // L'export reprend le réglage des lueurs du lecteur. La carte des effets est propre à la lecture.
  out.params->fx_glow = s.experimental.effect_glow ? 1.0 : 0.0;
  if (out.look == ExportGrade::Hdr10)
    out.looks = load_looks(s, paths::luts(p.paths)).luts;  // le SDR la coupe
  return out;
}

// La conversion par libplacebo vers l'encodeur ouvert, avec le grade de l'export.
// La lecture du fichier pour l'export, sans son ni sous-titres. Le grain AV1 est retiré au décodage quand
// libplacebo rend l'export (sans sink) : il le remet comme l'écran (FrameExportSetup::grain_percent).
// L'écriture directe par l'étage gpu (export_sink.h) n'a pas de libplacebo : elle n'écrit qu'une source sans
// grain à remettre (AV1 avec le réglage Grain à 0, ou un autre codec), où le décodeur ne retire rien.
PipelineConfig export_pipeline(const Player& p, const ChainEngines& c, bool sink) {
  media::DecoderOptions decoder =
      decoder_options(c.backend_name, p.screen.device(), p.screen.shared_devices(), c.held_extras());
  decoder.grain_split = !sink;
  return {.file = p.options.file, .decoder = std::move(decoder), .audio = false, .subtitles = false};
}

FrameExportSetup frame_setup(exporter::ExportWriter& writer, ExportSize size, const ExportDepth& depth,
                             const ExportGraded& graded, media::Rational rate, int grain) {
  return FrameExportSetup{.width = size.width,
                          .height = size.height,
                          .layout = writer.layout(),
                          .color = writer.color(),
                          .cuda_frames = writer.cuda_frames(),
                          .buffers = depth.buffers,
                          .grade = graded.params,
                          .grade_pq = graded.look == ExportGrade::Hdr10,
                          .looks = graded.looks,
                          .video_fps = static_cast<double>(rate.num) / static_cast<double>(rate.den),
                          .grain_percent = grain};
}

// Une source AV1 dont le grain doit revenir (réglage Grain au-dessus de 0) passe par libplacebo, qui le
// remet.
bool av1_grain_to_restore(const media::TrackInfo& video, int grain) {
  return video.codec == "av1" && grain > 0;
}

// Sous CUDA avec NVENC à la taille de la chaîne, l'étage gpu écrit les images de l'encodeur
// lui-même (export_sink.h) ; sinon le ring, rendu par libplacebo (placebo_export.h).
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
  // Avant les moteurs, l'encodeur ou toute création de fichier, même pour une sortie paire ou sans SPAN.
  if (const auto problem = export_source_problem(source_size)) return stopped(*problem);
  // Le dossier de destination avant la préparation des moteurs, qui dure : un refus tardif la perdrait.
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
  const RingRelease ring_release(p.screen);             // après le backend de l'export (A33-01)
  auto prepared = prepare_chain(p, settings, nullptr);  // l'export rejoue la chaîne demandée, ou rien
  if (!prepared) return stopped(prepared.error());
  if (!*prepared) return {.end = ExportEnd::Quit};
  ChainEngines& c = **prepared;
  const ExportSize chain_size{.width = c.work.width * c.factor, .height = c.work.height * c.factor};
  const ExportSize size = export_size(shaded_output(c), source_size, job.height);
  if (const auto problem = export_size_problem(size)) return stopped(*problem);
  const Factor factor = c.interpolates() ? factor_of(settings) : Factor{};
  media::Rational rate = export_rate(video.frame_rate, factor);
  if (rate.num <= 0) rate = export_rate({.num = 24'000, .den = 1'001}, factor);  // fréquence inconnue
  // P3.91 : le nom proposé suit ce que les moteurs font vraiment (un moteur absent : ni ×2, ni 4K).
  std::filesystem::path out_path = job.output;
  const ExportSize planned_size = export_size(chain_output(job.chain, video.width, video.height),
                                              {.width = video.width, .height = video.height}, job.height);
  const media::Rational planned_rate =
      export_rate(video.frame_rate, export_factor(job.chain, fps_of(video.frame_rate)));
  if (out_path == default_export_path(p.options.file, planned_size, planned_rate) &&
      (planned_size.width != size.width || planned_rate.num * rate.den != rate.num * planned_rate.den)) {
    out_path = default_export_path(p.options.file, size, rate);
    log->info("export : renommé {} (ce que les moteurs font)", onnx::utf8_path(out_path.filename()));
  }
  // Le RGB du ring garde le transfert et les primaires de la source. Libplacebo en a besoin pour le rendu
  // et le redimensionnement, même quand le grade est coupé (source HDR, par exemple).
  const ColorInfo source_color = media::track_color(video).value_or(ColorInfo{});
  p.screen.set_source_color(source_color);
  const ExportGraded graded = graded_export(p, job, source_color);
  // Le ring, la conversion et la file d'écriture : deux paires en vol si les voies le permettent.
  const ExportDepth depth = export_depth(c.one_lane ? 1 : c.backend->capabilities().lanes);
  show_loading(p.screen, p.ui, i18n::ui_tr("Opening the export"));

  // Ordre de déclaration = ordre inverse de destruction : l'écriture, qui rend ses images aux
  // tampons de la conversion, part avant elle ; les moteurs (prepared) partent les derniers.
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
      // Sans grade, la couleur que le rendu a lue (track_color) : un HDR10 sans matrice
      // reste en BT.2020, au lieu de la supposition BT.709 du muxer (color_of).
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
    auto opened =
        FrameExport::open(p.screen, frame_setup(**writer, size, depth, graded, rate, settings.grain));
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
        // Sans horloge : aucune paire sautée pour retard, chaque image intermédiaire est faite.
        UpscaleSetup setup = c.upscale(settings, live, nullptr, width, height, std::move(slots));
        setup.yuv_slots = sink;
        return UpscaleStage::start(std::move(stage), std::move(setup));
      });
  if (!pipeline) return stopped(pipeline.error());

  const std::int64_t duration_us = (*pipeline)->session_config().duration_us;
  const std::string chain_text =
      std::format("{}{}{}", c.motion_label(settings), graded.label(), c.span_label());
  log->info("export : {} → {} ; {}x{} à {} i/s · {} ; {}", onnx::utf8_path(p.options.file.filename()),
            onnx::utf8_path(out_path.filename()), size.width, size.height, rate_text(rate),
            (*writer)->encoder(), chain_text);
  log->info("export : profil {} : {} slots, {} tampons de conversion, file d'écriture de {}",
            depth.throughput ? "débit" : "mémoire", depth.ring_slots, depth.buffers, depth.queue);

  std::deque<RingFrame> waiting;          // reçues du thread gpu, pas encore converties
  std::optional<exporter::Picture> held;  // puits : prise au slot, refusée par la file pleine
  std::int64_t head_since = 0;            // puits : depuis quand la première image attend son signal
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
    if (was_armed != cancel_armed_at.has_value()) shown_at = 0;  // le libellé change tout de suite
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
    // Lu avant de vider la boîte : le thread gpu poste ses RingFrame avant de se dire au repos.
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
    // Puits : chaque image finie part à l'écriture dans l'ordre, son slot repart avec une image neuve.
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
      if (!(*writer)->try_push(std::move(*held))) break;  // refusée : l'image reste à held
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
                      i18n::tr_format("{}x{} at {} fps · {}", size.width, size.height, rate_text(rate),
                                      (*writer)->encoder()),
                      chain_text,
                      std::format("{} · {:.0f} Mo", onnx::utf8_path(out_path),
                                  static_cast<double>((*writer)->progress().bytes) / 1e6)},
          .show_details = details};
      if (auto shown = p.screen.show(ShowRequest{.ui = p.ui.preparation(now, view)}); !shown)
        log->warn("export : {}", shown.error().detail);
    }
    if (!moved) SDL_Delay(1);
  }

  std::string truncated;  // la source n'a pas pu être relue jusqu'au bout pour les pistes copiées
  if (!interrupted && !failure) {
    show_loading(p.screen, p.ui, i18n::ui_tr("Finishing the export"));
    if (auto finished = (*writer)->finish(); !finished)
      failure = std::move(finished.error());
    else
      truncated = (*writer)->warning();
  }
  const double elapsed = static_cast<double>(host_now_us() - started) / 1e6;
  const exporter::WriterProgress written = (*writer)->progress();
  // Ordre d'arrêt : les slots rendus, les threads arrêtés, l'écriture (abandonnée si elle n'est pas
  // finie : le fichier partiel est supprimé), la conversion, puis les moteurs avant leur backend.
  for (const RingFrame& frame : waiting)
    static_cast<void>((*pipeline)->stages().slot_free(sink ? release_of(frame) : p.screen.retire(frame)));
  waiting.clear();
  held.reset();
  (*pipeline)->stages().quit();
  pipeline->reset();
  writer->reset();
  frames.reset();
  sink.reset();  // attend les écritures YUV en vol : le backend vit encore
  prepared->reset();

  if (interrupted == ExportEnd::Quit) return {.end = ExportEnd::Quit};
  if (interrupted == ExportEnd::Cancelled) {
    log->info("export annulé après {} images", converted);
    return {.end = ExportEnd::Cancelled, .notice = i18n::ui_tr("Export cancelled")};
  }
  if (failure) return stopped(*failure);
  log->info("export terminé : {} images, {} octets, {:.1f} s", written.frames, written.bytes, elapsed);
  i18n::Translated notice =
      i18n::ui_tr_format("Export done: {} ({} frames, {:.0f} MB, {})", onnx::utf8_path(out_path.filename()),
                         written.frames, static_cast<double>(written.bytes) / 1e6, seconds_text(elapsed));
  if (!truncated.empty())
    notice =
        notice +
        i18n::ui_tr_format(
            " — warning: audio and subtitles stop early, the source could not be read again ({})", truncated);
  return {.end = ExportEnd::Done, .notice = std::move(notice)};
}

}  // namespace kirari::app::play
