// La préparation automatique du mode Performance de SPAN ; le contrat est dans span_auto.h.
#include "app/play/engines/span_auto.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "core/log.h"

namespace kirari::app::play {

std::string span_fp8_unavailable_reason(const SpanFp8Facts& facts) {
  if (facts.capability) return {};
  // Une carte AMD, Intel ou Apple : le moteur Vulkan le calcule là où la carte a des matrices FP8 (RDNA 4 et
  // un pilote qui annonce VK_EXT_shader_float8, gpu/vulkan/backend/nets/span/span8.h) ; TensorRT n'y change
  // rien.
  if (facts.vendor != GpuVendor::Nvidia) {
    return i18n::tr_format(
        "Performance mode (FP8) needs FP8 matrix units (an AMD Radeon RX 9000 with a recent driver, or an "
        "NVIDIA RTX 40): {} plays SPAN in FP16",
        facts.gpu_name.empty() ? std::string(i18n::tr("this card")) : facts.gpu_name);
  }
  if (facts.backend_name != "tensorrt") {
    if (facts.tensorrt_present) {
      return i18n::tr_format(
          "TensorRT is installed but the player uses {}: pick TensorRT in Settings > Video > General",
          facts.backend_name.empty() ? std::string(i18n::tr("another engine")) : facts.backend_name);
    }
    return i18n::tr("TensorRT is not installed: install it in Settings > Video > General");
  }
  if (facts.system_pending)
    return i18n::tr(
        "Performance mode is not available on Windows yet: its speed and quality are still to be "
        "measured there");
  return i18n::tr_format(
      "{} is not an NVIDIA RTX 40 (Ada) card, or the engine was built without these kernels",
      facts.gpu_name.empty() ? std::string(i18n::tr("this card")) : facts.gpu_name);
}

bool rdna4_presumed(std::string_view gpu_name) {
  if (gpu_name.contains("GFX12")) return true;
  return gpu_name.contains("Radeon") &&
         (gpu_name.contains("RX 90") || gpu_name.contains("R9700") || gpu_name.contains("R9600"));
}

SpanJob::~SpanJob() {
  if (note) stop_and_wait(*note);
}

void poll_prepare(PrepareNote& note) {
  if (!note.pending || note.pending->wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  const std::expected<std::string, Refusal> done = note.pending->get();
  note.pending.reset();
  note.progress.reset();
  note.stop.reset();
  if (done) {
    note.text = *done;
    note.failure.reset();
  } else {
    note.failure = done.error();
    // Le détail technique va au journal ; l'écran dit une phrase, dans la langue de l'interface.
    log_channel("app")->warn("SPAN Performance, preparation : {} {}",
                             name(done.error().code),  // i18n-ok : journal
                             done.error().detail);
    note.text =
        done.error().code == RefusalCode::DeviceLost
            ? i18n::tr("the graphics card stopped responding: restart the player")
            : i18n::tr("Performance mode could not be prepared on this machine; playback stays in FP16.");
  }
  note.refused = !done;
  note.completed = true;
}

std::optional<Refusal> span_device_loss(PrepareNote& note) {
  poll_prepare(note);
  return note.failure && note.failure->code == RefusalCode::DeviceLost ? note.failure : std::nullopt;
}

void stop_and_wait(PrepareNote& note) {
  if (note.stop) note.stop->request_stop();
  if (auto pending = std::exchange(note.pending, {})) {
    // get attend la fin de la tâche ; ne pas jeter une perte de l'appareil qui coïncide avec notre
    // annulation. Le destructeur de SpanJob passe ici aussi : aucune exception du futur ne peut en sortir.
    try {
      auto done = pending->get();
      if (!done && done.error().code == RefusalCode::DeviceLost) note.failure = std::move(done.error());
    } catch (...) {  // NOLINT(bugprone-empty-catch) : un futur arrêté ne doit pas faire lever le destructeur
    }
  }
  note.progress.reset();
  note.stop.reset();
}

i18n::Translated span_progress_text(float fraction) {
  return i18n::ui_tr_format("Preparing Performance mode… {} %",
                            static_cast<int>(std::clamp(fraction, 0.0F, 1.0F) * 100.0F));
}

i18n::Translated span_failure_text(std::string_view detail) {
  static_cast<void>(detail);  // le détail est au journal (poll_prepare)
  return i18n::ui_tr("Performance mode unavailable, playing in FP16.");
}

bool should_start_span_auto(PrecisionTier precision, const SpanPrepare& prepare, bool job_running,
                            std::string_view key, std::string_view attempted) {
  return precision == PrecisionTier::Performance && prepare.offered && !prepare.ready && !prepare.refused &&
         static_cast<bool>(prepare.run) && !job_running && key != attempted;
}

SpanAutoTick tick_span_auto(PrecisionTier precision, const SpanPrepare& prepare, SpanJob& job,
                            std::string_view key, bool quiet) {
  SpanAutoTick tick;
  PrepareNote& note = *job.note;
  if (auto lost = span_device_loss(note)) {
    tick.device_lost = std::move(*lost);
    return tick;
  }
  if (note.completed) {
    note.completed = false;
    if (quiet) {
      log_channel("app")->info("SPAN Performance (prereglage) : {}, pris a l'ouverture suivante",
                               note.refused ? "refuse" : "pret");
      return tick;
    }
    if (note.refused) {
      tick.notify = span_failure_text(note.text);
    } else {
      // P3.24 : la lecture n'est pas coupée ; le paquet sert dès la vidéo suivante.
      tick.notify = i18n::ui_tr("Performance mode ready: used from the next video");
    }
    return tick;
  }
  if (note.pending) {
    if (note.progress && !quiet) tick.notify = span_progress_text(note.progress->get().first);
    return tick;
  }
  if (should_start_span_auto(precision, prepare, false, key, job.attempted)) {
    job.attempted = std::string(key);
    log_channel("app")->info("SPAN Performance : preparation lancee pour {}{}", key,
                             quiet ? " (silencieuse)" : "");
    if (start_span_prepare(prepare, note) && !quiet) tick.notify = span_progress_text(0.0F);
  }
  return tick;
}

}  // namespace kirari::app::play
