// The notices of a relaunch or a replaced engine: the contract is in player_notices.h.
#include "app/play/player/player_notices.h"

#include "app/play/ui/first_run.h"

namespace kirari::app::play {

i18n::Translated relaunch_notice(const PlayOptions& options, const std::optional<RelaunchTarget>& reopened,
                                 bool video_reopens, std::string& problem) {
  const auto was = [&](RelaunchedFor launched, RelaunchReason reason) {
    return options.relaunched == launched || (reopened && reopened->reason == reason);
  };
  const bool crashed = was(RelaunchedFor::CudaCrash, RelaunchReason::CudaCrash);
  const bool surface = was(RelaunchedFor::SurfaceLost, RelaunchReason::SurfaceLost);
  if (!crashed && !surface && !was(RelaunchedFor::GpuLost, RelaunchReason::GpuLost)) return {};
  // The card did not stop: our CUDA kernels did, and the chain moved to Vulkan (chain_verdict.h); or the
  // screen went away.
  i18n::Translated note =
      crashed   ? i18n::ui_tr("Our CUDA kernels crashed on this card: the player restarted under Vulkan")
      : surface ? i18n::ui_tr("The display was turned off or disconnected: the player restarted")
                : i18n::ui_tr("The graphics card stopped responding: the player restarted");
  if (video_reopens) return note;
  problem += problem.empty() ? note.str() : " · " + note.str();
  return {};
}

i18n::Translated fallback_notice(std::optional<RefusalCode> passed_over, core::EngineId wanted,
                                 core::EngineId in_use) {
  if (passed_over == RefusalCode::SdkRejected)
    return i18n::ui_tr_format("{} needs a newer graphics driver: {} is used, slower", engine_label(wanted),
                              engine_label(in_use));
  return i18n::ui_tr_format("{} unavailable: {} is used, slower (Settings > Video > General)",
                            engine_label(wanted), engine_label(in_use));
}

}  // namespace kirari::app::play
