// The notices of a relaunch, a replaced engine or an offered one: the contract is in player_notices.h.
#include "app/play/player/player_notices.h"

#include <algorithm>

#include "app/play/settings/notices.h"
#include "core/log.h"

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

i18n::Translated engine_offer(const std::filesystem::path& notices, const GpuFacts& gpu,
                              const EnginesHere& here, const core::Settings& engines) {
  constexpr core::EngineId kCuda = core::EngineId::Cuda;
  // Present on this machine when the engine was chosen, or taken since: whoever plays with Vulkan chose it.
  const bool known = chosen(engines, kCuda) || std::ranges::contains(engines.installed_engines, kCuda);
  if (!engines.first_run_done || known) return {};
  const FirstRunView view = first_run_view(gpu, here, engines);
  if (std::ranges::none_of(view.engines,
                           [](const EngineRow& row) { return row.offer.id == kCuda && row.usable; }))
    return {};
  auto seen = read_notices(notices);
  if (!seen) {  // perhaps offered already: the next launch will know
    log_channel("app")->warn("{}", seen.error().detail);
    return {};
  }
  toml::table& section = notice_section(*seen, "engines");
  if (!section["cuda_offered"].is_array()) section.insert_or_assign("cuda_offered", toml::array{});
  toml::array& cards = *section["cuda_offered"].as_array();
  if (std::ranges::any_of(cards,
                          [&](const toml::node& card) { return card.value<std::string>() == gpu.name; }))
    return {};
  cards.push_back(gpu.name);
  if (auto written = write_notices(notices, *seen); !written)
    log_channel("app")->warn("{}", written.error().detail);
  log_channel("app")->info("CUDA offered once on {}", gpu.name);
  return i18n::ui_tr("This graphics card can play with CUDA, faster than Vulkan: Video > General > Backend.");
}

}  // namespace kirari::app::play
