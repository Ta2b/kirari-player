// The notices of an open chain; the contract is in chain_notices.h.
#include "app/play/ui/chain_notices.h"

#include "app/play/ui/visible_error.h"

namespace kirari::app::play {

i18n::Translated joined_notices(const i18n::Translated& first, const i18n::Translated& next) {
  if (next.str().contains(first.str())) return next;  // an empty first included
  if (first.str().contains(next.str())) return first;
  return first + i18n::Translated::data(" · ") + next;
}

i18n::Translated fused_refusal_notice(const OpenedChain& opened) {
  if (opened.drba_fused_refused)
    return i18n::ui_tr_format("Fused DistilDRBA unavailable ({}): the whole network runs, slower",
                              visible_error(Refusal{*opened.drba_fused_refused, ""}));
  if (opened.rife_fused_refused)
    return i18n::ui_tr_format("Fused RIFE unavailable ({}): the whole network runs, slower",
                              visible_error(Refusal{*opened.rife_fused_refused, ""}));
  return {};
}

i18n::Translated idle_autotune_notice(bool vk_autotune, std::string_view backend) {
  if (!vk_autotune || backend != "cuda") return {};
  return i18n::ui_tr(
      "--vk-autotune measures nothing under CUDA: choose Vulkan first (Settings > Video > General)");
}

i18n::Translated reduced_precision_notice(const std::string& engine, const gpu::PrecisionNotice& reduced) {
  // A float32 network computed in float16: neither its loss nor its gain is measured.
  i18n::Translated half =
      reduced.half_storage
          ? i18n::ui_tr_format(
                "{} engine: float32 network computed in FP16 for speed (loss and gain not measured)", engine)
          : i18n::Translated{};
  if (reduced.layers == 0) return half;
  const i18n::Translated loss = reduced.loss_measured
                                    ? i18n::ui_tr_format("{:.1f} dB against float", reduced.loss_db)
                                    : i18n::ui_tr("loss not measured");
  const i18n::Translated gain =
      !reduced.gain_measured ? i18n::ui_tr("speed gain not measured")
      : reduced.gain_from_table
          ? i18n::ui_tr_format("speed {:+.0f} % on the reference card", reduced.gain_percent)
          : i18n::ui_tr_format("speed {:+.0f} %", reduced.gain_percent);
  const i18n::Translated layers =
      i18n::ui_tr_format("{} engine: reduced precision on {} layer(s) for speed ({}, {})", engine,
                         reduced.layers, loss.str(), gain.str());
  return half.empty() ? layers : half + i18n::Translated::data(" · ") + layers;
}

}  // namespace kirari::app::play
