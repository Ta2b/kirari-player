// Les avis d'une chaîne ouverte ; le contrat est dans chain_notices.h.
#include "app/play/ui/chain_notices.h"

#include "app/play/ui/visible_error.h"

namespace kirari::app::play {

i18n::Translated fused_refusal_notice(const OpenedChain& opened) {
  if (opened.drba_fused_refused)
    return i18n::ui_tr_format("Fused DistilDRBA unavailable ({}): the whole network runs, slower",
                              visible_error(Refusal{*opened.drba_fused_refused, ""}));
  if (opened.rife_fused_refused)
    return i18n::ui_tr_format("Fused RIFE unavailable ({}): the whole network runs, slower",
                              visible_error(Refusal{*opened.rife_fused_refused, ""}));
  return {};
}

i18n::Translated reduced_precision_notice(const std::string& engine, const gpu::PrecisionNotice& reduced) {
  if (reduced.layers == 0) return {};
  const i18n::Translated loss = reduced.loss_measured
                                    ? i18n::ui_tr_format("{:.1f} dB against float", reduced.loss_db)
                                    : i18n::ui_tr("loss not measured");
  const i18n::Translated gain = reduced.gain_measured
                                    ? i18n::ui_tr_format("speed {:+.0f} %", reduced.gain_percent)
                                    : i18n::ui_tr("speed gain not measured");
  return i18n::ui_tr_format("{} engine: reduced precision on {} layer(s) for speed ({}, {})", engine,
                            reduced.layers, loss.str(), gain.str());
}

}  // namespace kirari::app::play
