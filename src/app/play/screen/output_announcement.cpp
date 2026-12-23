// The announcement of an HDR10 output (output_announcement.h).
#include "app/play/screen/output_announcement.h"

#include "render/display_model.h"

namespace kirari::app::play {

double sdr_reference_nits(const ReferenceFacts& facts) {
  // Windows does not apply its SDR white to an application's PQ: content = screen (k = 1), the pass
  // compresses like KWin at 203 nits, towards the screen's peak read from DXGI.
  if (facts.windows) return render::kContentReferenceNits;
  if (facts.automatic && facts.compositor) return *facts.compositor;
  // Without KDE (GNOME, Hyprland, Sway…): no known SDR white, PQ goes through as is as under Windows (content
  // = screen, k = 1), and the pass compresses towards the screen's peak.
  return facts.option.value_or(render::kContentReferenceNits);
}

OutputAnnouncement output_announcement(const OutputFacts& facts) {
  if (!facts.metadata || !facts.hdr10) return {};
  if (facts.graded) return {.compress = true, .max_nits = facts.graded_nits};
  // Without a grade on an HDR10 output (source already HDR, or grade off), and without an announcement,
  // libplacebo would believe the target is at 10,000 nits and would let the screen clip a source mastered
  // higher than it. The screen contract's peak is therefore announced, and libplacebo brings the source back
  // to that peak.
  return {.compress = false, .max_nits = facts.screen_nits.value_or(0.0)};
}

}  // namespace kirari::app::play
