// The Export tab's chain (settings_export.h): it follows playback as long as the tab has not changed it
// (D36-03), and a chain set in the tab stays.
#include "app/play/ui/menu/settings_export.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

TEST_CASE("Export tab: the chain follows playback until the tab changes it", "[app][export]") {
  ExportDraft draft;
  PlaySettings running;
  running.upscale = false;
  follow_playback(draft, running);
  CHECK_FALSE(draft.job.chain.upscale);

  // Upscaling turned on in playback after a first visit of the tab: the export takes it.
  running.upscale = true;
  follow_playback(draft, running);
  CHECK(draft.job.chain.upscale);

  // A choice made in the tab stays, whatever playback does next.
  draft.job.chain.grade = !running.grade;
  running.upscale = false;
  follow_playback(draft, running);
  CHECK(draft.job.chain.upscale);
  CHECK(draft.job.chain.grade != running.grade);
}

}  // namespace
}  // namespace kirari::app::play
