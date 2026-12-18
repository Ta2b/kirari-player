// The panel's undo / redo (settings_history.h): what the player changes on its own does not enter it.
#include "app/play/ui/menu/settings_history.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

TEST_CASE("Annuler : un volume changé aux touches n'est ni compté ni rejoué (B23-01)", "[app][settings]") {
  PlaySettings running;
  running.volume = 0.2F;
  SettingsHistory history;
  history.reset(running);
  PlaySettings draft = running;
  PlaySettings seen = running;

  draft.sharpness = 40;  // a panel setting: one undo entry, with the volume of the moment
  history.settle(draft);
  REQUIRE(history.can_undo());

  // The volume goes up with the wheel, outside the panel: the draft follows it (follow_running), not the
  // history.
  running.sharpness = 40;
  running.volume = 1.2F;
  const ExternalChange external = external_changes(seen, running, draft);
  CHECK(external.volume);
  draft.volume = running.volume;
  history.adopt(external, running);
  history.settle(draft);  // nothing new: no further entry
  PlaySettings restored = history.undo(draft);
  CHECK(restored.sharpness == PlaySettings{}.sharpness);  // sharpness comes back
  CHECK(restored.volume == 1.2F);                         // the volume stays today's
  CHECK_FALSE(history.can_undo());                        // a single "Undo" is enough
  // Redo takes sharpness back, still at the current volume.
  PlaySettings again = history.redo(restored);
  CHECK(again.sharpness == 40);
  CHECK(again.volume == 1.2F);
}

// A discrete setting taken outside the "Custom" level switches to Custom before the history: a single entry,
// a single "Undo".
TEST_CASE("Annuler : un réglage et son passage en Personnalisé ne font qu'une entrée (C23-05)",
          "[app][settings]") {
  PlaySettings s;
  s.preset = Preset::Auto;
  SettingsHistory history;
  history.reset(s);
  s.restore_lines = !s.restore_lines;
  s.preset = Preset::Custom;  // the panel switches in the same frame, before settle
  history.settle(s);
  history.settle(s);  // the next frame: nothing new
  REQUIRE(history.can_undo());
  const PlaySettings back = history.undo(s);
  CHECK(back.preset == Preset::Auto);
  CHECK(back.restore_lines == PlaySettings{}.restore_lines);
  CHECK_FALSE(history.can_undo());
}

TEST_CASE("Annuler : un réglage que le panneau a lui-même fait reste annulable (B23-01)", "[app][settings]") {
  PlaySettings running;
  SettingsHistory history;
  history.reset(running);
  PlaySettings draft = running;
  draft.audio_delay_ms = 120;  // the delay slider
  history.settle(draft);
  // The direct part applies it: running catches up with it, it is not a change from elsewhere.
  PlaySettings applied = running;
  applied.audio_delay_ms = 120;
  const ExternalChange external = external_changes(running, applied, draft);
  CHECK_FALSE(external.any());
  history.adopt(external, applied);
  CHECK(history.undo(draft).audio_delay_ms == 0);
}

TEST_CASE("Annuler : les états posés d'avant gardent le délai des touches et les statistiques",
          "[app][settings]") {
  PlaySettings running;
  SettingsHistory history;
  history.reset(running);
  PlaySettings draft = running;
  draft.deband = !draft.deband;
  history.settle(draft);
  PlaySettings later = running;
  later.deband = draft.deband;
  later.audio_delay_ms = -80;     // "-" key
  later.subtitle_delay_ms = 300;  // "x" key
  later.stats.all = true;         // Tab
  const ExternalChange external = external_changes(draft, later, draft);
  CHECK(external.audio_delay);
  CHECK(external.subtitle_delay);
  CHECK(external.stats);
  draft.audio_delay_ms = later.audio_delay_ms;
  draft.subtitle_delay_ms = later.subtitle_delay_ms;
  draft.stats = later.stats;
  history.adopt(external, later);
  history.settle(draft);
  const PlaySettings back = history.undo(draft);
  CHECK(back.deband == running.deband);
  CHECK(back.audio_delay_ms == -80);
  CHECK(back.subtitle_delay_ms == 300);
  CHECK(back.stats.all);
}

TEST_CASE("Annuler : un glissement compte pour un changement, la pile est bornée", "[app][settings]") {
  PlaySettings running;
  SettingsHistory history;
  history.reset(running);
  PlaySettings draft = running;
  for (int i = 1; i <= 150; ++i) {
    draft.sharpness = i % 100;
    history.settle(draft);
    history.settle(draft);  // the same state set twice: a single entry
  }
  int steps = 0;
  while (history.can_undo()) {
    draft = history.undo(draft);
    ++steps;
  }
  CHECK(steps == 100);
}

TEST_CASE("Annuler et Rétablir disent le réglage qu'ils reprennent", "[app][settings]") {
  PlaySettings running;
  SettingsHistory history;
  history.reset(running);
  CHECK(history.undo_label().empty());
  PlaySettings draft = running;
  draft.deband = !draft.deband;
  history.settle(draft, "Debanding");
  draft.sharpness = 40;
  history.settle(draft, "Sharpness");
  CHECK(history.undo_label() == "Sharpness");
  draft = history.undo(draft);
  CHECK(history.undo_label() == "Debanding");
  CHECK(history.redo_label() == "Sharpness");
  draft = history.redo(draft);
  CHECK(draft.sharpness == 40);
  CHECK(history.undo_label() == "Sharpness");
  CHECK(history.redo_label().empty());
}

}  // namespace
}  // namespace kirari::app::play
