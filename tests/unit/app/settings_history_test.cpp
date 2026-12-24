// The panel's undo / redo (settings_history.h): what the player changes on its own does not enter it.
#include "app/play/ui/menu/settings_history.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/ui/menu/settings_sound.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Undo: a volume changed with the keys is neither counted nor replayed (B23-01)",
          "[app][settings]") {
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
  CHECK(external.has("audio", "volume"));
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
TEST_CASE("Undo: a setting and its switch to Custom make only one entry (C23-05)", "[app][settings]") {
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

TEST_CASE("Undo: a setting the panel made itself stays undoable (B23-01)", "[app][settings]") {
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

TEST_CASE("Undo: earlier set states keep the key delay and the statistics", "[app][settings]") {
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
  CHECK(external.has("audio", "delay_ms"));
  CHECK(external.subtitle_delay);
  CHECK(external.has("stats", "all"));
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

TEST_CASE("Undo: a drag counts as one change, the stack is bounded", "[app][settings]") {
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

TEST_CASE("Undo and Redo state the setting they restore", "[app][settings]") {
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

TEST_CASE("F36-05: a setting changed outside the panel (click on the duration, Ctrl+G) is not undoable",
          "[app][settings]") {
  PlaySettings running;
  SettingsHistory history;
  history.reset(running);
  PlaySettings seen = running;
  PlaySettings draft = running;
  running.remaining_time = !running.remaining_time;
  running.grade = !running.grade;
  const ExternalChange external = external_changes(seen, running, draft);
  CHECK(external.has("general", "remaining_time"));
  CHECK(external.has("colors", "grade"));
  draft = follow_running(draft, seen, running);
  history.adopt(external, running);
  history.settle(draft);
  CHECK_FALSE(history.can_undo());
}

// The keys change the delay of the device that plays while another one waits for "Apply" in the draft.
TEST_CASE("Undo: a delay key follows the device that plays in every kept state", "[app][settings]") {
  PlaySettings running;
  running.audio_device = "Headset";
  running.audio_delay_ms = 50;
  running.audio_device_delays_ms = {{"", 60}};
  SettingsHistory history;
  history.reset(running);
  PlaySettings draft = running;
  draft.audio_device.clear();  // "The system's"
  switch_device_delay(draft, "Headset", {});
  REQUIRE(draft.audio_delay_ms == 60);
  REQUIRE(draft.audio_device_delays_ms.at("Headset") == 50);
  history.settle(draft, "Output device");
  // One value of the key is the waiting device's own delay: it still is a change of the playing one.
  const int pressed = GENERATE(60, 70);
  CAPTURE(pressed);
  const PlaySettings seen = running;
  running.audio_delay_ms = pressed;
  const ExternalChange external = external_changes(seen, running, draft);
  CHECK(external.has("audio", "delay_ms"));
  draft = follow_running(draft, seen, running);
  history.adopt(external, running);
  history.settle(draft);
  CHECK(draft.audio_delay_ms == 60);
  CHECK(draft.audio_device_delays_ms.at("Headset") == pressed);
  CHECK(history.undo_label() == "Output device");  // no entry of its own
  const PlaySettings back = history.undo(draft);
  CHECK(back.audio_device == "Headset");
  CHECK(back.audio_delay_ms == pressed);
  CHECK_FALSE(history.can_undo());
  const PlaySettings again = history.redo(back);
  CHECK(again.audio_device.empty());
  CHECK(again.audio_delay_ms == 60);
  CHECK(again.audio_device_delays_ms.at("Headset") == pressed);
}

}  // namespace
}  // namespace kirari::app::play
