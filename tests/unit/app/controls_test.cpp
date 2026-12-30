// Playback bar state, without ImGui or a window: visibility, dragging on the bar, volume, clicks on the
// image, short messages and the choice to recompose the interface.
#include "app/play/ui/controls.h"

#include <array>
#include <cmath>
#include <string>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "app/play/session/input.h"
#include "app/play/ui/controls_draw.h"
#include "app/play/ui/motion.h"

namespace kirari::app::play {
namespace {

using Catch::Matchers::WithinAbs;

constexpr std::int64_t kMs = 1'000;
constexpr std::int64_t kS = 1'000'000;

TEST_CASE("The time shows as in a player", "[app][controls]") {
  CHECK(format_clock(0, 24 * 60 * kS) == "0:00");
  CHECK(format_clock(65 * kS + 900 * kMs, 24 * 60 * kS) == "1:05");
  CHECK(format_clock(23 * 60 * kS + 59 * kS, 24 * 60 * kS) == "23:59");
  CHECK(format_clock(65 * kS, 2 * 3600 * kS) == "0:01:05");  // same form as the duration
  CHECK(format_clock(3723 * kS, 2 * 3600 * kS) == "1:02:03");
  CHECK(format_clock(kNoPts, 0) == "--:--");
  CHECK(format_clock(-1, 0) == "--:--");
}

// A case name does not start with "--": CTest passes it to Catch2, which would read it as an option.
TEST_CASE("Pause at --pause-at: the first source frame at the requested instant, not an interpolated instant",
          "[app][controls]") {
  ControlsView view{.position_us = 980 * kS + 20 * kMs, .on_source = false};
  CHECK_FALSE(pause_reached(view, 980 * kS));  // interpolated: playback goes on
  view.on_source = true;
  CHECK(pause_reached(view, 980 * kS));
  CHECK_FALSE(pause_reached(view, 981 * kS));  // not yet
  view.paused = true;
  CHECK_FALSE(pause_reached(view, 980 * kS));                      // already paused
  CHECK_FALSE(pause_reached(ControlsView{.on_source = true}, 0));  // unknown position
}

TEST_CASE("Bottom subtitles rise above the visible bar", "[app][controls]") {
  CHECK(subtitle_lift(1400.0F, 1440.0F, 190.0F) == 150.0F);
  CHECK(subtitle_lift(1200.0F, 1440.0F, 190.0F) == 0.0F);  // already above
  CHECK(subtitle_lift(1400.0F, 1440.0F, 0.0F) == 0.0F);    // bar hidden
}

TEST_CASE("The subtitles rise with the bar's fade, by steps, not by its whole height at once (E37-02)",
          "[app][controls]") {
  Controls controls;
  controls.activity(10 * kS);
  const float bar = controls_height({1920.0F, 1080.0F}, 1.0F);
  CHECK(bar_reserve(bar, controls.opacity(10 * kS, false)) == 0);  // the fade starts: nothing reserved yet
  const int half = bar_reserve(bar, controls.opacity(10 * kS + kFadeUs / 2, false));
  CHECK(half > 0);
  CHECK(half < static_cast<int>(bar));
  CHECK(half % kBarReserveStep == 0);
  CHECK(bar_reserve(bar, controls.opacity(10 * kS + kFadeUs, false)) == static_cast<int>(std::ceil(bar)));
  CHECK(bar_reserve(100.0F, 0.01F) == kBarReserveStep);
  CHECK(bar_reserve(100.0F, 0.99F) == 100);  // never above the bar
  CHECK(bar_reserve(0.0F, 1.0F) == 0);
}

TEST_CASE("Bar fraction and time answer each other, bounded", "[app][controls]") {
  CHECK(fraction_of(30 * kS, 120 * kS) == 0.25);
  CHECK(fraction_of(200 * kS, 120 * kS) == 1.0);
  CHECK(fraction_of(kNoPts, 120 * kS) == 0.0);
  CHECK(fraction_of(10 * kS, 0) == 0.0);  // unknown duration
  CHECK(time_at(0.5, 120 * kS) == 60 * kS);
  CHECK(time_at(-0.2, 120 * kS) == 0);
  CHECK(time_at(1.7, 120 * kS) == 120 * kS);
  CHECK(time_at(0.5, 0) == 0);
}

// Real player under UBSan: on moving to the next episode, the fading card computed duration − kNoPts (UBSan:
// "signed integer overflow: 2652000 - -9223372036854775808").
TEST_CASE("The remaining time is unknown as long as the position is, never negative", "[app][controls]") {
  CHECK(remaining_us(30 * kS, 120 * kS) == 90 * kS);
  CHECK(remaining_us(kNoPts, 120 * kS) == kNoPts);
  CHECK(format_clock(remaining_us(kNoPts, 120 * kS), 120 * kS) == "--:--");
  CHECK(remaining_us(200 * kS, 120 * kS) == 0);
  CHECK(remaining_us(-5 * kS, 120 * kS) == 120 * kS);  // a negative pts (container offset): the start
  CHECK(remaining_us(10 * kS, 0) == 0);                // unknown duration
}

TEST_CASE("The bar appears when the mouse moves and fades after inactivity", "[app][controls]") {
  Controls controls;
  CHECK(controls.opacity(0, false) == 0.0F);  // never shown
  controls.activity(10 * kS);
  CHECK(controls.opacity(10 * kS, false) == 0.0F);  // start of the fade
  CHECK_THAT(controls.opacity(10 * kS + kFadeUs / 2, false), WithinAbs(0.5, 1e-3));
  CHECK(controls.opacity(10 * kS + kFadeUs, false) == 1.0F);
  CHECK(controls.opacity(10 * kS + kHideAfterUs, false) == 1.0F);
  CHECK_THAT(controls.opacity(10 * kS + kHideAfterUs + kFadeUs / 2, false), WithinAbs(0.5, 1e-3));
  CHECK(controls.opacity(10 * kS + kHideAfterUs + kFadeUs, false) == 0.0F);
  CHECK(controls.cursor_hidden(10 * kS + kHideAfterUs + kFadeUs, false));
  CHECK_FALSE(controls.cursor_hidden(10 * kS + kHideAfterUs, false));
}

TEST_CASE("A movement while shown extends the bar without redoing the fade", "[app][controls]") {
  Controls controls;
  controls.activity(0);
  controls.activity(kS);
  CHECK(controls.opacity(kS, false) == 1.0F);
  CHECK(controls.opacity(kS + kHideAfterUs - 1, false) == 1.0F);
  CHECK(controls.opacity(kS + kHideAfterUs + kFadeUs, false) == 0.0F);
}

TEST_CASE("F37-01: a movement under a bar held by the pause or a menu does not redo the fade",
          "[app][controls]") {
  Controls controls;
  controls.activity(kS);
  controls.framed(kS + 300 * kMs, ControlsView{.paused = true}, true);
  controls.activity(10 * kS);  // the bar stayed shown by the pause
  CHECK(controls.opacity(10 * kS, true) == 1.0F);
  CHECK_FALSE(controls.cursor_hidden(10 * kS, true));
  controls.framed(10 * kS, ControlsView{}, true);  // playing, the menu holds the bar
  controls.set_held(true);
  controls.activity(30 * kS);
  CHECK(controls.opacity(30 * kS, false) == 1.0F);
}

TEST_CASE("OLED: while paused, the bar fades after 20 s without activity, except over a menu",
          "[app][controls]") {
  Controls controls;
  controls.set_oled_care(true);
  controls.activity(0);
  CHECK(controls.opacity(kPausedHideUs - 1, true) == 1.0F);
  CHECK_THAT(controls.opacity(kPausedHideUs + kFadeUs / 2, true), WithinAbs(0.5, 1e-3));
  CHECK(controls.opacity(kPausedHideUs + kFadeUs, true) == 0.0F);
  CHECK(controls.cursor_hidden(kPausedHideUs + kFadeUs, true));
  controls.set_held(true);  // menu open: the bar stays
  CHECK(controls.opacity(kPausedHideUs + kFadeUs, true) == 1.0F);
  controls.set_held(false);
  controls.activity(30 * kS);  // the mouse moves: it comes back
  CHECK(controls.opacity(30 * kS + kFadeUs, true) == 1.0F);
  controls.set_oled_care(false);  // outside OLED, the pause keeps it
  CHECK(controls.opacity(30 * kS + kPausedHideUs + kFadeUs, true) == 1.0F);
}

TEST_CASE("Pause and resume from the keyboard fade the bar in and out (E37-04)", "[app][controls]") {
  Controls controls;
  controls.activity(0);
  const std::int64_t pause_at = kHideAfterUs + 10 * kS;  // the bar has long faded
  controls.activity(pause_at);                           // what the pause key does (chain.cpp)
  CHECK(controls.opacity(pause_at, true) == 0.0F);
  CHECK_THAT(controls.opacity(pause_at + kFadeUs / 2, true), WithinAbs(0.5, 1e-3));
  const std::int64_t resume_at = pause_at + 30 * kS;
  CHECK(controls.opacity(resume_at, false) == 0.0F);  // before: resumed, the bar vanished at once
  controls.resumed(resume_at);  // the resume key: the bar stays the usual delay, then fades
  CHECK(controls.opacity(resume_at, false) == 1.0F);
  CHECK_THAT(controls.opacity(resume_at + kHideAfterUs + kFadeUs / 2, false), WithinAbs(0.5, 1e-3));
}

TEST_CASE("The bar stays while paused, over a menu or during a drag", "[app][controls]") {
  Controls controls;
  controls.activity(0);
  const std::int64_t later = kHideAfterUs + 10 * kS;
  CHECK(controls.opacity(later, false) == 0.0F);
  CHECK(controls.opacity(later, true) == 1.0F);  // pause
  controls.set_held(true);
  CHECK(controls.opacity(later, false) == 1.0F);
  controls.set_held(false);
  controls.press(0.3);
  CHECK(controls.opacity(later, false) == 1.0F);
  static_cast<void>(controls.release(0.3, 100 * kS));
  CHECK(controls.opacity(later, false) == 0.0F);
}

TEST_CASE("The mouse leaving the window clears the bar without waiting", "[app][controls]") {
  Controls controls;
  controls.activity(0);
  controls.pointer_left(kS);
  CHECK(controls.opacity(kS + kFadeUs, false) == 0.0F);
  CHECK_FALSE(controls.cursor_hidden(kS + kFadeUs, false));  // the cursor is no longer ours
  controls.activity(2 * kS);                                 // back: new fade
  CHECK(controls.opacity(2 * kS, false) == 0.0F);
  CHECK(controls.opacity(2 * kS + kFadeUs, false) == 1.0F);
}

TEST_CASE("Dragging on the bar makes spaced fast seeks, releasing an exact seek", "[app][controls]") {
  Controls controls;
  const std::int64_t duration = 100 * kS;
  controls.press(0.25);
  CHECK(controls.dragging());
  CHECK(controls.drag_fraction() == 0.25);

  auto first = controls.drag_to(0.3, duration, 0);
  REQUIRE(first);
  CHECK(first->target_us == 30 * kS);
  CHECK_FALSE(first->exact);
  CHECK_FALSE(controls.drag_to(0.35, duration, kDragSeekUs - 1));  // too early
  CHECK(controls.drag_fraction() == 0.35);                         // the head follows anyway
  CHECK_FALSE(controls.drag_to(0.3, duration, kDragSeekUs));       // same target as the last one
  auto second = controls.drag_to(0.4, duration, kDragSeekUs);
  REQUIRE(second);
  CHECK(second->target_us == 40 * kS);

  const cmd::Seek last = controls.release(0.42, duration);
  CHECK(last.target_us == 42 * kS);
  CHECK(last.exact);
  CHECK_FALSE(controls.dragging());
  CHECK_FALSE(controls.drag_fraction());
}

TEST_CASE("A drag released without a valid pointer seeks where the drag was, not to 0:00 (E37-03)",
          "[app][controls]") {
  Controls controls;
  constexpr std::int64_t duration = 100 * kS;
  controls.press(0.25);
  static_cast<void>(controls.drag_to(0.6, duration, 0));
  const cmd::Seek last = controls.release(std::nullopt, duration);
  CHECK(last.target_us == 60 * kS);
  CHECK(last.exact);
  CHECK_FALSE(controls.dragging());
}

TEST_CASE("Without a known duration, the bar does not seek while dragging", "[app][controls]") {
  Controls controls;
  CHECK_FALSE(controls.drag_to(0.5, 0, 0));
  CHECK(controls.release(0.5, 0).target_us == 0);
}

TEST_CASE("Volume: bounds, regular steps, mute", "[app][controls]") {
  Controls controls;
  CHECK(controls.volume() == 1.0F);
  CHECK(controls.set_volume(3.0F).gain == kMaxVolume);
  CHECK(controls.set_volume(-1.0F).gain == 0.0F);
  CHECK_THAT(controls.set_volume(0.83F).gain, WithinAbs(0.83, 1e-6));
  CHECK_THAT(controls.step_volume(kVolumeStep).gain, WithinAbs(0.9, 1e-5));  // falls back on a step
  CHECK_THAT(controls.step_volume(-kVolumeStep).gain, WithinAbs(0.85, 1e-5));

  CHECK(controls.toggle_mute().gain == 0.0F);
  CHECK(controls.muted());
  CHECK_THAT(controls.volume(), WithinAbs(0.85, 1e-5));  // kept while muted
  CHECK_THAT(controls.toggle_mute().gain, WithinAbs(0.85, 1e-5));
  controls.toggle_mute();
  CHECK_THAT(controls.step_volume(kVolumeStep).gain, WithinAbs(0.9, 1e-5));  // adjusting leaves mute
  CHECK_FALSE(controls.muted());
}

TEST_CASE("Volume: the saved volume applied when a video opens keeps mute", "[app][controls]") {
  Controls controls;
  controls.toggle_mute();
  controls.restore_volume(0.85F);  // the next episode, or the first one after a mute on the home screen
  CHECK(controls.muted());
  CHECK(controls.volume_command().gain == 0.0F);
  CHECK_THAT(controls.toggle_mute().gain, WithinAbs(0.85, 1e-5));
  controls.restore_volume(3.0F);
  CHECK(controls.volume() == kMaxVolume);
  CHECK_FALSE(controls.muted());
}

TEST_CASE("The volume keys change the volume and say it", "[app][controls]") {
  Controls controls;
  const auto said = [&](std::int64_t now) { return std::string(controls.toast(now).value_or("")); };
  const auto lower = change_volume(controls, VolumeStep{.delta = -kVolumeStep}, kS);
  REQUIRE(lower);
  CHECK_THAT(lower->gain, WithinAbs(0.95, 1e-5));
  CHECK(said(kS) == "Volume 95 %");
  const auto muted = change_volume(controls, ToggleMute{}, 2 * kS);
  REQUIRE(muted);
  CHECK(muted->gain == 0.0F);
  CHECK(said(2 * kS) == "Muted");
  CHECK(change_volume(controls, ToggleMute{}, 3 * kS));
  CHECK(said(3 * kS) == "Volume 95 %");
  // Another key neither changes nor says anything.
  CHECK_FALSE(change_volume(controls, ToggleSettings{}, 10 * kS));
  CHECK_FALSE(controls.toast(10 * kS));
}

TEST_CASE("Click on the frame: a single one asks for a pause, a double one for full screen (P3.77)",
          "[app][controls]") {
  CHECK(Controls::click(1) == Controls::VideoClick::TogglePause);
  CHECK(Controls::click(2) == Controls::VideoClick::Fullscreen);
  CHECK_FALSE(Controls::click(3));
}

TEST_CASE("Brief message: visible then faded out", "[app][controls]") {
  Controls controls;
  CHECK_FALSE(controls.toast(0));
  controls.notify(i18n::Translated::data("Volume 80 %"), kS);
  REQUIRE(controls.toast(kS));
  CHECK(*controls.toast(kS) == "Volume 80 %");
  CHECK(controls.toast_opacity(kS) == 1.0F);
  CHECK_THAT(controls.toast_opacity(kS + kToastUs - kFadeUs / 2), WithinAbs(0.5, 1e-3));
  CHECK_FALSE(controls.toast(kS + kToastUs));
}

TEST_CASE("A long brief message stays long enough to be read", "[app][controls]") {
  Controls controls;
  // A file refused: the reason comes after its name.
  const std::string refusal =
      "Cannot open " + std::string(90, 'a') + ".mkv: the file is damaged or incomplete";
  controls.notify(i18n::Translated::data(refusal), kS);
  CHECK(controls.toast(kS + kNoticeUs) == refusal);
  CHECK_FALSE(controls.toast(kS + kNoticeMaxUs));
  // A notice waits for its end, whether it came before or after.
  controls.warn(i18n::Translated::data("Quality lost"), kS + 1);
  CHECK(controls.toast(kS + kNoticeUs) == refusal);
  CHECK(controls.toast(kS + kNoticeMaxUs) == "Quality lost");
  Controls before;
  before.warn(i18n::Translated::data("Quality lost"), kS);
  before.notify(i18n::Translated::data(refusal), kS + 1);
  CHECK(before.toast(kS + kNoticeUs) == refusal);
  CHECK(before.toast(kS + kNoticeMaxUs + 1) == "Quality lost");
  // A short one keeps its time.
  controls.notify(i18n::Translated::data("Reuse the middle frame on long pans: on"), 100 * kS);
  CHECK(controls.toast_opacity(100 * kS + kToastUs - kFadeUs) == 1.0F);
  CHECK_FALSE(controls.toast(100 * kS + kToastUs));
}

TEST_CASE("Notices to read: queued, never replaced by the next one (A24-01)", "[app][controls]") {
  Controls controls;
  controls.warn(i18n::Translated::data("DistilDRBA unavailable: using RIFE"), kS);
  controls.warn(i18n::Translated::data("Instant mode: too many frames lost, back to Stable"), kS + 100'000);
  // The first stays readable much longer than a short message, the second comes when it ends.
  REQUIRE(controls.toast(kS + kToastUs + 500'000));
  CHECK(*controls.toast(kS + kToastUs + 500'000) == "DistilDRBA unavailable: using RIFE");
  const std::int64_t first_ends = kS + kNoticeUs;
  REQUIRE(controls.toast(first_ends + 1));
  CHECK(*controls.toast(first_ends + 1) == "Instant mode: too many frames lost, back to Stable");
  CHECK_FALSE(controls.toast(kS + 2 * kNoticeMaxUs));
  // The same notice repeated in quick succession does not stack.
  Controls again;
  again.warn(i18n::Translated::data("Same"), kS);
  again.warn(i18n::Translated::data("Same"), kS + 1);
  CHECK_FALSE(again.toast(kS + 2 * kNoticeUs + 1));
}

TEST_CASE("A brief message goes in front of a notice, which resumes afterwards", "[app][controls]") {
  Controls controls;
  controls.warn(i18n::Translated::data("Quality lost"), kS);
  controls.notify(i18n::Translated::data("Volume 80 %"), kS + 1'000'000);
  CHECK(*controls.toast(kS + 1'500'000) == "Volume 80 %");
  const std::int64_t after = kS + 1'000'000 + kToastUs;
  REQUIRE(controls.toast(after + 1));
  CHECK(*controls.toast(after + 1) == "Quality lost");
}

TEST_CASE("A notice almost read resumes for what it had left, not from its start (E37-17)",
          "[app][controls]") {
  Controls controls;
  controls.warn(i18n::Translated::data("Quality lost"), 0);  // shown kNoticeUs from 0
  const std::int64_t cut = kNoticeUs - 400'000;
  controls.notify(i18n::Translated::data("Volume 80 %"), cut);
  const std::int64_t resumes = cut + kToastUs;
  REQUIRE(controls.toast(resumes + 1));
  CHECK(*controls.toast(resumes + 1) == "Quality lost");
  CHECK_FALSE(controls.toast(resumes + kNoticeResumeUs + 1));  // before: shown kNoticeUs again
}

TEST_CASE("The messages of an ended video are forgotten, the deferred ones stay", "[app][controls]") {
  Controls c;
  constexpr std::int64_t kNow = 1'000'000;
  c.defer(i18n::Translated::data("shortcut ignored"));
  c.warn(i18n::Translated::data("engine changed"), kNow);
  c.notify(i18n::Translated::data("Volume 90 %"), kNow);
  c.clear_messages();
  CHECK_FALSE(c.toast(kNow));
  CHECK_FALSE(c.toast(kNow + kToastUs));
  c.show_deferred(kNow);
  CHECK(c.toast(kNow) == "shortcut ignored");
}

// The end of an export left alone for hours: read when the user is back, not eight seconds after it.
TEST_CASE("A message that waits for the user stays until a gesture", "[app][controls]") {
  Controls c;
  constexpr std::int64_t kNow = 1'000'000, kHour = 3'600 * kS;
  c.warn(i18n::Translated::data("engine changed"), kNow);
  c.defer(i18n::Translated::data("Export done"), true);
  c.show_deferred(kNow);
  CHECK(c.toast(kNow) == "engine changed");  // the others first
  CHECK(c.toast(kNow + kNoticeUs) == "Export done");
  CHECK(c.toast(kHour) == "Export done");
  CHECK(c.toast_opacity(kHour) == 1.0F);
  CHECK_FALSE(c.animating(kHour, false));  // still: the loop sleeps
  c.clear_messages();                      // the next episode plays
  CHECK(c.toast(kHour) == "Export done");
  c.notify(i18n::Translated::data("Volume 90 %"), kHour);
  CHECK(c.toast(kHour) == "Volume 90 %");

  const std::int64_t back = kHour + kToastUs;
  c.seen(back);
  CHECK(c.toast(back) == "Export done");
  CHECK_FALSE(c.toast(back + kNoticeUs));
  c.seen(back + kNoticeUs);  // read once
  CHECK_FALSE(c.toast(back + kNoticeUs));
}

TEST_CASE("What the playback waits for is shown under the messages, until it comes", "[app][controls]") {
  Controls c;
  constexpr std::int64_t kNow = 1'000'000;
  const auto file = i18n::Translated::data("waiting for the file");
  c.wait_for(file);
  CHECK(c.toast(kNow) == "waiting for the file");
  CHECK(c.toast(600 * kS) == "waiting for the file");
  CHECK(c.toast_opacity(600 * kS) == 1.0F);
  CHECK_FALSE(c.animating(600 * kS, false));
  c.notify(i18n::Translated::data("Volume 90 %"), kNow);
  CHECK(c.toast(kNow) == "Volume 90 %");
  CHECK(c.toast(kNow + kToastUs) == "waiting for the file");
  c.wait_for(std::nullopt);
  CHECK_FALSE(c.toast(kNow + kToastUs));
  CHECK(c.toast_opacity(kNow + kToastUs) == 0.0F);
  c.wait_for(file);
  c.clear_messages();  // the video that waited has ended
  CHECK_FALSE(c.toast(kNow + kToastUs));
}

TEST_CASE("On OLED, a message that waits leaves the screen and comes back with the user", "[app][controls]") {
  Controls c;
  c.set_oled_care(true);
  c.defer(i18n::Translated::data("Export done"), true);
  c.show_deferred(kS);
  CHECK(c.toast(kS + kPausedHideUs - 1) == "Export done");
  CHECK_FALSE(c.toast(kS + kPausedHideUs));
  c.seen(100 * kS);
  CHECK(c.toast(100 * kS) == "Export done");
}

TEST_CASE("The interface is recomposed only when it changes", "[app][controls]") {
  Controls controls;
  ControlsView view{.position_us = 10 * kS, .duration_us = 100 * kS};
  CHECK_FALSE(controls.needs_frame(0, view, false));  // nothing visible, nothing drawn

  controls.activity(kS);
  CHECK(controls.needs_frame(kS, view, true));
  controls.framed(kS, view, true);
  CHECK_FALSE(controls.needs_frame(kS + kUiFrameUs - 1, view, true));  // at most ~60 Hz
  CHECK(controls.needs_frame(kS + kUiFrameUs, view, false));           // fade in progress

  const std::int64_t steady = kS + kFadeUs;
  controls.framed(steady, view, true);
  CHECK_FALSE(controls.needs_frame(steady + kUiFrameUs, view, false));  // nothing moved
  view.position_us += kPositionStepUs;
  CHECK(controls.needs_frame(steady + kUiFrameUs, view, false));  // the position moved one step
  controls.framed(steady + kUiFrameUs, view, true);
  view.paused = true;
  CHECK(controls.needs_frame(steady + 2 * kUiFrameUs, view, false));
  controls.framed(steady + 2 * kUiFrameUs, view, true);
  // While paused, once the icon has settled, the opening found in the background appears on the bar without
  // waiting for the position to move.
  // The frame that caught the icon halfway is replaced, however late it came.
  const std::int64_t halfway = steady + 3 * kUiFrameUs;
  controls.framed(halfway, view, true);
  CHECK(controls.needs_frame(halfway + kMorphUs, view, false));
  const std::int64_t still = steady + 2 * kUiFrameUs + kMorphUs;
  controls.framed(still, view, true);
  CHECK_FALSE(controls.needs_frame(still + kUiFrameUs, view, false));
  const std::array<ChapterMark, 2> found{{{.start_us = 0}, {.start_us = 5 * kS, .title = "Opening"}}};
  view.chapters = found;
  CHECK(controls.needs_frame(still + kUiFrameUs, view, false));
  controls.framed(still + kUiFrameUs, view, true);
  CHECK_FALSE(controls.needs_frame(still + 2 * kUiFrameUs, view, false));
  view.paused = false;
  controls.framed(still + 2 * kUiFrameUs, view, true);

  const std::int64_t gone = kS + kHideAfterUs + kFadeUs;
  CHECK(controls.needs_frame(gone, view, false));  // one last time to take it off the screen
  controls.framed(gone, view, false);
  CHECK_FALSE(controls.needs_frame(gone + kS, view, false));
}

TEST_CASE("F37-05: a still card or message is not recomposed at each round", "[app][controls]") {
  Controls controls;
  ControlsView view{.position_us = 10 * kS, .duration_us = 100 * kS, .paused = false};
  controls.framed(kS, view, true);  // the bar hidden, a card on screen
  CHECK_FALSE(controls.needs_frame(kS + kUiFrameUs, view, false));
  view.position_us += kPositionStepUs;  // its countdown
  CHECK(controls.needs_frame(kS + kUiFrameUs, view, false));
  controls.warn(i18n::ui_tr("Settings"), 2 * kS);
  CHECK(controls.needs_frame(2 * kS, view, false));
  controls.framed(2 * kS, view, true);
  CHECK_FALSE(controls.needs_frame(2 * kS + kUiFrameUs, view, false));
}

TEST_CASE("The frame that clears a card gone from the screen is composed", "[app][controls]") {
  Controls controls;
  controls.set_oled_care(true);
  controls.activity(kS);
  const ControlsView view{.position_us = 5 * kS, .paused = true};
  const std::int64_t rest = kS + kPausedHideUs + kS;  // the bar has faded out, only the card is drawn
  controls.next_card_motion().follow(true, 2 * kS);
  controls.framed(rest, view, true);
  REQUIRE_FALSE(controls.needs_frame(rest + kUiFrameUs, view, false));
  controls.next_card_motion().follow(false, rest + kS);
  // The last frame of the exit still shows the card, pale; nothing else asks for a frame while paused.
  const std::int64_t last = rest + kS + kAppearUs - 10 * kMs;
  REQUIRE(controls.next_card_motion().amount(last) > 0.0F);
  controls.framed(last, view, true);
  const std::int64_t after = last + kUiFrameUs;
  CHECK(controls.needs_frame(after, view, false));
  controls.framed(after, view, false);
  CHECK_FALSE(controls.needs_frame(after + kS, view, false));  // once
}

TEST_CASE("F37-09: a drag that stops on a refused target seeks there once the pace allows",
          "[app][controls]") {
  Controls controls;
  const ControlsView view{.position_us = 0, .duration_us = 100 * kS, .paused = true};
  controls.press(0.1);
  REQUIRE(controls.drag_to(0.2, 100 * kS, kS));
  REQUIRE_FALSE(controls.drag_to(0.5, 100 * kS, kS + 10 * kMs));
  CHECK_FALSE(controls.drag_seek_due(kS + 20 * kMs, 100 * kS));
  CHECK(controls.drag_seek_due(kS + kDragSeekUs, 100 * kS));
  CHECK(controls.needs_frame(kS + kDragSeekUs, view, false));
  REQUIRE(controls.drag_to(0.5, 100 * kS, kS + kDragSeekUs));
  CHECK_FALSE(controls.drag_seek_due(kS + 2 * kDragSeekUs, 100 * kS));
}

TEST_CASE("A menu opened from the keyboard, bar cleared, redraws the interface", "[app][controls]") {
  Controls controls;
  const ControlsView view{.position_us = 10 * kS, .duration_us = 100 * kS};
  // A key alone does not make the bar appear: with nothing visible, no frame.
  CHECK_FALSE(controls.needs_frame(kS, view, true));
  controls.set_held(true);  // PlayerUi::toggle_settings
  CHECK(controls.needs_frame(kS, view, true));
  controls.framed(kS, view, true);
  controls.set_held(false);  // menu closed: one last frame to take it off
  CHECK(controls.needs_frame(kS + kUiFrameUs, view, false));
}

}  // namespace
TEST_CASE("C24-03: a sign separate from the dialogue does not rise with it", "[app][controls]") {
  constexpr float kHeight = 1000.0F;
  const std::vector<std::pair<float, float>> spans{
      {900.0F, 940.0F},  // last line of the dialogue
      {855.0F, 895.0F},  // first line, right against the previous one
      {600.0F, 700.0F},  // typeset sign, much higher
      {100.0F, 140.0F},  // top half: never raised
  };
  const std::vector<bool> lifted = bottom_cluster(spans, kHeight);
  REQUIRE(lifted.size() == 4);
  CHECK(lifted[0]);
  CHECK(lifted[1]);
  CHECK_FALSE(lifted[2]);
  CHECK_FALSE(lifted[3]);
  CHECK(bottom_cluster({}, kHeight).empty());
}

}  // namespace kirari::app::play

TEST_CASE("held arrow: keyframe seeks, then exact on release (P3.43)", "[app][controls]") {
  using namespace kirari::app::play;
  const kirari::core::KeyMap keys = kirari::core::KeyMap::defaults();
  SDL_Event down{};
  down.type = SDL_EVENT_KEY_DOWN;
  down.key.key = SDLK_RIGHT;
  down.key.repeat = true;
  down.key.scancode = SDL_SCANCODE_RIGHT;
  const auto held = input_of(down, keys);
  REQUIRE(held);
  const auto* command = std::get_if<kirari::Command>(&*held);
  REQUIRE(command != nullptr);
  const auto* seek = std::get_if<kirari::cmd::SeekRelative>(command);
  REQUIRE(seek != nullptr);
  CHECK(seek->delta_us > 0);
  CHECK_FALSE(seek->exact);
  SDL_Event up{};
  up.type = SDL_EVENT_KEY_UP;
  up.key.key = SDLK_RIGHT;
  up.key.scancode = SDL_SCANCODE_RIGHT;
  const auto released = input_of(up, keys);
  REQUIRE(released);
  const auto* last = std::get_if<kirari::cmd::SeekRelative>(&std::get<kirari::Command>(*released));
  REQUIRE(last != nullptr);
  CHECK(last->delta_us == 0);
  CHECK(last->exact);
  CHECK_FALSE(input_of(up, keys));  // a release without a repeat says nothing
}

TEST_CASE("Play ⇄ pause: the icon starts from the old shape, without a round trip", "[app][controls]") {
  using namespace kirari::app::play;
  set_reduced_motion(false);
  Controls controls;
  ControlsView view;
  view.paused = false;
  controls.framed(0, view, true);
  CHECK(controls.play_pause_shape(1'000'000, false) == 1.0F);  // playing: the pause icon
  // The frame that sees the pause still shows the previous icon; the transformation starts from there
  // afterwards.
  CHECK(controls.play_pause_shape(1'000'000, true) == 1.0F);
  view.paused = true;
  controls.framed(1'000'000, view, true);
  float last = controls.play_pause_shape(1'000'000, true);
  CHECK(last == 1.0F);
  for (std::int64_t t = 1'016'000; t <= 1'000'000 + kMorphUs; t += 16'000) {
    const float now = controls.play_pause_shape(t, true);
    CHECK(now <= last);
    last = now;
  }
  CHECK(controls.play_pause_shape(2'000'000, true) == 0.0F);
}
