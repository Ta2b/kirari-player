// "Turn off if the graphics card can't keep up" (app/play/live/motion_cut.h): the threshold of one
// interpolated frame per pair, the ten or so seconds in a row, what does not count (seek, pause, nearly still
// shot), and the option in play.toml, readable in an old file.
#include "app/play/live/motion_cut.h"

#include <cstdint>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "app/play/settings/settings.h"

namespace kirari::app::play {
namespace {

// The player's loop reads the screen every 500 ms; a 24 fps source gives 12 pairs per reading.
constexpr std::int64_t kPollUs = 500'000;

struct Feed {
  MotionWatch watch;
  MotionTally tally;
  std::int64_t now_us = 0;

  // `seconds` seconds of playback: `owed` pairs due and `made` interpolated frames per reading. True if the
  // cut falls.
  bool play(double seconds, std::uint64_t owed, std::uint64_t made, bool counting = true) {
    bool cut = false;
    for (int i = 0; i < static_cast<int>(seconds * 2.0); ++i) {
      now_us += kPollUs;
      tally.owed += owed;
      tally.made += made;
      cut = watch.note(now_us, tally, counting) || cut;
    }
    return cut;
  }
};

}  // namespace

TEST_CASE("motion cut: RIFE that holds one frame per pair is never cut", "[app][motion_cut]") {
  Feed feed;
  CHECK_FALSE(feed.play(120.0, 12, 12));  // just one frame per pair: it holds
  CHECK_FALSE(feed.play(120.0, 12, 30));
  CHECK(feed.watch.behind() == 0);
}

TEST_CASE("motion cut: less than one frame per pair for 10 s cuts, not before", "[app][motion_cut]") {
  Feed feed;
  CHECK_FALSE(feed.play(5.0, 12, 30));  // the warm-up
  // RIFE late: the original frame stays on screen, a few pairs still interpolated.
  CHECK_FALSE(feed.play(8.0, 12, 6));
  CHECK(feed.watch.behind() >= 7);
  CHECK(feed.play(3.0, 12, 6));
  CHECK(feed.watch.behind() >= MotionWatch::kCutWindows);
}

TEST_CASE("motion cut: a second that holds resets the count to zero", "[app][motion_cut]") {
  Feed feed;
  CHECK_FALSE(feed.play(3.0, 12, 30));
  CHECK_FALSE(feed.play(8.0, 12, 0));
  CHECK_FALSE(feed.play(1.0, 12, 24));  // RIFE recovers: the interpolated frames come back
  CHECK(feed.watch.behind() == 0);
  CHECK_FALSE(feed.play(8.0, 12, 0));  // late again: the count starts again
  CHECK(feed.play(4.0, 12, 0));
}

TEST_CASE("motion cut: seeks, pauses and nearly still shots do not count", "[app][motion_cut]") {
  Feed feed;
  CHECK_FALSE(feed.play(3.0, 12, 30));
  CHECK_FALSE(feed.play(8.0, 12, 0));
  const int before = feed.watch.behind();
  // A pause: nothing is counted, neither lateness nor catching up; then the resume waits kSettleUs.
  CHECK_FALSE(feed.play(60.0, 0, 0, false));
  CHECK_FALSE(feed.play(2.0, 12, 0));  // the queue fills after the resume
  CHECK(feed.watch.behind() == before);
  // A seek: likewise.
  ++feed.tally.restarts;
  CHECK_FALSE(feed.play(2.0, 12, 0));
  CHECK(feed.watch.behind() == before);
  // A drawing held for a long time: one pair due per second, too few to judge.
  CHECK_FALSE(feed.play(30.0, 0, 0));
  CHECK(feed.watch.behind() == before);
  // The lateness resumes where it was: the cut falls without waiting 10 more seconds.
  CHECK(feed.play(static_cast<double>(MotionWatch::kCutWindows - before), 12, 0));
}

TEST_CASE("motion cut: the threshold of due pairs that allows judging a second", "[app][motion_cut]") {
  Feed feed;
  CHECK_FALSE(feed.play(3.0, 12, 30));
  // Two pairs due per second, none interpolated: below kMinOwed, the second stays without a verdict.
  CHECK_FALSE(feed.play(30.0, 1, 0));
  CHECK(feed.watch.behind() == 0);
  // Three per second (2 then 1 per reading), two interpolated: the second is judged, late.
  for (int i = 0; i < 4; ++i) {
    CHECK_FALSE(feed.play(0.5, 2, 1));
    CHECK_FALSE(feed.play(0.5, 1, 1));
  }
  CHECK(feed.watch.behind() >= 3);
}

TEST_CASE("motion cut: a screen that cannot show one frame per pair is not judged", "[app][motion_cut]") {
  CHECK(room_for_motion(144.0, 0, 23.976));
  CHECK(room_for_motion(60.0, 0, 23.976));
  CHECK_FALSE(room_for_motion(40.0, 0, 23.976));
  CHECK_FALSE(room_for_motion(144.0, 40, 23.976));  // the chosen ceiling, not the screen
  // A screen that gives no refresh rate plays Fast at 60 Hz: the card is judged there too.
  CHECK(room_for_motion(0.0, 0, 23.976));
  CHECK_FALSE(room_for_motion(0.0, 40, 23.976));
}

TEST_CASE("motion cut: the interpolation choice that keeps the cut", "[app][motion_cut]") {
  PlaySettings s;
  const InterpolationChoice cut = interpolation_choice(s);
  PlaySettings changed = s;
  changed.volume = 0.2F;  // a setting outside interpolation does not bring it back
  CHECK(interpolation_choice(changed) == cut);
  changed.auto_off = false;  // unticked: RIFE goes on whatever happens
  CHECK_FALSE(interpolation_choice(changed) == cut);
  changed = s;
  changed.auto_cap = 60;  // a lower frame rate may hold with the same card
  CHECK_FALSE(interpolation_choice(changed) == cut);
  changed = s;
  changed.strong_middle = true;
  CHECK_FALSE(interpolation_choice(changed) == cut);
}

TEST_CASE("motion cut: a reopening keeps the cut unless the chain it judged changes", "[app][motion_cut]") {
  PlaySettings s;
  s.motion_engine = MotionEngine::Gmfss;
  const InterpolationChoice cut = interpolation_choice(s);
  const auto held = [&](auto&& edit) {
    PlaySettings reopened = s;
    edit(reopened);
    return interpolation_choice(reopened) == cut;
  };
  // What reloads the chain without changing its load: waking up, another sound output, the grade.
  CHECK(held([](PlaySettings&) {}));
  CHECK(held([](PlaySettings& r) { r.audio_device = "another"; }));
  CHECK(held([](PlaySettings& r) { r.hdr_native = !r.hdr_native; }));
  CHECK(held([](PlaySettings& r) { r.preset = Preset::Custom; }));  // the same chain under another name
  // The engine the warning advises, and everything that gives the card another load.
  CHECK_FALSE(held([](PlaySettings& r) { r.motion_engine = MotionEngine::DistilDrba; }));
  CHECK_FALSE(held([](PlaySettings& r) { r.rife_model = "lighter.onnx"; }));
  CHECK_FALSE(held([](PlaySettings& r) { r.upscale = false; }));
  CHECK_FALSE(held([](PlaySettings& r) { r.work_height = 540; }));
  CHECK_FALSE(held([](PlaySettings& r) { r.model = "lighter.onnx"; }));
  CHECK_FALSE(held([](PlaySettings& r) { r.restore_lines = !r.restore_lines; }));
  CHECK_FALSE(held([](PlaySettings& r) { r.span_precision = PrecisionTier::Quality; }));
  CHECK_FALSE(held([](PlaySettings& r) { r.temporal_fix = TemporalFix::Normal; }));
  CHECK_FALSE(held([](PlaySettings& r) { r.kernel_check = !r.kernel_check; }));
  // Without upscaling, the choices of the network that does not run apply live and change nothing.
  s.upscale = false;
  const InterpolationChoice alone = interpolation_choice(s);
  PlaySettings idle = s;
  idle.model = "another.onnx";
  idle.span_precision = PrecisionTier::Quality;
  idle.restore_lines = !idle.restore_lines;
  idle.work_height = 480;
  idle.temporal_fix_full = !idle.temporal_fix_full;
  CHECK(interpolation_choice(idle) == alone);
  // The height it works at then gives the card another load.
  idle.work_height_off = 540;
  CHECK_FALSE(interpolation_choice(idle) == alone);
}

TEST_CASE("motion cut: the message names GMFSS only when GMFSS ran", "[app][motion_cut]") {
  OpenedChain opened;
  opened.rife_loaded = true;  // GMFSS chosen but refused: RIFE plays
  CHECK_FALSE(cut_notice(opened).str().contains("GMFSS"));
  opened.gmfss = true;
  CHECK(cut_notice(opened).str().contains("GMFSS"));
}

TEST_CASE("motion cut: it holds until asked again or until the choice changes", "[app][motion_cut]") {
  PlaySettings s;
  s.rife_factor = 2;
  MotionMemory memory;
  CHECK_FALSE(cut_holds(memory, s));
  memory.cut = interpolation_choice(s);
  CHECK(cut_holds(memory, s));  // Ctrl+I then turns it back on instead of off
  PlaySettings off = s;
  off.rife_factor = 0;
  CHECK_FALSE(cut_holds(memory, off));
}

// The option is kept in play.toml; without the key, ticked (the default).
TEST_CASE("play.toml: \"Turn off interpolation if the card cannot keep up\", absent from the file",
          "[app][settings][motion_cut]") {
  CHECK(PlaySettings{}.auto_off);
  const std::string old =
      "version = 2\n[interpolation]\nauto = true\nauto_mode = \"libre\"\nfps_limit = 0\nfactor = 2\n";
  const auto read = parse_settings(old);
  REQUIRE(read);
  CHECK(read->auto_off);
  PlaySettings off;
  off.auto_off = false;
  const std::string text = format_settings(off);
  CHECK(text.find("turn_off_if_behind = false") != std::string::npos);
  const auto reread = parse_settings(text);
  REQUIRE(reread);
  CHECK_FALSE(reread->auto_off);
  // It changes live, without reopening playback.
  PlaySettings running;
  CHECK_FALSE(live_part(running, off, true).auto_off);
}

}  // namespace kirari::app::play
