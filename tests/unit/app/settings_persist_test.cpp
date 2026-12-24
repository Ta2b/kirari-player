// play.toml loses nothing: a refused write is caught up at the next one, a return to an older version keeps
// the values and keys of the newer one.
#include <array>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/live/chain.h"
#include "app/play/player/options.h"
#include "app/play/settings/invalid_copies.h"
#include "app/play/settings/settings.h"
#include "app/play/settings/settings_options.h"

namespace kirari::app::play {
namespace {

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);  // closed before remove: Windows refuses an open file
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// A play.toml of the current version: without "version", the file would be an old one, set aside on loading.
void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << (text.contains("version =") ? text : "version = 2\n" + text);
}

TEST_CASE("play.toml from before version 2: set aside, not deleted", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-v1";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  {
    std::ofstream out(path, std::ios::binary);
    out << "version = 1\n[look]\nsaturation = 130\n";
  }
  std::vector<std::string> ignored;
  auto settings = load_settings(path, &ignored);
  REQUIRE(settings);
  CHECK_FALSE(std::filesystem::exists(path));
  CHECK(read_text(dir / "play.toml.v1").contains("saturation = 130"));
  // F35-04: the home screen says it, like a refused value.
  CHECK(ignored_values_note(ignored).contains("play.toml.v1"));
  std::filesystem::remove_all(dir);
}

TEST_CASE("F57-05: a copy of an older version is not offered for restoring", "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-before-wizard.toml";
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "[look]\nsaturation = 130\n";  // no version: before 2
  }
  CHECK_FALSE(current_settings_file(path));
  write_text(path, "[audio]\nvolume = 0.5\n");
  CHECK(current_settings_file(path));
  std::filesystem::remove(path);
  CHECK_FALSE(current_settings_file(path));
}

TEST_CASE("play.toml: a refused write is carried over by the next one (A22-02)", "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-refused.toml";
  std::filesystem::remove_all(path);
  REQUIRE(save_settings(path, PlaySettings{}));
  const std::string on_disk = read_text(path);
  auto settings = load_settings(path);
  REQUIRE(settings);
  // A non-empty folder in place of the file: the rename fails, even for root (an antivirus holding the file
  // on Windows).
  std::filesystem::remove(path);
  std::filesystem::create_directories(path / "full");
  settings->sharpness = 40;
  CHECK_FALSE(save_settings(path, *settings));
  std::filesystem::remove_all(path);
  write_text(path, on_disk);
  // Another setting afterwards: the write succeeds, and sharpness is in it too.
  settings->volume = 0.5F;
  REQUIRE(save_settings(path, *settings));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->sharpness == 40);
  CHECK(reread->volume == 0.5F);
  std::filesystem::remove(path);
}

// The write of path refused while this lives (a folder in its place), reading either refused with it or, with
// readable, giving back the file as it was.
class RefusedWrites {
 public:
  RefusedWrites(const std::filesystem::path& path, bool readable) : path_(path), text_(read_text(path)) {
    std::filesystem::remove(path_);
    std::filesystem::create_directories(path_ / "full");
    readable_ = readable;
  }
  void release() {
    std::filesystem::remove_all(path_);
    if (!text_.empty()) write_text(path_, text_);
  }
  // Refused, then read again: at once when the disk only refuses writes.
  std::expected<void, Refusal> save(const PlaySettings& settings) {
    auto written = save_settings(path_, settings);
    if (readable_) release();
    return written;
  }

 private:
  std::filesystem::path path_;
  std::string text_;
  bool readable_ = false;
};

TEST_CASE("Settings whose last save failed reach the next video", "[app][settings]") {
  const bool readable = GENERATE(true, false);  // a disk full, or a file another program holds
  CAPTURE(readable);
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-next-video.toml";
  std::filesystem::remove_all(path);
  PlaySettings first;
  first.volume = 1.0F;
  first.hdr_mode = HdrMode::On;
  REQUIRE(save_settings(path, first));
  const auto video = load_settings(path);
  REQUIRE(video);
  PlaySettings played = *video;
  played.volume = 0.8F;
  RefusedWrites refused(path, readable);
  CHECK_FALSE(refused.save(played));
  CHECK(settings_unwritten(path));
  // The next video, and the one after, whose reading starts from the first's.
  for (int next = 0; next < 2; ++next) {
    const auto reread = load_settings(path);
    REQUIRE(reread);
    CHECK(reread->volume == 0.8F);
    CHECK(reread->hdr_mode == HdrMode::On);
  }
  refused.release();
  if (readable) CHECK(peek_settings(path)->volume == 0.8F);  // the updates thread
  // The disk has room again: the settings read are written, once.
  const auto last = load_settings(path);
  REQUIRE(last);
  CHECK(settings_unwritten(path));
  REQUIRE(save_settings(path, *last));
  CHECK_FALSE(settings_unwritten(path));
  CHECK(read_text(path).contains("volume = 0.8"));
  std::filesystem::remove_all(path);
}

TEST_CASE("play.toml: a refused write does not take back what another launch wrote since",
          "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-refused-merge.toml";
  std::filesystem::remove_all(path);
  REQUIRE(save_settings(path, PlaySettings{}));
  PlaySettings ours = *load_settings(path);
  ours.volume = 0.8F;
  RefusedWrites refused(path, true);
  CHECK_FALSE(refused.save(ours));
  write_text(path, "[audio]\nvolume = 0.6\ndelay_ms = 120\n");
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->volume == 0.8F);         // ours, not written yet
  CHECK(reread->audio_delay_ms == 120);  // the other launch's
  // An older snapshot refused later does not replace it, and the write that goes through ends it.
  REQUIRE(save_settings(path, *reread));
  CHECK_FALSE(settings_unwritten(path));
  CHECK(load_settings(path)->volume == 0.8F);
  std::filesystem::remove_all(path);
}

TEST_CASE("play.toml: a refused first write is not lost with the file still missing", "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-refused-first.toml";
  std::filesystem::remove_all(path);
  PlaySettings chosen;
  chosen.volume = 0.8F;
  const std::uint64_t older = settings_ticket();
  RefusedWrites refused(path, true);
  CHECK_FALSE(refused.save(chosen));
  REQUIRE_FALSE(std::filesystem::exists(path));
  CHECK(load_settings(path)->volume == 0.8F);
  // An older snapshot refused after it does not take its place.
  std::filesystem::create_directories(path / "full");
  PlaySettings before;
  before.volume = 0.3F;
  CHECK_FALSE(save_settings(path, before, older));
  std::filesystem::remove_all(path);
  CHECK(load_settings(path)->volume == 0.8F);
}

TEST_CASE("play.toml: a value it does not accept does not hold back the others", "[app][settings]") {
  // One name per case: this process remembers what it wrote of a file.
  const bool over_a_file = GENERATE(true, false);
  const std::filesystem::path path =
      kirari::test::scratch_root() / std::format("kirari-play-refused-value-{}.toml", over_a_file);
  std::filesystem::remove(path);
  PlaySettings wanted;
  wanted.auto_cap = 120;
  wanted.audio_device_delays_ms = {{"Speakers", 40}, {"Headset", 150}};
  if (over_a_file) REQUIRE(save_settings(path, wanted));
  wanted.auto_cap = kAutoCapMax + 1;
  wanted.volume = 0.42F;
  wanted.language = "fr";
  wanted.audio_device_delays_ms.erase("Headset");
  const auto refused = save_settings(path, wanted);
  REQUIRE_FALSE(refused);  // still said, by its key
  CHECK(refused.error().key == "interpolation.fps_limit");
  PlaySettings written = wanted;
  written.auto_cap = over_a_file ? 120 : 0;  // the file's value, otherwise the default
  auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(*reread == written);
  // The value corrected afterwards goes in like any other.
  wanted.auto_cap = 60;
  REQUIRE(save_settings(path, wanted));
  reread = load_settings(path);
  REQUIRE(reread);
  CHECK(*reread == wanted);
  std::filesystem::remove(path);
}

TEST_CASE("play.toml: an unknown value from a recent version stays, and its keys too (A36-01)",
          "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-newer.toml";
  write_text(path,
             "version = 3\nfuture_option = 7\n[upscaling]\nenabled = false\n[image]\nsharpen_lines = true\n"
             "[interpolation]\nengine = \"rife425_fused\"\n");
  auto loaded = load_settings(path);
  REQUIRE(loaded);
  CHECK(loaded->motion_engine == MotionEngine::Rife);  // the default, for this version
  CHECK_FALSE(loaded->upscale);
  loaded->volume = 0.5F;  // the first setting touched rewrites the file
  REQUIRE(save_settings(path, *loaded));
  const std::string text = read_text(path);
  CHECK(text.contains("future_option = 7"));
  CHECK(text.contains("sharpen_lines = true"));
  CHECK(text.contains("engine = 'rife425_fused'"));
  CHECK(text.contains("version = 3"));
  auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(*reread == *loaded);
  // Changed here, this version's value wins.
  reread->motion_engine = MotionEngine::DistilDrba;
  REQUIRE(save_settings(path, *reread));
  const std::string changed = read_text(path);
  CHECK_FALSE(changed.contains("rife425_fused"));
  CHECK(changed.contains("future_option = 7"));
  const auto last = load_settings(path);
  REQUIRE(last);
  CHECK(last->motion_engine == MotionEngine::DistilDrba);
  std::filesystem::remove(path);
}

// A play.toml that cannot be read is neither taken as missing nor replaced by the session's defaults.
TEST_CASE("play.toml unreadable: refused at read, never overwritten afterwards (B22-02)", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-unreadable";
  std::filesystem::remove_all(dir);
  // A folder in place of the file: on Linux it opens and reads as empty, a misleading "missing".
  const std::filesystem::path path = dir / "play.toml";
  std::filesystem::create_directories(path);
  const auto loaded = load_settings(path);
  REQUIRE_FALSE(loaded);
  CHECK(loaded.error().code == RefusalCode::FileUnreadable);
  PlaySettings changed;
  changed.volume = 0.5F;
  CHECK_FALSE(save_settings(path, changed));
  CHECK(std::filesystem::is_directory(path));  // nothing was replaced
  std::filesystem::remove_all(dir);
}

TEST_CASE("C36-01: play.toml unreadable at launch then released, the session's changes are written",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-unreadable-then-free";
  std::filesystem::remove_all(dir);
  const std::filesystem::path path = dir / "play.toml";
  std::filesystem::create_directories(path);  // held by an antivirus at launch
  REQUIRE_FALSE(load_settings(path));
  // Released a second later: the previous file, with its own choices.
  std::filesystem::remove_all(path);
  PlaySettings before_launch;
  before_launch.oled_care = !PlaySettings{}.oled_care;
  REQUIRE(save_settings(dir / "other.toml", before_launch));
  std::filesystem::rename(dir / "other.toml", path);
  // The session, started from the defaults, changes the volume: written (before: endless "unreadable at
  // launch").
  PlaySettings session;
  session.volume = 0.5F;
  REQUIRE(save_settings(path, session));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->volume == 0.5F);
  // What the session did not change stays the file's.
  CHECK(reread->oled_care == before_launch.oled_care);
  std::filesystem::remove_all(dir);
}

TEST_CASE("F35-02: the preset's chain does not replace an unreadable file's once it reads again",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-unreadable-preset";
  std::filesystem::remove_all(dir);
  const std::filesystem::path path = dir / "play.toml";
  std::filesystem::create_directories(path);  // held at launch
  REQUIRE_FALSE(load_settings(path));
  PlaySettings started;  // Auto's chain on this display
  started.work_height = 540;
  note_session_start(path, started);
  std::filesystem::remove_all(path);
  PlaySettings own;
  own.preset = Preset::Custom;
  own.work_height = 1080;
  REQUIRE(save_settings(dir / "other.toml", own));
  std::filesystem::rename(dir / "other.toml", path);
  PlaySettings session = started;
  session.volume = 0.5F;
  REQUIRE(save_settings(path, session));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->volume == 0.5F);
  CHECK(reread->work_height == 1080);
  std::filesystem::remove_all(dir);
}

TEST_CASE("The options of a launch do not replace an unreadable file's values once it reads again",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-unreadable-options";
  std::filesystem::remove_all(dir);
  const std::filesystem::path path = dir / "play.toml";
  std::filesystem::create_directories(path);  // held at launch
  REQUIRE_FALSE(load_settings(path));
  const std::array<std::string_view, 4> launch{"ep.mkv", "--mute", "--no-upscale", "--rife=0"};
  const auto options = parse_play_options(launch);
  REQUIRE(options);
  const PlaySettings from_file;  // the defaults, for want of the file
  const PlaySettings started = settings_for(from_file, *options);
  REQUIRE(started.volume == 0.0F);
  note_session_start(path, settings_to_save(started, from_file, started, *options));
  std::filesystem::remove_all(path);
  PlaySettings own;
  own.volume = 0.4F;
  own.upscale = false;
  own.rife_factor = 4;
  own.rife_auto = false;
  REQUIRE(save_settings(dir / "other.toml", own));
  std::filesystem::rename(dir / "other.toml", path);
  PlaySettings running = started;
  running.oled_care = !started.oled_care;
  REQUIRE(save_settings(path, settings_to_save(running, from_file, started, *options)));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->oled_care == running.oled_care);
  CHECK(reread->volume == 0.4F);
  CHECK_FALSE(reread->upscale);
  CHECK(reread->rife_factor == 4);
  CHECK_FALSE(reread->rife_auto);
  std::filesystem::remove_all(dir);
}

// play.toml held by another program at launch, with the user's settings once released.
class HeldAtLaunch {
 public:
  explicit HeldAtLaunch(std::string_view name) : dir_(kirari::test::scratch_root() / name) {
    std::filesystem::remove_all(dir_);
    std::filesystem::create_directories(path());
    own.preset = Preset::Custom;
    own.work_height = 1080;
    own.volume = 0.5F;
    own.audio_delay_ms = 120;
    own.autoplay_next = !PlaySettings{}.autoplay_next;
    REQUIRE(save_settings(dir_ / "other.toml", own));
  }
  HeldAtLaunch(const HeldAtLaunch&) = delete;
  HeldAtLaunch& operator=(const HeldAtLaunch&) = delete;
  HeldAtLaunch(HeldAtLaunch&&) = delete;
  HeldAtLaunch& operator=(HeldAtLaunch&&) = delete;
  ~HeldAtLaunch() { std::filesystem::remove_all(dir_); }
  std::filesystem::path path() const { return dir_ / "play.toml"; }
  void release() const {
    std::filesystem::remove_all(path());
    std::filesystem::rename(dir_ / "other.toml", path());
  }

  PlaySettings own;

 private:
  std::filesystem::path dir_;
};

TEST_CASE("play.toml held at launch: read again after a refused write, it keeps its own settings",
          "[app][settings]") {
  const bool changed = GENERATE(false, true);  // the assistant opened, then cancelled: nothing touched
  CAPTURE(changed);
  HeldAtLaunch file(changed ? "kirari-play-held-changed" : "kirari-play-held-untouched");
  REQUIRE_FALSE(load_settings(file.path()));
  PlaySettings home;  // the defaults, for want of the file
  if (changed) home.volume = 0.8F;
  CHECK_FALSE(save_settings(file.path(), home));
  file.release();
  PlaySettings expected = file.own;
  if (changed) expected.volume = 0.8F;
  const auto reread = load_settings(file.path());
  REQUIRE(reread);
  CHECK(*reread == expected);
  REQUIRE(save_settings(file.path(), *reread));
  CHECK(load_settings(file.path()) == expected);
}

TEST_CASE("play.toml held at launch: a setting of the home screen reaches it past the first video",
          "[app][settings]") {
  const bool read_first = GENERATE(false, true);  // the next video reads the file, or a setting is written
  CAPTURE(read_first);
  HeldAtLaunch file(read_first ? "kirari-play-held-home-read" : "kirari-play-held-home-write");
  REQUIRE_FALSE(load_settings(file.path()));
  PlaySettings home;
  home.volume = 0.8F;
  CHECK_FALSE(save_settings(file.path(), home));
  const auto opened = load_settings(file.path());
  REQUIRE(opened);
  CHECK(*opened == home);
  PlaySettings started = *opened;  // with Auto's chain on this display
  started.work_height = 540;
  note_session_start(file.path(), started);
  file.release();
  PlaySettings expected = file.own;
  expected.volume = 0.8F;
  if (!read_first) {
    started.oled_care = expected.oled_care = !PlaySettings{}.oled_care;
    REQUIRE(save_settings(file.path(), started));
  }
  CHECK(load_settings(file.path()) == expected);
}

// A folder synchronized late: the launch finds no play.toml, the user's arrives during the session.
TEST_CASE("play.toml missing at launch: the session writes its changes over the one that comes back",
          "[app][settings]") {
  HeldAtLaunch file("kirari-play-back-later");
  std::filesystem::remove_all(file.path());
  PlaySettings session = load_settings(file.path()).value();
  CHECK(session == PlaySettings{});
  file.release();
  session.volume = 0.8F;
  REQUIRE(save_settings(file.path(), session));
  PlaySettings expected = file.own;
  expected.volume = 0.8F;
  CHECK(load_settings(file.path()) == expected);
}

TEST_CASE("C30-03: an older deferred write does not overwrite the direct write that follows it",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-order";
  std::filesystem::remove_all(dir);
  const std::filesystem::path path = dir / "play.toml";
  PlaySettings older;
  older.volume = 0.25F;
  const std::uint64_t posted = settings_ticket();  // the write posted to the thread, late
  PlaySettings newer;
  newer.volume = 0.75F;
  REQUIRE(save_settings(path, newer));          // the main thread writes at once
  REQUIRE(save_settings(path, older, posted));  // then the thread finishes: skipped
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->volume == 0.75F);
  std::filesystem::remove_all(dir);
}

// A passing lock on reading back (antivirus) does not close writes until exit.
TEST_CASE("play.toml: a passing lock at re-read does not forbid the following writes (C22-01)",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-transient";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  REQUIRE(save_settings(path, PlaySettings{}));
  // The file becomes unreadable for a moment (a folder in its place), the read-back gives its last
  // settings...
  std::filesystem::rename(path, dir / "play.toml.bak");
  std::filesystem::create_directories(path);
  REQUIRE(load_settings(path) == PlaySettings{});
  // ...the refusal holds as long as the file is unreadable...
  PlaySettings changed;
  changed.volume = 0.5F;
  CHECK_FALSE(save_settings(path, changed));
  // ...then the file becomes readable again: the next read lifts the refusal.
  std::filesystem::remove_all(path);
  std::filesystem::rename(dir / "play.toml.bak", path);
  REQUIRE(load_settings(path));
  CHECK(save_settings(path, changed));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->volume == 0.5F);
  std::filesystem::remove_all(dir);
}

// The caller of a refused re-read keeps what it had, or starts again from the defaults: written back, those
// are not taken for choices.
TEST_CASE("play.toml: a passing lock at re-read gives back the settings last read", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-lock-reread";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  PlaySettings chosen;
  chosen.volume = 0.4F;
  chosen.audio_delay_ms = 120;
  chosen.hdr_mode = HdrMode::Off;
  REQUIRE(save_settings(path, chosen));
  std::filesystem::rename(path, dir / "play.toml.bak");
  std::filesystem::create_directories(path);
  const auto held = load_settings(path);
  REQUIRE(held);
  CHECK(*held == chosen);
  std::filesystem::remove_all(path);
  std::filesystem::rename(dir / "play.toml.bak", path);
  // The assistant's "Next": its own choice on what it read.
  PlaySettings next = held.value_or(PlaySettings{});
  next.accent = AccentColor::Violet;
  REQUIRE(save_settings(path, next));
  PlaySettings expected = chosen;
  expected.accent = AccentColor::Violet;
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(*reread == expected);
  std::filesystem::remove_all(dir);
}

// A hand edit that is not TOML any more, found by a re-read: its copy is kept, the settings stay.
TEST_CASE("play.toml: a re-read that finds an invalid file gives back the settings last read",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-invalid-reread";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  PlaySettings chosen;
  chosen.volume = 0.4F;
  REQUIRE(save_settings(path, chosen));
  write_text(path, "version = 2\n[image\nwork_height = 540\n");
  const auto kept = load_settings(path);
  REQUIRE(kept);
  CHECK(*kept == chosen);
  REQUIRE(save_settings(path, *kept));
  CHECK(invalid_copies(path).size() == 1);
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(*reread == chosen);
  std::filesystem::remove_all(dir);
}

// Without a new read, the write itself reads the file again before refusing.
TEST_CASE("play.toml: the write re-reads a file that became readable again before refusing (C22-01)",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-transient-save";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  REQUIRE(save_settings(path, PlaySettings{}));
  std::filesystem::rename(path, dir / "play.toml.bak");
  std::filesystem::create_directories(path);
  REQUIRE(load_settings(path) == PlaySettings{});
  std::filesystem::remove_all(path);
  std::filesystem::rename(dir / "play.toml.bak", path);
  PlaySettings changed;
  changed.volume = 0.25F;
  CHECK(save_settings(path, changed));
  std::filesystem::remove_all(dir);
}

// An invalid TOML, edited by hand during playback, is kept as a copy before being replaced.
TEST_CASE("play.toml invalid: a copy is kept before the rewrite (B22-04)", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-invalid-copy";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  const std::string broken = "version = 2\n[image\nwork_height = 540\n";
  write_text(path, broken);
  PlaySettings changed;
  changed.volume = 0.5F;
  REQUIRE(save_settings(path, changed));
  int copies = 0;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.path().filename().string().starts_with("play.toml.invalid-")) {
      ++copies;
      CHECK(read_text(entry.path()) == broken);
    }
  }
  CHECK(copies == 1);
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->volume == 0.5F);
  std::filesystem::remove_all(dir);
}

// An invalid play.toml whose write keeps failing does not multiply the copies.
TEST_CASE("play.toml invalid: an identical copy already kept is enough, six at most (C22-06)",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-copies";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  const auto count = [&] {
    int copies = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir))
      if (entry.path().filename().string().starts_with("play.toml.invalid-")) ++copies;
    return copies;
  };
  PlaySettings changed;
  changed.volume = 0.5F;
  // The same invalid content, three times in a row (the next write puts it back identically): one copy.
  for (int round = 0; round < 3; ++round) {
    write_text(path, "version = 2\n[image\nwork_height = 540\n");
    REQUIRE(save_settings(path, changed));
  }
  CHECK(count() == 1);
  // Different invalid contents: the oldest copies go, five stay.
  for (int round = 0; round < 6; ++round) {
    write_text(path, std::format("version = 2\n[image\nwork_height = {}\n", 100 + round));
    REQUIRE(save_settings(path, changed));
    std::this_thread::sleep_for(std::chrono::milliseconds(1050));  // the timestamp is to the second
  }
  CHECK(count() == 5);
  std::filesystem::remove_all(dir);
}

// A file that is not a settings file (more than one MB) is refused, named, never overwritten.
TEST_CASE("play.toml: more than one MiB is refused, and the file is not overwritten (C22-07)",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-huge";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  write_text(path, "version = 2\n" + std::string(std::size_t{1} << 21, '#') + "\n");
  const auto loaded = load_settings(path);
  REQUIRE_FALSE(loaded);
  CHECK(loaded.error().code == RefusalCode::FileUnreadable);
  PlaySettings changed;
  changed.volume = 0.5F;
  CHECK_FALSE(save_settings(path, changed));
  CHECK(std::filesystem::file_size(path) > (std::uintmax_t{1} << 20));
  std::filesystem::remove_all(dir);
}

// settings.toml reads back like play.toml; a folder in its place stays refused.
TEST_CASE("settings.toml: read by the retry loop, missing = defaults (C22-03)", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-engine-settings";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const auto absent = load_engine_settings(dir / "settings.toml");
  REQUIRE(absent);
  CHECK_FALSE(absent->first_run_done);
  std::filesystem::create_directories(dir / "blocked.toml");
  const auto refused = load_engine_settings(dir / "blocked.toml");
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FileUnreadable);
  std::filesystem::remove_all(dir);
}

TEST_CASE("settings.toml not read at launch: the session writes its changes, not its defaults",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-engines-unread";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "settings.toml";
  core::Settings mine;
  mine.first_run_done = true;
  mine.first_run_step = 8;
  mine.chosen_engines = mine.installed_engines = {core::EngineId::Vulkan, core::EngineId::Cuda};
  mine.preferred = {core::EngineId::Cuda, core::EngineId::Cuda};
  mine.resume_position = false;
  REQUIRE(save_engine_settings(path, mine));

  // Held by an antivirus longer than the retries: the session started from the defaults. The file reads again
  // when the first write comes.
  note_engines_unread(path);
  core::Settings session;
  session.open_with_registered = true;
  REQUIRE(save_engine_settings(path, session));
  core::Settings expected = mine;
  expected.open_with_registered = true;
  CHECK(load_engine_settings(path) == expected);

  // A second change, then its return to the default: the session's own choice, no longer the file's.
  session.resume_position = false;
  REQUIRE(save_engine_settings(path, session));
  session.resume_position = true;
  REQUIRE(save_engine_settings(path, session));
  expected.resume_position = true;
  CHECK(load_engine_settings(path) == expected);

  // A file that was read is written as the session has it.
  const std::filesystem::path read = dir / "read.toml";
  REQUIRE(save_engine_settings(read, mine));
  REQUIRE(save_engine_settings(read, core::Settings{}));
  CHECK(load_engine_settings(read) == core::Settings{});
  std::filesystem::remove_all(dir);
}

TEST_CASE("a faulty value only invalidates its key", "[settings][lenient]") {
  const std::string text =
      "version = 2\n[upscaling]\nenabled = false\nwork_height = 99999\n[audio]\nvolume = 0.5\n"
      "display_latency_ms = \"oops\"\n";
  CHECK_FALSE(parse_settings(text).has_value());  // strict mode refuses the whole file
  std::vector<std::string> dropped;
  const auto lenient = parse_settings_lenient(text, &dropped);
  if (!lenient) UNSCOPED_INFO(lenient.error().detail);
  REQUIRE(lenient.has_value());
  CHECK_FALSE(lenient->upscale);  // the other keys stay in force
  CHECK(lenient->volume == 0.5F);
  CHECK(lenient->work_height == PlaySettings{}.work_height);  // the faulty key falls back to the default
  CHECK(lenient->video_latency_ms == PlaySettings{}.video_latency_ms);
  CHECK(dropped.size() == 2);
  CHECK_FALSE(parse_settings_lenient("[video\nbroken").has_value());  // an unreadable TOML stays refused
}

TEST_CASE("the old grade keys read back, ignored", "[settings]") {
  // colors.lights and colors.bright_areas had no screen. Highlights, local glows and face skin went with
  // emitter detection: a play.toml that carries them reads back, and they are no longer written.
  const auto old = parse_settings(
      "version = 2\n[colors]\nlights = 0.2\nbright_areas = 0.9\nhighlights = 150\ndeep_blacks = 0.4\n"
      "wide_colors = 30\n[hdr]\nlocal_glows = false\nskin_from_faces = true\n[experimental]\neffect_glow = "
      "false\n");
  REQUIRE(old);
  render::GradeSettings want = PlaySettings{}.grade_values;
  want.shadows = 0.4;
  CHECK(old->grade_values == want);
  const std::string saved = format_settings(*old);
  for (const std::string_view key : {"\nlights", "bright_areas", "\nhighlights", "local_glows",
                                     "skin_from_faces", "effect_glow", "wide_colors"})
    CHECK(saved.find(key) == std::string::npos);
}

TEST_CASE("a faulty language only discards the preferences, grade included", "[settings][lenient]") {
  const std::string text =
      "version = 2\n[colors]\ngrade = true\ndeep_blacks = 0.42\nlut_contrast = 31\n[languages]\n"
      "own = \"fre\"\nversion = \"custom\"\n"
      "presets = [{ audio = \"not a language!\", subtitles = \"eng\" }]\n";
  std::vector<std::string> dropped;
  const auto lenient = parse_settings_lenient(text, &dropped);
  if (!lenient) UNSCOPED_INFO(lenient.error().detail);
  REQUIRE(lenient.has_value());
  CHECK(lenient->look_contrast == 31);
  CHECK(lenient->grade_values.shadows == 0.42);
  CHECK(lenient->own_language == "fre");
  CHECK(dropped.size() == 1);
}

// A faulty value is set aside alone, and stated.
TEST_CASE("play.toml: discarded values reported (B22-05)", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-ignored";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  write_text(path, "version = 2\n[upscaling]\nwork_height = 5000\n[hdr]\npeak = 300\nwhite_level = 80\n");
  std::vector<std::string> ignored;
  const auto loaded = load_settings(path, &ignored);
  REQUIRE(loaded);
  CHECK(loaded->work_height == PlaySettings{}.work_height);
  CHECK(loaded->true_hdr_peak == 0);
  CHECK(loaded->white_level == 80);
  CHECK(ignored.size() == 2);
  const std::string note = ignored_values_note(ignored);
  CHECK(note.find("upscaling.work_height") != std::string::npos);
  CHECK(note.find("hdr.peak") != std::string::npos);
  // The keys alone: the reasons, in English, are for the log.
  CHECK(note.ends_with(": upscaling.work_height, hdr.peak"));
  CHECK(ignored_values_note({}).empty());
  std::filesystem::remove_all(dir);
}

// A session shortcut (Ctrl+G, Ctrl+I, Ctrl+0) does not enter play.toml, whatever the reopening (next episode,
// dropped file, menu): what it writes goes through with_kept_choices.
TEST_CASE("play.toml keeps the grade and interpolation from before a session shortcut", "[app][settings]") {
  PlaySettings running;  // the current chain, Ctrl+0 shortcut applied
  running.grade = false;
  running.rife_factor = 0;
  const PlaySettings saved =
      with_kept_choices(KeptChoices{.grade = true, .rife = MotionRate{2, 1, false}}, running);
  CHECK(saved.grade);
  CHECK(saved.rife_factor == 2);
  CHECK(saved.rife_factor_den == 1);
  CHECK_FALSE(saved.rife_auto);
  const PlaySettings untouched = with_kept_choices(KeptChoices{}, running);
  CHECK(untouched == running);
}

// What a preset fits to the video and a session shortcut are not the user's change: the option still holds.
TEST_CASE("An option nobody has gone against holds after a video the preset adapts to", "[app][settings]") {
  const Machine machine{.tier = Tier::Fast, .display_height = 1440, .display_hz = 120.0};
  const core::SourceInfo clip{.width = 1280, .height = 720, .fps = 60.0};
  for (const Preset preset : {Preset::Auto, Preset::Fast, Preset::Quality}) {
    INFO(key(preset));
    PlaySettings chosen;
    chosen.preset = preset;
    chosen = with_chain(chosen, apply_preset(chosen, machine, clip));
    const std::vector<std::string_view> args{"--rife=0", "--work-height=720", "/v/a.mkv"};
    const PlayOptions options = parse_play_options(args).value();
    const PlaySettings started = settings_for(chosen, options);
    KeptChoices kept{.fit = PresetFit{preset, machine, clip}};
    CHECK(options_left(kept, started, started, options).empty());

    // Ctrl+I, for this session only; then the menu.
    PlaySettings running = started;
    kept.rife = motion_rate(started);
    set_motion_rate(running, {.factor = 3});
    CHECK(options_left(kept, running, started, options).empty());
    kept.rife.reset();
    CHECK(options_left(kept, running, started, options) == std::vector<std::string>{"--rife"});
  }
}

// Auto fits its chain to the open video. A menu edit made then switches to Custom, which the next videos take
// as it is: they get the height and the interpolation of an episode, not those of this video.
TEST_CASE("play.toml does not keep what a preset fitted to one video", "[app][settings]") {
  const Machine machine{.tier = Tier::Quality, .display_height = 1440, .display_hz = 144.0};
  const core::SourceInfo clip{.width = 640, .height = 480, .fps = 60000.0 / 1001.0};
  const PlaySettings automatic;
  PlaySettings running = with_chain(automatic, apply_preset(automatic, machine, clip));
  REQUIRE(running.work_height == 480);
  REQUIRE(running.rife_factor == 0);
  KeptChoices kept;
  kept.fit = PresetFit{Preset::Auto, machine, clip};
  // Under Auto too: the home screen edits this file without a video.
  CHECK(with_kept_choices(kept, running).work_height == 1080);
  running.downscale = Downscale::Spline36;
  running.preset = Preset::Custom;
  const PlaySettings saved = with_kept_choices(kept, running);
  CHECK(saved.preset == Preset::Custom);
  CHECK(saved.downscale == Downscale::Spline36);
  CHECK(saved.work_height == 1080);
  CHECK(saved.rife_auto);
  CHECK(saved.rife_factor >= 2);
  // Interpolation turned off by the shortcut on an episode: the file still has it on.
  const PlaySettings episode = with_chain(automatic, apply_preset(automatic, machine, kTypicalSource));
  PlaySettings off = episode;
  off.rife_factor = 0;
  kept = {.grade = std::nullopt,
          .rife = motion_rate(episode),
          .fit = PresetFit{Preset::Auto, machine, kTypicalSource}};
  CHECK(with_kept_choices(kept, off) == episode);
}

TEST_CASE("play.toml: the update thread's re-read refuses a giant file like a load (E35-10)",
          "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-giant.toml";
  std::filesystem::remove_all(path);
  std::string giant = format_settings(PlaySettings{});
  giant.append(std::size_t{2} << 20, '\n');  // valid TOML, beyond the 1 MB cap
  write_text(path, giant);
  CHECK_FALSE(peek_settings(path));
  CHECK_FALSE(names_key(path, "audio", "volume"));
  std::filesystem::remove(path);
}

TEST_CASE("play.toml: a hand edit survives the update thread's re-read (B36-02)", "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-peek.toml";
  std::filesystem::remove_all(path);
  REQUIRE(save_settings(path, PlaySettings{}));
  auto ours = load_settings(path);  // the player at launch
  REQUIRE(ours);
  PlaySettings edited = *ours;  // the user sets the volume by hand, player open
  edited.volume = 0.25F;
  write_text(path, format_settings(edited));
  const auto peeked = peek_settings(path);  // the updates thread, every 30 minutes
  REQUIRE(peeked);
  CHECK(peeked->volume == edited.volume);
  ours->audio_delay_ms = 120;  // then a change in the menu
  REQUIRE(save_settings(path, *ours));
  const auto merged = load_settings(path);
  REQUIRE(merged);
  CHECK(merged->audio_delay_ms == 120);
  CHECK(merged->volume == edited.volume);
  std::filesystem::remove(path);
}

TEST_CASE("D35-01: a mistaken value of this version is dropped at rewrite, kept aside once",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-mistake";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  write_text(path, "version = 2\n[upscaling]\nwork_height = 99999\n");
  std::vector<std::string> ignored;
  auto loaded = load_settings(path, &ignored);
  REQUIRE(loaded);
  REQUIRE_FALSE(ignored.empty());
  // The default chosen again in the menu: the same value as the lenient reading's.
  REQUIRE(save_settings(path, *loaded));
  CHECK_FALSE(read_text(path).contains("99999"));
  std::vector<std::string> again;
  REQUIRE(load_settings(path, &again));
  CHECK(again.empty());
  int copies = 0;
  for (const auto& entry : std::filesystem::directory_iterator(dir))
    if (entry.path().filename().string().starts_with("play.toml.invalid-")) {
      ++copies;
      CHECK(read_text(entry.path()).contains("99999"));
    }
  CHECK(copies == 1);
  std::filesystem::remove_all(dir);
}

TEST_CASE("D35-01: an unknown choice name of this version still comes back", "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-unknown-name.toml";
  write_text(path, "version = 2\n[interpolation]\nengine = \"later_engine\"\n");
  auto loaded = load_settings(path);
  REQUIRE(loaded);
  loaded->volume = 0.5F;
  REQUIRE(save_settings(path, *loaded));
  CHECK(read_text(path).contains("later_engine"));
  std::filesystem::remove(path);
}

TEST_CASE("F35-03: a refused folder of this version is dropped at rewrite, not noted at every launch",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-folder";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  write_text(path, "version = 2\n[general]\nscreenshot_folder = \"captures\"\n");
  std::vector<std::string> ignored;
  auto loaded = load_settings(path, &ignored);
  REQUIRE(loaded);
  REQUIRE(ignored.size() == 1);
  loaded->volume = 0.5F;
  REQUIRE(save_settings(path, *loaded));
  CHECK_FALSE(read_text(path).contains("captures"));
  std::vector<std::string> again;
  REQUIRE(load_settings(path, &again));
  CHECK(again.empty());
  std::filesystem::remove_all(dir);
}

TEST_CASE("D35-02: a refused factor names interpolation.factor and keeps the RIFE model", "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-factor.toml";
  write_text(path, "version = 2\n[interpolation]\nfactor = 0.5\nrife_model = \"rife_v4.25.onnx\"\n");
  std::vector<std::string> ignored;
  const auto loaded = load_settings(path, &ignored);
  REQUIRE(loaded);
  REQUIRE(ignored.size() == 1);
  CHECK(ignored.front().starts_with("interpolation.factor"));
  CHECK(loaded->rife_model == "rife_v4.25.onnx");
  std::filesystem::remove(path);
}

TEST_CASE("E35-05: an empty play.toml reads as absent, never set aside as play.toml.v0", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-empty";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  for (const char* text : {"", " \n\r\n"}) {
    {
      std::ofstream out(path, std::ios::binary);
      out << text;
    }
    const auto loaded = load_settings(path);
    REQUIRE(loaded);
    CHECK(*loaded == PlaySettings{});
    CHECK_FALSE(std::filesystem::exists(dir / "play.toml.v0"));
  }
  std::filesystem::remove_all(dir);
}

TEST_CASE("D35-05: a v1 file set aside twice keeps both copies", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-v1-twice";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  for (const char* text : {"version = 1\n# first\n", "version = 1\n# second\n"}) {
    {
      std::ofstream out(path, std::ios::binary);
      out << text;
    }
    REQUIRE(load_settings(path));
  }
  CHECK(read_text(dir / "play.toml.v1").contains("first"));
  CHECK(read_text(dir / "play.toml.v1-02").contains("second"));
  std::filesystem::remove_all(dir);
}

TEST_CASE("D35-05: a v1 file restored during the session is kept aside before the rewrite",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-v1-restored";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  {
    std::ofstream out(path, std::ios::binary);
    out << "version = 1\n[look]\nsaturation = 130\n";
  }
  PlaySettings changed;
  changed.volume = 0.5F;
  REQUIRE(save_settings(path, changed));
  CHECK(read_text(dir / "play.toml.v1").contains("saturation = 130"));
  std::filesystem::remove_all(dir);
}

TEST_CASE("D35-06: a file the lenient reading gives up on is kept aside before the rewrite",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-given-up";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  // Every known key with a value of the wrong type: far beyond the lenient reading's 64 refusals.
  std::string text;
  const std::string defaults = format_settings(PlaySettings{});
  std::string_view formatted = defaults;
  int wrong = 0;
  while (!formatted.empty()) {
    const std::size_t end = formatted.find('\n');
    const std::string_view line = formatted.substr(0, end);
    const std::size_t equals = line.find(" = ");
    if (equals != std::string_view::npos && !line.starts_with("version")) {
      text += std::format("{} = {{ wrong = 1 }}\n", line.substr(0, equals));
      ++wrong;
    } else {
      text += std::string(line) + "\n";
    }
    if (end == std::string_view::npos) break;
    formatted.remove_prefix(end + 1);
  }
  REQUIRE(wrong > 64);
  write_text(path, text);
  PlaySettings changed;
  changed.volume = 0.5F;
  REQUIRE(save_settings(path, changed));
  bool kept = false;
  for (const auto& entry : std::filesystem::directory_iterator(dir))
    kept = kept || (entry.path().filename().string().starts_with("play.toml.invalid-") &&
                    read_text(entry.path()).contains("wrong = 1"));
  CHECK(kept);
  std::filesystem::remove_all(dir);
}

TEST_CASE("D35-10: relative folders, model paths and control characters are refused", "[app][settings]") {
  PlaySettings s;
  s.screenshot_dir = "captures";
  CHECK_FALSE(validate(s));
  s.screenshot_dir.clear();
  REQUIRE(validate(s));
  for (const char* model : {"../x.onnx", "C:x.onnx", "a/b.onnx"}) {
    PlaySettings m;
    m.model = model;
    CHECK_FALSE(validate(m));
  }
  PlaySettings g;
  g.gpu = "card\nname";
  CHECK_FALSE(validate(g));
  PlaySettings a;
  a.audio_device_delays_ms[std::string(600, 'x')] = 10;
  CHECK_FALSE(validate(a));
}

TEST_CASE("D35-12: a device delay table new to this process keeps another launch's devices",
          "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-delays.toml";
  std::filesystem::remove(path);
  REQUIRE(save_settings(path, PlaySettings{}));
  auto ours = load_settings(path);
  REQUIRE(ours);
  // Another launch writes a delay for its device in the meantime.
  PlaySettings other;
  other.audio_device_delays_ms["Speakers"] = 80;
  write_text(path, format_settings(other));
  ours->audio_device_delays_ms["Headphones"] = 30;
  REQUIRE(save_settings(path, *ours));
  const auto merged = load_settings(path);
  REQUIRE(merged);
  CHECK(merged->audio_device_delays_ms.contains("Speakers"));
  CHECK(merged->audio_device_delays_ms.contains("Headphones"));
  std::filesystem::remove(path);
}
}  // namespace
}  // namespace kirari::app::play

TEST_CASE("C36-10, D35-04: only the last five set-aside copies remain", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-invalid-copies";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* stamp : {"20260101-000000", "20260201-000000", "20260301-000000", "20260401-000000",
                            "20260501-000000", "20260601-000000", "20260701-000000"})
    std::ofstream(dir / (std::string("play.toml.invalide-") + stamp)) << "x";
  std::ofstream(dir / "settings.toml.invalide-20250101-000000") << "x";  // another file: its own
  kirari::app::play::prune_invalid_copies(dir / "play.toml");
  CHECK_FALSE(std::filesystem::exists(dir / "play.toml.invalide-20260101-000000"));
  CHECK_FALSE(std::filesystem::exists(dir / "play.toml.invalide-20260201-000000"));
  CHECK(std::filesystem::exists(dir / "play.toml.invalide-20260301-000000"));
  CHECK(std::filesystem::exists(dir / "play.toml.invalide-20260501-000000"));
  CHECK(std::filesystem::exists(dir / "settings.toml.invalide-20250101-000000"));
  std::filesystem::remove_all(dir);
}

TEST_CASE("E35-02, E35-07: the copy just made stays, old and new names are pruned together",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-invalid-made";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* stamp : {"20260301-000000", "20260401-000000", "20260501-000000"})
    std::ofstream(dir / (std::string("play.toml.invalide-") + stamp)) << "x";
  for (const char* stamp : {"20260601-000000", "20260701-000000"})
    std::ofstream(dir / (std::string("play.toml.invalid-") + stamp)) << "x";
  // The clock was set back: the copy made now is named older than all the others.
  const std::filesystem::path made = dir / "play.toml.invalid-20260101-000000";
  std::ofstream(made) << "x";
  const auto listed = kirari::app::play::invalid_copies(dir / "play.toml");
  REQUIRE(listed.size() == 6);
  CHECK(listed.front() == made);
  CHECK(listed.back() == dir / "play.toml.invalid-20260701-000000");
  kirari::app::play::prune_invalid_copies(dir / "play.toml", made);
  CHECK(std::filesystem::exists(made));  // before: removed at once, the user's file replaced without a copy
  CHECK_FALSE(std::filesystem::exists(dir / "play.toml.invalide-20260301-000000"));
  CHECK(std::filesystem::exists(dir / "play.toml.invalide-20260401-000000"));
  CHECK(kirari::app::play::invalid_copies(dir / "play.toml").size() == kirari::app::play::kKeptInvalidCopies);
  CHECK(kirari::app::play::invalid_copy_name(dir / "play.toml")
            .filename()
            .string()
            .starts_with("play.toml.invalid-"));
  std::filesystem::remove_all(dir);
}

namespace kirari::app::play {
namespace {

TEST_CASE("play.toml: the interface size is saved, automatic without the key", "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-ui-scale.toml";
  std::filesystem::remove_all(path);
  write_text(path, "[general]\ninterface_language = \"fr\"\n");
  auto old = load_settings(path);
  REQUIRE(old);
  CHECK(old->ui_scale == 0);
  PlaySettings wanted = *old;
  wanted.ui_scale = 150;
  REQUIRE(save_settings(path, wanted));
  auto again = load_settings(path);
  REQUIRE(again);
  CHECK(again->ui_scale == 150);
  PlaySettings wrong;
  wrong.ui_scale = 90;
  CHECK_FALSE(validate(wrong));
  std::filesystem::remove(path);
}

TEST_CASE("play.toml: the Auto tastes are saved, both ticked without the keys", "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-auto-tastes.toml";
  std::filesystem::remove_all(path);
  write_text(path, "[video]\npreset = \"auto\"\n");
  auto old = load_settings(path);
  REQUIRE(old);
  CHECK(old->auto_sharper);
  CHECK(old->auto_smoother);
  // A file from before the tastes: the player migrates them from the calibrations only when both are absent.
  CHECK_FALSE(names_key(path, "video", "auto_smoother"));
  PlaySettings wanted = *old;
  wanted.auto_smoother = false;
  REQUIRE(save_settings(path, wanted));
  CHECK(names_key(path, "video", "auto_smoother"));
  CHECK_FALSE(names_key(path, "general", "auto_smoother"));
  auto again = load_settings(path);
  REQUIRE(again);
  CHECK(again->auto_sharper);
  CHECK_FALSE(again->auto_smoother);
  CHECK_FALSE(names_key(kirari::test::scratch_root() / "kirari-play-missing.toml", "video", "auto_smoother"));
  std::filesystem::remove(path);
}

TEST_CASE("play.toml: two launches, each only rewrites the keys it changed (P2.14)", "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-two.toml";
  std::filesystem::remove(path);
  REQUIRE(kirari::app::play::save_settings(path, kirari::app::play::PlaySettings{}));
  auto ours = kirari::app::play::load_settings(path);
  REQUIRE(ours);
  // The other launch rewrites the file: the volume changes.
  kirari::app::play::PlaySettings theirs = *ours;
  theirs.volume = 0.25F;
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << kirari::app::play::format_settings(theirs);
  }
  ours->audio_delay_ms = 120;
  REQUIRE(kirari::app::play::save_settings(path, *ours));
  const auto merged = kirari::app::play::load_settings(path);
  REQUIRE(merged);
  CHECK(merged->audio_delay_ms == 120);
  CHECK(merged->volume == Catch::Approx(0.25F));
  std::filesystem::remove(path);
}

}  // namespace
}  // namespace kirari::app::play
