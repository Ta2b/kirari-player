// The full loop with the real source, audio (SDL "dummy" driver) and subs threads, a substitute gpu thread
// and a screen without a window that presents every 5 ms. The clip is generated in the test (FFV1, PCM, ASS):
// no binary in the repository.
#include "app/play/player/pipeline.h"

#include <algorithm>
#include <chrono>
#include <expected>
#include <filesystem>
#include <fstream>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_init.h>
#include <catch2/catch_test_macros.hpp>

#include "../../support/machine_lag.h"
#include "app/play/player/player_probe.h"
#include "app/play/player/source_return.h"
#include "app/play/player/wiring.h"
#include "app/play/session/audio_read.h"
#include "app/play/session/session.h"
#include "app/play/ui/visible_error.h"
#include "clip_writer.h"
#include "doubles.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

// Screen without a window at the pace of a 200 Hz screen, in real time.
struct RealtimeScreen final : Screen {
  test::FakeScreen record;
  std::vector<std::int64_t> shown_at_us;  // host, one per presentation
  OutputSize size() const override { return {640, 360}; }
  std::expected<ScreenTiming, Refusal> show(const ShowRequest& request) override {
    std::this_thread::sleep_for(5ms);
    (void)record.show(request);
    shown_at_us.push_back(host_now_us());
    return ScreenTiming{.render_us = 100, .present_us = shown_at_us.back()};
  }
  SlotFree retire(const RingFrame& frame) override { return record.retire(frame); }
  void set_fullscreen(bool on) override { record.set_fullscreen(on); }
  bool fullscreen() const override { return record.fullscreen(); }
};

std::filesystem::path clip() {
  static const auto path = media::test::write_clip(media::test::ClipSpec{
      .name = "app-pipeline.mkv",
      .frames = 50,
      .audio = {{.language = "jpn", .is_default = true}},
      .subtitles = {{.language = "fre",
                     .is_default = true,
                     .events = {{.start_ms = 0, .duration_ms = 1500, .text = "Hello"}}}},
  });
  REQUIRE(path);
  return *path;
}

// 10 s with a single line, at 8 s: neither the source nor the reading ahead reaches it from the start.
std::filesystem::path silent_clip() {
  static const auto path = media::test::write_clip(media::test::ClipSpec{
      .name = "app-pipeline-silent.mkv",
      .frames = 250,
      .audio = {{.language = "jpn", .is_default = true}},
      .subtitles = {{.language = "fre",
                     .is_default = true,
                     .events = {{.start_ms = 8000, .duration_ms = 1000, .text = "Hello"}}}},
      .interleave_subtitles = true,
  });
  REQUIRE(path);
  return *path;
}

struct Playing {
  kirari::test::MachineLag lag;
  std::unique_ptr<Pipeline> pipeline;
  RealtimeScreen screen;
  std::optional<Session> session;

  explicit Playing(const std::filesystem::path& file = clip(), std::int64_t audio_delay_us = 0) {
    SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER, "dummy", SDL_HINT_OVERRIDE);
    REQUIRE(SDL_InitSubSystem(SDL_INIT_AUDIO));
    auto opened =
        Pipeline::open(PipelineConfig{.file = file,
                                      .decoder = {.attempts = {media::HwApi::Software}},
                                      .audio_delay_us = audio_delay_us},
                       [](VideoStageInit init) { return test::PassthroughStage::start(std::move(init), 4); });
    REQUIRE(opened);
    pipeline = std::move(*opened);
    session.emplace(pipeline->session_config(), pipeline->stages(), screen, pipeline->clock());
    // The player still has work to do between the two (window, chain): the sound is already read by then.
    if (audio_delay_us != 0) std::this_thread::sleep_for(300ms);
    session->begin(host_now_us());
  }
  ~Playing() {
    session->end();
    pipeline.reset();
    SDL_QuitSubSystem(SDL_INIT_AUDIO);
  }

  // Five frames, plus those a loaded machine may have made late: the clip plays in real time, at 25 fps.
  int most_dropped() const { return 5 + static_cast<int>(lag.total() / 40ms); }

  // Main rounds until the end, or until until(); false if the timeout passes.
  template <class Until>
  bool run(Until until, std::chrono::seconds limit = 20s) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!session->finished() && !until()) {
      if (std::chrono::steady_clock::now() > deadline) return false;
      pipeline->pump();
      while (auto message = try_take(pipeline->inbox())) session->handle(std::move(*message));
      REQUIRE(session->tick(host_now_us()));
      // The player's loop waits too: one that spins is the first the scheduler makes wait on a loaded
      // machine.
      std::this_thread::sleep_for(1ms);
    }
    return true;
  }
};

std::vector<RingFrame> shown_frames(const RealtimeScreen& screen) {
  std::vector<RingFrame> frames;
  for (const auto& shown : screen.record.shown) {
    if (shown.frame && (frames.empty() || frames.back().ready_value != shown.frame->ready_value ||
                        frames.back().slot != shown.frame->slot)) {
      frames.push_back(*shown.frame);
    }
  }
  return frames;
}

// The longest time a frame stayed before the next one.
std::int64_t longest_hold_us(const RealtimeScreen& screen) {
  std::int64_t longest = 0;
  std::int64_t since = 0;
  std::int64_t pts = kNoPts;
  for (std::size_t i = 0; i < screen.record.shown.size(); ++i) {
    const auto& frame = screen.record.shown[i].frame;
    if (!frame || frame->pts_us == pts) continue;
    if (pts != kNoPts) longest = std::max(longest, screen.shown_at_us[i] - since);
    pts = frame->pts_us;
    since = screen.shown_at_us[i];
  }
  return longest;
}

TEST_CASE("End-to-end playback: frames in order, audio master, subtitles, end", "[app][pipeline]") {
  Playing playing;
  REQUIRE(playing.run([] { return false; }));
  CHECK(playing.session->finished());

  const auto frames = shown_frames(playing.screen);
  const auto& stats = playing.session->stats();
  CHECK(frames.size() + static_cast<std::size_t>(stats.dropped) == 50);
  CHECK(stats.dropped <= playing.most_dropped());
  for (std::size_t i = 1; i < frames.size(); ++i) CHECK(frames[i].pts_us > frames[i - 1].pts_us);
  bool subtitled = false;
  for (const auto& shown : playing.screen.record.shown)
    subtitled = subtitled || shown.subtitles_pts.has_value();
  CHECK(subtitled);
  // Audio leads: the last frame appears about 2 s after the first.
  CHECK(stats.frame_interval.median() > 30'000);
  CHECK(stats.frame_interval.median() < 50'000 + playing.lag.total().count());
}

// A delay that reached the sound after its first block would move the clock under the first frames.
TEST_CASE("A positive audio delay lets the picture start at its pace", "[app][pipeline]") {
  Playing playing(clip(), 600'000);
  REQUIRE(playing.run([] { return false; }));
  const auto frames = shown_frames(playing.screen);
  REQUIRE(frames.size() > 1);
  CHECK(frames.front().pts_us == 0);
  CHECK(playing.session->stats().dropped <= playing.most_dropped());
  // 50 frames at 25 fps: nothing is caught up.
  const std::vector<std::int64_t>& at_us = playing.screen.shown_at_us;
  std::int64_t first_us = 0;
  std::int64_t last_us = 0;
  for (std::size_t i = 0; i < at_us.size(); ++i) {
    const auto& frame = playing.screen.record.shown[i].frame;
    if (frame && frame->pts_us == frames.front().pts_us && first_us == 0) first_us = at_us[i];
    if (frame && frame->pts_us == frames.back().pts_us && last_us == 0) last_us = at_us[i];
  }
  CHECK(last_us - first_us > frames.back().pts_us - 200'000 - playing.lag.total().count());
}

// With the source stopped on a frame nobody takes, the packets after a hole are never read: the frame would
// wait for the sound, and the sound for the frame.
TEST_CASE("The picture goes on when the audio track has nothing to play", "[app][pipeline]") {
  std::string name;
  std::pair<std::int64_t, std::int64_t> silent_ms;
  bool ends = false;
  SECTION("it ends before the video") {
    ends = true;
    name = "app-pipeline-short-audio.mkv";
    silent_ms = {1'000, 4'000};
  }
  SECTION("it starts after the video") {
    name = "app-pipeline-late-audio.mkv";
    silent_ms = {0, 1'000};
  }
  SECTION("it has a hole") {
    name = "app-pipeline-audio-hole.mkv";
    silent_ms = {1'000, 2'000};
  }
  const auto file = media::test::write_clip(media::test::ClipSpec{
      .name = name,
      .frames = 100,
      .audio_hole_ms = silent_ms,
      .audio = {{.language = "jpn", .is_default = true}},
  });
  REQUIRE(file);
  Playing playing(*file);
  REQUIRE(playing.run([] { return false; }));
  CHECK(longest_hold_us(playing.screen) < 300'000 + playing.lag.total().count());
  CHECK(playing.session->stats().dropped <= playing.most_dropped());
  CHECK(playing.session->refusals().empty());  // nothing failed: no message
  // A sound that comes back is found, and still leads.
  const auto* clock = dynamic_cast<const LeadClock*>(&playing.pipeline->clock());
  REQUIRE(clock != nullptr);
  CHECK(clock->host_leads() == ends);
}

// Two transport streams end to end, 2 s each at 25 fps: the second one starts at second_ms.
std::filesystem::path spliced_clip(const std::string& name, int second_ms) {
  const media::test::ClipSpec first{.name = name + "-1.ts",
                                    .container = "mpegts",
                                    .codec = media::test::VideoCodec::Mpeg4,
                                    .frames = 50,
                                    .audio = {{.language = "jpn", .is_default = true, .encoder = "aac"}}};
  media::test::ClipSpec second = first;
  second.name = name + "-2.ts";
  second.video_delay = second_ms / 40;
  second.audio_start_ms = second_ms;
  const auto joined = media::test::join_clips(name + ".ts", first, second);
  REQUIRE(joined);
  return *joined;
}

bool host_leads(const Playing& playing) {
  const auto* clock = dynamic_cast<const LeadClock*>(&playing.pipeline->clock());
  REQUIRE(clock != nullptr);
  return clock->host_leads();
}

// A recording joined to another one, a download with a hole: the clock follows the file whoever leads,
// instead of living through the gap.
TEST_CASE("A jump of the file's timestamps does not freeze the picture", "[app][pipeline]") {
  Playing playing(spliced_clip("app-pipeline-jump", 32'000));
  bool screen_leads = false;
  bool seeks = false;
  SECTION("the sound leads") {}
  SECTION("the screen leads") {
    screen_leads = true;
  }
  SECTION("the screen leads, after a seek into the gap") {
    screen_leads = true;
    seeks = true;
  }
  if (screen_leads) REQUIRE(playing.pipeline->stages().set_speed(1.001));
  const auto shows_past = [&](std::int64_t pts_us) {
    const auto& shown = playing.screen.record.shown;
    return !shown.empty() && shown.back().frame && shown.back().frame->pts_us > pts_us;
  };
  if (seeks) {
    REQUIRE(playing.run([&] { return shows_past(200'000); }, 10s));
    playing.session->command(cmd::Seek{.target_us = 15'000'000});
  }
  CHECK(playing.run([&] { return shows_past(33'000'000); }, 10s));
  CHECK(host_leads(playing) == screen_leads);
  CHECK(longest_hold_us(playing.screen) < 500'000 + playing.lag.total().count());
}

// What is left of an anime without its repeated images, an MP4 with B-frames: a drawing held for seconds is
// decoded before the short images that precede it on screen, with a duration that covers them all. Such a
// file is read to its end as one stretch, no image lost and each in its time.
TEST_CASE("Images held for seconds in a file with B-frames all show in their time", "[app][pipeline]") {
  media::test::ClipSpec spec{.name = "app-pipeline-held-b.mp4",
                             .container = "mp4",
                             .codec = media::test::VideoCodec::Mpeg4,
                             .frames = 80,
                             .gop = 80,
                             .b_frames = 3,
                             .audio = {{.language = "jpn", .is_default = true, .encoder = "aac"}}};
  std::int64_t tick = 0;
  for (int n = 0; n < spec.frames; ++n) {
    spec.frame_ticks.push_back(tick);
    tick += n % 20 == 16 ? 50 : 1;  // a P-frame stays 2 s
  }
  const auto file = media::test::write_clip(spec);
  REQUIRE(file);
  Playing playing(*file);
  REQUIRE(playing.run([] { return false; }, 30s));
  CHECK(playing.session->played_out());
  const auto frames = shown_frames(playing.screen);
  const std::int64_t dropped = playing.session->stats().dropped;
  CHECK(static_cast<std::int64_t>(frames.size()) + dropped == spec.frames);
  CHECK(dropped <= playing.most_dropped());
  CHECK(std::ranges::is_sorted(frames, {}, &RingFrame::pts_us));
  CHECK(longest_hold_us(playing.screen) < 2'400'000 + playing.lag.total().count());
}

// A still picture under music, a fixed title card: the next frame is far, and its sound goes on.
TEST_CASE("A picture held for more than ten seconds is held when the screen leads", "[app][pipeline]") {
  media::test::ClipSpec spec{
      .name = "app-pipeline-held.mkv", .frames = 325, .audio = {{.language = "jpn", .is_default = true}}};
  for (int n = 0; n < spec.frames; ++n) spec.frame_ticks.push_back(n < 25 ? n : n + 300);
  const auto file = media::test::write_clip(spec);
  REQUIRE(file);
  Playing playing(*file);
  REQUIRE(playing.pipeline->stages().set_speed(1.001));
  const auto shown_pts = [&] {
    const auto& shown = playing.screen.record.shown;
    return shown.empty() || !shown.back().frame ? kNoPts : shown.back().frame->pts_us;
  };
  REQUIRE(playing.run([&] { return shown_pts() == 960'000; }));
  REQUIRE(host_leads(playing));
  CHECK_FALSE(playing.run([&] { return shown_pts() != 960'000; }, 3s));
}

TEST_CASE("The file's chapters come with their kinds, read once", "[app][pipeline]") {
  const auto file = media::test::write_clip(
      media::test::ClipSpec{.name = "app-pipeline-chapters.mkv",
                            .frames = 50,
                            .chapters = {{.start_ms = 0, .end_ms = 1000, .title = "Intro"},
                                         {.start_ms = 1000, .end_ms = 2000, .title = "Part A"}}});
  REQUIRE(file);
  const Playing playing(*file);
  const std::vector<ChapterMark> chapters = playing.pipeline->session_config().chapters;
  REQUIRE(chapters.size() == 2);
  CHECK(chapters[0].kind == ChapterKind::Opening);
  CHECK(chapters[1].kind == ChapterKind::Other);
}

TEST_CASE("External subtitles: competing with the container, by their language (P3.73)", "[app][pipeline]") {
  const std::filesystem::path video = clip();
  const std::filesystem::path srt = video.parent_path() / "app-pipeline.eng.srt";
  std::ofstream(srt) << "1\n00:00:00,000 --> 00:00:01,000\nHello\n";
  SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER, "dummy", SDL_HINT_OVERRIDE);
  REQUIRE(SDL_InitSubSystem(SDL_INIT_AUDIO));
  {
    // English wanted: the .eng.srt file goes before the container's French track.
    auto opened =
        Pipeline::open(PipelineConfig{.file = video,
                                      .decoder = {.attempts = {media::HwApi::Software}},
                                      .languages = {.audio = {"jpn"}, .subtitles = {"eng"}}},
                       [](VideoStageInit init) { return test::PassthroughStage::start(std::move(init), 4); });
    REQUIRE(opened);
    CHECK((*opened)->tracks().subtitle_selected == kExternalSubtitleBase);
    // The dialog opens in the video's folder: the file chosen there may be in the menu already.
    const std::size_t listed = (*opened)->tracks().subtitles.size();
    const auto respelled = std::filesystem::absolute(srt).parent_path() / "." / srt.filename();
    CHECK((*opened)->add_subtitle_file(respelled) == kExternalSubtitleBase);
    CHECK((*opened)->tracks().subtitles.size() == listed);
    CHECK((*opened)->add_subtitle_file("/elsewhere/other.srt") == kExternalSubtitleBase + 1);
    CHECK((*opened)->tracks().subtitles.size() == listed + 1);
  }
  SDL_QuitSubSystem(SDL_INIT_AUDIO);
  std::filesystem::remove(srt);
}

TEST_CASE("The statistics name software decoding in the interface's language", "[app][pipeline]") {
  Playing playing;
  CHECK(plain_text(playing.pipeline->describe().front()).ends_with("Decoder: software"));
  const FrenchUi french;
  CHECK(plain_text(playing.pipeline->describe().front()).ends_with("logiciel"));
}

// An external index kept from another opening (a file dropped from elsewhere, the previous episode) no longer
// exists here; the opening forgets it instead of dereferencing a missing track.
TEST_CASE("External subtitles: a kept index that no longer exists is forgotten (A13-01)", "[app][pipeline]") {
  SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER, "dummy", SDL_HINT_OVERRIDE);
  REQUIRE(SDL_InitSubSystem(SDL_INIT_AUDIO));
  {
    auto opened =
        Pipeline::open(PipelineConfig{.file = clip(),
                                      .decoder = {.attempts = {media::HwApi::Software}},
                                      .subtitle_track = std::optional<int>(kExternalSubtitleBase + 5)},
                       [](VideoStageInit init) { return test::PassthroughStage::start(std::move(init), 4); });
    REQUIRE(opened);
    CHECK((*opened)->tracks().subtitle_selected != kExternalSubtitleBase + 5);
  }
  SDL_QuitSubSystem(SDL_INIT_AUDIO);
}

TEST_CASE("Paused, the line a negative delay reaches is drawn once read", "[app][pipeline]") {
  Playing playing(silent_clip());
  REQUIRE(playing.run([&] { return playing.session->stats().new_frames >= 5; }));
  playing.session->command(cmd::Pause{});
  playing.session->set_subtitle_delay(-8'200'000);
  CHECK(playing.run([&] { return playing.screen.record.shown.back().subtitles_drawn; }, 5s));
}

TEST_CASE("Ctrl+right reaches a line the playback has not read yet", "[app][pipeline]") {
  Playing playing(silent_clip());
  REQUIRE(playing.run([&] { return playing.session->stats().new_frames >= 5; }));
  SECTION("paused") {
    playing.session->command(cmd::Pause{});
  }
  SECTION("playing") {}
  playing.session->command(cmd::SubtitleSeek{.direction = 1});
  CHECK(playing.run(
      [&] {
        const auto& shown = playing.screen.record.shown.back();
        return shown.subtitles_drawn && shown.frame && shown.frame->pts_us >= 8'000'000;
      },
      5s));  // far less than playing up to it
}

// A Blu-ray remux: a PGS track in French, and nothing the player can draw.
std::filesystem::path image_subtitles_clip(bool with_text) {
  using Tracks = std::vector<media::test::SubtitleSpec>;
  const media::test::SubtitleSpec image{.language = "fre", .image = true};
  const media::test::SubtitleSpec text{.language = "fre",
                                       .events = {{.start_ms = 0, .duration_ms = 500, .text = "Hello"}}};
  const auto path = media::test::write_clip(media::test::ClipSpec{
      .name = with_text ? "app-pipeline-pgs-text.mkv" : "app-pipeline-pgs.mkv",
      .frames = 10,
      .audio = {{.language = "jpn", .is_default = true}},
      .subtitles = with_text ? Tracks{image, text} : Tracks{image},
  });
  REQUIRE(path);
  return *path;
}

TEST_CASE("Image subtitles alone are told on screen, unless nobody asked for subtitles", "[app][pipeline]") {
  SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER, "dummy", SDL_HINT_OVERRIDE);
  REQUIRE(SDL_InitSubSystem(SDL_INIT_AUDIO));
  PipelineConfig config{.file = image_subtitles_clip(false),
                        .decoder = {.attempts = {media::HwApi::Software}},
                        .languages = {.presets = {{.audio = "jpn", .subtitles = "fre"}}}};
  bool told = false;
  SECTION("French wanted, the French track is an image one") {
    told = true;
  }
  SECTION("French chosen by hand on the previous episode") {
    config.languages = {};
    config.manual.subtitles = TrackLike{.language = "fre"};
    told = true;
  }
  SECTION("turned off by hand") {
    config.manual.subtitles = std::optional<TrackLike>();
  }
  SECTION("a preset without subtitles") {
    config.languages.presets = {{.audio = "jpn", .subtitles = ""}};
  }
  SECTION("the chain reopens on the same file") {
    config.subtitle_track = std::optional<int>();
  }
  SECTION("a text track of the same language plays") {
    config.file = image_subtitles_clip(true);
  }
  {
    auto opened = Pipeline::open(
        config, [](VideoStageInit init) { return test::PassthroughStage::start(std::move(init), 4); });
    REQUIRE(opened);
    RealtimeScreen screen;
    Session session((*opened)->session_config(), (*opened)->stages(), screen, (*opened)->clock());
    while (auto message = try_take((*opened)->inbox())) session.handle(std::move(*message));
    const std::optional<Refusal> notice = session.take_notice();
    CHECK(notice.has_value() == told);
    if (notice) CHECK(notice->key == kImageSubtitlesKey);
    session.end();
  }
  SDL_QuitSubSystem(SDL_INIT_AUDIO);
}

// The two sound tracks of a file whose Japanese one, the default, has no decoder in the player.
TEST_CASE("An audio track without a decoder leaves its place to the next one, and says so",
          "[app][pipeline]") {
  SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER, "dummy", SDL_HINT_OVERRIDE);
  REQUIRE(SDL_InitSubSystem(SDL_INIT_AUDIO));
  const auto path = media::test::write_clip(media::test::ClipSpec{
      .name = "app-pipeline-unread-audio.mkv",
      .frames = 25,
      .audio = {{.language = "jpn", .is_default = true, .encoder = "adpcm_ms"}, {.language = "eng"}}});
  REQUIRE(path);
  PipelineConfig config{.file = *path, .decoder = {.attempts = {media::HwApi::Software}}};
  bool told = true;
  SECTION("by the default flag") {}
  SECTION("by the languages") {
    config.languages.presets = {{.audio = "jpn", .subtitles = ""}};
  }
  SECTION("chosen by hand on the previous episode") {
    config.languages.presets = {{.audio = "eng", .subtitles = ""}};
    config.manual.audio = TrackLike{.language = "jpn"};
  }
  SECTION("the readable track is the one wanted: nothing to say") {
    config.languages.presets = {{.audio = "eng", .subtitles = ""}};
    told = false;
  }
  SECTION("the chain reopens on the same file: already said") {
    config.audio_track = 2;
    told = false;
  }
  {
    auto opened = Pipeline::open(
        config, [](VideoStageInit init) { return test::PassthroughStage::start(std::move(init), 4); });
    REQUIRE(opened);
    CHECK((*opened)->tracks().audio_selected == 2);
    RealtimeScreen screen;
    Session session((*opened)->session_config(), (*opened)->stages(), screen, (*opened)->clock());
    while (auto message = try_take((*opened)->inbox())) session.handle(std::move(*message));
    const std::optional<Refusal> notice = session.take_notice();
    CHECK(notice.has_value() == told);
    if (notice) CHECK(notice->key == kAudioReplacedKey);
    session.end();
  }
  SDL_QuitSubSystem(SDL_INIT_AUDIO);
}

// A broadcast that carries its mobile program before the main one, whose picture is the one played.
TEST_CASE("The sound that plays is the one of the picture's program", "[app][pipeline]") {
  SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER, "dummy", SDL_HINT_OVERRIDE);
  REQUIRE(SDL_InitSubSystem(SDL_INIT_AUDIO));
  const auto path =
      media::test::write_clip(media::test::ClipSpec{.name = "app-pipeline-two-programs.ts",
                                                    .container = "mpegts",
                                                    .codec = media::test::VideoCodec::Mpeg2,
                                                    .frames = 25,
                                                    .extra_videos = {{320, 180}},
                                                    .extra_videos_first = true,
                                                    .audio = {{.language = "jpn", .encoder = "aac"},
                                                              {.language = "fre", .encoder = "aac"},
                                                              {.language = "jpn", .encoder = "aac"},
                                                              {.language = "eng", .encoder = "aac"}},
                                                    .programs = {{0, 2, 3}, {1, 4, 5}}});
  REQUIRE(path);
  const auto demuxer = media::Demuxer::open(*path);
  REQUIRE(demuxer);
  const auto sound = [&](int program, std::string_view language) {
    for (const media::TrackInfo& track : demuxer->tracks())
      if (track.kind == media::TrackKind::Audio && track.language == language &&
          track.programs == std::vector<int>{program})
        return track.index;
    return -1;
  };
  REQUIRE(sound(1, "jpn") >= 0);
  PipelineConfig config{.file = *path, .decoder = {.attempts = {media::HwApi::Software}}, .languages = {}};
  int expected = sound(2, "jpn");
  SECTION("without a wanted language") {}
  SECTION("by the languages") {
    config.languages.presets = {{.audio = "eng", .subtitles = ""}};
    expected = sound(2, "eng");
  }
  SECTION("a wanted language that only the other program has") {
    config.languages.presets = {{.audio = "fre", .subtitles = ""}};
  }
  SECTION("chosen by hand on an earlier video, at the place the other program has here") {
    config.manual.audio = TrackLike{.language = "jpn", .index = sound(1, "jpn")};
  }
  SECTION("chosen by hand on an earlier video, in a language only the other program has") {
    config.manual.audio = TrackLike{.language = "fre"};
  }
  SECTION("the other program's, chosen by hand on this video, which reopens") {
    config.audio_track = sound(1, "fre");
    expected = sound(1, "fre");
  }
  {
    auto opened = Pipeline::open(
        config, [](VideoStageInit init) { return test::PassthroughStage::start(std::move(init), 4); });
    REQUIRE(opened);
    CHECK((*opened)->tracks().audio_selected.value_or(-1) == expected);
    CHECK((*opened)->tracks().audio.size() == 4);  // the menu and the shortcut still offer them all
  }
  // The sound read apart (subtitle sync, openings) is the same as the one heard.
  auto apart = open_audio(*path, {});
  REQUIRE(apart);
  CHECK(apart->track.index == sound(2, "jpn"));
  SDL_QuitSubSystem(SDL_INIT_AUDIO);
}

TEST_CASE("The probe knows a video filmed at 29.97i, and its openings do not measure it again",
          "[app][pipeline]") {
  const auto file = media::test::write_clip({.name = "app-pipeline-native-30i.mkv",
                                             .width = 96,
                                             .height = 64,
                                             .frames = 100,
                                             .frame_rate = {30'000, 1'001},
                                             .gop = 3,
                                             .shot_frames = 41,
                                             .shot_lumas = {40, 110, 180, 75, 145},
                                             .fields = media::test::Fields::Native});
  REQUIRE(file);
  constexpr media::Rational kFilmed{30'000, 1'001};
  constexpr media::Rational kFilm{24'000, 1'001};
  // The preset, the ring and the engines are chosen from this track: the assumed telecine prepared them
  // twice.
  auto probed = probe_once(*file);
  REQUIRE(probed);
  CHECK(probed->frame_rate == kFilmed);
  CHECK_FALSE(probed->inverse_telecine);

  const auto opened_rate = [&](std::optional<media::TrackInfo> known) {
    const auto read = Pipeline::read_source({.file = *file, .probed = std::move(known)});
    REQUIRE(read);
    return read->demuxer.track(*read->choice.video)->frame_rate;
  };
  CHECK(opened_rate(*probed) == kFilmed);
  CHECK(opened_rate(std::nullopt) == kFilmed);
  // Another answer shows where the opening takes it from.
  probed->inverse_telecine = true;
  probed->frame_rate = kFilm;
  CHECK(opened_rate(*probed) == kFilm);
}

// An unfinished download: the header announces 20 s, the file holds the first ones.
TEST_CASE("A cut file ends with its last frame, and says where", "[app][pipeline]") {
  const auto whole = media::test::write_clip(media::test::ClipSpec{
      .name = "app-pipeline-whole.mkv", .frames = 500, .audio = {{.language = "jpn", .is_default = true}}});
  REQUIRE(whole);
  const std::filesystem::path cut = whole->parent_path() / "app-pipeline-cut.mkv";
  std::filesystem::copy_file(*whole, cut, std::filesystem::copy_options::overwrite_existing);
  std::filesystem::resize_file(cut, std::filesystem::file_size(cut) / 10);
  {
    Playing playing(cut);
    const auto began = std::chrono::steady_clock::now();
    REQUIRE(playing.run([] { return false; }));
    CHECK(std::chrono::steady_clock::now() - began < 8s);  // about 2 s of video and the grace
    REQUIRE(playing.session->cut_short_at());
    CHECK(*playing.session->cut_short_at() > 1'000'000);
    CHECK(*playing.session->cut_short_at() < 4'000'000);
    CHECK_FALSE(playing.session->failure());
  }
  std::filesystem::remove(cut);
}

// A share or a USB disk that comes back after the wake-up: the chain reopens on a file still away.
TEST_CASE("A file missing at the reopening after a sleep is waited for", "[app][pipeline]") {
  const std::filesystem::path away = clip().parent_path() / "app-pipeline-away.mkv";
  std::filesystem::remove(away);
  const PipelineConfig config{.file = away};
  const auto read = [&config] { return Pipeline::read_source(config); };

  // The first opening refuses at once.
  CHECK_FALSE(read_until_back(0ms, {}, read));
  std::jthread back([&away] {
    std::this_thread::sleep_for(600ms);
    const std::filesystem::path part = away.parent_path() / "app-pipeline-away.part";
    std::filesystem::copy_file(clip(), part, std::filesystem::copy_options::overwrite_existing);
    std::filesystem::rename(part, away);
  });
  {
    // Windows refuses to remove a file that is still open.
    const auto found = read_until_back(20s, {}, read);
    back.join();
    REQUIRE(found);
    CHECK(found->choice.video);
  }
  std::filesystem::remove(away);
}

TEST_CASE("The wait for a file ends with its last refusal, on a stop, or at once if nothing can heal",
          "[app][pipeline]") {
  int reads = 0;
  RefusalCode code = RefusalCode::MediaUnreadable;
  const auto refused = [&]() -> std::expected<int, Refusal> {
    ++reads;
    return refuse(code, "refusal " + std::to_string(reads));
  };
  const auto lasting = read_until_back(300ms, {}, refused);
  REQUIRE_FALSE(lasting);
  CHECK(reads >= 2);
  CHECK(lasting.error().detail == "refusal " + std::to_string(reads));

  reads = 0;
  std::stop_source stop;
  std::jthread closing([&stop] {
    std::this_thread::sleep_for(50ms);
    stop.request_stop();
  });
  const auto began = std::chrono::steady_clock::now();
  CHECK_FALSE(read_until_back(20s, stop.get_token(), refused));
  CHECK(std::chrono::steady_clock::now() - began < 5s);

  for (const RefusalCode lasting_code : {RefusalCode::TrackUnavailable, RefusalCode::Cancelled}) {
    reads = 0;
    code = lasting_code;
    CHECK_FALSE(read_until_back(20s, {}, refused));
    CHECK(reads == 1);
  }
}

// A group's sign left open to five minutes over two seconds of video.
TEST_CASE("A line left open past the end does not lengthen the picture and the sound", "[app][pipeline]") {
  const auto file = media::test::write_clip(media::test::ClipSpec{
      .name = "app-pipeline-open-line.mkv",
      .frames = 50,
      .audio = {{.language = "jpn", .is_default = true}},
      .subtitles = {{.language = "fre",
                     .is_default = true,
                     .events = {{.start_ms = 1000, .duration_ms = 299'000, .text = "Hello"}}}}});
  REQUIRE(file);
  const Playing playing(*file);
  const SessionConfig config = playing.pipeline->session_config();
  CHECK(config.duration_us == 300'000'000);
  CHECK(config.played_duration_us == 2'000'000);
}

TEST_CASE("Subtitle colours are read as the picture's, guessed with the edges the file hides",
          "[app][pipeline][crop]") {
  // 960x720 is high definition, BT.709; the 960x544 shown would be read as BT.601.
  const auto file = media::test::write_clip(media::test::ClipSpec{.name = "app-pipeline-hidden-bars.mkv",
                                                                  .width = 960,
                                                                  .height = 720,
                                                                  .frames = 2,
                                                                  .hidden_edges = {88, 88, 0, 0}});
  REQUIRE(file);
  const Playing playing(*file);
  const SessionConfig config = playing.pipeline->session_config();
  CHECK(config.video_height == 544);
  REQUIRE(config.video_matrix);
  CHECK(config.video_matrix->matrix == ColorMatrix::Bt709);
}

// The queue outlives the track it opens on: opened on a mono commentary, it folded every stereo track chosen
// afterwards into one channel.
TEST_CASE("Audio output: its channels are the device's, whatever the first track", "[app][pipeline]") {
  const media::TrackInfo mono{.kind = media::TrackKind::Audio, .sample_rate = 48'000, .channels = 1};
  const media::TrackInfo surround{.kind = media::TrackKind::Audio, .sample_rate = 44'100, .channels = 6};
  const audio::AudioDevice headphones{.id = 1, .name = "Headphones", .channels = 2, .sample_rate = 48'000};
  // 0: left to the queue, which takes the device's (audio::queue_channels).
  CHECK(output_request(mono, "", headphones).channels == 0);
  CHECK(output_request(surround, "", headphones).channels == 0);
  CHECK(output_request(mono, "", std::nullopt).channels == 0);
  // The rate stays the device's when it is known, otherwise the track's.
  CHECK(output_request(surround, "Headphones", headphones).sample_rate == 48'000);
  CHECK(output_request(surround, "Headphones", headphones).device == "Headphones");
  CHECK(output_request(surround, "", std::nullopt).sample_rate == 44'100);
}

TEST_CASE("Seek during playback: new epoch, frames of the target", "[app][pipeline]") {
  Playing playing;
  REQUIRE(playing.run([&] { return playing.session->stats().new_frames >= 5; }));
  playing.session->command(cmd::Seek{.target_us = 1'200'000});
  REQUIRE(playing.run([&] {
    const auto frames = shown_frames(playing.screen);
    return !frames.empty() && frames.back().epoch == 1 && frames.back().pts_us >= 1'400'000;
  }));
  const auto frames = shown_frames(playing.screen);
  const auto first_new = std::ranges::find_if(frames, [](const RingFrame& f) { return f.epoch == 1; });
  REQUIRE(first_new != frames.end());
  CHECK(first_new->pts_us == 1'200'000);
  REQUIRE(playing.run([] { return false; }));  // then the end of the file
}

}  // namespace
}  // namespace kirari::app::play
