// The session and the threads' refusals: fatal or not, failure or end of episode, reopening on a size change
// (split out of session_test.cpp, 800-line rule).
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <spdlog/sinks/callback_sink.h>
#include <spdlog/sinks/null_sink.h>

#include "app/play/session/session.h"
#include "app/play/ui/visible_error.h"
#include "core/log.h"
#include "doubles.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

using test::FakeClock;
using test::FakeScreen;
using test::FakeStages;

struct Rig {
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session;

  explicit Rig(SessionConfig config = {}) : session(std::move(config), stages, screen, clock) {}
};

// Keeps the lines logged while it lives.
class CapturedLog {
 public:
  CapturedLog() {
    install_log_sinks(
        {std::make_shared<spdlog::sinks::callback_sink_mt>([this](const spdlog::details::log_msg& msg) {
          lines.emplace_back(msg.payload.begin(), msg.payload.end());
        })},
        spdlog::level::info);
  }
  CapturedLog(const CapturedLog&) = delete;
  CapturedLog& operator=(const CapturedLog&) = delete;
  CapturedLog(CapturedLog&&) = delete;
  CapturedLog& operator=(CapturedLog&&) = delete;
  ~CapturedLog() {
    install_log_sinks({std::make_shared<spdlog::sinks::null_sink_mt>()}, spdlog::level::info);
  }
  std::vector<std::string> lines;
};

TEST_CASE("A fatal refusal from a thread stops playback and is shown", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  rig.session.handle(
      StageRefusal{.stage = "gpu", .refusal = {RefusalCode::ThreadFailed, "boum"}, .fatal = true});
  CHECK(rig.session.finished());
  REQUIRE(rig.session.refusals().size() == 1);
  CHECK(rig.session.refusals()[0] == "gpu: ThreadFailed boum");
}

// The report copied while the video plays only has the log to say why there are no subtitles.
TEST_CASE("A refusal is in the log as soon as it arrives, once if it repeats", "[app][session]") {
  Rig rig;
  const CapturedLog log;
  rig.session.handle(
      StageRefusal{.stage = "subs", .refusal = {RefusalCode::TrackUnavailable, "image subtitles"}});
  REQUIRE(log.lines.size() == 1);
  CHECK(log.lines[0] == "subs: TrackUnavailable image subtitles");
  // A render refused at each frame does not write as many lines.
  for (int k = 0; k < 100; ++k)
    rig.session.handle(StageRefusal{
        .stage = "subs", .refusal = {RefusalCode::LibassFailed, std::format("frame at {} µs", k * 41'708)}});
  CHECK(log.lines.size() == 2);
  // Every cause stays in the log, where the statistics keep the last three.
  for (const char* cause : {"a", "b", "c"})
    rig.session.handle(StageRefusal{.stage = "source", .refusal = {RefusalCode::SeekFailed, cause}});
  CHECK(log.lines.size() == 6);  // the 99 repetitions are counted
  CHECK(rig.session.refusals().size() == 3);
}

TEST_CASE("The count of a refusal that comes back until playback ends is in the log", "[app][session]") {
  Rig rig;
  const CapturedLog log;
  for (int k = 0; k < 240; ++k)
    rig.session.handle(StageRefusal{
        .stage = "subs", .refusal = {RefusalCode::LibassFailed, std::format("frame at {} µs", k * 41'708)}});
  CHECK(log.lines.size() == 1);
  rig.session.end();
  REQUIRE(log.lines.size() == 2);
  CHECK(log.lines.back().contains("239 more times"));
}

TEST_CASE("A fatal refusal is a failure, not an end of episode; a non-fatal refusal is not",
          "[app][session]") {
  Rig rig;
  rig.session.handle(StageRefusal{.stage = "audio", .refusal = {RefusalCode::AudioDecodeFailed, "paquet"}});
  CHECK_FALSE(rig.session.failure().has_value());
  CHECK_FALSE(rig.session.finished());
  rig.session.handle(
      StageRefusal{.stage = "source", .refusal = {RefusalCode::DecodeFailed, "lecture"}, .fatal = true});
  rig.session.handle(
      StageRefusal{.stage = "gpu", .refusal = {RefusalCode::ThreadFailed, "boum"}, .fatal = true});
  CHECK(rig.session.finished());
  REQUIRE(rig.session.failure().has_value());
  CHECK(rig.session.failure()->code == RefusalCode::DecodeFailed);  // the first, the cause
  CHECK(rig.session.failure()->detail == "source: lecture");
}

TEST_CASE("The fallen subtitle thread cuts the subtitles, not the video (B31-14)", "[app][session]") {
  SessionConfig config;
  config.subtitles = true;
  Rig rig(std::move(config));
  rig.session.handle(StageRefusal{.stage = "subs", .refusal = {RefusalCode::ThreadFailed, "std::bad_alloc"}});
  CHECK_FALSE(rig.session.finished());
  CHECK_FALSE(rig.session.failure().has_value());
  const auto notice = rig.session.take_notice();
  REQUIRE(notice.has_value());
  CHECK(notice->key == kSubtitlesLostKey);
}

TEST_CASE("Unreadable subtitles are said on screen, the video goes on (E52-06)", "[app][session]") {
  SessionConfig config;
  config.subtitles = true;
  Rig rig(std::move(config));
  rig.session.handle(
      StageRefusal{.stage = "subs", .refusal = {RefusalCode::SubtitleUnreadable, "Episode 01.ass: read"}});
  CHECK_FALSE(rig.session.finished());
  const auto notice = rig.session.take_notice();
  REQUIRE(notice.has_value());
  CHECK(notice->code == RefusalCode::SubtitleUnreadable);
}

TEST_CASE("Malformed subtitles are said on screen too (F32-05)", "[app][session]") {
  SessionConfig config;
  config.subtitles = true;
  Rig rig(std::move(config));
  rig.session.handle(
      StageRefusal{.stage = "subs", .refusal = {RefusalCode::SubtitleFormat, "x.srt: no cue", false}});
  CHECK_FALSE(rig.session.finished());
  const auto notice = rig.session.take_notice();
  REQUIRE(notice.has_value());
  CHECK(notice->code == RefusalCode::SubtitleFormat);
}

// A Blu-ray remux on a PC without an audio output: the subtitles' notice does not hide the sound's.
TEST_CASE("No sound and no subtitles are both told on screen", "[app][session]") {
  Rig rig;
  rig.session.handle(StageRefusal{.stage = "audio",
                                  .refusal = {.code = RefusalCode::AudioDeviceUnavailable,
                                              .detail = "no audio output: playing without sound",
                                              .recoverable = true}});
  rig.session.handle(StageRefusal{.stage = "subs",
                                  .refusal = {.code = RefusalCode::TrackUnavailable,
                                              .detail = "image subtitles (hdmv_pgs_subtitle) not supported",
                                              .recoverable = true,
                                              .key = std::string(kImageSubtitlesKey)}});
  const auto sound = rig.session.take_notice();
  REQUIRE(sound.has_value());
  CHECK(sound->code == RefusalCode::AudioDeviceUnavailable);
  const auto subtitles = rig.session.take_notice();
  REQUIRE(subtitles.has_value());
  CHECK(subtitles->key == kImageSubtitlesKey);
  CHECK_FALSE(rig.session.take_notice().has_value());
}

TEST_CASE("A change in the source's size stops the session and requests reopening", "[app][session]") {
  kirari::app::play::FrenchUi french;
  Rig rig;
  CHECK_FALSE(rig.session.resize_asked());
  rig.session.handle(StageRefusal{.stage = "gpu", .refusal = {RefusalCode::SourceResized, "1920x1080"}});
  CHECK(rig.session.resize_asked());
  CHECK(rig.session.finished());
  CHECK_FALSE(rig.session.failure().has_value());  // a reopening, not a failure
}

// The source abandons playback (NAS unplugged) with a recoverable refusal, then returns the end of the
// stream. This is not the end of the video: a failure, which does not chain to the next episode.
TEST_CASE("An end of stream after playback was abandoned is a failure, not an end of episode",
          "[app][session]") {
  Rig rig;
  Refusal lost{RefusalCode::DecodeFailed, "lecture d'un paquet, après 6 essais"};
  lost.recoverable = true;
  rig.session.handle(StageRefusal{.stage = "source", .refusal = lost});
  CHECK_FALSE(rig.session.failure().has_value());  // the frames already decoded still go through
  rig.session.handle(StreamEnded{.epoch = rig.session.epoch()});
  REQUIRE(rig.session.failure().has_value());
  CHECK(rig.session.failure()->code == RefusalCode::DecodeFailed);
  CHECK(rig.session.failure()->detail == "source: lecture d'un paquet, après 6 essais");
}

TEST_CASE("A read the source abandons is not announced as playback going on", "[app][session]") {
  Rig rig;
  Refusal lost{RefusalCode::IoFailed, "packet read, after 9 attempts"};
  lost.recoverable = true;
  rig.session.handle(StageRefusal{.stage = "source", .refusal = lost});
  CHECK_FALSE(rig.session.take_notice().has_value());
}

TEST_CASE("A seek after an abandoned read reads the file again: the failure goes", "[app][session]") {
  Rig rig(SessionConfig{.duration_us = 600'000'000});
  Refusal lost{RefusalCode::IoFailed, "packet read, after 9 attempts"};
  lost.recoverable = true;
  rig.session.handle(StageRefusal{.stage = "source", .refusal = lost});
  rig.session.handle(StreamEnded{.epoch = rig.session.epoch()});
  REQUIRE(rig.session.failure().has_value());
  rig.session.command(cmd::Seek{.target_us = 60'000'000});
  CHECK_FALSE(rig.session.failure().has_value());
  // A fatal failure stays, whatever the seeks.
  rig.session.handle(
      StageRefusal{.stage = "gpu", .refusal = {RefusalCode::DeviceLost, "lost"}, .fatal = true});
  rig.session.command(cmd::Seek{.target_us = 30'000'000});
  CHECK(rig.session.failure().has_value());
}

TEST_CASE("A real end of stream stays an end of episode", "[app][session]") {
  Rig rig;
  rig.session.handle(StageRefusal{.stage = "audio", .refusal = {RefusalCode::AudioDecodeFailed, "paquet"}});
  rig.session.handle(StreamEnded{.epoch = rig.session.epoch()});
  CHECK_FALSE(rig.session.failure().has_value());
}

// A gpu stage that fails keeps its code; DeviceLost reaches playback as is (message, restart).
TEST_CASE("A lost device stays DeviceLost for playback", "[app][session]") {
  Rig rig;
  Refusal lost{RefusalCode::DeviceLost, "contexte CUDA perdu"};
  lost.key = std::string(kFatalStageKey);
  rig.session.handle(StageRefusal{.stage = "gpu", .refusal = lost, .fatal = true});
  CHECK(rig.session.finished());
  REQUIRE(rig.session.failure().has_value());
  CHECK(rig.session.failure()->code == RefusalCode::DeviceLost);
}

// The screen that lost its device stops the session instead of freezing the image.
TEST_CASE("A display without a device stops the session on DeviceLost", "[app][session]") {
  Rig rig;
  rig.screen.lost = Refusal{RefusalCode::DeviceLost, "appareil Vulkan perdu"};
  auto record = rig.session.tick(0);
  REQUIRE_FALSE(record);
  CHECK(record.error().code == RefusalCode::DeviceLost);
}

}  // namespace
}  // namespace kirari::app::play
