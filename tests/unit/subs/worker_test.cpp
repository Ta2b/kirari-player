#include <memory>
#include <stop_token>
#include <string>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "subs/subs_messages.h"
#include "subs/subs_worker.h"
#include "support.h"

using kirari::Flush;
using kirari::RefusalCode;
using kirari::subs::AtlasReturned;
using kirari::subs::RenderRequest;
using kirari::subs::SubsInbox;
using kirari::subs::SubsWorker;
using kirari::subs::SubtitleFrame;
using kirari::subs::test::RecordingSink;

namespace {

constexpr int kReserve = static_cast<int>(kirari::subs::kMaxAtlasesInFlight);

RenderRequest at(double seconds, std::uint32_t epoch = 0) {
  return {.pts_us = static_cast<std::int64_t>(seconds * 1e6),
          .epoch = epoch,
          .target = {.width = 640, .height = 360}};
}

// The worker without its thread: the mailbox receives the returned atlases, the test passes them to it.
struct Harness {
  RecordingSink sink;
  std::shared_ptr<SubsInbox> inbox = std::make_shared<SubsInbox>(kirari::subs::kSubsInboxBounds);
  std::unique_ptr<SubsWorker> worker;

  Harness() {
    auto created =
        SubsWorker::create({}, sink, [box = inbox](std::unique_ptr<kirari::subs::SubtitleAtlas> atlas) {
          std::ignore = box->try_push(AtlasReturned{std::move(atlas)});
        });
    REQUIRE(created);
    worker = std::move(*created);
  }

  bool send(SubsInbox::Message message) { return worker->handle(std::move(message)); }

  // Passes to the worker the atlases returned to the mailbox.
  void pump() {
    std::stop_source stop;
    while (inbox->pending<AtlasReturned>() > 0) {
      auto message = inbox->wait(stop.get_token());
      REQUIRE(message);
      send(std::move(*message));
    }
  }

  void select_script(std::string_view script, std::uint32_t id = 1) {
    const kirari::subs::test::TempFile file("track.ass", script);
    send(kirari::subs::SelectTrack{.id = id, .source = kirari::subs::ExternalFile{file.path()}});
  }
};

}  // namespace

TEST_CASE("SubsWorker: one answer per request, empty without a track", "[worker]") {
  Harness harness;
  REQUIRE(harness.send(at(0.5)));
  auto frames = harness.sink.take_frames();
  REQUIRE(frames.size() == 1);
  CHECK(frames.front().atlas == nullptr);
  CHECK(frames.front().pts_us == 500'000);
}

TEST_CASE("SubsWorker: external track rendered at the requested pts", "[worker]") {
  Harness harness;
  harness.select_script(kirari::subs::test::reference_script());
  harness.send(at(0.5));
  harness.send(at(2.5));
  harness.send(at(9.0));
  auto frames = harness.sink.take_frames();
  REQUIRE(frames.size() == 3);
  kirari::subs::test::check_atlas(frames[0]);
  kirari::subs::test::check_atlas(frames[1]);
  CHECK(frames[2].atlas == nullptr);
  CHECK(harness.sink.refusals().empty());
}

TEST_CASE("SubsWorker: a rendering past the reserve waits for an atlas to come back from render",
          "[worker]") {
  Harness harness;
  harness.select_script(kirari::subs::test::numbered_script(kReserve + 4));
  for (int i = 0; i <= kReserve; ++i) harness.send(at(i + 0.5));
  std::vector<SubtitleFrame> held = harness.sink.take_frames();
  REQUIRE(held.size() == kirari::subs::kMaxAtlasesInFlight);
  CHECK(harness.worker->waiting() == 1);
  CHECK(harness.worker->atlases_in_flight() == kirari::subs::kMaxAtlasesInFlight);

  harness.send(at(kReserve + 1.5));  // the next one waits behind, in order
  CHECK(harness.worker->waiting() == 2);

  held.erase(held.begin());
  harness.pump();
  auto served = harness.sink.take_frames();
  REQUIRE(served.size() == 1);
  CHECK(served.front().pts_us == at(kReserve + 0.5).pts_us);
  kirari::subs::test::check_atlas(served.front());
  CHECK(harness.worker->waiting() == 1);

  held.clear();
  harness.pump();
  served = harness.sink.take_frames();
  REQUIRE(served.size() == 1);
  CHECK(served.front().pts_us == at(kReserve + 1.5).pts_us);
  CHECK(harness.worker->waiting() == 0);
}

TEST_CASE("SubsWorker: beyond kMaxPendingRequests, empty answer and refusal", "[worker]") {
  Harness harness;
  harness.select_script(kirari::subs::test::numbered_script(20));
  std::vector<SubtitleFrame> held;
  for (int i = 0; i < kReserve; ++i) harness.send(at(i + 0.5));
  held = harness.sink.take_frames();
  for (std::size_t i = 0; i < kirari::subs::kMaxPendingRequests; ++i) harness.send(at(10.5));
  CHECK(harness.worker->waiting() == kirari::subs::kMaxPendingRequests);
  harness.send(at(11.5));
  auto frames = harness.sink.take_frames();
  REQUIRE(frames.size() == 1);
  CHECK(frames.front().atlas == nullptr);
  REQUIRE(harness.sink.refusals().size() == 1);
  CHECK(harness.sink.refusals().front().code == RefusalCode::SubtitleBacklog);
}

TEST_CASE("SubsWorker: Flush throws away the requests of a past epoch", "[worker]") {
  Harness harness;
  harness.select_script(kirari::subs::test::numbered_script(kReserve + 4));
  for (int i = 0; i <= kReserve; ++i) harness.send(at(i + 0.5));
  std::vector<SubtitleFrame> held = harness.sink.take_frames();
  CHECK(harness.worker->waiting() == 1);

  harness.send(Flush{1});
  CHECK(harness.worker->waiting() == 0);
  harness.send(at(0.5, 0));  // arrived late: dropped without an answer
  CHECK(harness.sink.frame_count() == 0);
  held.clear();
  harness.pump();
  harness.send(at(3.5, 1));
  auto frames = harness.sink.take_frames();
  REQUIRE(frames.size() == 1);
  CHECK(frames.front().epoch == 1);

  harness.send(Flush{1});  // an epoch does not go back
  REQUIRE_FALSE(harness.sink.refusals().empty());
  CHECK(harness.sink.refusals().back().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("SubsWorker: packets of the chosen track only", "[worker]") {
  Harness harness;
  harness.send(kirari::subs::SelectTrack{.id = 7, .source = kirari::subs::TextStream{}});
  harness.send(kirari::subs::TrackPacket{.track = 7,
                                         .packet = {.start_us = 0, .duration_us = 1'000'000, .data = "Yes"}});
  harness.send(kirari::subs::TrackPacket{
      .track = 3, .packet = {.start_us = 2'000'000, .duration_us = 1'000'000, .data = "No"}});
  harness.send(at(0.5));
  harness.send(at(2.5));
  auto frames = harness.sink.take_frames();
  REQUIRE(frames.size() == 2);
  CHECK(frames[0].atlas != nullptr);
  CHECK(frames[1].atlas == nullptr);

  harness.send(
      kirari::subs::TrackPacket{.track = 7, .packet = {.start_us = 0, .duration_us = -5, .data = "x"}});
  REQUIRE(harness.sink.refusals().size() == 1);
  CHECK(harness.sink.refusals().front().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("SubsWorker: an unreadable track is refused, the next one works", "[worker]") {
  Harness harness;
  harness.send(
      kirari::subs::SelectTrack{.id = 1, .source = kirari::subs::ExternalFile{"/missing/track.srt"}});
  REQUIRE(harness.sink.refusals().size() == 1);
  CHECK(harness.sink.refusals().front().code == RefusalCode::SubtitleUnreadable);
  harness.send(kirari::subs::SelectTrack{
      .id = 2, .source = kirari::subs::AssStream{"[Script Info]\nScriptType: v4.00+\n"}});
  harness.send(kirari::subs::TrackPacket{
      .track = 2, .packet = {.start_us = 0, .duration_us = 1'000'000, .data = "0,0,Default,,0,0,0,,A"}});
  harness.send(at(0.5));
  auto frames = harness.sink.take_frames();
  REQUIRE(frames.size() == 1);
  CHECK(frames.front().atlas != nullptr);
}

TEST_CASE("SubsWorker: attached font without a system font", "[worker]") {
  const std::vector<std::byte> font = kirari::subs::test::system_font_bytes();
  if (font.empty()) SKIP("DejaVu Sans missing from the system");
  RecordingSink sink;
  const auto discard = [](std::unique_ptr<kirari::subs::SubtitleAtlas>) {};
  auto worker = SubsWorker::create({.fonts = kirari::subs::FontProvider::None}, sink, discard);
  REQUIRE(worker);
  const kirari::subs::test::TempFile file("track.ass", kirari::subs::test::reference_script());
  (*worker)->handle(kirari::subs::SelectTrack{.id = 1, .source = kirari::subs::ExternalFile{file.path()}});

  (*worker)->handle(at(0.5));
  (*worker)->handle(kirari::subs::AttachFont{.name = "DejaVuSans.ttf", .data = font});
  (*worker)->handle(at(0.6));
  auto frames = sink.take_frames();
  REQUIRE(frames.size() == 2);
  CHECK(frames[0].atlas == nullptr);  // no known font: nothing to draw
  kirari::subs::test::check_atlas(frames[1]);
}

TEST_CASE("SubsWorker: cmd::Quit stops the loop, the other commands do not", "[worker]") {
  Harness harness;
  CHECK(harness.send(kirari::Command{kirari::cmd::Pause{}}));
  CHECK_FALSE(harness.send(kirari::Command{kirari::cmd::Quit{}}));
}

// The answer went out before the track was read up to its instant (a jump, a negative delay): the requester
// learns that a line came since, or a paused video would stay without it.
TEST_CASE("SubsWorker: a line received after the answer outdates it", "[worker]") {
  Harness harness;
  harness.send(kirari::subs::SelectTrack{.id = 1, .source = kirari::subs::TextStream{}});
  const auto line = [&](double start, double duration, std::string text) {
    harness.send(
        kirari::subs::TrackPacket{.track = 1,
                                  .packet = {.start_us = static_cast<std::int64_t>(start * 1e6),
                                             .duration_us = static_cast<std::int64_t>(duration * 1e6),
                                             .data = std::move(text)}});
  };
  line(100.0, 1.0, "Before any answer");
  CHECK(harness.sink.outdated_count() == 0);

  auto request = at(105.0);  // libass draws the track's 110 s
  request.delay_us = -5'000'000;
  harness.send(kirari::subs::RenderRequest(request));
  line(100.0, 1.0, "Before any answer");  // seen again: nothing new
  line(50.0, 1.0, "Older than the previous line");
  CHECK(harness.sink.outdated_count() == 0);
  line(109.0, 3.0, "On screen");
  CHECK(harness.sink.outdated_count() == 1);
  line(109.5, 3.0, "On screen too");  // once per answer: the next one will hold both
  CHECK(harness.sink.outdated_count() == 1);

  harness.send(kirari::subs::RenderRequest(request));
  const auto frames = harness.sink.take_frames();
  REQUIRE(frames.size() == 2);
  CHECK(frames[0].rects.empty());
  CHECK_FALSE(frames[1].rects.empty());
  line(120.0, 1.0, "The next line");  // none was known: Ctrl+right needs it
  CHECK(harness.sink.outdated_count() == 2);
  harness.send(kirari::subs::RenderRequest(request));
  line(130.0, 1.0, "The one after");
  CHECK(harness.sink.outdated_count() == 2);
}
