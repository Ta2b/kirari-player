#include <chrono>
#include <memory>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "subs/subs_messages.h"
#include "subs/subs_thread.h"
#include "support.h"

using kirari::subs::RenderRequest;
using kirari::subs::SubsInbox;
using kirari::subs::SubsThread;
using kirari::subs::SubtitleFrame;
using kirari::subs::test::RecordingSink;
using namespace std::chrono_literals;

namespace {

constexpr auto kTimeout = 10s;

RenderRequest at(double seconds) {
  return {.pts_us = static_cast<std::int64_t>(seconds * 1e6),
          .epoch = 0,
          .target = {.width = 640, .height = 360}};
}

}  // namespace

TEST_CASE("SubsThread: renders on its thread and returns at cmd::Quit", "[thread]") {
  RecordingSink sink;
  auto inbox = std::make_shared<SubsInbox>(kirari::subs::kSubsInboxBounds);
  auto thread = SubsThread::start({}, sink, inbox);
  REQUIRE(thread);

  const kirari::subs::test::TempFile file("track.ass", kirari::subs::test::reference_script());
  REQUIRE(
      inbox->try_push(kirari::subs::SelectTrack{.id = 1, .source = kirari::subs::ExternalFile{file.path()}}));
  REQUIRE(inbox->try_push(at(0.5)));
  REQUIRE(inbox->try_push(at(0.7)));
  REQUIRE(sink.wait_for_frames(2, kTimeout));
  const auto frames = sink.take_frames();
  kirari::subs::test::check_atlas(frames[0]);
  CHECK(frames[1].atlas == frames[0].atlas);  // unchanged: same atlas

  REQUIRE(inbox->try_push(kirari::Command{kirari::cmd::Quit{}}));
  thread->reset();  // waits for the thread to end
}

TEST_CASE("SubsThread: a rendering past the reserve waits for the return of an atlas held by render",
          "[thread]") {
  RecordingSink sink;
  auto inbox = std::make_shared<SubsInbox>(kirari::subs::kSubsInboxBounds);
  auto thread = SubsThread::start({}, sink, inbox);
  REQUIRE(thread);

  constexpr int kLines = static_cast<int>(kirari::subs::kMaxAtlasesInFlight) + 1;
  const kirari::subs::test::TempFile file("track.ass", kirari::subs::test::numbered_script(kLines));
  REQUIRE(
      inbox->try_push(kirari::subs::SelectTrack{.id = 1, .source = kirari::subs::ExternalFile{file.path()}}));
  // At most kMaxPendingRequests requests without an answer: one at a time, then the one too many.
  std::vector<SubtitleFrame> held;
  double seconds = 0.5;
  for (; held.size() < kirari::subs::kMaxAtlasesInFlight; seconds += 1.0) {
    REQUIRE(inbox->try_push(at(seconds)));
    REQUIRE(sink.wait_for_frames(1, kTimeout));
    held.push_back(std::move(sink.take_frames().front()));
  }
  REQUIRE(inbox->try_push(at(seconds)));
  std::this_thread::sleep_for(100ms);
  CHECK(sink.frame_count() == 0);

  held.erase(held.begin());  // render releases an image: its atlas comes back through the mailbox
  REQUIRE(sink.wait_for_frames(1, kTimeout));
  const auto served = sink.take_frames();
  CHECK(served.front().pts_us == at(seconds).pts_us);
  kirari::subs::test::check_atlas(served.front());
}

TEST_CASE("SubsThread: stopping the std::jthread wakes the loop", "[thread]") {
  RecordingSink sink;
  auto inbox = std::make_shared<SubsInbox>(kirari::subs::kSubsInboxBounds);
  auto thread = SubsThread::start({}, sink, inbox);
  REQUIRE(thread);
  const auto begin = std::chrono::steady_clock::now();
  thread->reset();
  CHECK(std::chrono::steady_clock::now() - begin < kTimeout);
}

TEST_CASE("SubsThread: an atlas released after the thread is simply destroyed", "[thread]") {
  RecordingSink sink;
  std::vector<SubtitleFrame> held;
  {
    auto inbox = std::make_shared<SubsInbox>(kirari::subs::kSubsInboxBounds);
    auto thread = SubsThread::start({}, sink, inbox);
    REQUIRE(thread);
    const kirari::subs::test::TempFile file("track.ass", kirari::subs::test::reference_script());
    REQUIRE(inbox->try_push(
        kirari::subs::SelectTrack{.id = 1, .source = kirari::subs::ExternalFile{file.path()}}));
    REQUIRE(inbox->try_push(at(0.5)));
    REQUIRE(sink.wait_for_frames(1, kTimeout));
    held = sink.take_frames();
  }
  REQUIRE(held.front().atlas != nullptr);
  held.clear();  // the mailbox no longer exists: no access, no leak (ASan)
}

TEST_CASE("SubsThread: refuses a missing mailbox", "[thread]") {
  RecordingSink sink;
  CHECK(SubsThread::start({}, sink, nullptr).error().code == kirari::RefusalCode::FieldMissing);
}
