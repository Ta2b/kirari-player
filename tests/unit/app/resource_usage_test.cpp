// The log's resources line gives the drift and the video memory of the open chain.
#include "app/play/player/resource_usage.h"

#include <string>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {

TEST_CASE("B33-05: drift of memory or descriptors is flagged beyond half again", "[resources]") {
  const ProcessResources first{.resident_bytes = 400ULL << 20U, .threads = 40, .handles = 100};
  CHECK(resource_drift(first, first).empty());
  CHECK(resource_drift(first, {.resident_bytes = 590ULL << 20U, .threads = 40, .handles = 149}).empty());
  const std::string memory =
      resource_drift(first, {.resident_bytes = 700ULL << 20U, .threads = 40, .handles = 100});
  CHECK(memory.find("700") != std::string::npos);
  const std::string handles =
      resource_drift(first, {.resident_bytes = 400ULL << 20U, .threads = 40, .handles = 151});
  CHECK(handles.find("151") != std::string::npos);
  CHECK(resource_drift(ProcessResources{}, first).empty());  // nothing known at the first reading
  // Threads count too, the sign of an abandoned thread.
  const std::string threads =
      resource_drift(first, {.resident_bytes = 400ULL << 20U, .threads = 61, .handles = 100});
  CHECK(threads.find("61 threads") != std::string::npos);
}

// A leak per episode stays under the threshold within each chain; against the session's first readout it
// shows on the third episode.
TEST_CASE("resources: a drift across chains is reported", "[app][resources]") {
  DriftWatch watch;
  const auto at = [](std::uint64_t mib) {
    return ProcessResources{.resident_bytes = mib << 20U, .threads = 40, .handles = 100};
  };
  CHECK(watch.add(at(400), 1).empty());
  CHECK(watch.add(at(500), 2).empty());
  const std::string third = watch.add(at(650), 3);
  CHECK(third.find("since the session's first readout") != std::string::npos);
  CHECK(third.find("650") != std::string::npos);
  // Within one chain, the chain's reference alone speaks.
  DriftWatch one;
  CHECK(one.add(at(400), 1).empty());
  CHECK(one.add(at(700), 1).find("since the session") == std::string::npos);
}

TEST_CASE("F54-02: the home screen before the first chain is not the session's reference",
          "[app][resources]") {
  DriftWatch watch;
  const auto at = [](std::uint64_t mib) {
    return ProcessResources{.resident_bytes = mib << 20U, .threads = 40, .handles = 100};
  };
  CHECK(watch.add(at(200), 0).empty());  // home screen, no chain yet
  CHECK(watch.add(at(900), 1).empty());  // a chain opens: its memory is no leak
  CHECK(watch.add(at(950), 1).empty());
}

TEST_CASE("resources: the video memory left by the closed chains is watched", "[app][resources]") {
  const auto at = [](std::uint64_t mib) {
    return ProcessResources{.resident_bytes = 400ULL << 20U,
                            .threads = 40,
                            .handles = 100,
                            .video_bytes = mib << 20U,
                            .video_total_bytes = 12282ULL << 20U};
  };
  CHECK(describe(at(1200)).find("video memory 1200 / 12282 MiB") != std::string::npos);
  CHECK(describe(ProcessResources{.threads = 40}).find("video") == std::string::npos);

  // 40 MiB lost per episode: said once the card holds half again what it held after the first chain.
  ClosingWatch closings;
  std::uint64_t taken = 1160;
  std::string told;
  while (taken < 4000 && told.empty()) told = closings.add(at(taken += 40));
  CHECK(taken == 1840);
  CHECK(told.find("video memory 1840 MiB against 1200") != std::string::npos);

  // A readout the driver did not give is neither a reference nor a rise.
  ClosingWatch late;
  CHECK(late.add(ProcessResources{.threads = 40}).empty());
  CHECK(late.add(at(1200)).empty());
  CHECK(late.add(ProcessResources{.threads = 40}).empty());
  CHECK_FALSE(late.add(at(2400)).empty());
}

TEST_CASE("resources: a heavier chain is not a video memory leak", "[app][resources]") {
  DriftWatch watch;
  const auto at = [](std::uint64_t mib) {
    return ProcessResources{.resident_bytes = 400ULL << 20U, .video_bytes = mib << 20U};
  };
  CHECK(watch.add(at(1200), 1).empty());                                    // without a network
  CHECK(watch.add(at(4800), 2).empty());                                    // an interpolation network
  CHECK(watch.add(at(7300), 2).find("video memory") != std::string::npos);  // the same chain grows
}

TEST_CASE("D55-10: Linux memory is the private part, like Windows's commit", "[resources]") {
  // VmRSS counts mapped files and GPU buffers; RssAnon + VmSwap is what the process allocated itself.
  const std::string status =
      "VmRSS:\t  900000 kB\nRssAnon:\t  300000 kB\nRssFile:\t  500000 kB\nVmSwap:\t   20000 kB\n";
  CHECK(private_bytes_from_status(status) == 320000ULL * 1024);
  CHECK(private_bytes_from_status("VmRSS:\t  900000 kB\n") == 900000ULL * 1024);  // kernel before 4.5
  CHECK(private_bytes_from_status("RssAnon:\t 10 kB\n") == 10ULL * 1024);         // no swap line
  CHECK_FALSE(private_bytes_from_status("Threads:\t12\n"));
}

}  // namespace kirari::app::play
