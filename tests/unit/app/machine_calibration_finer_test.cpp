// Calibration beyond the tier's models and the close-call replay: next to machine_calibration_test.cpp, which
// approaches the size limit.
#include <filesystem>
#include <stop_token>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/bench/machine_calibration.h"

using namespace kirari::app::play;

namespace {

template <typename Holds>
std::vector<CandidateTrial> search(Holds holds, int start_height, bool try_finer) {
  std::vector<CandidateTrial> tried;
  while (const auto chain = next_candidate(tried, start_height, try_finer)) {
    REQUIRE(tried.size() < 20);
    tried.push_back({.chain = *chain, .holds = holds(*chain)});
  }
  return tried;
}

}  // namespace

TEST_CASE("C07-03: a card that holds the highest step tries the Quality models", "[machine_calibration]") {
  using C = ChainCandidate;
  const C finer{.span = true, .rife = true, .height = 1080, .finer = true};
  // An RTX 3080 estimated as Normal (720p) holds everything: SPAN + RIFE goes up from 720 to 1080, then the
  // Quality models are tried there, and kept.
  auto tried = search([](const C&) { return true; }, 720, true);
  REQUIRE(tried.size() == 3);
  CHECK(tried.back().chain == finer);
  CHECK(best_candidate(tried) == finer);
  // They do not hold: the tier's chain stays recommended.
  tried = search([](const C& c) { return !c.finer; }, 720, true);
  CHECK(tried.back().chain == finer);
  CHECK(best_candidate(tried) == C{.span = true, .rife = true, .height = 1080});
  // The chain only holds at 720: nothing heavier is tried.
  tried = search([](const C& c) { return c.height <= 720; }, 720, true);
  for (const CandidateTrial& trial : tried) CHECK_FALSE(trial.chain.finer);
  // Models already at Quality (try_finer false): no further trial.
  tried = search([](const C&) { return true; }, 1080, false);
  CHECK(tried.size() == 1);
  // The Quality models are those of the Quality tier.
  CHECK(finer_models(true) == calibration_models(Tier::Quality, true));
  CHECK(finer_models(true) != calibration_models(Tier::Normal, true));
}

TEST_CASE("C07-03: the recommendation of the Quality models reads back and Auto follows it",
          "[machine_calibration]") {
  using C = ChainCandidate;
  const C finer{.span = true, .rife = true, .height = 1080, .finer = true};
  MachineCalibration c{.chosen = finer,
                       .tried = {{.chain = {.span = true, .rife = false, .height = 1080}, .holds = true},
                                 {.chain = {.span = true, .rife = true, .height = 1080}, .holds = true},
                                 {.chain = finer, .holds = true}},
                       .gpu = "RTX 3080",
                       .display_height = 1440,
                       .version = kCudaCalibrationVersion,
                       .models = finer_models(true),
                       .engine = "cuda"};
  const auto read = parse_calibration(format_calibration(c));
  REQUIRE(read);
  CHECK(read->chosen == finer);
  REQUIRE(read->tried.size() == 3);
  CHECK(read->tried[2].chain.finer);
  CHECK_FALSE(read->tried[1].chain.finer);
  const CalibrationHost host{.gpu = "RTX 3080", .display_height = 1440, .on_cuda = true};
  const auto followed = followed_chain(*read, host);
  REQUIRE(followed);
  CHECK(followed->height == 1080);
  CHECK(followed->span_model == kQualitySpanModel);
  CHECK(followed->rife_model == kQualityRifeModel);
  // A file from before "finer" existed reads back as before.
  const auto old = parse_calibration(
      "version = 4\nchosen = { span = true, rife = true, height = 720 }\n"
      "[[trials]]\nspan = true\nrife = true\nheight = 720\nholds = true\n");
  REQUIRE(old);
  CHECK_FALSE(old->chosen.finer);
}

TEST_CASE("C07-05: the accuracy replay counts the losses per targeted frame", "[machine_calibration]") {
  // Holds, with 0.3% of target frames lost (more than half of the 0.5% allowed): replayed.
  CandidateTrial close{.chain = {.span = true, .rife = true, .height = 720},
                       .holds = true,
                       .lost_percent = 0.25,
                       .fps = 47.9,
                       .target_fps = 48.0,
                       .lost_per_image = 0.003};
  CHECK(needs_second_run(close));
  close.lost_per_image = 0.001;  // one frame in a thousand: clear
  CHECK_FALSE(needs_second_run(close));
  // The search replays it: 0.4% of the 480 target frames in ten seconds at 60 Hz (two losses) barely holds;
  // before, 1% of presentations was needed, beyond what the verdict lets hold.
  int played = 0;
  const TrialPlayer play = [&](const ChainCandidate& chain, int,
                               bool) -> std::expected<BenchReading, kirari::Refusal> {
    BenchReading reading{.gpu = "RTX 4070 Ti", .driver = "581", .engine = "cuda"};
    reading.run = {.presents = 600, .lag_p95_us = 4000, .period_us = 16'667};
    const double fps = chain.rife ? 48.0 : 24.0;
    reading.interval_mean_us = static_cast<std::int64_t>(1e6 / fps);
    reading.new_frames = static_cast<std::int64_t>(fps * 10.0);
    if (chain.rife && chain.height == 1080) {
      ++played;
      reading.run.dropped = 2;
    }
    return reading;
  };
  const auto trials = run_calibration_trials(play, std::stop_token{}, {}, {.height = 1080});
  REQUIRE(trials);
  CHECK(played == 2);
}

TEST_CASE("the wizard's preferences bound the search (CalibrationWish)", "[machine_calibration]") {
  using C = ChainCandidate;
  const auto search_wished = [](const CalibrationWish& wish) {
    std::vector<CandidateTrial> tried;
    while (const auto chain = next_wished(tried, 720, false, wish)) {
      REQUIRE(tried.size() < 20);
      tried.push_back({.chain = *chain, .holds = true});
    }
    return tried;
  };
  // Without smoothness: SPAN alone climbs from the start step, then nothing; the best keeps SPAN without
  // RIFE.
  auto tried = search_wished({.span = true, .rife = false});
  REQUIRE_FALSE(tried.empty());
  for (const CandidateTrial& trial : tried) CHECK_FALSE(trial.chain.rife);
  CHECK(best_wished(tried, {.span = true, .rife = false}) == C{.span = true, .rife = false, .height = 1080});
  // Without sharpness: RIFE alone, one trial.
  tried = search_wished({.span = false, .rife = true});
  REQUIRE(tried.size() == 1);
  CHECK(tried[0].chain == C{.span = false, .rife = true, .height = 0});
  // Nothing wanted: nothing to try.
  CHECK(search_wished({.span = false, .rife = false}).empty());
  // A trial that does not keep the tastes is never retained, even if it held.
  const std::vector<CandidateTrial> mixed{
      {.chain = C{.span = true, .rife = true, .height = 720}, .holds = true},
      {.chain = C{.span = true, .rife = false, .height = 540}, .holds = true}};
  CHECK(best_wished(mixed, {.span = true, .rife = false}) == C{.span = true, .rife = false, .height = 540});
}

TEST_CASE("a single wanted stage still tries the Quality models", "[machine_calibration]") {
  using C = ChainCandidate;
  const auto search_wished = [](const CalibrationWish& wish, bool finer_holds) {
    std::vector<CandidateTrial> tried;
    while (const auto chain = next_wished(tried, 720, true, wish)) {
      REQUIRE(tried.size() < 20);
      tried.push_back({.chain = *chain, .holds = finer_holds || !chain->finer});
    }
    return tried;
  };
  const CalibrationWish sharp{.span = true, .rife = false};
  const CalibrationWish smooth{.span = false, .rife = true};
  const C span{.span = true, .rife = false, .height = 1080};
  const C rife{.span = false, .rife = true, .height = 0};
  C finer_span = span;
  finer_span.finer = true;
  C finer_rife = rife;
  finer_rife.finer = true;
  CHECK(best_wished(search_wished(sharp, true), sharp) == finer_span);
  CHECK(best_wished(search_wished(smooth, true), smooth) == finer_rife);
  // Tried once, not held: the level's models stay.
  CHECK(best_wished(search_wished(sharp, false), sharp) == span);
  CHECK(best_wished(search_wished(smooth, false), smooth) == rife);
  CHECK(search_wished(smooth, false).size() == 2);
  // A step under the highest: nothing heavier is tried.
  std::vector<CandidateTrial> low;
  while (const auto chain = next_wished(low, 720, true, sharp))
    low.push_back({.chain = *chain, .holds = chain->height <= 720});
  for (const CandidateTrial& trial : low) CHECK_FALSE(trial.chain.finer);
  // Only a wanted stage counts: without matrix units, the upscaler is the same at every level.
  const CalibrationModels level = calibration_models(Tier::Normal, false);
  CHECK_FALSE(moves_up(level, finer_models(false), sharp));
  CHECK(moves_up(level, finer_models(false), smooth));
  CHECK(moves_up(calibration_models(Tier::Normal, true), finer_models(true), sharp));
  CHECK_FALSE(moves_up(finer_models(true), finer_models(true), {}));
}
