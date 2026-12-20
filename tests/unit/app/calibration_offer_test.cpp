#include "app/play/bench/calibration_offer.h"

#include <cstdint>
#include <optional>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/file_sync.h"
#include "core/text_file.h"

using namespace kirari::app::play;

namespace {

// A driverVersion whose branch (the major, at bit 22) is major.
std::string driver(std::uint32_t major, std::uint32_t minor = 0) {
  return std::to_string((major << 22U) | (minor << 14U));
}

MachineCalibration followed_here() {
  return MachineCalibration{.chosen = {.span = true, .rife = true, .height = 720},
                            .tried = {{.chain = {.span = true, .rife = true, .height = 720}, .holds = true}},
                            .gpu = "RTX 3070",
                            .display_height = 1440,
                            .version = kCudaCalibrationVersion,
                            .engine = "cuda",
                            .driver = driver(580, 82)};
}

const CalibrationHost kHost{
    .gpu = "RTX 3070", .display_height = 1440, .on_cuda = true, .driver = driver(580, 95)};
const WantedMeasure kBoth{};
const StartupFacts kAuto{.auto_preset = true};

}  // namespace

TEST_CASE("The profile says why it is not up to date", "[calibration_offer]") {
  CHECK(profile_state(std::nullopt, kHost, kBoth) == ProfileState::Missing);
  CHECK(profile_state(followed_here(), kHost, kBoth) == ProfileState::Fresh);  // a minor driver update
  MachineCalibration old = followed_here();
  old.version = kCudaCalibrationVersion - 1;  // an update changed the engines
  CHECK(profile_state(old, kHost, kBoth) == ProfileState::OldVersion);
  MachineCalibration elsewhere = followed_here();
  elsewhere.gpu = "GTX 1080";
  CHECK(profile_state(elsewhere, kHost, kBoth) == ProfileState::OtherCard);
  // The same card on a display never measured: the file read is an older one of another display.
  CalibrationHost television = kHost;
  television.display_height = 2160;
  CHECK(profile_state(followed_here(), television, kBoth) == ProfileState::Missing);
  MachineCalibration unplugged = followed_here();
  unplugged.on_battery = true;
  CHECK(profile_state(unplugged, kHost, kBoth) == ProfileState::OnBattery);
  CalibrationHost vulkan = kHost;
  vulkan.on_cuda = false;
  CHECK(profile_state(followed_here(), vulkan, kBoth) == ProfileState::OtherEngine);
  CalibrationHost new_branch = kHost;
  new_branch.driver = driver(590, 1);
  CHECK(profile_state(followed_here(), new_branch, kBoth) == ProfileState::DriverChanged);
}

TEST_CASE("The profile measured for other choices is not up to date", "[calibration_offer]") {
  const WantedMeasure sharp_only{.wish = {.span = true, .rife = false}};
  CHECK(profile_state(followed_here(), kHost, sharp_only) == ProfileState::OtherChoices);
  MachineCalibration measured_sharp = followed_here();
  measured_sharp.chosen = {.span = true, .rife = false, .height = 720};
  measured_sharp.tried = {{.chain = {.span = true, .rife = false, .height = 720}, .holds = true},
                          {.chain = {.span = true, .rife = false, .height = 1080}, .holds = false}};
  CHECK(profile_state(measured_sharp, kHost, sharp_only) == ProfileState::Fresh);
  CHECK(profile_state(measured_sharp, kHost, kBoth) == ProfileState::OtherChoices);  // motion ticked again
  // An older file does not say its stability: up to date whatever the stability.
  const WantedMeasure steady{.steady = true};
  CHECK(profile_state(followed_here(), kHost, steady) == ProfileState::Fresh);
  MachineCalibration without = followed_here();
  without.steady = false;
  CHECK(profile_state(without, kHost, kBoth) == ProfileState::Fresh);
  CHECK(profile_state(without, kHost, steady) == ProfileState::OtherChoices);  // "Less flicker" turned on
  MachineCalibration with = followed_here();
  with.steady = true;
  CHECK(profile_state(with, kHost, steady) == ProfileState::Fresh);
  CHECK(profile_state(with, kHost, {.steady = true, .steady_full = true}) == ProfileState::OtherChoices);
}

TEST_CASE("What the settings ask to measure", "[calibration_offer]") {
  PlaySettings settings;
  settings.auto_smoother = false;
  settings.temporal_fix = TemporalFix::Strong;
  settings.temporal_fix_full = true;
  const WantedMeasure wanted = wanted_of(settings);
  CHECK(wanted.wish == CalibrationWish{.span = true, .rife = false});
  CHECK(wanted.steady);
  CHECK(wanted.steady_full);
  settings.temporal_fix = TemporalFix::Off;
  CHECK_FALSE(wanted_of(settings).steady);
}

TEST_CASE("The calibration is offered at startup in Auto, on mains, unless declined for good",
          "[calibration_offer]") {
  CHECK(offer_at_startup(ProfileState::Missing, kAuto, {}));
  CHECK(offer_at_startup(ProfileState::DriverChanged, kAuto, {}));
  CHECK_FALSE(offer_at_startup(ProfileState::Fresh, kAuto, {}));
  // Custom and the fixed presets are the user's own settings.
  CHECK_FALSE(offer_at_startup(ProfileState::Missing, {}, {}));
  // "Don't offer again".
  CHECK_FALSE(offer_at_startup(ProfileState::Missing, {.auto_preset = true, .offer = false}, {}));
  // On battery the measure would be wrong: asked at a launch on mains power.
  CHECK_FALSE(offer_at_startup(ProfileState::Missing, {.auto_preset = true, .on_battery = true}, {}));
  CHECK_FALSE(offer_at_startup(ProfileState::Missing, {.auto_preset = true, .driven = true}, {}));
  CHECK_FALSE(offer_at_startup(ProfileState::Missing, {.auto_preset = true, .wizard_ran = true}, {}));
  // Neither stage wanted: nothing to measure.
  CHECK_FALSE(offer_at_startup(ProfileState::Missing, kAuto, {.span = false, .rife = false}));
  CHECK(offer_at_startup(ProfileState::Missing, kAuto, {.span = false, .rife = true}));
}

TEST_CASE("The startup question at most once a day, whatever its answer", "[calibration_offer]") {
  constexpr std::int64_t kAsked = 1'800'000'000;
  CHECK_FALSE(asked_recently(0, kAsked));                          // never asked
  CHECK(asked_recently(kAsked, kAsked + 3600));                    // the next episode, an hour later
  CHECK_FALSE(asked_recently(kAsked, kAsked + kAskAgainSeconds));  // the next evening
  CHECK_FALSE(asked_recently(kAsked, kAsked - 60));                // a clock set back asks
  CHECK_FALSE(offer_at_startup(ProfileState::Missing, {.auto_preset = true, .asked_recently = true}, {}));

  // Its instant survives the launch, beside the other keys of the file; a damaged file asks.
  const kirari::test::ScratchDir dir("calibration-offer");
  const auto file = dir / "startup-offers.toml";
  CHECK(load_question_time(file) == 0);
  REQUIRE(kirari::core::write_text_atomically(file, "[update]\nasked = 7\n"));
  REQUIRE(save_question_time(file, kAsked));
  CHECK(load_question_time(file) == kAsked);
  CHECK(kirari::core::read_text_file(file)->contains("[update]"));
  REQUIRE(kirari::core::write_text_atomically(file, "[calibration\nasked = "));
  CHECK(load_question_time(file) == 0);
}

TEST_CASE("The tastes an older version kept only in its calibrations", "[calibration_offer]") {
  CHECK(wish_of({}) == CalibrationWish{});
  CHECK(wish_of({followed_here()}) == CalibrationWish{});
  MachineCalibration sharp_only = followed_here();
  sharp_only.tried = {{.chain = {.span = true, .rife = false, .height = 720}, .holds = true},
                      {.chain = {.span = true, .rife = false, .height = 1080}, .holds = false}};
  CHECK(wish_of({sharp_only, followed_here()}) == CalibrationWish{.span = true, .rife = false});
  MachineCalibration smooth_only = followed_here();
  smooth_only.tried = {{.chain = {.span = false, .rife = true, .height = 0}, .holds = true}};
  CHECK(wish_of({smooth_only}) == CalibrationWish{.span = false, .rife = true});
  // A search that wanted both always tries SPAN + RIFE first, even if only a lighter chain was kept.
  MachineCalibration both = followed_here();
  both.tried = {{.chain = {.span = true, .rife = true, .height = 360}, .holds = false},
                {.chain = {.span = false, .rife = true, .height = 0}, .holds = false},
                {.chain = {.span = true, .rife = false, .height = 360}, .holds = true}};
  CHECK(wish_of({both}) == CalibrationWish{});
  MachineCalibration empty = followed_here();
  empty.tried.clear();
  CHECK(wish_of({empty, sharp_only}) == CalibrationWish{.span = true, .rife = false});
  CHECK(display_key(1080, 143.86) == "1080p-144hz");
  CHECK(display_key(1080, 0.0) == "1080p");
}
