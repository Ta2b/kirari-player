#include "app/play/bench/auto_calibration.h"

#include <cstdint>
#include <optional>
#include <string>

#include <catch2/catch_test_macros.hpp>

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
constexpr std::int64_t kToday = 20441;
const CalibrationFacts kAuto{.auto_preset = true, .today = kToday};

}  // namespace

TEST_CASE("Auto calibrates on its own when no measure of this machine is followed", "[auto_calibration]") {
  CHECK(calibration_due(std::nullopt, kHost, kAuto) == CalibrationDue::Missing);
  CHECK(calibration_due(followed_here(), kHost, kAuto) == CalibrationDue::None);  // a minor driver update
  MachineCalibration old = followed_here();
  old.version = kCudaCalibrationVersion - 1;  // an update changed the trials
  CHECK(calibration_due(old, kHost, kAuto) == CalibrationDue::Stale);
  MachineCalibration elsewhere = followed_here();
  elsewhere.gpu = "GTX 1080";  // a new card
  CHECK(calibration_due(elsewhere, kHost, kAuto) == CalibrationDue::Stale);
  MachineCalibration unplugged = followed_here();
  unplugged.on_battery = true;  // measured on battery, now on mains
  CHECK(calibration_due(unplugged, kHost, kAuto) == CalibrationDue::Stale);
  CalibrationHost vulkan = kHost;
  vulkan.on_cuda = false;
  CHECK(calibration_due(followed_here(), vulkan, kAuto) == CalibrationDue::Stale);
  CalibrationHost new_branch = kHost;
  new_branch.driver = driver(590, 1);
  CHECK(calibration_due(followed_here(), new_branch, kAuto) == CalibrationDue::DriverChanged);
}

TEST_CASE("Auto's own calibration: Auto only, on mains, a week after a cancel", "[auto_calibration]") {
  // Custom and the fixed presets are the user's choice: never measured behind their back.
  CHECK(calibration_due(std::nullopt, kHost, {.today = kToday}) == CalibrationDue::None);
  // On battery the card is throttled: the measure would bound Auto too low.
  CHECK(calibration_due(std::nullopt, kHost, {.auto_preset = true, .on_battery = true, .today = kToday}) ==
        CalibrationDue::None);
  // "Cancel and watch" or a failure, six days ago: not yet; seven: again.
  CalibrationFacts postponed = kAuto;
  postponed.postponed_on = kToday - (kCalibrationPostponeDays - 1);
  CHECK(calibration_due(std::nullopt, kHost, postponed) == CalibrationDue::None);
  postponed.postponed_on = kToday - kCalibrationPostponeDays;
  CHECK(calibration_due(std::nullopt, kHost, postponed) == CalibrationDue::Missing);
  // Neither SPAN nor RIFE wanted: nothing to measure, never an empty calibration every week.
  CHECK(calibration_due(std::nullopt, kHost,
                        {.auto_preset = true, .wish = {.span = false, .rife = false}, .today = kToday}) ==
        CalibrationDue::None);
  // A postponement dated after today (a clock set back) does not hold.
  postponed.postponed_on = kToday + 30;
  CHECK(calibration_due(std::nullopt, kHost, postponed) == CalibrationDue::Missing);
  CHECK(today_days() > kToday);  // the clock reads days since 1970, not seconds
  CHECK(today_days() < kToday + 365 * 100);
}

TEST_CASE("Auto measures again when the stability differs from the one measured", "[auto_calibration]") {
  CHECK(display_key(1080, 143.86) == "1080p-144hz");
  CHECK(display_key(1080, 0.0) == "1080p");
  // A postponement holds for what was to be measured: a stage ticked again or stability changed is not put
  // off by an older cancel.
  CHECK(postpone_key("1080p-144hz", {}, false, false) == "1080p-144hz/sharper+smoother");
  CHECK(postpone_key("1080p-144hz", {.span = true, .rife = false}, true, true) ==
        "1080p-144hz/sharper+steady-full");
  CHECK(postpone_key("1080p", {}, true, false) != postpone_key("1080p", {}, false, false));
  // An older file does not say: followed whatever the stability.
  CalibrationFacts steady = kAuto;
  steady.steady = true;
  CHECK(calibration_due(followed_here(), kHost, steady) == CalibrationDue::None);
  MachineCalibration without = followed_here();
  without.steady = false;
  CHECK(calibration_due(without, kHost, kAuto) == CalibrationDue::None);
  CHECK(calibration_due(without, kHost, steady) == CalibrationDue::Stale);  // "Less flicker" turned on since
  MachineCalibration with = followed_here();
  with.steady = true;
  CHECK(calibration_due(with, kHost, steady) == CalibrationDue::None);
  CHECK(calibration_due(with, kHost, kAuto) == CalibrationDue::Stale);
}

TEST_CASE("Auto measures again when the tastes differ from the ones measured", "[auto_calibration]") {
  CHECK(tried_stages(followed_here()) == CalibrationWish{});
  CalibrationFacts smooth_off = kAuto;
  smooth_off.wish = {.span = true, .rife = false};
  CHECK(calibration_due(followed_here(), kHost, smooth_off) == CalibrationDue::Stale);
  MachineCalibration sharp_only = followed_here();
  sharp_only.chosen = {.span = true, .rife = false, .height = 720};
  sharp_only.tried = {{.chain = {.span = true, .rife = false, .height = 720}, .holds = true},
                      {.chain = {.span = true, .rife = false, .height = 1080}, .holds = false}};
  CHECK(tried_stages(sharp_only) == CalibrationWish{.span = true, .rife = false});
  CHECK(calibration_due(sharp_only, kHost, smooth_off) == CalibrationDue::None);
  // Motion ticked again: the measure without RIFE no longer bounds Auto.
  CHECK(calibration_due(sharp_only, kHost, kAuto) == CalibrationDue::Stale);
}

TEST_CASE("The tastes an older version kept only in its calibrations", "[auto_calibration]") {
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
}
