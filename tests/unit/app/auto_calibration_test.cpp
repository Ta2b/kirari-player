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
constexpr CalibrationFacts kAuto{.auto_preset = true, .today = kToday};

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
  CHECK(calibration_due(std::nullopt, kHost, {.auto_preset = true, .wished = false, .today = kToday}) ==
        CalibrationDue::None);
  // A postponement dated after today (a clock set back) does not hold.
  postponed.postponed_on = kToday + 30;
  CHECK(calibration_due(std::nullopt, kHost, postponed) == CalibrationDue::Missing);
  CHECK(today_days() > kToday);  // the clock reads days since 1970, not seconds
  CHECK(today_days() < kToday + 365 * 100);
}

TEST_CASE("Auto's own calibration keeps the wizard's tastes, on any display", "[auto_calibration]") {
  const kirari::core::Settings unset;
  CHECK(wish_of(unset, {}) == CalibrationWish{});
  // Kept in settings.toml: they decide, whatever the calibrations tried (a new display has none).
  kirari::core::Settings smooth_off;
  keep_wish(smooth_off, {.span = true, .rife = false});
  CHECK(smooth_off.calibration_span == true);
  CHECK(smooth_off.calibration_rife == false);
  CHECK(wish_of(smooth_off, {}) == CalibrationWish{.span = true, .rife = false});
  CHECK(wish_of(smooth_off, {followed_here()}) == CalibrationWish{.span = true, .rife = false});
  CHECK(stored_wish(smooth_off, "/nonexistent/kirari") == CalibrationWish{.span = true, .rife = false});
  CHECK(stored_wish(unset, "/nonexistent/kirari") == CalibrationWish{});
  // Written by an older version: the stages the newest calibration of any display tried.
  CHECK(wish_of(unset, {followed_here()}) == CalibrationWish{});
  MachineCalibration sharp_only = followed_here();
  sharp_only.tried = {{.chain = {.span = true, .rife = false, .height = 720}, .holds = true},
                      {.chain = {.span = true, .rife = false, .height = 1080}, .holds = false}};
  CHECK(wish_of(unset, {sharp_only, followed_here()}) == CalibrationWish{.span = true, .rife = false});
  MachineCalibration smooth_only = followed_here();
  smooth_only.tried = {{.chain = {.span = false, .rife = true, .height = 0}, .holds = true}};
  CHECK(wish_of(unset, {smooth_only}) == CalibrationWish{.span = false, .rife = true});
  // A search that wanted both always tries SPAN + RIFE first, even if only a lighter chain was kept.
  MachineCalibration both = followed_here();
  both.tried = {{.chain = {.span = true, .rife = true, .height = 360}, .holds = false},
                {.chain = {.span = false, .rife = true, .height = 0}, .holds = false},
                {.chain = {.span = true, .rife = false, .height = 360}, .holds = true}};
  CHECK(wish_of(unset, {both}) == CalibrationWish{});
  MachineCalibration empty = followed_here();
  empty.tried.clear();
  CHECK(wish_of(unset, {empty, sharp_only}) == CalibrationWish{.span = true, .rife = false});
}
