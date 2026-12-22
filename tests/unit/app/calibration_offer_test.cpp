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
  // A new driver branch rarely slows a card: the profile stays up to date, nothing asks for a new measure.
  CalibrationHost new_branch = kHost;
  new_branch.driver = driver(590, 1);
  CHECK(profile_state(followed_here(), new_branch, kBoth) == ProfileState::Fresh);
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

TEST_CASE("Playback announces a profile out of date because of the machine, not of the choices",
          "[calibration_offer]") {
  CHECK(machine_changed(ProfileState::OldVersion));
  CHECK(machine_changed(ProfileState::OtherCard));
  CHECK(machine_changed(ProfileState::OtherEngine));
  CHECK(machine_changed(ProfileState::OnBattery));
  // Followed, never measured (the assistant offered it), or measured before the user's own change: nothing
  // to announce, the Calibration box says it.
  CHECK_FALSE(machine_changed(ProfileState::Fresh));
  CHECK_FALSE(machine_changed(ProfileState::Missing));
  CHECK_FALSE(machine_changed(ProfileState::OtherChoices));
}

TEST_CASE("The change is announced once, whichever card a launch starts on", "[calibration_offer]") {
  const MachineCalibration measured = followed_here();
  const std::string here = change_key(ProfileState::OtherCard, kHost, measured);
  // The same change, seen again: the same key, not announced twice.
  CHECK(change_key(ProfileState::OtherCard, kHost, measured) == here);
  // A driver update, minor or a new branch, while the cause lasts: the same change, said once.
  CalibrationHost minor = kHost;
  minor.driver = driver(580, 96);
  CHECK(change_key(ProfileState::OtherCard, minor, measured) == here);
  CalibrationHost newer = kHost;
  newer.driver = driver(590);
  CHECK(change_key(ProfileState::OtherCard, newer, measured) == here);
  // Another card or engine: a new change.
  CalibrationHost other_card = kHost;
  other_card.gpu = "Intel Arc A770";
  CHECK(change_key(ProfileState::OtherCard, other_card, measured) != here);
  CalibrationHost vulkan = kHost;
  vulkan.on_cuda = false;
  CHECK(change_key(ProfileState::OtherEngine, vulkan, measured) !=
        change_key(ProfileState::OtherEngine, kHost, measured));

  // The last change announced survives the launch, beside the other keys of the file; a damaged file
  // announces again.
  const kirari::test::ScratchDir dir("calibration-offer");
  const auto file = dir / "notices.toml";
  CHECK(load_noticed(file).empty());
  REQUIRE(kirari::core::write_text_atomically(file, "[update]\nseen = \"0.9\"\n"));
  REQUIRE(save_noticed(file, here));
  CHECK(load_noticed(file) == here);
  CHECK(kirari::core::read_text_file(file)->contains("[update]"));
  REQUIRE(kirari::core::write_text_atomically(file, "[calibration\nnoticed = "));
  CHECK(load_noticed(file).empty());
}

TEST_CASE("A new profile out of date the same way is announced again", "[calibration_offer]") {
  // An update makes the profile out of date and says so; the user calibrates again; the next update makes
  // the new profile out of date the same way: a new change, Auto leaving it is said again.
  MachineCalibration before = followed_here();
  before.version = kCudaCalibrationVersion - 1;
  before.date = "2026-11-02";
  MachineCalibration again = followed_here();
  again.version = kCudaCalibrationVersion - 1;
  again.date = "2026-12-20";
  again.tried.front().fps = 48.0;
  CHECK(change_key(ProfileState::OldVersion, kHost, before) !=
        change_key(ProfileState::OldVersion, kHost, again));
  // Measured the same day, on battery then on battery again: the frame rates still tell the two apart.
  MachineCalibration second = again;
  second.tried.front().fps = 47.6;
  CHECK(change_key(ProfileState::OnBattery, kHost, again) !=
        change_key(ProfileState::OnBattery, kHost, second));
  // The same file read again: the same change.
  CHECK(change_key(ProfileState::OldVersion, kHost, again) ==
        change_key(ProfileState::OldVersion, kHost, again));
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

// F12-03: under Vulkan, "Check the kernels" off can take slower kernels: a profile measured with it checked
// is not up to date once it is unchecked; under CUDA it is not a cost per frame.
TEST_CASE("a profile measured with the kernels checked is not fresh once they are unchecked",
          "[calibration_offer]") {
  MachineCalibration vulkan = followed_here();
  vulkan.engine = "vulkan";
  vulkan.version = kCalibrationVersion;
  CalibrationHost host = kHost;
  host.on_cuda = false;
  CHECK(profile_state(vulkan, host, kBoth) == ProfileState::Fresh);
  const WantedMeasure unchecked{.kernel_check = false};
  CHECK(profile_state(vulkan, host, unchecked) == ProfileState::OtherChoices);
  host.kernel_check = false;
  CHECK(profile_state(vulkan, host, unchecked) == ProfileState::OtherChoices);
  CHECK(profile_state(followed_here(), kHost, unchecked) == ProfileState::Fresh);
  PlaySettings settings;
  settings.kernel_check = false;
  CHECK_FALSE(wanted_of(settings).kernel_check);
}

// Under Vulkan, full precision doubles SPAN's cost: a profile measured at one precision says nothing of the
// other; CUDA does not read this setting.
TEST_CASE("a Vulkan profile measured in FP16 is not fresh once the precision is FP32",
          "[calibration_offer]") {
  MachineCalibration vulkan = followed_here();
  vulkan.engine = "vulkan";
  vulkan.version = kCalibrationVersion;
  CalibrationHost host = kHost;
  host.on_cuda = false;
  const WantedMeasure full{.fast_precision = false};
  CHECK(profile_state(vulkan, host, kBoth) == ProfileState::Fresh);
  CHECK(profile_state(vulkan, host, full) == ProfileState::OtherChoices);
  host.fast_precision = false;
  CHECK(profile_state(vulkan, host, full) == ProfileState::OtherChoices);
  vulkan.fast_precision = false;
  CHECK(profile_state(vulkan, host, full) == ProfileState::Fresh);
  CHECK(profile_state(followed_here(), kHost, full) == ProfileState::Fresh);
  PlaySettings settings;
  settings.fast_precision = false;
  CHECK_FALSE(wanted_of(settings).fast_precision);
}
