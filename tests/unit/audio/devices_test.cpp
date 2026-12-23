// Designating the system default in the device list.
#include "audio/devices.h"

#include <vector>

#include <catch2/catch_test_macros.hpp>

using kirari::audio::AudioDevice;
using kirari::audio::describe_output;
using kirari::audio::listed_with_other_channels;
using kirari::audio::mark_default_device;
using kirari::audio::queue_channels;
using kirari::audio::resolve_device;

namespace {

std::vector<AudioDevice> devices() {
  return {{.id = 1, .name = "HDMI", .channels = 8, .sample_rate = 192'000},
          {.id = 2, .name = "USB DAC", .channels = 2, .sample_rate = 48'000},
          {.id = 3, .name = "USB DAC", .channels = 2, .sample_rate = 96'000}};
}

}  // namespace

TEST_CASE("mark_default_device: a single device, the first with that name", "[audio][devices]") {
  auto list = devices();
  mark_default_device(list, "USB DAC");
  CHECK_FALSE(list[0].is_default);
  CHECK(list[1].is_default);
  CHECK_FALSE(list[2].is_default);  // the twin is not the default too
}

TEST_CASE("mark_default_device: without a device of that name, none is the default", "[audio][devices]") {
  auto list = devices();
  mark_default_device(list, "Headset");
  for (const AudioDevice& device : list) CHECK_FALSE(device.is_default);
  mark_default_device(list, "");
  for (const AudioDevice& device : list) CHECK_FALSE(device.is_default);
  // The HDMI 7.1 at the head of the list is not taken as the default.
  CHECK_FALSE(resolve_device(list, ""));
}

// The menu's device, by its name; the first of the twins; a vanished name returns the default.
TEST_CASE("resolve_device: by its name, otherwise the system's default", "[audio][devices]") {
  auto list = devices();
  mark_default_device(list, "HDMI");
  const auto usb = resolve_device(list, "USB DAC");
  REQUIRE(usb);
  CHECK(usb->id == 2);
  const auto gone = resolve_device(list, "Headset");
  REQUIRE(gone);
  CHECK(gone->id == 1);
  mark_default_device(list, "");
  CHECK_FALSE(resolve_device(list, "Headset"));
  REQUIRE(resolve_device(list, "HDMI"));
  CHECK(resolve_device(list, "HDMI")->id == 1);
}

TEST_CASE("queue_channels: the device's, never a mono queue", "[audio][devices]") {
  CHECK(queue_channels(0) == 2);  // unknown
  CHECK(queue_channels(1) == 2);  // a headset in call mode: SDL folds by the mean, without overshoot
  CHECK(queue_channels(2) == 2);
  CHECK(queue_channels(6) == 6);
  CHECK(queue_channels(8) == 8);
  CHECK(queue_channels(16) == 8);  // beyond what SDL3 places
}

// The default output moved under a queue opened on Linux: closing the new one to ask would stop the sound.
TEST_CASE("listed_with_other_channels: only a device known to differ from the queue", "[audio][devices]") {
  const std::vector<AudioDevice> listed{
      {.name = "Headphones", .channels = 2}, {.name = "Headset", .channels = 1},
      {.name = "Amplifier", .channels = 6},  {.name = "Twin", .channels = 2},
      {.name = "Twin", .channels = 8},       {.name = "Silent", .channels = 0}};
  CHECK_FALSE(listed_with_other_channels(listed, "Headphones", 2));  // another stereo output: kept
  CHECK_FALSE(listed_with_other_channels(listed, "Headset", 2));     // its queue is never mono
  CHECK(listed_with_other_channels(listed, "Amplifier", 2));
  CHECK_FALSE(listed_with_other_channels(listed, "Amplifier", 6));
  CHECK(listed_with_other_channels(listed, "Headphones", 6));
  // Not known: the queue is kept.
  CHECK_FALSE(listed_with_other_channels(listed, "Twin", 6));
  CHECK_FALSE(listed_with_other_channels(listed, "Silent", 6));
  CHECK_FALSE(listed_with_other_channels(listed, "Just plugged in", 6));
}

TEST_CASE("describe_output: the interface, the device's own format and why it is this one",
          "[audio][devices]") {
  CHECK(
      describe_output({.driver = "pipewire", .sample_rate = 48'000, .channels = 2, .buffer_frames = 1'024}) ==
      "pipewire, 48000 Hz, 2 channels, buffer of 1024 frames (21.3 ms), system output");
  CHECK(describe_output({.driver = "wasapi",
                         .sample_rate = 44'100,
                         .channels = 6,
                         .buffer_frames = 441,
                         .on_default = false,
                         .chosen = true}) ==
        "wasapi, 44100 Hz, 6 channels, buffer of 441 frames (10.0 ms), chosen device");
  CHECK(describe_output({.driver = "alsa", .on_default = true, .chosen = true}) ==
        "alsa, system output (chosen device missing)");
}
