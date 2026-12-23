// The system's output devices (SDL3): the list, their channels, the default one. The player opens the device
// chosen in the settings (OutputRequest::device) or the system's. The queue follows the channels of the
// device it plays on, also when the default changes (AudioSink::reopen_in_place): libswresample mixes to them
// at its levels, where SDL's normalized matrix would lower a 5.1 queue by 10.6 dB on a stereo device.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::audio {

struct AudioDevice {
  std::uint32_t id = 0;  // SDL_AudioDeviceID
  std::string name;
  int channels = 0;  // those of the device's preferred format; 0: unknown
  int sample_rate = 0;
  bool is_default = false;
};

// The playback devices, the system default marked. Empty if the audio subsystem is not ready.
std::vector<AudioDevice> playback_devices();

// Marks as default the device with this name, a single one: the first. Two identical DACs carry the same
// name, and marking both would make the choice random. Without a device of this name, none is marked: the
// first of the list is not the system default.
void mark_default_device(std::vector<AudioDevice>& devices, std::string_view default_name);

// The system default as SDL describes it (its preferred format), for when the list does not name it.
std::optional<AudioDevice> system_default_device();

// The channels of a queue on a device with this many (0: unknown): the device's, up to those SDL3 places, and
// never fewer than two. libswresample would fold stereo into a mono queue above full scale (L + R at −3 dB
// each), where SDL folds a stereo queue onto a mono device by the mean.
int queue_channels(int device_channels);

// The queue moved to the device `name`: the channels listed for it before are not those of the queue. False
// when they are not known (device not listed, or two of that name that differ).
bool listed_with_other_channels(const std::vector<AudioDevice>& devices, std::string_view name,
                                int queue_channels);

// The device a queue plays on, for the log: what a late or crackling sound may come from. Not its name, which
// may carry its owner's, in a log that is sent with a report.
struct OutputFacts {
  std::string_view driver;  // SDL's: "pipewire", "pulseaudio", "alsa", "wasapi"
  int sample_rate = 0;      // as SDL opened the device; 0: unknown, like the two below
  int channels = 0;
  int buffer_frames = 0;
  bool on_default = true;  // the system's default output
  bool chosen = false;     // a device was chosen in the settings: on the default one, it is missing
};
std::string describe_output(const OutputFacts& facts);

// The device with this name; the system's if name is empty or no longer exists.
std::optional<AudioDevice> resolve_device(const std::vector<AudioDevice>& devices, std::string_view name);

}  // namespace kirari::audio
