// Queue of an output device: what AudioOutput expects from SDL3. The interface separates the device from the
// rest; the tests simulate it to replay an exact consumption, to the microsecond.
#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <string>

#include "audio/pcm.h"
#include "core/types.h"

namespace kirari::audio {

// Queue reading: frames consumed by the device at host instant host_us.
struct DeviceReading {
  std::int64_t consumed_frames = 0;
  std::int64_t host_us = 0;
};

// Wanted format for the queue; 0 leaves it to the device.
struct OutputRequest {
  int sample_rate = 0;
  int channels = 0;    // 0: the device's, taken again when the queue reopens (devices.h, queue_channels)
  std::string device;  // name of the output device (devices.h); empty or gone: the system's
  bool night = false;  // night mode: dynamics tightened at the last stage (shaper.h)
};

class AudioSink {
 public:
  virtual ~AudioSink() = default;
  // False when no output could open: the queue is dormant, answers Refusal to everything and plays nothing;
  // reopen_default() wakes it when an output appears.
  virtual bool ready() const { return true; }
  // A device was chosen, but the queue plays on the system's default output (the device was missing at
  // opening): the chosen device's delay does not hold here.
  virtual bool on_fallback() const { return false; }
  // Queue input format: interleaved float32, channels in SDL3's order.
  virtual PcmFormat format() const = 0;
  virtual std::expected<void, Refusal> put(std::span<const float> samples) = 0;
  // Frames pushed since opening; never decreases, even on flush.
  virtual std::int64_t pushed_frames() const = 0;
  // Frames consumed now: pushed minus still queued.
  virtual DeviceReading reading() const = 0;
  // Device buffer, in input frames: what is consumed but not yet heard.
  virtual std::int64_t latency_frames() const = 0;
  // Resumed after release(), the queue takes the device back; without it, on_removed says so. Its channels
  // may have changed: reopen_in_place() first.
  virtual void set_paused(bool paused) = 0;
  // Paused: gives the device back to the system, which an open one keeps awake even in silence. The queue
  // keeps its content, and still accepts and drops some.
  virtual void release() = 0;
  virtual void set_gain(float gain) = 0;
  virtual float gain() const = 0;
  virtual void set_ratio(double ratio) = 0;
  virtual double ratio() const = 0;
  // Drops everything queued; the dropped frames count as consumed. Returns the frames really consumed by the
  // device at this instant.
  virtual std::int64_t clear() = 0;
  // Called on the device thread, each time it requests frames, with the exact reading of that instant. Must
  // not block.
  virtual void on_demand(std::function<void(const DeviceReading&)> callback) = 0;
  // Called, from an SDL thread, when the open device disappears (headphones unplugged). Must not block: the
  // callback only notifies the audio thread.
  virtual void on_removed(std::function<void()> callback) { static_cast<void>(callback); }
  // Called, from an SDL thread, when a playback device carries the chosen device's name (headphones plugged
  // back in). Must not block.
  virtual void on_returned(std::function<void()> callback) { static_cast<void>(callback); }
  // Called, from an SDL thread, when the format of the device under the queue changed: another default
  // output, or another setting of the same one. Must not block.
  virtual void on_reformatted(std::function<void()> callback) { static_cast<void>(callback); }
  // The queue is on another default output than the one it opened on, and SDL did not say whether its
  // channels are others: reopen_in_place() follows them. Asked once a second: otherwise, the channels of the
  // other devices are read, for the day the queue moves to one of them.
  virtual bool moved() { return false; }
  // Reopens the queue on the system's default output, or on the chosen device if it is there: an output lost
  // with every other one may come back together with them. Empty queue, paused, gain and speed kept;
  // pushed_frames() continues. To call after clear() or take_back.
  virtual std::expected<void, Refusal> reopen_default() {
    return std::unexpected(Refusal{RefusalCode::AudioDeviceUnavailable, "output cannot be reopened"});
  }
  // Reopens the queue on the chosen device (OutputRequest::device) if it is back while the sound goes to the
  // default output. Same contract as reopen_default(). Refused: nothing to reopen.
  virtual std::expected<void, Refusal> reopen_chosen() {
    return std::unexpected(Refusal{RefusalCode::AudioDeviceUnavailable, "no chosen device to reopen"});
  }
  // Reopens the queue on the device it plays on, or takes back after release(), when that device no longer
  // has the queue's channels. Same contract as reopen_default(). Refused: the channels are the same or
  // imposed, and nothing has moved.
  virtual std::expected<void, Refusal> reopen_in_place() {
    return std::unexpected(Refusal{RefusalCode::AudioDeviceUnavailable, "no other channels to follow"});
  }
};

// Opens the chosen output device, or the default one, with SDL3 (audio subsystem included). An invalid format
// is refused; a device that does not open returns a dormant queue (AudioSink::ready) that reopen_default()
// will wake.
std::expected<std::unique_ptr<AudioSink>, Refusal> open_sdl_sink(const OutputRequest& request);

}  // namespace kirari::audio
