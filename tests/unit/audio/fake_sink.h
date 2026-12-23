// Simulated device: the test decides how many frames it consumes and when.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "audio/sink.h"
#include "core/clock.h"

namespace kirari::audio::test {

class FakeSink final : public AudioSink {
 public:
  explicit FakeSink(PcmFormat format, std::int64_t latency_frames = 0, bool keep_data = true)
      : format_(format), latency_(latency_frames), keep_data_(keep_data) {}

  bool ready() const override { return !dormant_; }
  bool on_fallback() const override { return fallback_; }
  PcmFormat format() const override { return format_; }
  std::expected<void, Refusal> put(std::span<const float> samples) override {
    if (refuse_puts_) return std::unexpected(Refusal{RefusalCode::AudioDeviceUnavailable, "device gone"});
    if (keep_data_) data_.insert(data_.end(), samples.begin(), samples.end());
    pushed_ += std::ssize(samples) / format_.channels;
    return {};
  }
  std::int64_t pushed_frames() const override { return pushed_; }
  DeviceReading reading() const override {
    return {.consumed_frames = consumed_, .host_us = real_time_ ? host_now_us() : host_us_};
  }
  std::int64_t latency_frames() const override { return latency_; }
  // Resumed after a release, the queue takes the device back; missing, it says so like a removal.
  void set_paused(bool paused) override {
    paused_ = paused;
    if (paused || !released_) return;
    take_back();
    moved_ = moved_ || known_late_;
    if (missing_) {
      paused_ = true;  // nothing plays
      remove();
    }
  }
  void release() override {
    released_ = true;
    ++releases_;
  }
  bool moved() override { return moved_; }
  void set_gain(float gain) override { gain_ = gain; }
  float gain() const override { return gain_; }
  void set_ratio(double ratio) override { ratio_ = ratio; }
  double ratio() const override { return ratio_; }
  std::int64_t clear() override {
    const std::int64_t consumed = consumed_;
    consumed_ = pushed_;
    ++clears_;
    return consumed;
  }
  void on_demand(std::function<void(const DeviceReading&)> callback) override {
    demand_ = std::move(callback);
  }
  void on_removed(std::function<void()> callback) override { removed_ = std::move(callback); }
  // Like a new queue on the chosen device if it is there, on the default output otherwise: empty, paused.
  std::expected<void, Refusal> reopen_default() override {
    ++reopens_;
    if (failed_reopens_ > 0) {  // no default output
      --failed_reopens_;
      return std::unexpected(Refusal{RefusalCode::AudioDeviceUnavailable, "no default output"});
    }
    dormant_ = false;
    released_ = false;
    fallback_ = !chosen_available_;
    consumed_ = pushed_;
    paused_ = true;
    if (next_channels_ > 0) format_.channels = next_channels_;
    return {};
  }
  // The chosen device, if it is back; otherwise a refusal, without changing anything.
  std::expected<void, Refusal> reopen_chosen() override {
    ++chosen_reopens_;
    if (!chosen_available_) {
      return std::unexpected(Refusal{RefusalCode::AudioDeviceUnavailable, "chosen device missing"});
    }
    fallback_ = false;
    released_ = false;
    consumed_ = pushed_;
    paused_ = true;
    return {};
  }
  void on_returned(std::function<void()> callback) override { returned_ = std::move(callback); }
  std::expected<void, Refusal> reopen_in_place() override {
    moved_ = false;
    if (next_channels_ == 0 || next_channels_ == format_.channels || (released_ && known_late_))
      return std::unexpected(Refusal{RefusalCode::AudioDeviceUnavailable, "same channels"});
    if (released_)
      take_back();
    else
      open_device();
    ++in_place_reopens_;
    format_.channels = next_channels_;
    consumed_ = pushed_;
    paused_ = true;
    return {};
  }
  void on_reformatted(std::function<void()> callback) override { reformatted_ = std::move(callback); }
  // The readings carry the machine's time, not that of the last play(): for a thread that waits.
  void follow_host_time() { real_time_ = true; }
  // The device is with the system, no longer with the queue.
  bool released() const { return released_; }
  int releases() const { return releases_; }
  int taken_back() const { return taken_back_; }
  // Taking a released device back, or reopening the queue in place, takes this long (the thread waits).
  void set_opening_us(std::int64_t opening_us) { opening_us_ = opening_us; }
  // The released device is no longer there when it is taken back.
  void set_missing(bool missing) { missing_ = missing; }
  // The default output changed under the queue, without SDL saying a format changed.
  void move() { moved_ = true; }
  // The default output changed during a release, which is only known once the device opens.
  void know_late() { known_late_ = true; }
  // No output opened: the queue is dormant until a successful reopening.
  void set_dormant(bool dormant) { dormant_ = dormant; }
  // Opened on the system output because the chosen device is missing.
  void set_fallback(bool fallback) { fallback_ = fallback; }
  // Another default output, or another setting of it: SDL notifies from its thread.
  void reformat() const {
    if (reformatted_) reformatted_();
  }
  int in_place_reopens() const { return in_place_reopens_; }
  // The device the next reopening lands on has this many channels (0: unchanged).
  void set_next_channels(int channels) { next_channels_ = channels; }
  // The device refuses every block, as a queue whose device disappeared without a removal event.
  void refuse_puts(bool refuse) { refuse_puts_ = refuse; }
  void set_chosen_available(bool available) { chosen_available_ = available; }
  // Headphones plugged back in: SDL notifies from its thread.
  void bring_back() const {
    if (returned_) returned_();
  }
  int chosen_reopens() const { return chosen_reopens_; }
  // The next n reopenings fail: no default output anymore, then the headphones plugged back in.
  void fail_reopens(int n) { failed_reopens_ = n; }
  // Headphones unplugged: SDL notifies from its thread.
  void remove() const {
    if (removed_) removed_();
  }
  int reopens() const { return reopens_; }

  // The device plays frames frames at nominal speed (rate ratio included), then reads the queue at instant
  // host_us. Paused, it plays nothing.
  DeviceReading play(double frames, std::int64_t host_us) {
    if (!paused_) {
      owed_ += frames * ratio_;
      const auto whole = static_cast<std::int64_t>(std::floor(owed_));
      owed_ -= static_cast<double>(whole);
      consumed_ = std::min(pushed_, consumed_ + whole);
    }
    host_us_ = host_us;
    const DeviceReading now = reading();
    if (demand_) demand_(now);
    return now;
  }

  std::span<const float> data() const { return data_; }
  bool paused() const { return paused_; }
  int clears() const { return clears_; }

 private:
  void open_device() const {
    if (opening_us_ > 0) std::this_thread::sleep_for(std::chrono::microseconds(opening_us_));
  }
  void take_back() {
    open_device();
    ++taken_back_;
    released_ = false;
  }

  PcmFormat format_;
  std::int64_t latency_;
  bool keep_data_;
  std::vector<float> data_;
  std::int64_t pushed_ = 0;
  std::int64_t consumed_ = 0;
  std::int64_t host_us_ = host_now_us();
  double owed_ = 0.0;
  bool paused_ = true;
  float gain_ = 1.0F;
  double ratio_ = 1.0;
  int clears_ = 0;
  bool refuse_puts_ = false;
  int reopens_ = 0;
  int failed_reopens_ = 0;
  int chosen_reopens_ = 0;
  std::atomic<int> in_place_reopens_{0};  // read by the test while the audio thread reopens
  std::atomic<bool> released_{false};     // read by the test while the audio thread waits
  int releases_ = 0;
  std::atomic<int> taken_back_{0};
  bool missing_ = false;
  bool known_late_ = false;
  std::int64_t opening_us_ = 0;
  bool real_time_ = false;
  bool moved_ = false;
  bool dormant_ = false;
  bool fallback_ = false;
  int next_channels_ = 0;
  bool chosen_available_ = false;
  std::function<void()> returned_;
  std::function<void()> reformatted_;
  std::function<void(const DeviceReading&)> demand_;
  std::function<void()> removed_;
};

// Master clock set by the test, as present would publish it.
class FakeMaster final : public MasterClock {
 public:
  void set(const ClockSnapshot& snapshot) { snapshot_ = snapshot; }
  ClockSnapshot snapshot() const override { return snapshot_; }

 private:
  ClockSnapshot snapshot_;
};

}  // namespace kirari::audio::test
