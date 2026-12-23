// SDL3 queue: an SDL_AudioStream bound to the chosen output device (the system's by default).
//
// The played position is measured without a race: SDL calls on_device_request with the stream's lock held,
// just before pulling frames, and pushed_ only changes under that same lock. Frames consumed = pushed - still
// queued.
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <SDL3/SDL_audio.h>
#include <SDL3/SDL_error.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_log.h>

#include "audio/converter.h"
#include "audio/devices.h"
#include "audio/log.h"
#include "audio/shaper.h"
#include "audio/sink.h"
#include "core/clock.h"
#include "core/types.h"

namespace kirari::audio {
namespace {

// --- Audio subsystem ---

std::unexpected<Refusal> refuse_sdl(std::string_view call) {
  return refuse(RefusalCode::AudioDeviceUnavailable, std::format("{}: {}", call, SDL_GetError()));
}

// SDL's audio subsystem; SDL counts the initializations itself.
class AudioSubsystem {
 public:
  // The stream is a movie for the system (PipeWire, PulseAudio), not a game: correct role and routing.
  AudioSubsystem() {
    SDL_SetHint(SDL_HINT_AUDIO_DEVICE_STREAM_ROLE, "Movie");
    ready_ = SDL_InitSubSystem(SDL_INIT_AUDIO);
  }
  ~AudioSubsystem() {
    if (ready_) SDL_QuitSubSystem(SDL_INIT_AUDIO);
  }
  AudioSubsystem(const AudioSubsystem&) = delete;
  AudioSubsystem& operator=(const AudioSubsystem&) = delete;
  bool ready() const { return ready_; }
  // A driver that could not start at launch (PipeWire not ready yet) is retried.
  bool retry() {
    if (!ready_) ready_ = SDL_InitSubSystem(SDL_INIT_AUDIO);
    return ready_;
  }

 private:
  bool ready_ = false;
};

// PulseAudio and PipeWire open a device with the queue's channels and mix for it: while it is open, its own
// ones cannot be read (they are read before, listed_), and SDL sees no change of format when the default
// output moves.
#ifdef SDL_PLATFORM_LINUX
constexpr bool kOpensAtQueueChannels = true;
#else
constexpr bool kOpensAtQueueChannels = false;
#endif

// Queue rate when neither the request nor the device states one (dormant queue).
constexpr int kDormantRate = 48'000;

// --- The SDL queue ---

class SdlSink final : public AudioSink {
 public:
  SdlSink() = default;
  SdlSink(const SdlSink&) = delete;
  SdlSink& operator=(const SdlSink&) = delete;
  // Closing the device waits for the end of a running callback.
  ~SdlSink() override {
    if (watching_) SDL_RemoveEventWatch(&on_event, this);
    close_device();
    if (stream_ != nullptr) SDL_DestroyAudioStream(stream_);
  }

  std::expected<void, Refusal> open(const OutputRequest& request);

  bool ready() const override { return stream_ != nullptr; }
  PcmFormat format() const override { return format_; }
  std::expected<void, Refusal> put(std::span<const float> samples) override;
  std::int64_t pushed_frames() const override { return pushed_; }
  DeviceReading reading() const override;
  std::int64_t latency_frames() const override;
  void set_paused(bool paused) override;
  void release() override {
    if (paused_) close_device();
  }
  // The gain goes through the postmix callback (ramp, soft limiter beyond 1); without it, through SDL's.
  void set_gain(float gain) override {
    gain_.store(gain);
    if (!postmix_ && stream_ != nullptr) SDL_SetAudioStreamGain(stream_, gain);
  }
  float gain() const override { return gain_.load(); }
  void set_ratio(double ratio) override {
    ratio_ = ratio;
    if (stream_ != nullptr) SDL_SetAudioStreamFrequencyRatio(stream_, static_cast<float>(ratio));
  }
  double ratio() const override { return ratio_; }
  std::int64_t clear() override;
  void on_demand(std::function<void(const DeviceReading&)> callback) override;
  void on_removed(std::function<void()> callback) override {
    const std::scoped_lock lock(removed_mutex_);
    removed_ = std::move(callback);
  }
  void on_returned(std::function<void()> callback) override {
    const std::scoped_lock lock(removed_mutex_);
    returned_ = std::move(callback);
  }
  void on_reformatted(std::function<void()> callback) override {
    const std::scoped_lock lock(removed_mutex_);
    reformatted_ = std::move(callback);
  }
  bool moved() override;
  std::expected<void, Refusal> reopen_default() override;
  std::expected<void, Refusal> reopen_chosen() override;
  std::expected<void, Refusal> reopen_in_place() override;
  bool on_fallback() const override { return !request_.device.empty() && on_default_; }

  // Device thread, stream lock held by SDL.
  void notify_demand() const;
  // Device thread, just before sending to the hardware: gain, ramps, limiter, then the pause it was asked
  // for.
  void shape(const SDL_AudioSpec& spec, float* buffer, int bytes);

 private:
  // Pausing: asked for, the device's next buffer fades out before it.
  enum class Flow : std::uint8_t { Paused, Playing, Pausing };

  std::int64_t consumed_locked() const;
  // The chosen device, if it is there: SDL no longer lists one that has just been removed.
  std::optional<SDL_AudioDeviceID> chosen_device() const;
  std::expected<void, Refusal> open_stream(SDL_AudioDeviceID device_id);
  // Opens device_id, paused, and puts the stream on it.
  std::expected<void, Refusal> attach(SDL_AudioStream* stream, SDL_AudioDeviceID device_id);
  // The device is given back; the stream stays, with what it holds.
  void close_device() {
    if (const SDL_AudioDeviceID logical = device_.exchange(0); logical != 0) SDL_CloseAudioDevice(logical);
  }
  // The device given back, or today's default output; on_removed is called if it is gone.
  bool take_device_back();
  // 0: the chosen device is not there.
  SDL_AudioDeviceID output_device() const {
    return on_default_ ? SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK : chosen_device().value_or(0);
  }
  // The device's own channels are not the queue's; asked while it is closed (kOpensAtQueueChannels).
  bool other_channels(SDL_AudioDeviceID device_id) const;
  // The channels of every device, while none is open.
  void list_devices() {
    if (kOpensAtQueueChannels && on_default_) listed_ = playback_devices();
  }
  // The device the queue is on, to the log, when it differs from the last one told.
  void tell_output(bool on_default);
  // The name of the physical device under the queue now; empty: none.
  std::string device_name() const;
  bool left_its_device() const {
    const std::string name = device_name();
    return !name.empty() && name != opened_on_;
  }
  // Replaces the stream with a new one on device_id; the old one stays in place if the new one does not open.
  std::expected<void, Refusal> reopen(SDL_AudioDeviceID device_id);
  // SDL thread that posts the event: SDL_EVENT_AUDIO_DEVICE_REMOVED or SDL_EVENT_AUDIO_DEVICE_FORMAT_CHANGED
  // of the open logical device, or SDL_EVENT_AUDIO_DEVICE_ADDED of a device that carries the chosen device's
  // name.
  static bool SDLCALL on_event(void* sink, SDL_Event* event);
  void call_locked(const std::function<void()>& callback);

  AudioSubsystem subsystem_;
  OutputRequest request_;
  SDL_AudioStream* stream_ = nullptr;  // null: dormant queue
  PcmFormat format_;
  std::int64_t pushed_ = 0;  // written under the stream's lock, by the audio thread alone
  std::function<void(const DeviceReading&)> demand_;
  std::atomic<SDL_AudioDeviceID> device_{0};  // the stream's logical device, read by on_event; 0: none open
  std::string opened_on_;                     // the name of its physical device at the opening
  std::string told_;                          // tell_output's last line
  std::vector<AudioDevice> listed_;           // each device's own channels, read while it was closed
  std::atomic<float> gain_{1.0F};             // gain target, read by the postmix callback
  std::atomic<Flow> flow_{Flow::Paused};      // what the device does, written by both threads
  std::atomic<bool> fade_in_{false};          // the next buffer fades in
  std::atomic<bool> cut_{false};              // the queue was dropped since the last buffer
  std::atomic<bool> night_{false};            // night mode, read by the postmix callback
  OutputShaper shaper_;                       // for the postmix callback only
  bool postmix_ = false;                      // the postmix callback is set
  double ratio_ = 1.0;
  bool paused_ = true;
  bool on_default_ = true;  // the sound goes to the default output (chosen, or fallback)
  bool watching_ = false;
  std::mutex removed_mutex_;
  std::function<void()> removed_;
  std::function<void()> returned_;
  std::function<void()> reformatted_;
};

// --- SDL callbacks ---

void SdlSink::call_locked(const std::function<void()>& callback) {
  if (!callback) return;
  try {
    callback();
  } catch (...) {  // NOLINT(bugprone-empty-catch): no exception goes up into SDL
  }
}

bool SDLCALL SdlSink::on_event(void* sink, SDL_Event* event) {
  auto* self = static_cast<SdlSink*>(sink);
  const bool audio_event = event->type == SDL_EVENT_AUDIO_DEVICE_REMOVED ||
                           event->type == SDL_EVENT_AUDIO_DEVICE_ADDED ||
                           event->type == SDL_EVENT_AUDIO_DEVICE_FORMAT_CHANGED;
  if (!audio_event || event->adevice.recording) return true;  // adevice only has meaning for these types
  if (event->type == SDL_EVENT_AUDIO_DEVICE_REMOVED && event->adevice.which == self->device_.load()) {
    const std::scoped_lock lock(self->removed_mutex_);
    self->call_locked(self->removed_);
  } else if (event->type == SDL_EVENT_AUDIO_DEVICE_FORMAT_CHANGED &&
             event->adevice.which == self->device_.load()) {
    // When the system's default output changes, SDL moves the logical devices opened on it and only says so
    // here: no device is removed.
    const std::scoped_lock lock(self->removed_mutex_);
    self->call_locked(self->reformatted_);
  } else if (event->type == SDL_EVENT_AUDIO_DEVICE_ADDED && !self->request_.device.empty()) {
    // The chosen device comes back (headphones plugged back in, amplifier turned back on).
    const char* name = SDL_GetAudioDeviceName(event->adevice.which);
    if (name != nullptr && self->request_.device == name) {
      const std::scoped_lock lock(self->removed_mutex_);
      self->call_locked(self->returned_);
    }
  }
  return true;  // the event continues on its way
}

void SDLCALL on_device_request(void* sink, SDL_AudioStream* /*stream*/, int /*additional*/, int /*total*/) {
  static_cast<const SdlSink*>(sink)->notify_demand();
}

void SDLCALL on_postmix(void* sink, const SDL_AudioSpec* spec, float* buffer, int bytes) {
  static_cast<SdlSink*>(sink)->shape(*spec, buffer, bytes);
}

// Above 100% the gain is followed by the soft limiter, instead of the mixer's hard clipping; likewise when
// SDL must mix the queue down to fewer channels; the gain changes through a kRampMs ramp, and a
// sound that restarts (resume, flush, new queue) fades in.
void SdlSink::shape(const SDL_AudioSpec& spec, float* buffer, int bytes) {
  if (spec.channels <= 0 || bytes <= 0) return;
  const std::span<float> samples{buffer, static_cast<std::size_t>(bytes) / sizeof(float)};
  // SDL calls the postmix on silence too while the queue is dry (after a seek): the fade waits for the sound,
  // otherwise it passes on the silence and the sound restarts with a click.
  const bool sound = std::ranges::any_of(samples, [](float sample) { return sample != 0.0F; });
  const bool pausing = flow_.load() == Flow::Pausing;
  shaper_.process(samples, {.channels = spec.channels,
                            .sample_rate = spec.freq,
                            .gain = gain_.load(),
                            .fade_in = sound && fade_in_.exchange(false),
                            .fade_out = pausing,
                            .cut = cut_.exchange(false),
                            .force_limit = mix_may_clip(format_.channels, spec.channels),
                            .night = night_.load()});
  if (!pausing) return;
  // Paused here and not by the audio thread, which would let more buffers go by, silenced, hence lost. If it
  // resumed in the meantime, its resume may have come before this pause: it is redone.
  const SDL_AudioDeviceID logical = device_.load();
  SDL_PauseAudioDevice(logical);
  if (Flow expected = Flow::Pausing; !flow_.compare_exchange_strong(expected, Flow::Paused)) {
    fade_in_.store(true);
    SDL_ResumeAudioDevice(logical);
  }
}

// --- Opening and reopening ---

std::optional<SDL_AudioDeviceID> SdlSink::chosen_device() const {
  if (request_.device.empty()) return std::nullopt;
  const auto found = resolve_device(playback_devices(), request_.device);
  if (!found || found->name != request_.device) return std::nullopt;
  return found->id;
}

// Log: the dormant queue says why, once; the player announces it and retries.
std::expected<void, Refusal> SdlSink::open(const OutputRequest& request) {
  request_ = request;
  night_.store(request.night);
  const std::shared_ptr<spdlog::logger> log = make_logger();
  // The chosen device if it still exists, otherwise the system default (followed by SDL when it changes).
  SDL_AudioDeviceID device_id = SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK;
  std::optional<Refusal> unavailable;
  SDL_AudioSpec preferred{};
  if (!subsystem_.ready()) {
    unavailable = refuse_sdl("SDL_InitSubSystem(SDL_INIT_AUDIO)").error();
  } else {
    device_id = chosen_device().value_or(device_id);
    if (!SDL_GetAudioDeviceFormat(device_id, &preferred, nullptr)) {
      unavailable = refuse_sdl("SDL_GetAudioDeviceFormat").error();
      preferred = {};
    }
  }
  const auto format =
      checked({.sample_rate = request.sample_rate != 0 ? request.sample_rate
                              : preferred.freq != 0    ? preferred.freq
                                                       : kDormantRate,
               .channels = request.channels != 0 ? request.channels : queue_channels(preferred.channels)});
  if (!format) return std::unexpected(format.error());
  format_ = *format;
  on_default_ = device_id == SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK;
  list_devices();
  if (!unavailable) {
    if (auto opened = open_stream(device_id); !opened) unavailable = opened.error();
  }
  if (unavailable) {
    log->warn("audio output unavailable at startup ({}): queue idle, retried at regular intervals",
              unavailable->detail);
  }
  watching_ = SDL_AddEventWatch(&on_event, this);
  return {};
}

std::expected<void, Refusal> SdlSink::open_stream(SDL_AudioDeviceID device_id) {
  const SDL_AudioSpec spec{
      .format = SDL_AUDIO_F32, .channels = format_.channels, .freq = format_.sample_rate};
  // SDL converts to the device's real format if needed.
  SDL_AudioStream* opened = SDL_CreateAudioStream(&spec, &spec);
  if (opened == nullptr) return refuse_sdl("SDL_CreateAudioStream");
  if (auto attached = attach(opened, device_id); !attached) {
    SDL_DestroyAudioStream(opened);
    return attached;
  }
  stream_ = opened;
  if (ratio_ != 1.0) SDL_SetAudioStreamFrequencyRatio(stream_, static_cast<float>(ratio_));
  return {};
}

// The stream is not SDL_OpenAudioDeviceStream's, which is destroyed with its device: this one can leave it
// and go back to it (release).
std::expected<void, Refusal> SdlSink::attach(SDL_AudioStream* stream, SDL_AudioDeviceID device_id) {
  const SDL_AudioSpec spec{
      .format = SDL_AUDIO_F32, .channels = format_.channels, .freq = format_.sample_rate};
  const SDL_AudioDeviceID logical = SDL_OpenAudioDevice(device_id, &spec);
  if (logical == 0) return refuse_sdl("SDL_OpenAudioDevice");
  SDL_PauseAudioDevice(logical);  // before the stream is there: nothing is played yet
  postmix_ = SDL_SetAudioPostmixCallback(logical, &on_postmix, this);
  // Without a postmix callback: SDL's gain, hard clipping beyond 1.
  SDL_SetAudioStreamGain(stream, postmix_ ? 1.0F : gain_.load());
  if (!postmix_)
    make_logger()->warn("SDL_SetAudioPostmixCallback: {} (gain without limiter or ramp)", SDL_GetError());
  if (!SDL_BindAudioStream(logical, stream)) {
    auto refused = refuse_sdl("SDL_BindAudioStream");
    SDL_CloseAudioDevice(logical);
    return refused;
  }
  device_.store(logical);
  opened_on_ = device_name();
  paused_ = true;
  flow_.store(Flow::Paused);
  cut_.store(false);
  fade_in_.store(true);  // the sound fades in
  tell_output(device_id == SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK);
  return {};
}

void SdlSink::tell_output(bool on_default) {
  SDL_AudioSpec device{};
  int buffer_frames = 0;
  if (!SDL_GetAudioDeviceFormat(device_.load(), &device, &buffer_frames)) return;
  const char* driver = SDL_GetCurrentAudioDriver();
  std::string line = describe_output({.driver = driver != nullptr ? driver : "",
                                      .sample_rate = device.freq,
                                      .channels = device.channels,
                                      .buffer_frames = buffer_frames,
                                      .on_default = on_default,
                                      .chosen = !request_.device.empty()});
  if (line == told_) return;
  told_ = std::move(line);
  make_logger()->info("audio output: {}", told_);
}

bool SdlSink::take_device_back() {
  list_devices();
  const auto attached = attach(stream_, output_device());
  if (attached) return true;
  make_logger()->warn("audio device given back, not found again: {}", attached.error().detail);
  const std::scoped_lock lock(removed_mutex_);
  call_locked(removed_);
  return false;
}

bool SdlSink::other_channels(SDL_AudioDeviceID device_id) const {
  SDL_AudioSpec own{};
  return request_.channels == 0 && SDL_GetAudioDeviceFormat(device_id, &own, nullptr) &&
         queue_channels(own.channels) != format_.channels;
}

// The new stream first; if it does not open, the old one stays in place (a removed device that no longer
// plays anything, instead of a null stream for the whole video). The player retries later
// (PlayerConfig::reopen_retry_us).
std::expected<void, Refusal> SdlSink::reopen(SDL_AudioDeviceID device_id) {
  SDL_AudioStream* old = stream_;
  const SDL_AudioDeviceID old_device = device_.load();
  device_.store(0);
  const bool had_postmix = postmix_;
  const bool was_paused = paused_;
  if (old != nullptr) {
    SDL_SetAudioStreamGetCallback(old, nullptr, nullptr);  // waits for the end of a callback
    // The old stream no longer touches the shaper (the wait above and this one cover a running callback) and
    // no longer plays what the new one will replay.
    if (old_device != 0) SDL_PauseAudioDevice(old_device);
    if (old_device != 0 && had_postmix) SDL_SetAudioPostmixCallback(old_device, nullptr, nullptr);
  }
  // The queue takes the new device's channels: SDL would otherwise mix 5.1 to stereo itself, with a
  // normalized matrix (front −10.6 dB), where libswresample keeps the levels (converter.cpp). The player
  // converts what it holds (AudioOutput::reopen, AudioPlayer::adopt_output).
  const PcmFormat old_format = format_;
  if (request_.channels == 0) {
    SDL_AudioSpec preferred{};
    if (SDL_GetAudioDeviceFormat(device_id, &preferred, nullptr) && preferred.channels > 0)
      format_.channels = queue_channels(preferred.channels);
  }
  if (auto opened = open_stream(device_id); !opened) {
    format_ = old_format;
    device_.store(old_device);
    postmix_ = had_postmix;
    if (old != nullptr) {
      if (old_device != 0 && had_postmix) SDL_SetAudioPostmixCallback(old_device, &on_postmix, this);
      if (old_device != 0 && !was_paused) {
        fade_in_.store(true);
        flow_.store(Flow::Playing);
        SDL_ResumeAudioDevice(old_device);
      }
      if (demand_) SDL_SetAudioStreamGetCallback(old, &on_device_request, this);
    }
    return opened;  // stream_ kept
  }
  if (old != nullptr) {
    if (old_device != 0) SDL_CloseAudioDevice(old_device);
    SDL_DestroyAudioStream(old);
  }
  on_default_ = device_id == SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK;
  if (demand_) SDL_SetAudioStreamGetCallback(stream_, &on_device_request, this);
  return {};
}

std::expected<void, Refusal> SdlSink::reopen_default() {
  if (stream_ == nullptr && !subsystem_.retry()) return refuse_sdl("SDL_InitSubSystem(SDL_INIT_AUDIO)");
  return reopen(chosen_device().value_or(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK));
}

// The sound is on the default output because the chosen device had disappeared; it comes back.
std::expected<void, Refusal> SdlSink::reopen_chosen() {
  if (request_.device.empty() || !on_default_ || stream_ == nullptr) {
    return std::unexpected(Refusal{RefusalCode::AudioDeviceUnavailable, "no chosen device to reopen"});
  }
  const std::optional<SDL_AudioDeviceID> chosen = chosen_device();
  if (!chosen) return std::unexpected(Refusal{RefusalCode::AudioDeviceUnavailable, "chosen device missing"});
  return reopen(*chosen);
}

std::string SdlSink::device_name() const {
  const char* name = SDL_GetAudioDeviceName(device_.load());
  return name != nullptr ? name : "";
}

// SDL moves a queue opened on the default output by itself.
bool SdlSink::moved() {
  if (!kOpensAtQueueChannels || !on_default_ || request_.channels != 0 || device_.load() == 0) return false;
  if (left_its_device()) return true;
  std::vector<AudioDevice> devices = playback_devices();
  // A device SDL was moving the queue to during the listing was read open, at the queue's channels. This
  // question waits for the end of the move, which holds the queue's device.
  SDL_AudioSpec current{};
  SDL_GetAudioDeviceFormat(device_.load(), &current, nullptr);
  if (left_its_device()) return true;
  // The queue's own device is open: it keeps what was read of it before.
  std::erase_if(devices, [this](const AudioDevice& device) { return device.name == opened_on_; });
  for (AudioDevice& device : listed_) {
    if (device.name == opened_on_) devices.push_back(std::move(device));
  }
  listed_ = std::move(devices);
  return false;
}

// Closing the device to read its own channels would stop the sound a second time, for nothing between two
// stereo outputs: those listed while it was closed decide. Not known (a device plugged in and made the
// default at once), they are followed at the next opening: a long pause, the next video.
std::expected<void, Refusal> SdlSink::reopen_in_place() {
  std::unexpected refused(Refusal{RefusalCode::AudioDeviceUnavailable, "no other channels to follow"});
  const SDL_AudioDeviceID logical = device_.load();
  if (stream_ == nullptr || request_.channels != 0) return refused;
  if (logical == 0) {  // released: the device of the resume, whose own channels can be read
    const SDL_AudioDeviceID next = output_device();
    if (next == 0 || !other_channels(next)) return refused;
    list_devices();
    return reopen(next);
  }
  // SDL opens the physical device of a logical one: a chosen device is not looked up again by its name.
  const SDL_AudioDeviceID device_id = on_default_ ? SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK : logical;
  const bool was_paused = paused_;
  if (kOpensAtQueueChannels && on_default_) {
    opened_on_ = device_name();
    if (!listed_with_other_channels(listed_, opened_on_, format_.channels)) {
      tell_output(on_default_);
      return refused;
    }
    close_device();  // reopen() reads them again
  } else if (!other_channels(device_id)) {
    tell_output(on_default_);
    return refused;
  }
  auto reopened = reopen(device_id);
  if (reopened) return reopened;
  refused = std::unexpected(std::move(reopened.error()));
  // The same queue goes on, on the device it is on now.
  if (device_.load() == 0 && take_device_back()) set_paused(was_paused);
  return refused;
}

// --- Writing, reading and flushing ---

std::expected<void, Refusal> SdlSink::put(std::span<const float> samples) {
  if (samples.empty()) return {};
  if (stream_ == nullptr) return refuse(RefusalCode::AudioDeviceUnavailable, "audio queue idle");
  const auto channels = static_cast<std::size_t>(format_.channels);
  if (samples.size() % channels != 0 || samples.size_bytes() > static_cast<std::size_t>(INT_MAX)) {
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("{} samples for {} channels", samples.size(), channels));
  }
  SDL_LockAudioStream(stream_);
  const bool queued = SDL_PutAudioStreamData(stream_, samples.data(), static_cast<int>(samples.size_bytes()));
  if (queued) pushed_ += static_cast<std::int64_t>(samples.size() / channels);
  SDL_UnlockAudioStream(stream_);
  if (!queued) return refuse_sdl("SDL_PutAudioStreamData");
  return {};
}

DeviceReading SdlSink::reading() const {
  if (stream_ == nullptr) return {.consumed_frames = pushed_, .host_us = host_now_us()};
  SDL_LockAudioStream(stream_);
  const std::int64_t consumed = consumed_locked();
  SDL_UnlockAudioStream(stream_);
  return {.consumed_frames = consumed, .host_us = host_now_us()};
}

std::int64_t SdlSink::latency_frames() const {
  if (stream_ == nullptr) return 0;
  SDL_AudioSpec device{};
  int buffer_frames = 0;
  if (!SDL_GetAudioDeviceFormat(device_.load(), &device, &buffer_frames) || device.freq <= 0) {
    return 0;
  }
  // The buffer is counted in device frames; we bring it back to queue frames.
  const double scale = static_cast<double>(format_.sample_rate) / device.freq * ratio();
  return std::llround(buffer_frames * scale);
}

void SdlSink::set_paused(bool paused) {
  if (stream_ != nullptr && !paused && device_.load() == 0) take_device_back();
  paused_ = paused;
  if (device_.load() == 0) return;
  if (!paused) {
    fade_in_.store(true);
    flow_.store(Flow::Playing);
    SDL_ResumeAudioDevice(device_.load());
  } else if (postmix_) {
    // The device thread fades its next buffer and pauses (shape).
    Flow expected = Flow::Playing;
    flow_.compare_exchange_strong(expected, Flow::Pausing);
  } else {
    SDL_PauseAudioDevice(device_.load());
  }
}

std::int64_t SdlSink::clear() {
  if (stream_ == nullptr) return pushed_;
  if (!paused_) fade_in_.store(true);  // sound cut sharply restarts with a fade
  SDL_LockAudioStream(stream_);
  const std::int64_t consumed = consumed_locked();
  SDL_ClearAudioStream(stream_);
  cut_.store(true);  // before the device thread can take a buffer of the emptied queue
  SDL_UnlockAudioStream(stream_);
  return consumed;
}

void SdlSink::on_demand(std::function<void(const DeviceReading&)> callback) {
  if (stream_ != nullptr)
    SDL_SetAudioStreamGetCallback(stream_, nullptr, nullptr);  // waits for the end of a callback
  demand_ = std::move(callback);
  if (demand_ && stream_ != nullptr) SDL_SetAudioStreamGetCallback(stream_, &on_device_request, this);
}

void SdlSink::notify_demand() const {
  if (!demand_) return;
  try {
    demand_(DeviceReading{.consumed_frames = consumed_locked(), .host_us = host_now_us()});
  } catch (...) {
    // No exception goes up into SDL's thread; the next reading will replace this one.
    SDL_LogWarn(SDL_LOG_CATEGORY_AUDIO, "kirari: audio queue measurement lost");
  }
}

std::int64_t SdlSink::consumed_locked() const {
  const int queued_bytes = SDL_GetAudioStreamQueued(stream_);
  const std::int64_t frame_bytes = std::int64_t{format_.channels} * std::int64_t{sizeof(float)};
  return pushed_ - (queued_bytes > 0 ? queued_bytes / frame_bytes : 0);
}

}  // namespace

std::expected<std::unique_ptr<AudioSink>, Refusal> open_sdl_sink(const OutputRequest& request) {
  auto sink = std::make_unique<SdlSink>();
  if (auto opened = sink->open(request); !opened) return std::unexpected(opened.error());
  return std::unique_ptr<AudioSink>(std::move(sink));
}

}  // namespace kirari::audio
