// Audio thread (audio_thread.h): bounds of its mailbox, credits returned to the producer, loop that passes
// each message to the player.
#include "audio/audio_thread.h"

#include <chrono>
#include <cstdint>
#include <exception>
#include <format>
#include <optional>
#include <tuple>
#include <variant>

#include <spdlog/spdlog.h>

#include "audio/log.h"
#include "core/thread_role.h"
#include "core/types.h"

namespace kirari::audio {
namespace {

constexpr std::size_t kMaxPacketBound = 4096;

// Packets, tracks, ends of stream, commands, Flush, readings, master choice. A single reading waits: the next
// one, refused, would bring nothing more.
AudioInbox::Bounds bounds(std::size_t max_packets) {
  return {max_packets, 2, 2, 32, 4, 1, 2, 1, 1, 1};
}

}  // namespace

std::expected<std::unique_ptr<AudioThread>, Refusal> AudioThread::start(std::unique_ptr<AudioOutput> output,
                                                                        AudioThreadOptions options) {
  if (!output) return refuse(RefusalCode::AudioDeviceUnavailable, "no audio output");
  if (options.max_packets < 1 || options.max_packets > kMaxPacketBound) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("audio.max_packets = {}, expected 1 to {}",
                                                            options.max_packets, kMaxPacketBound));
  }
  if (auto config = checked(options.player); !config) return std::unexpected(config.error());
  // The thread starts once the object is built: a refusal from the system destroys the object without any
  // thread having seen it.
  std::unique_ptr<AudioThread> audio(new AudioThread(std::move(output), std::move(options)));
  AudioThread* self = audio.get();
  auto thread = start_thread("audio", audio->report_,
                             [self](const std::stop_token& stop, const ThreadReport& /*report*/) {
                               set_thread_role(ThreadRole::Audio);
                               self->run(stop);
                             });
  if (!thread) return std::unexpected(std::move(thread.error()));
  audio->thread_ = std::move(*thread);
  return audio;
}

AudioThread::AudioThread(std::unique_ptr<AudioOutput> output, AudioThreadOptions options)
    : max_packets_(options.max_packets),
      credit_(std::move(options.credit)),
      inbox_(bounds(options.max_packets)),
      report_([log = make_logger(), refused = options.refused](const Refusal& refusal) {
        log->error("{}: {}", name(refusal.code), refusal.detail);
        if (refused) refused(refusal);
      }) {
  // Device thread: set the reading, nothing else. If a reading is already waiting, this one is one too many
  // and is lost harmlessly.
  output->on_demand(
      [this](const DeviceReading& reading) { std::ignore = inbox_.try_push(DeviceReading{reading}); });
  // SDL thread: only notify. A removal already pending is enough.
  output->on_removed([this] { std::ignore = inbox_.try_push(DeviceRemoved{}); });
  output->on_returned([this] { std::ignore = inbox_.try_push(DeviceReturned{}); });
  output->on_reformatted([this] { std::ignore = inbox_.try_push(DeviceReformatted{}); });
  player_ = std::make_unique<AudioPlayer>(std::move(output), options.player,
                                          PlayerEvents{.packet_released = [this] { release_packet(); },
                                                       .refused = std::move(options.refused),
                                                       .resumed = std::move(options.resumed)});
  clock_ = player_->clock();
  output_lost_.store(player_->output_lost());
}

AudioThread::~AudioThread() = default;

bool AudioThread::push_packet(AudioPacket&& packet) {
  if (in_flight_.fetch_add(1) >= max_packets_ || !inbox_.try_push(std::move(packet))) {
    in_flight_.fetch_sub(1);
    return false;
  }
  return true;
}

void AudioThread::run(const std::stop_token& stop) {
  const std::shared_ptr<spdlog::logger> log = make_logger();
  while (!stop.stop_requested()) {
    // During a pause, nothing arrives: the wait ends when the device is to be released.
    const std::optional<std::int64_t> idle_us = player_->release_idle();
    auto message = idle_us ? inbox_.wait_for(stop, std::chrono::microseconds(*idle_us)) : inbox_.wait(stop);
    if (!message) continue;
    dry_.store(false);  // a packet gives its place back before its sound is counted
    // No exception leaves the loop: the faulty message is lost, the thread continues.
    try {
      std::visit([this](auto&& m) { player_->handle(std::forward<decltype(m)>(m)); }, std::move(*message));
    } catch (const std::exception& error) {
      log->error("message lost ({})", error.what());
    } catch (...) {
      log->error("message lost (unknown exception)");
    }
    dry_.store(player_->dry());
    output_lost_.store(player_->output_lost());
  }
}

// Audio thread. The bound may have been reached: the producer may be waiting for a credit. One credit too
// many only costs a retry.
void AudioThread::release_packet() {
  if (in_flight_.fetch_sub(1) >= max_packets_ && credit_) credit_(Credit{});
}

}  // namespace kirari::audio
