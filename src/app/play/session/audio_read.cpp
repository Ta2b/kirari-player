// A file's audio read apart (audio_read.h): mono 8 kHz output through libswresample.
#include "app/play/session/audio_read.h"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <mutex>

#include "app/play/player/bridges.h"
#include "audio/decoder.h"
#include "audio/fingerprint.h"
#include "core/thread_role.h"
#include "media/selection.h"

namespace kirari::app::play {

// --- The pace ---

ReadPace::ReadPace(const media::Demuxer& demuxer, const std::atomic<std::int64_t>* late,
                   std::int64_t full_rate)
    : demuxer_(demuxer),
      late_(late),
      full_rate_(full_rate),
      seen_(late != nullptr ? late->load(std::memory_order_relaxed) : 0) {
  restart();
}

namespace {

// A wait that stopping interrupts at once.
bool sleep_unless_stopped(std::chrono::steady_clock::duration time, const std::stop_token& stop) {
  std::mutex mutex;
  std::condition_variable_any wake;
  std::unique_lock lock(mutex);
  wake.wait_for(lock, stop, time, [] { return false; });
  return !stop.stop_requested();
}

}  // namespace

bool ReadPace::wait(const std::stop_token& stop) {
  const auto now = Clock::now();
  if (late_ != nullptr) {
    if (const std::int64_t late = late_->load(std::memory_order_relaxed); late > seen_) {
      seen_ = late;
      slow_until_ = now + std::chrono::microseconds(kSlowUs);
    }
  }
  // A change of pace starts again from zero: the lead taken at full pace is not paid back in restraint.
  if (const bool slow = now < slow_until_; slow != slow_) {
    slow_ = slow;
    restart();
  }
  const std::int64_t rate = slow_ ? std::min(kReadBytesPerSecond, full_rate_) : full_rate_;
  const auto due =
      start_ + std::chrono::microseconds((demuxer_.bytes_read() - start_bytes_) * 1'000'000 / rate);
  if (due > now) return sleep_unless_stopped(due - now, stop);
  return !stop.stop_requested();
}

void ReadPace::restart() {
  start_ = Clock::now();
  start_bytes_ = demuxer_.bytes_read();
}

// --- Opening and decoding ---

std::expected<OpenedAudio, Refusal> open_audio(const std::filesystem::path& file,
                                               const std::stop_token& stop) {
  set_thread_role(ThreadRole::Background);
  auto demuxer = media::Demuxer::open(file, {.attachments = false}, stop);
  if (!demuxer) return std::unexpected(std::move(demuxer.error()));
  const std::vector<media::TrackInfo> tracks = media::tracks_to_choose(demuxer->tracks());
  const auto track = std::ranges::find_if(tracks, [](const media::TrackInfo& candidate) {
    return candidate.kind == media::TrackKind::Audio && audio_codec_info(candidate);
  });
  if (track == tracks.end()) return refuse(RefusalCode::TrackUnavailable, "no decodable audio track");
  const media::TrackInfo& audio_track = *track;
  const std::array<int, 1> keep{audio_track.index};
  if (auto ok = demuxer->keep_only(keep); !ok) return std::unexpected(std::move(ok.error()));
  return OpenedAudio{std::move(*demuxer), audio_track};
}

std::expected<void, Refusal> decode_each(media::Demuxer& demuxer, const media::TrackInfo& track,
                                         std::int64_t from_us, std::int64_t to_us,
                                         const std::stop_token& stop,
                                         const std::function<void(std::span<const float>)>& each,
                                         ReadPace* pace) {
  auto codec = audio_codec_info(track);
  if (!codec) return std::unexpected(std::move(codec.error()));
  auto decoder = audio::AudioDecoder::open(
      *codec, audio::PcmFormat{.sample_rate = audio::kFingerprintRate, .channels = 1});
  if (!decoder) return std::unexpected(std::move(decoder.error()));
  if (from_us > 0) {
    if (auto placed = demuxer.seek_file(from_us, track.index); !placed)
      return std::unexpected(std::move(placed.error()));
  }
  const auto wanted =
      static_cast<std::size_t>(static_cast<double>(to_us - from_us) * audio::kFingerprintRate / 1'000'000.0);
  std::size_t given = 0;
  const auto keep = [&](std::vector<audio::PcmBlock>&& blocks) {
    for (audio::PcmBlock& block : blocks) {
      block.drop_before(from_us, audio::kFingerprintRate);
      if (block.samples.empty()) continue;  // wholly before from_us: the next blocks may not be
      // A track that starts late or has a hole: silence up to the block, or everything after it would be
      // shifted (the subtitle sync, the theme edges). Within 10 ms, the timestamps' jitter.
      const double expected_us =
          static_cast<double>(from_us) + (static_cast<double>(given) * 1'000'000.0 / audio::kFingerprintRate);
      const auto gap = static_cast<std::int64_t>((static_cast<double>(block.pts_us) - expected_us) *
                                                 audio::kFingerprintRate / 1'000'000.0);
      if (gap > audio::kFingerprintRate / 100) {
        const std::vector<float> silence(std::min(static_cast<std::size_t>(gap), wanted - given), 0.0F);
        each(silence);
        given += silence.size();
      }
      const std::size_t take = std::min(block.samples.size(), wanted - given);
      if (take == 0) return;
      each(std::span<const float>(block.samples).first(take));
      given += take;
    }
  };
  while (given < wanted) {
    if (stop.stop_requested() || (pace != nullptr && !pace->wait(stop)))
      return refuse(RefusalCode::Cancelled, "audio read interrupted");
    auto packet = demuxer.read();
    if (!packet) return std::unexpected(std::move(packet.error()));
    if (!*packet) {  // end of the file
      if (auto rest = decoder->drain()) keep(std::move(*rest));
      break;
    }
    if ((*packet)->track != track.index) continue;
    auto blocks = decoder->decode(audio_packet(**packet));
    if (!blocks) continue;  // a damaged packet does not stop the reading
    keep(std::move(*blocks));
  }
  return {};
}

std::expected<std::vector<float>, Refusal> decode_span(media::Demuxer& demuxer, const media::TrackInfo& track,
                                                       std::int64_t from_us, std::int64_t to_us,
                                                       const std::stop_token& stop, ReadPace* pace) {
  std::vector<float> mono;
  mono.reserve(
      static_cast<std::size_t>(static_cast<double>(to_us - from_us) * audio::kFingerprintRate / 1'000'000.0));
  auto read = decode_each(
      demuxer, track, from_us, to_us, stop,
      [&](std::span<const float> samples) { mono.insert(mono.end(), samples.begin(), samples.end()); }, pace);
  if (!read) return std::unexpected(std::move(read.error()));
  return mono;
}

}  // namespace kirari::app::play
