// Le second décodage de la réserve (ahead_source.h).
#include "app/play/player/ahead_source.h"

#include <tuple>
#include <utility>

#include "core/log.h"
#include "core/messages.h"

namespace kirari::app::play {

std::expected<std::unique_ptr<AheadSource>, Refusal> AheadSource::start(media::SourceMedia media) {
  std::unique_ptr<AheadSource> self(new AheadSource());
  auto thread = media::SourceThread::start(
      std::move(media), media::SourceLinks{.frames = self.get(), .listener = self.get()}, self->inbox_);
  if (!thread) return std::unexpected(std::move(thread.error()));
  self->thread_ = std::move(*thread);
  return self;
}

AheadSource::~AheadSource() {
  thread_.reset();  // le thread pousse dans la file : il s'arrête avant elle
}

std::optional<DecodedFrame> AheadSource::pop() {
  std::optional<DecodedFrame> frame;
  {
    const std::lock_guard lock(mutex_);
    if (frames_.empty()) return std::nullopt;
    frame.emplace(std::move(frames_.front()));
    frames_.pop_front();
  }
  std::ignore = inbox_.try_push(Credit{});  // une place de plus : le thread source reprend
  return frame;
}

void AheadSource::restart(std::uint32_t epoch, std::int64_t pts_us) {
  {
    const std::lock_guard lock(mutex_);
    if (failed_) return;
    epoch_ = epoch;
    frames_.clear();
  }
  std::ignore = inbox_.try_push(Flush{.epoch = epoch});
  std::ignore = inbox_.try_push(Command{cmd::Seek{.target_us = pts_us, .exact = true}});
}

bool AheadSource::try_push(DecodedFrame&& frame) {
  const std::lock_guard lock(mutex_);
  if (frame.epoch != epoch_) return true;  // d'avant un saut : jetée
  if (frames_.size() >= kQueued) return false;
  frames_.push_back(std::move(frame));
  return true;
}

void AheadSource::failed(const Refusal& refusal) {
  {
    const std::lock_guard lock(mutex_);
    failed_ = true;
    frames_.clear();
  }
  log_channel("app")->warn("réserve : le second décodage s'arrête ({}), la lecture calcule en direct",
                           refusal.detail);
}

}  // namespace kirari::app::play
