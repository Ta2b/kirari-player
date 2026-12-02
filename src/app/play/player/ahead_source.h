// Le second décodage de la réserve (chain/run/ahead_feed.h) : un thread source de plus sur le même fichier,
// sans audio ni sous-titres, dont les images attendent dans une petite file que l'étage gpu les prenne.
// La file pleine, le thread source attend un Credit, rendu à chaque image prise. Un refus du décodage ne
// touche pas la lecture : la réserve se tait, l'étage calcule en direct.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>

#include "chain/run/ahead_feed.h"
#include "core/frame.h"
#include "core/types.h"
#include "media/source.h"

namespace kirari::app::play {

class AheadSource final : public AheadFeed, public FrameSink, public media::SourceListener {
 public:
  // Images décodées en attente au plus : autant de surfaces NVDEC tenues par la file.
  static constexpr std::size_t kQueued = 4;

  static std::expected<std::unique_ptr<AheadSource>, Refusal> start(media::SourceMedia media);
  AheadSource(const AheadSource&) = delete;
  AheadSource& operator=(const AheadSource&) = delete;
  ~AheadSource() override;

  std::optional<DecodedFrame> pop() override;
  void restart(std::uint32_t epoch, std::int64_t pts_us) override;
  bool try_push(DecodedFrame&& frame) override;
  void end_of_stream(std::uint32_t /*epoch*/) override {}
  void failed(const Refusal& refusal) override;

 private:
  AheadSource() = default;

  std::mutex mutex_;
  std::deque<DecodedFrame> frames_;
  std::uint32_t epoch_ = 0;
  bool failed_ = false;
  media::SourceInbox inbox_{media::kSourceInboxBounds};
  std::unique_ptr<media::SourceThread> thread_;  // le dernier : arrêté avant la file et la boîte
};

}  // namespace kirari::app::play
