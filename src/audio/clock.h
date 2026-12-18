// Audio clock: published by the audio thread at each device reading, read by present and gpu when audio is
// master (VRR). A std::mutex guarding three word copies: the section is short, but a reader preempted inside
// it would make the audio thread wait until it resumes, without priority inheritance. A seqlock would lift
// that wait; as long as no measurement shows the need, the lock stays.
#pragma once

#include <mutex>

#include "core/clock.h"

namespace kirari::audio {

class AudioClock final : public MasterClock {
 public:
  // Thread audio seulement.
  void publish(const ClockSnapshot& snapshot) {
    const std::scoped_lock lock(mutex_);
    snapshot_ = snapshot;
  }
  ClockSnapshot snapshot() const override {
    const std::scoped_lock lock(mutex_);
    return snapshot_;
  }

 private:
  mutable std::mutex mutex_;
  ClockSnapshot snapshot_;
};

}  // namespace kirari::audio
