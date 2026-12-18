// The ledger of in-flight presentations and of their feedback. Pure: no I/O, no clock of its own;
// placebo_feedback.cpp feeds it with what Vulkan reads back.
//
// Each presentation receives an increasing identifier (VkPresentId2KHR). The feedback (date when the frame
// became visible) arrives later, out of order and sometimes partially: each identifier is returned only once,
// with the target date and the submission time kept at sending. The driver's feedback queue is bounded: when
// it overflows (VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT), date requests are suspended until the next feedback.
// A presentation left without feedback behind kLost newer ones is lost.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>

namespace kirari::core {

struct PresentSample {
  std::uint64_t id = 0;
  std::int64_t submit_us = 0;   // host time of the submission
  std::int64_t target_us = 0;   // target date, host time (0: none)
  std::int64_t visible_us = 0;  // date when the frame appeared, host time
};

class PresentLedger {
 public:
  static constexpr std::size_t kLost = 64;

  struct Issue {
    std::uint64_t id = 0;
    bool timing = false;  // ask for the date of this presentation
  };

  // A presentation leaves: its identifier, and whether to ask for its date (wanted, unless the queue is
  // suspended). Only dated presentations wait for feedback.
  Issue issue(std::int64_t submit_us, std::int64_t target_us, bool wanted = true);
  // The last emitted presentation found no room in the feedback queue: no more requests until the next
  // feedback (it will not get one itself).
  void queue_full();
  // The feedback of a presentation; nothing for an identifier that is unknown, already returned or lost.
  std::optional<PresentSample> report(std::uint64_t id, std::int64_t visible_us);
  // The oldest presentation in flight (Wait level: the one to probe), 0 if there is none.
  std::uint64_t oldest() const { return pending_.empty() ? 0 : pending_.front().id; }
  // A new swapchain: the presentations in flight on the old one will not come back.
  void forget();

  bool suspended() const { return suspended_; }
  std::uint64_t issued() const { return next_id_ - 1; }
  std::uint64_t returned() const { return returned_; }
  std::uint64_t lost() const { return lost_; }        // dated ones left without feedback
  std::uint64_t untimed() const { return untimed_; }  // presentations sent without a date request
  std::size_t in_flight() const { return pending_.size(); }

 private:
  struct Pending {
    std::uint64_t id;
    std::int64_t submit_us;
    std::int64_t target_us;
  };
  std::deque<Pending> pending_;
  std::uint64_t next_id_ = 1;
  std::uint64_t returned_ = 0;
  std::uint64_t lost_ = 0;
  std::uint64_t untimed_ = 0;
  bool suspended_ = false;
};

// The offset between a swapchain time domain and host time, read from calibrated timestamps.
class TimeDomainMap {
 public:
  static constexpr std::int64_t kRecalibrateUs = 2'000'000;

  // CLOCK_MONOTONIC domain: no offset, never any recalibration.
  void set_monotonic() {
    monotonic_ = true;
    known_ = true;
    offset_ns_ = 0;
  }
  // A simultaneous reading of both clocks (in ns), at host time now_us.
  void calibrate(std::uint64_t domain_ns, std::uint64_t monotonic_ns, std::int64_t now_us);
  bool due(std::int64_t now_us) const {
    return !monotonic_ && (!known_ || now_us - taken_us_ >= kRecalibrateUs);
  }
  bool known() const { return known_; }
  // A domain date (ns) in host time (µs).
  std::int64_t to_host_us(std::uint64_t domain_ns) const;
  // A host time (µs) as a domain date (ns); 0 for 0.
  std::uint64_t to_domain_ns(std::int64_t host_us) const;
  void reset() { *this = TimeDomainMap{}; }

 private:
  std::int64_t offset_ns_ = 0;  // monotonic − domain
  std::int64_t taken_us_ = 0;
  bool monotonic_ = false;
  bool known_ = false;
};

}  // namespace kirari::core
