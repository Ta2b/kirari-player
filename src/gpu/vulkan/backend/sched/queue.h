// Backend queue: all of the backend's submissions (chain kernels, engines) are chained there in call order,
// on the GPU side, through a timeline semaphore that counts the submissions. signal() returns the point of
// the last submission; wait() makes the next one wait, on the GPU side, on a point of another queue. No host
// wait.
//
// Submissions accumulate into a batch (VkContext::enqueue): a single vkQueueSubmit per frame, at the first
// signal of a semaphore from elsewhere (ring slot, decoded frame), at flush() (before exporting last() to
// another queue) or at any host wait.
//
// Lanes (gpu/lanes.h): when the device has several queues in the family, each lane has its timeline and its
// queue (upscaling on the main one, interpolation and measurement on the others). use_lane chooses the lane
// of the following submissions; the ordering between lanes comes from what each recording reads and writes
// (Recording::reads, writes) through LaneHazards. Without extra queues: a single lane.
#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <expected>
#include <optional>
#include <span>
#include <vector>

#include "core/types.h"
#include "gpu/lanes.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"
#include "gpu/vulkan/compute/sync.h"

namespace kirari::gpu::vk {

class BackendQueue {
 public:
  // Lanes on several queues when the context has them (otherwise only one).
  static std::expected<BackendQueue, Refusal> create(VkContext& context);

  // Lanes that really overlap (BackendCaps::lanes): 1, 2 or 3.
  int lanes() const { return files_; }
  // The lane of the following submissions; without lanes, nothing changes.
  void use_lane(Lane lane) { current_ = files_ > 1 ? lane_index(lane) : kMain; }
  // The queue of the current lane (index of VkContext::queue_lanes): what slips in there outside the lanes,
  // like the timestamps of the GPU profile (sched/stage_clock.h), follows the submission order of this queue.
  std::size_t current_file() const { return lanes_[current_].file; }

  // The recording after everything submitted earlier on its lane, after what it reads or writes on the
  // others, and after the waits requested by wait() since; extra_waits and extra_signals are added to it
  // (semaphores of a ring slot, of a decoded frame). extra_signals make the batch leave, unless flush_signals
  // is false: the caller then makes it leave itself, after what it still slips in behind (the end timestamp
  // of a stage, sched/stage_clock.h).
  Done submit(Recording& recording, std::span<const TimelinePoint> extra_waits = {},
              std::span<const TimelinePoint> extra_signals = {}, bool flush_signals = true);

  // The point reached when the last submission of the current lane completes (value 0 before the first).
  TimelinePoint last() const { return lanes_[current_].timeline.at(lanes_[current_].value); }
  // The last submission of each lane (end of life of a resource: VkContext::settle).
  std::array<TimelinePoint, kLanes> lasts() const {
    std::array<TimelinePoint, kLanes> points{};
    for (std::size_t lane = 0; lane < kLanes; ++lane)
      points[lane] = lanes_[lane].timeline.at(lanes_[lane].value);
    return points;
  }
  // A point that follows everything submitted, on all lanes (Backend::signal): a join without a command on
  // the current lane when other lanes have work after it.
  std::expected<TimelinePoint, Refusal> joined();
  // The ticket of the last submission, all lanes together: increasing from one submission to the next, it
  // dates a use (a buffer free after it); without lanes, the value of last().
  std::uint64_t ticket() const { return files_ == 1 ? lanes_[kMain].value : tickets_; }
  // The point that marks the end of the ticket's submission; a submission already finished returns a reached
  // point.
  TimelinePoint at(std::uint64_t ticket) const;
  // The next submission of each lane will wait for this point, on the GPU side.
  void wait(const TimelinePoint& point);
  // Submits the batch: last() becomes waitable by another queue or another API.
  Done flush() { return context_->flush(); }

  // Value reached at this moment: the submissions up to it are finished (observation, without waiting). In
  // tickets: all submissions up to it are finished.
  std::expected<std::uint64_t, Refusal> completed();
  // Is the device still responding (KernelOps::health)? The value of each timeline, read without waiting
  // (vkGetSemaphoreCounterValue); DeviceLost if the device is lost. Safe from another thread.
  Done health() const;

 private:
  static constexpr std::size_t kMain = lane_index(Lane::Upscale);
  static constexpr std::size_t kMarks = 1024;  // ranks kept per lane (LaneHazards → value)
  // A lane: its timeline, its queue (index of VkContext::queue_lanes), its pending waits and the value of its
  // last ranks.
  struct LaneState {
    TimelineSemaphore timeline;
    std::size_t file = 0;
    std::uint64_t value = 0;
    std::vector<TimelinePoint> pending;
    std::array<std::uint64_t, kMarks> marks{};   // rank kept at each slot
    std::array<std::uint64_t, kMarks> values{};  // its value
    std::uint64_t last_mark_value = 0;           // value of the last rank submitted
  };
  BackendQueue(VkContext& context, std::vector<LaneState> lanes, int files)
      : context_(&context), lanes_(std::move(lanes)), files_(files) {}
  // Point of lane's timeline that covers its rank mark: the kept value, or a newer one (a stronger wait,
  // never weaker).
  TimelinePoint mark_point(std::size_t lane, std::uint64_t mark) const;
  void keep_mark(std::size_t lane, std::uint64_t mark);
  void add_waits(const LaneHazards::Op& op);

  VkContext* context_;
  std::vector<LaneState> lanes_;  // kLanes lanes; without lanes, only kMain serves
  int files_ = 1;
  std::size_t current_ = kMain;
  LaneHazards hazards_;
  // The tickets not yet seen finished (lanes only), in order.
  struct Ticket {
    std::uint64_t ticket = 0;
    std::size_t lane = 0;
    std::uint64_t value = 0;
  };
  std::deque<Ticket> open_;
  std::uint64_t tickets_ = 0;
  void issued(std::size_t lane);
  std::vector<TimelinePoint> waits_;  // reused from one submission to the next
  std::vector<TimelinePoint> signals_;
  std::vector<std::uintptr_t> reads_;
};

}  // namespace kirari::gpu::vk
