#include "gpu/vulkan/backend/sched/queue.h"

#include <algorithm>
#include <utility>

namespace kirari::gpu::vk {
namespace {

// Read by every submission, written by the one whose accesses are unknown: it waits for everything, and
// everything after it waits for it. Outside the values of a buffer handle, which a small integer could be on
// a driver that numbers its handles.
constexpr std::uintptr_t kUnknownAccess = ~std::uintptr_t{0};

}  // namespace

std::expected<BackendQueue, Refusal> BackendQueue::create(VkContext& context) {
  // The lanes on the queues: upscaling on the main one (0), interpolation on the second, measurement on the
  // third or, failing that, with upscaling.
  const std::size_t files = std::min<std::size_t>(context.queue_lanes(), 3);
  std::vector<LaneState> states;
  for (std::size_t lane = 0; lane < kLanes; ++lane) {
    auto timeline = TimelineSemaphore::create(context, 0);
    if (!timeline) return std::unexpected(timeline.error());
    std::size_t file = 0;
    // GMFSS's pair shares the interpolation queue.
    if ((lane == lane_index(Lane::Interpolate) || lane == lane_index(Lane::Pair)) && files >= 2) file = 1;
    if (lane == lane_index(Lane::Measure) && files >= 3) file = 2;
    states.push_back(LaneState{.timeline = std::move(*timeline), .file = file});
  }
  return BackendQueue(context, std::move(states), static_cast<int>(files));
}

void BackendQueue::issued(std::size_t lane) {
  if (files_ == 1) return;
  open_.push_back({.ticket = ++tickets_, .lane = lane, .value = lanes_[lane].value});
}

TimelinePoint BackendQueue::at(std::uint64_t ticket) const {
  if (files_ == 1) return lanes_[kMain].timeline.at(ticket);
  const auto found = std::ranges::lower_bound(open_, ticket, {}, &Ticket::ticket);
  if (found == open_.end() || found->ticket != ticket) return lanes_[kMain].timeline.at(0);  // finished
  return lanes_[found->lane].timeline.at(found->value);
}

std::expected<std::uint64_t, Refusal> BackendQueue::completed() {
  if (files_ == 1) return lanes_[kMain].timeline.value();
  std::array<std::uint64_t, kLanes> reached{};
  for (std::size_t lane = 0; lane < kLanes; ++lane) {
    auto value = lanes_[lane].timeline.value();
    if (!value) return std::unexpected(value.error());
    reached[lane] = *value;
  }
  while (!open_.empty() && open_.front().value <= reached[open_.front().lane]) open_.pop_front();
  return open_.empty() ? tickets_ : open_.front().ticket - 1;
}

TimelinePoint BackendQueue::mark_point(std::size_t lane, std::uint64_t mark) const {
  const LaneState& state = lanes_[lane];
  const std::size_t slot = mark % kMarks;
  // Rank kept: its value. Older than the slot (overwritten): the newer value that replaced it. Never
  // submitted (submission refused): the lane's last value.
  std::uint64_t value = state.last_mark_value;
  if (state.marks[slot] == mark || (state.marks[slot] > mark && state.marks[slot] != 0))
    value = state.values[slot];
  return state.timeline.at(value);
}

void BackendQueue::keep_mark(std::size_t lane, std::uint64_t mark) {
  LaneState& state = lanes_[lane];
  state.marks[mark % kMarks] = mark;
  state.values[mark % kMarks] = state.value;
  state.last_mark_value = state.value;
}

void BackendQueue::add_waits(const LaneHazards::Op& op) {
  for (const LaneHazards::Wait& wait : op.waits) {
    const TimelinePoint point = mark_point(lane_index(wait.lane), wait.mark);
    if (point.value > 0) waits_.push_back(point);
  }
}

void BackendQueue::wait(const TimelinePoint& point) {
  // One point per semaphore, the highest value: a lane that submits nothing for a while (Pair without GMFSS)
  // keeps a bounded list, and its first submission waits for the same thing.
  const auto add = [&point](std::vector<TimelinePoint>& pending) {
    const auto same = std::ranges::find(pending, point.semaphore, &TimelinePoint::semaphore);
    if (same == pending.end()) {
      pending.push_back(point);
    } else if (same->value < point.value) {
      same->value = point.value;
    }
  };
  if (files_ == 1) {
    add(lanes_[kMain].pending);
    return;
  }
  for (LaneState& state : lanes_) add(state.pending);
}

Done BackendQueue::submit(Recording& recording, std::span<const TimelinePoint> extra_waits,
                          std::span<const TimelinePoint> extra_signals, bool flush_signals) {
  LaneState& state = lanes_[current_];
  waits_.assign(state.pending.begin(), state.pending.end());
  if (state.value > 0) waits_.push_back(state.timeline.at(state.value));
  std::array<std::uint64_t, 2> marks{};
  std::size_t mark_count = 0;
  if (files_ > 1) {
    const Lane lane = static_cast<Lane>(current_);
    if (recording.unknown_access()) {
      const LaneHazards::Op all = hazards_.join(lane);
      add_waits(all);
      marks[mark_count++] = all.mark;
      const std::array<std::uintptr_t, 1> unknown{kUnknownAccess};
      const LaneHazards::Op op = hazards_.access(lane, {}, unknown);
      add_waits(op);
      marks[mark_count++] = op.mark;
    } else {
      reads_.assign(recording.reads().begin(), recording.reads().end());
      reads_.push_back(kUnknownAccess);
      const LaneHazards::Op op = hazards_.access(lane, reads_, recording.writes());
      add_waits(op);
      marks[mark_count++] = op.mark;
    }
  }
  waits_.insert(waits_.end(), extra_waits.begin(), extra_waits.end());
  signals_.assign(1, state.timeline.at(state.value + 1));
  signals_.insert(signals_.end(), extra_signals.begin(), extra_signals.end());
  if (auto ok = context_->enqueue(recording, waits_, signals_, state.file); !ok) return ok;
  ++state.value;
  issued(current_);
  for (std::size_t i = 0; i < mark_count; ++i) keep_mark(current_, marks[i]);
  state.pending.clear();
  // A semaphore from elsewhere (ring slot, decoded frame) is waited for outside the batch: it leaves.
  return extra_signals.empty() || !flush_signals ? Done{} : context_->flush();
}

std::expected<TimelinePoint, Refusal> BackendQueue::joined() {
  LaneState& state = lanes_[current_];
  if (files_ == 1) return last();
  const LaneHazards::Op op = hazards_.join(static_cast<Lane>(current_));
  waits_.clear();
  add_waits(op);
  if (waits_.empty() && state.pending.empty()) {
    keep_mark(current_, op.mark);
    return last();
  }
  waits_.insert(waits_.end(), state.pending.begin(), state.pending.end());
  if (state.value > 0) waits_.push_back(state.timeline.at(state.value));
  signals_.assign(1, state.timeline.at(state.value + 1));
  if (auto ok = context_->enqueue_join(waits_, signals_, state.file); !ok) return std::unexpected(ok.error());
  ++state.value;
  issued(current_);
  keep_mark(current_, op.mark);
  state.pending.clear();
  return last();
}

Done BackendQueue::health() const {
  if (context_->lost()) return refuse(RefusalCode::DeviceLost, "Vulkan device lost, restart");
  // The lanes' semaphores do not change after create: reading them from another thread is safe.
  for (const LaneState& lane : lanes_) {
    if (auto reached = lane.timeline.value(); !reached) {
      if (reached.error().code == RefusalCode::DeviceLost) context_->mark_lost();
      return std::unexpected(reached.error());
    }
  }
  return {};
}

}  // namespace kirari::gpu::vk
