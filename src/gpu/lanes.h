// Compute lanes of a backend: measurement, upscaling, interpolation and GMFSS's pair each queued on its own
// queue, overlapping on the device.
//
// Backend::use_lane chooses the lane of the next calls (enqueue, kernels, write_ring): a state of the
// backend, not of the calling thread. A backend is used by one thread at a time; the player sets the lane
// before handing a load to its loading thread (player_engines.cpp). The caller sets no dependency: the
// backend deduces it from the resources each operation reads and writes (LaneHazards). A wrong lane choice
// costs overlap, never a wrong result.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <unordered_map>

namespace kirari::gpu {

// Measurement: ingestion, pair measurements, read-backs. Upscaling: SPAN and the write of its slot.
// Interpolation: RIFE, DistilDRBA, warp and the write of the intermediate frames. Pair: GMFSS's "pair" graph
// (FeatureNet, GMFlow, MetricNet, 14 to 32 ms at 1280x768 on an RTX 4070 Ti), on its own queue and its own
// activation area, so that the next pair runs during the fusions of the current pair
// (chain/run/upscale_gmfss.cpp); at the rank of interpolation.
enum class Lane : std::uint8_t { Measure, Upscale, Interpolate, Pair };
inline constexpr std::size_t kLanes = 4;

constexpr std::size_t lane_index(Lane lane) {
  return static_cast<std::size_t>(lane);
}

// The priority rank of a lane, 0 the most urgent. Measurement first: its kernels take 0.02 to 0.3 ms and the
// host waits for its read-backs to decide on the pair; at the lowest priority, it waited for SPAN to give
// back the SMs (p95 of the host wait: 14 ms, the length of a SPAN). Then upscaling, then interpolation. The
// GMFSS pair stays at the lowest rank. Queue priorities only act at block boundaries, and only with several
// lanes (the player's --gmfss-lanes): a single lane has nothing to order. Interpolation ahead of upscaling
// was measured and set aside.
constexpr int lane_rank(Lane lane) {
  switch (lane) {
    case Lane::Measure:
      return 0;
    case Lane::Upscale:
      return 1;
    case Lane::Interpolate:
      return 2;
    case Lane::Pair:
      return 2;
  }
  return 2;
}

// The queue priority of the lane within a device's range, least (the lowest) and greatest (the highest), as
// CUDA gives them: a smaller number has higher priority. With only two levels, measurement and upscaling
// share the top (upscaling stays above interpolation, as before per-lane priorities); an even shorter range
// squeezes the ranks downwards.
constexpr int lane_priority(Lane lane, int least, int greatest) {
  const int step = greatest <= least ? 1 : -1;
  const int levels = (least - greatest) * step + 1;
  const int ranked = lane_rank(lane);
  const int rank = levels == 2 ? (ranked == 2 ? 1 : 0) : ranked;
  const int priority = greatest + step * rank;
  return greatest <= least ? std::min(priority, least) : std::max(priority, least);
}

// The dependencies between lanes. For each resource (an address: tensor, activation area, engine context,
// kernel sums), the last write and the reads made since, per lane, each dated by the rank of its operation on
// its lane. An operation waits, on the other lanes, for the last write of what it reads; if it writes, also
// for the reads made since that write. Without a GPU: the backend turns a wait (lane, rank) into a wait on
// the event placed after that operation on the lane's queue. A single thread calls it.
class LaneHazards {
 public:
  struct Wait {
    Lane lane = Lane::Measure;
    std::uint64_t mark = 0;  // rank of the awaited operation on lane, 1 for the first
    friend bool operator==(const Wait&, const Wait&) = default;
  };
  // At most one wait per other lane: kLanes - 1 places without allocation (one access per operation of each
  // frame, on the thread that queues the GPU). Iterates like a vector.
  class Waits {
   public:
    Waits() = default;
    Waits(std::initializer_list<Wait> waits) {
      for (const Wait& wait : waits) push_back(wait);
    }
    void push_back(const Wait& wait) { items_.at(count_++) = wait; }
    const Wait* begin() const { return items_.data(); }
    const Wait* end() const { return items_.data() + count_; }
    bool empty() const { return count_ == 0; }
    std::size_t size() const { return count_; }
    friend bool operator==(const Waits& a, const Waits& b) { return std::ranges::equal(a, b); }

   private:
    std::array<Wait, kLanes - 1> items_{};
    std::size_t count_ = 0;
  };
  struct Op {
    std::uint64_t mark = 0;  // rank of this operation on its lane
    Waits waits;             // at most one per other lane, the most recent
  };

  // The next operation of lane, which reads reads and writes writes (a resource read and written goes into
  // both): its rank, and the waits to place before it. A wait already placed on lane's queue (a rank at least
  // as recent) is not repeated.
  Op access(Lane lane, std::span<const std::uintptr_t> reads, std::span<const std::uintptr_t> writes) {
    const std::size_t self = lane_index(lane);
    // The first operation of the pair lane (GMFSS) follows everything already queued: while it was empty,
    // settled did not wait for it to forget addresses.
    std::array<std::uint64_t, kLanes> need{};
    if (lane == Lane::Pair && marks_[self] == 0) need = marks_;
    for (const std::uintptr_t resource : reads) {
      const auto found = states_.find(resource);
      if (found != states_.end()) need_write(found->second, self, need);
    }
    for (const std::uintptr_t resource : writes) {
      const auto found = states_.find(resource);
      if (found == states_.end()) continue;
      need_write(found->second, self, need);
      for (std::size_t other = 0; other < kLanes; ++other) {
        if (other != self) need[other] = std::max(need[other], found->second.read[other]);
      }
    }
    Op op = settle(self, need);
    for (const std::uintptr_t resource : reads) states_[resource].read[self] = op.mark;
    for (const std::uintptr_t resource : writes) {
      State& state = states_[resource];
      state.writer = self;
      state.written = op.mark;
      state.read = {};
    }
    if (states_.size() > prune_above_) prune();
    return op;
  }

  // An operation of lane that follows all the work already queued on the other lanes: a join (signal(), the
  // end of a ring generation, the destruction).
  Op join(Lane lane) {
    const std::size_t self = lane_index(lane);
    std::array<std::uint64_t, kLanes> need = marks_;
    need[self] = 0;
    Op op = settle(self, need);
    prune();
    return op;
  }

  // Memory given back (freed behind all lanes): its address has no history left. Reused by another buffer, it
  // does not inherit the reads of the old one.
  void forget(std::uintptr_t resource) { states_.erase(resource); }

  std::size_t tracked() const { return states_.size(); }  // tracked addresses (tests)

  // Rank of the last operation of lane; 0 if none.
  std::uint64_t last(Lane lane) const { return marks_[lane_index(lane)]; }

 private:
  struct State {
    std::size_t writer = 0;
    std::uint64_t written = 0;                 // rank of the last write; 0: never written
    std::array<std::uint64_t, kLanes> read{};  // last read per lane since the write
  };

  static void need_write(const State& state, std::size_t self, std::array<std::uint64_t, kLanes>& need) {
    if (state.written != 0 && state.writer != self)
      need[state.writer] = std::max(need[state.writer], state.written);
  }

  // An address each of whose accesses is already awaited by all the other lanes will impose no more waits:
  // forgetting it changes no result. Without this the table kept every address it saw (freed buffers, old
  // ring generations) for the whole life of the backend.
  bool settled(const State& state) const {
    for (std::size_t other = 0; other < kLanes; ++other) {
      // The pair lane, as long as it is empty (without GMFSS): its first operation will follow everything
      // (access).
      if (other == lane_index(Lane::Pair) && marks_[other] == 0) continue;
      if (state.written != 0 && other != state.writer && waited_[other][state.writer] < state.written)
        return false;
      for (std::size_t reader = 0; reader < kLanes; ++reader) {
        if (other != reader && waited_[other][reader] < state.read[reader]) return false;
      }
    }
    return true;
  }
  void prune() {
    std::erase_if(states_, [this](const auto& entry) { return settled(entry.second); });
    // What remains is still useful: the threshold follows, so as not to scan everything again at each access.
    prune_above_ = std::max(kPruneAbove, states_.size() * 2);
  }

  Op settle(std::size_t self, const std::array<std::uint64_t, kLanes>& need) {
    Op op{.mark = ++marks_[self], .waits = {}};
    for (std::size_t other = 0; other < kLanes; ++other) {
      if (other == self || need[other] <= waited_[self][other]) continue;
      op.waits.push_back(Wait{.lane = static_cast<Lane>(other), .mark = need[other]});
      waited_[self][other] = need[other];
    }
    return op;
  }

  std::array<std::uint64_t, kLanes> marks_{};
  // waited_[a][b]: rank of b that a's queue already waits for.
  std::array<std::array<std::uint64_t, kLanes>, kLanes> waited_{};
  // The addresses the backend has seen that can still impose a wait (prune); memory freed and then given back
  // at the same address only costs extra waits.
  std::unordered_map<std::uintptr_t, State> states_;
  static constexpr std::size_t kPruneAbove = 256;
  std::size_t prune_above_ = kPruneAbove;
};

}  // namespace kirari::gpu
