// The GPU profile of playback under Vulkan (KernelOps::gpu_profile, gpu/gpu_profile.h), like the CUDA
// backend's: each stage of the chain (ingestion, ring write, SPAN engine…) bounded by two timestamps,
// summarized as number of measurements, total, median and 95th percentile.
//
// A timestamp is a small separate recording (resets its query, writes it at the end of the pipeline), slipped
// into the batch on the queue of the current lane, before then after the stage's submissions: the first waits
// for the end of what precedes it on this queue, the second for that of the stage. No extra barrier in the
// chain's recordings, no host wait: a pair is read back when its two timestamps are finished, observed
// without waiting, at the start of a following stage or at profile().
//
// As under CUDA (GpuTiming), a stage that waits for a semaphore from elsewhere (decoded frame, ring slot)
// counts this wait. All pairs in flight: the stage is not measured, nothing waits. A stage closed on a queue
// other than the one it was opened on is abandoned (its two timestamps do not compare). Without timestamps on
// the compute queue, create() returns nullptr: gpu_profile stays empty. Otherwise KernelOps always creates
// it: it runs at every playback, whether --stats is requested or not.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "core/sample_reservoir.h"
#include "gpu/gpu_profile.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/backend/tune/query.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

class StageClock {
 public:
  // Timestamp pairs in flight at most; beyond that, a stage is not measured. An image of RIFE takes twenty.
  static constexpr std::size_t kPairs = 256;
  // Measurements kept per stage for the percentiles; all count in the number and the total.
  static constexpr std::size_t kMaxSamples = std::size_t{1} << 16U;
  static constexpr std::size_t kNone = ~std::size_t{0};

  // nullptr: the compute queue has no timestamps (timestampValidBits at 0), or the query pool could not be
  // created. The context, the allocator and the queue must outlive the clock.
  static std::unique_ptr<StageClock> create(VkContext& context, MemoryAllocator& memory, BackendQueue& queue);

  StageClock(const StageClock&) = delete;
  StageClock& operator=(const StageClock&) = delete;
  StageClock(StageClock&&) = delete;
  StageClock& operator=(StageClock&&) = delete;
  // Waits for the end of the timestamps in flight (~Recording) before destroying the pool.
  ~StageClock();

  // Opens the measurement of stage name on the queue of the current lane: the pair, or kNone when the stage
  // is not measured (all in flight, timestamp refused).
  std::size_t open(std::string_view name);
  // Closes the pair opened by open; kNone: nothing.
  void close(std::size_t pair);

  // The stages measured so far, by name; only finished pairs count. Callable from a thread other than the
  // queue's.
  std::vector<GpuStageSummary> profile();

  // Closes the measurement at the end of the scope: a stage with several submissions (fused RIFE) as one.
  class Scope {
   public:
    Scope(StageClock* clock, std::string_view name)
        : clock_(clock), pair_(clock != nullptr ? clock->open(name) : kNone) {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    Scope(Scope&&) = delete;
    Scope& operator=(Scope&&) = delete;
    ~Scope() {
      if (clock_ != nullptr) clock_->close(pair_);
    }

   private:
    StageClock* clock_;
    std::size_t pair_;
  };

 private:
  enum class State : std::uint8_t { Free, Open, Closed, Abandoned };
  struct Pair {
    std::unique_ptr<Recording> begin;  // query 2 i
    std::unique_ptr<Recording> end;    // query 2 i + 1
    State state = State::Free;
    std::size_t stage = 0;  // index in stages_
    std::size_t file = 0;   // the opening queue
  };
  struct Stage {
    std::string name;
    core::SampleReservoir<float> all{kMaxSamples};
  };

  StageClock(VkContext& context, MemoryAllocator& memory, BackendQueue& queue, net::TimestampSupport support,
             std::unique_ptr<net::QueryPool> pool);
  // Pair i ready to serve: its two timestamps recorded (the first time), otherwise refusal.
  Done ready(std::size_t i);
  std::expected<std::unique_ptr<Recording>, Refusal> stamp(std::uint32_t query);
  // Reads back the finished pairs and frees the finished abandoned ones, without waiting (lock held).
  void collect();
  std::size_t stage_index(std::string_view name);

  VkContext& context_;
  MemoryAllocator& memory_;
  BackendQueue& queue_;
  net::TimestampSupport support_;
  std::unique_ptr<net::QueryPool> pool_;  // before pairs_: destroyed after the timestamps
  std::mutex mutex_;
  std::vector<Pair> pairs_;
  std::vector<Stage> stages_;
  std::map<std::string, std::size_t, std::less<>> by_name_;
};

}  // namespace kirari::gpu::vk
