// Compute lanes of the CUDA backend (gpu/lanes.h): one non-blocking CUDA queue per lane, and the dependencies
// between them from each operation's resources (LaneHazards). Each operation of a lane leaves an event there,
// set at the lane's next operation (its end is then queued) or when another lane must wait for it. kLaneMarks
// events per lane serve in turn: an old rank is read on a more recent event of the same queue, a stronger
// wait, never a weaker one.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <format>
#include <string>
#include <thread>

#include "gpu/nvidia/backend.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/cuda_warn.h"
#include "gpu/nvidia/sched/activations.h"

namespace kirari::gpu::cuda {
namespace {

// The query before the blocking wait: a measurement queued one pair ahead is almost always finished before.
constexpr auto kQueryBeforeWait = std::chrono::microseconds(200);

}  // namespace

bool CudaBackend::any_lane() const {
  return std::ranges::any_of(streams_, [](cudaStream_t lane) { return lane != nullptr; });
}

void CudaBackend::release_arenas() {
  // The activation zones, the largest allocation of the pool, go before its purge: destroyed after the
  // destructor's body (members), they came back to the already purged pool and stayed there until the end of
  // the process. The engines that held them are already destroyed (ChainEngines); a zone an engine still held
  // frees itself through cudaFree, without calling this backend back. Their size in the log: what one more
  // lane costs, the measurement behind the kLaneFreeMemory threshold.
  // Called from ~CudaBackend: a refused allocation of the log line must not end the process.
  try {
    std::string sizes;
    for (const std::shared_ptr<SharedActivations>& zone : arenas_) {
      if (zone) sizes += std::format("{}{} MiB", sizes.empty() ? "" : ", ", zone->bytes() >> 20);
    }
    if (!sizes.empty())
      log(BackendLogLevel::Info, std::format("activation areas ({} lane(s)): {}", lanes_, sizes));
  } catch (...) {  // NOLINT(bugprone-empty-catch): the log line is only lost
  }
  for (std::shared_ptr<SharedActivations>& zone : arenas_) {
    if (!zone) continue;
    zone->set_pool({}, {});
    zone.reset();
  }
}

std::expected<void, Refusal> CudaBackend::create_lanes() {
  // 8 GB and more, with enough of it free at opening: the four lanes (gpu/lanes.h); otherwise all go through
  // the upscaling queue, with a single activation zone. Free memory counts: an 8 GB card of which the
  // desktop, a browser or a game already holds a share does not pay for the second zone (under WDDM, the
  // driver would overflow into system memory without an error, and playback would stutter).
  std::size_t free = 0;
  std::size_t total = 0;
  if (cudaMemGetInfo(&free, &total) != cudaSuccess) {
    static_cast<void>(clear_error());
    free = properties_.totalGlobalMem;  // unknown: the total alone decides, as before
  }
  lanes_ = lane_count(properties_.totalGlobalMem, free);
  if (lanes_ == 1 && properties_.totalGlobalMem >= kLaneMemory) {
    // The player recognizes the start of this sentence (player_engines.cpp): it puts it in the report and
    // says it on screen.
    log(BackendLogLevel::Info,
        std::format("a single compute lane: {} MiB free on {} at opening, {} expected for four", free >> 20U,
                    properties_.totalGlobalMem >> 20U, kLaneFreeMemory >> 20U));
  }
  // Priorities per lane (gpu::lane_priority): measurement, then upscaling, then interpolation.
  int least = 0;
  int greatest = 0;
  if (auto ok =
          cuda_check(cudaDeviceGetStreamPriorityRange(&least, &greatest), "cudaDeviceGetStreamPriorityRange");
      !ok) {
    return ok;
  }
  for (std::size_t lane = 0; lane < kLanes; ++lane) {
    const int priority = lane_priority(static_cast<Lane>(lane), least, greatest);
    if (auto ok = cuda_check(cudaStreamCreateWithPriority(&streams_[lane], cudaStreamNonBlocking, priority),
                             "cudaStreamCreateWithPriority");
        !ok) {
      return ok;
    }
    for (cudaEvent_t& event : lane_events_[lane]) {
      if (auto ok = cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "cudaEventCreate");
          !ok) {
        return ok;
      }
    }
  }
  lane_ = Lane::Upscale;
  stream_ = streams_[lane_index(lane_)];
  tune_pool();
  return {};
}

void CudaBackend::drain() {
  // A SPAN or interpolation pass queued by the gpu thread just before it stops is still running: its engines,
  // their graphs and their weights are only freed after it. At most one frame.
  if (auto bound = bind(); !bound) return;
  for (cudaStream_t stream : streams_) {
    if (stream != nullptr) cuda_warn(cudaStreamSynchronize(stream), "cudaStreamSynchronize (drain)");
  }
}

void CudaBackend::destroy_lanes() {
  for (std::size_t lane = 0; lane < kLanes; ++lane) {
    if (streams_[lane] != nullptr) cudaStreamSynchronize(streams_[lane]);
  }
  if (warp_rgb_memory_ != nullptr) cuda_warn(cudaFree(warp_rgb_memory_), "release of the warp sources");
  for (std::size_t lane = 0; lane < kLanes; ++lane) {
    for (cudaEvent_t event : lane_events_[lane]) {
      if (event != nullptr) cudaEventDestroy(event);
    }
    if (streams_[lane] != nullptr) cudaStreamDestroy(streams_[lane]);
    streams_[lane] = nullptr;
    if (free_marks_[lane] != nullptr) cudaEventDestroy(free_marks_[lane]);
    free_marks_[lane] = nullptr;
  }
  stream_ = nullptr;
  // The CUDA reserve keeps its peak during playback (tune_pool); when the chain closes, what it no longer
  // lends goes back to the driver (the home screen and calibration get the video memory), and its threshold
  // returns to CUDA's: the default pool is that of the whole process, a tensor freed after the backend must
  // not stay there.
  cudaMemPool_t pool = nullptr;
  if (cudaDeviceSynchronize() == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, device_) == cudaSuccess) {
    std::uint64_t release_all = 0;
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &release_all);
    cudaMemPoolTrimTo(pool, 0);
  }
  static_cast<void>(clear_error());
}

void CudaBackend::use_lane(Lane lane) {
  lane_ = lanes_ > 1 ? lane : Lane::Upscale;
  if (streams_[lane_index(lane_)] != nullptr) stream_ = streams_[lane_index(lane_)];
}

const std::shared_ptr<SharedActivations>& CudaBackend::arena() {
  // Three zones: upscaling; measurement and interpolation; GMFSS's pair, which runs during the fusions (a
  // shared zone would put them one after the other).
  const std::size_t zone = lanes_ <= 1 || lane_ == Lane::Upscale ? 0 : lane_ == Lane::Pair ? 2 : 1;
  if (!arenas_[zone]) {
    arenas_[zone] = std::make_shared<SharedActivations>();
    // The backend's pool: the zone lives shorter than it (the engines hold it, the backend destroys them
    // before its queues).
    arenas_[zone]->set_pool(
        [this](std::size_t bytes) -> void* {
          const auto attempt = [this, bytes]() -> void* {
            void* memory = nullptr;
            if (cudaMallocAsync(&memory, bytes, stream_) != cudaSuccess ||
                cudaStreamSynchronize(stream_) != cudaSuccess) {
              if (memory != nullptr) cudaFree(memory);
              static_cast<void>(clear_error());
              return nullptr;
            }
            return memory;
          };
          if (void* memory = attempt(); memory != nullptr) return memory;
          // Refusal: the reserve may hold free memory (infinite threshold, tune_pool), including a zone just
          // returned behind the lanes. Once the lanes are finished, it goes back to the driver, then one last
          // attempt; only on refusal, rare, when an engine loads.
          cudaMemPool_t pool = nullptr;
          if (cudaDeviceSynchronize() == cudaSuccess &&
              cudaDeviceGetDefaultMemPool(&pool, device_) == cudaSuccess)
            cudaMemPoolTrimTo(pool, 0);
          static_cast<void>(clear_error());
          return attempt();
        },
        [this](void* memory) { free_after_lanes(memory); });
  }
  return arenas_[zone];
}

std::expected<void, Refusal> CudaBackend::record(std::size_t lane) {
  const std::uint64_t mark = std::exchange(unrecorded_[lane], 0);
  if (mark == 0) return {};
  return cuda_check(cudaEventRecord(lane_events_[lane][mark % kLaneMarks], streams_[lane]),
                    "cudaEventRecord");
}

std::expected<void, Refusal> CudaBackend::apply(const LaneHazards::Op& op) {
  const std::size_t self = lane_index(lane_);
  if (auto ok = record(self); !ok) return ok;  // the end of this lane's previous operation
  for (const LaneHazards::Wait& wait : op.waits) {
    const std::size_t other = lane_index(wait.lane);
    // The other lane's last operation does not have its event yet: set now, after what it queued.
    if (unrecorded_[other] != 0 && wait.mark >= unrecorded_[other]) {
      if (auto ok = record(other); !ok) return ok;
    }
    if (auto ok = cuda_check(cudaStreamWaitEvent(stream_, lane_events_[other][wait.mark % kLaneMarks], 0),
                             "cudaStreamWaitEvent");
        !ok) {
      return ok;
    }
  }
  unrecorded_[self] = op.mark;
  return {};
}

std::expected<void, Refusal> CudaBackend::order(std::initializer_list<std::uintptr_t> reads,
                                                std::initializer_list<std::uintptr_t> writes) {
  return order(std::span(reads.begin(), reads.size()), std::span(writes.begin(), writes.size()));
}

std::expected<void, Refusal> CudaBackend::order(std::span<const std::uintptr_t> reads,
                                                std::span<const std::uintptr_t> writes) {
  invalidate_warp_pack(writes);
  if (lanes_ == 1) return {};
  used_lanes_ |= 1U << lane_index(lane_);
  return apply(hazards_.access(lane_, reads, writes));
}

std::expected<void, Refusal> CudaBackend::join() {
  if (lanes_ == 1) return {};
  return apply(hazards_.join(lane_));
}

std::expected<void, Refusal> CudaBackend::wait_event(cudaEvent_t event) {
  const auto until = std::chrono::steady_clock::now() + kQueryBeforeWait;
  while (true) {
    const cudaError_t state = cudaEventQuery(event);
    if (state == cudaSuccess) return {};
    if (state != cudaErrorNotReady) return cuda_check(state, "cudaEventQuery");
    if (std::chrono::steady_clock::now() >= until) break;
    std::this_thread::yield();
  }
  return cuda_check(cudaEventSynchronize(event), "cudaEventSynchronize");
}

}  // namespace kirari::gpu::cuda
