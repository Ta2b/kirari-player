// A step of a fused engine (RIFE, DistilDRBA): a recording made when a call first wants it, then replayed.
#pragma once

#include <expected>
#include <memory>
#include <utility>

#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"

namespace kirari::gpu::vk {

using Step = std::unique_ptr<Recording>;

// Submits step on queue. record(Recorder&) queues its commands, the first time only.
template <class Record>
Done submit_step(BackendQueue& queue, Step& step, VkContext& context, MemoryAllocator& memory,
                 const Record& record) {
  if (!step) {
    auto recorder = Recorder::begin(context, memory);
    if (!recorder) return std::unexpected(std::move(recorder.error()));
    if (auto ok = record(*recorder); !ok) return ok;
    auto recording = recorder->finish();
    if (!recording) return std::unexpected(std::move(recording.error()));
    step = std::move(*recording);
  }
  return queue.submit(*step);
}

}  // namespace kirari::gpu::vk
