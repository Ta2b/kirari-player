// Export depth: how many frames the ring, the conversion and the write queue hold at once. Without a display,
// latency does not count; with several compute lanes (gpu/lanes.h, cards of at least 7.5 GiB), the
// "throughput" profile keeps two pairs in flight so that the lanes never run dry: 8 ring slots instead of 4,
// 11 conversion buffers instead of 7, a write queue of 8 instead of 4. NVENC's CUDA pool grows as much
// (WriterConfig): about 230 MB more at 4K, hence the base depth under 7.5 GiB.
#pragma once

#include <cstddef>
#include <cstdint>

#include "app/play/export/placebo_export.h"
#include "app/play/player/links.h"
#include "export/export_writer.h"

namespace kirari::app::play {

struct ExportDepth {
  std::uint32_t ring_slots = 4;                      // ring slots of the gpu stage
  std::size_t buffers = 7;                           // FrameExportSetup::buffers
  std::size_t queue = exporter::kDefaultQueueDepth;  // WriterConfig::queue_depth
  bool throughput = false;
};

constexpr ExportDepth export_depth(int lanes) {
  if (lanes <= 1) return {};
  return ExportDepth{.ring_slots = 8, .buffers = 11, .queue = 8, .throughput = true};
}

// In host memory, an entrusted frame keeps its buffer: the writer holds its queue, the frame being encoded
// and, at a fixed frame rate, the previous one it repeats. The conversion keeps at least one more buffer,
// otherwise the queue never fills; the ring holds at least two ×2 pairs.
inline constexpr std::size_t kWriterHeldBeyondQueue = 2;
static_assert(export_depth(3).buffers > export_depth(3).queue + kWriterHeldBeyondQueue);
static_assert(export_depth(1).buffers > export_depth(1).queue + kWriterHeldBeyondQueue);
static_assert(export_depth(3).buffers <= FrameExport::kMaxBuffers);
// The CUDA sink (export_sink.h) holds one pool frame per slot, plus the one the full queue refuses: the pool
// the writer plans for the conversion buffers covers them.
static_assert(export_depth(3).buffers >= export_depth(3).ring_slots + 1);
static_assert(export_depth(1).buffers >= export_depth(1).ring_slots + 1);
static_assert(export_depth(3).ring_slots <= kMaxRingSlots);

}  // namespace kirari::app::play
