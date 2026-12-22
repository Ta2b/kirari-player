// The temporal stabilization window in the gpu stage (upscale_temporal.cpp): the working frames ingested as
// they are ("raw"), kept in pts order, and the seven that surround a frame. Nothing here touches the GPU
// outside the buffers: the choice of frames and the mirroring at the edges are tested alone
// (tests/unit/app/temporal_fix_test.cpp).
//
// Edges: an epoch that starts has no frames before, the end of the stream no frames after. Like
// vs_temporalfix (gen_shifts), the window is then mirrored around the frame: the missing frame k before is
// frame k after, and conversely; without either, the closest one already taken, then the frame itself.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "chain/plan/temporal_fix.h"
#include "core/frame.h"
#include "gpu/kernel_ops.h"
#include "gpu/tensor.h"

namespace kirari::app::play {

class TemporalWindow {
 public:
  // What a raw buffer keeps: the frame, its downscale (another downscale, changed live, needs another
  // ingestion) and its debanding.
  struct Raw {
    SourceId id;
    std::uint32_t epoch = 0;
    std::int64_t pts_us = kNoPts;
    gpu::Reduction reduce;
    bool debanded = false;
    bool filled = false;
  };

  // capacity buffers: from the oldest frame a window reads (the head minus kTemporalFixRadius) to the
  // farthest that the stage reads ahead, plus kTemporalFixRadius.
  explicit TemporalWindow(std::size_t capacity = 0) : raws_(capacity) {
    before_.reserve(capacity);
    after_.reserve(capacity);
  }

  std::size_t capacity() const { return raws_.size(); }
  const Raw& raw(std::size_t index) const { return raws_[index]; }

  // The buffer that already keeps this frame at this downscale.
  std::optional<std::size_t> find(const DecodedFrame& frame, const gpu::Reduction& reduce) const;
  // The buffer to ingest this frame into: a free one or one with another downscale, otherwise the one with
  // the smallest pts. Buffers from another epoch are forgotten (a seek). The frame is recorded there, filled.
  std::size_t claim(const DecodedFrame& frame, const gpu::Reduction& reduce, bool debanded);
  void set_debanded(std::size_t index, bool debanded) { raws_[index].debanded = debanded; }
  // The kTemporalFixFrames buffers around center, in time order (the middle: center), taken among those of
  // the same epoch, downscale and debanding, mirrored at the edges. mirrored: true if an edge was used.
  std::array<std::size_t, kTemporalFixFrames> window(std::size_t center, bool* mirrored = nullptr) const;
  // Forget everything (the chain changes downscale, a refusal).
  void clear();

 private:
  std::vector<Raw> raws_;
  // The neighbors window() sorts, kept from one frame to the next: no allocation on the gpu thread per frame.
  mutable std::vector<std::size_t> before_;
  mutable std::vector<std::size_t> after_;
};

// The window's tensors, one per buffer: the raw frame and its features, encoded once at ingestion
// (onnx/onnx_cache.h); and its counters for the final log.
struct TemporalBuffers {
  TemporalWindow window;
  std::vector<std::unique_ptr<gpu::TensorBuffer>> rgb;
  std::vector<std::unique_ptr<gpu::TensorBuffer>> features;
  // Input k of the engine reads the frame of rank inputs[k] in the window, or the features of rank inputs[k]
  // - kTemporalFixFrames.
  std::array<std::size_t, 2 * kTemporalFixFrames> inputs{};
  std::vector<std::size_t> fresh;  // buffers ingested for the current pass, encoded just before it
  std::uint64_t runs = 0;
  std::uint64_t mirrored = 0;  // passes whose window was mirrored at an edge
  std::uint64_t raws = 0;      // raw ingestions, each encoded once
  std::uint64_t held = 0;      // passes avoided: held drawing whose SPAN is reused, the previous one copied

  // The pass of a frame, deferred until the SPAN reuse decision (TemporalIngest::settle): a reused held
  // drawing does not need it. Its inputs are fixed at ingestion, as for an immediate pass.
  struct Deferred {
    SourceId id;
    std::uint32_t epoch = 0;
    std::array<gpu::Tensor, std::size_t{2} * kTemporalFixFrames> inputs{};
    std::size_t count = 0;
    bool mirrored = false;
  };
  std::optional<Deferred> deferred;

  // The raw frame behind a stabilization output: the pair's measurements (held drawing, SPAN reused) are made
  // on it and not on the output, which the stabilization retouches at each frame: a held drawing would hardly
  // look held there any more. Recorded at each pass, for the tensor that receives the output.
  void note_origin(const gpu::Tensor& out, std::size_t raw, const DecodedFrame& frame) {
    forget_origin(out);
    origins[next_origin++ % origins.size()] =
        Origin{.handle = out.handle, .offset = out.offset, .raw = raw, .id = frame.id, .epoch = frame.epoch};
  }
  // out receives a frame without stabilization (pass skipped): it no longer comes from any raw buffer, whose
  // frame, still kept, is not its own.
  void forget_origin(const gpu::Tensor& out) {
    for (Origin& o : origins)
      if (o.handle == out.handle && o.offset == out.offset) o = Origin{};
  }
  // The raw buffer of the last frame written into t, if it still keeps it; nullopt if t is not a
  // stabilization output or if the buffer received another frame since.
  std::optional<std::size_t> origin_of(const gpu::Tensor& t) const {
    for (const Origin& o : origins) {
      if (o.handle == 0 || o.handle != t.handle || o.offset != t.offset) continue;
      if (o.raw >= window.capacity()) return std::nullopt;  // window rebuilt since
      const TemporalWindow::Raw& r = window.raw(o.raw);
      if (r.filled && r.id == o.id && r.epoch == o.epoch) return o.raw;
      return std::nullopt;
    }
    return std::nullopt;
  }

 private:
  struct Origin {
    std::uintptr_t handle = 0;
    std::uint64_t offset = 0;
    std::size_t raw = 0;
    SourceId id;
    std::uint32_t epoch = 0;
  };
  std::array<Origin, 8> origins{};
  std::size_t next_origin = 0;
};

}  // namespace kirari::app::play
