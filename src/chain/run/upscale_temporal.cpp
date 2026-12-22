#include "chain/run/upscale_temporal.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "chain/run/stage_blame.h"
#include "core/log.h"
#include "onnx/onnx_cache.h"
#include "onnx/onnx_frames.h"

namespace kirari::app::play {
namespace {

constexpr auto kRadius = static_cast<std::size_t>(kTemporalFixRadius);
constexpr auto kFrames = static_cast<std::size_t>(kTemporalFixFrames);

gpu::Shape planes3(int width, int height) {
  return gpu::Shape{.dims = {1, 3, height, width}};
}

// The rank of frame behind the head: 0 for the head, otherwise the one where next() gives it.
std::size_t rank_of(const DecodedFrame& frame, std::size_t ahead, const NextFrame& next) {
  for (std::size_t q = 1; q <= ahead; ++q) {
    const DecodedFrame* candidate = next(q);
    if (candidate == nullptr) return 0;
    if (candidate->id == frame.id && candidate->epoch == frame.epoch) return q;
  }
  return 0;
}

// A neighbor with a timestamp and of the source's size; another size is not read, its SourceResized refusal
// will come when it is at the head.
bool same_source_size(const DecodedFrame* frame, int width, int height) {
  return frame != nullptr && frame->pts_us != kNoPts && frame->width == width && frame->height == height;
}

}  // namespace

std::size_t temporal_frames_ahead(const StageShared& shared, std::size_t base) {
  const UpscaleSetup& setup = shared.setup;
  if (setup.temporal_fix == nullptr) return base;
  // The next frame is read ahead without base counting it (LookAhead): its window must be there too.
  const bool next = setup.drba_by_shot || shared.engines.looks_ahead();
  return std::max<std::size_t>(base, next ? 1 : 0) + kRadius;
}

// --- Ingestion and deband ---

std::expected<bool, Refusal> TemporalIngest::ingest_plain(const DecodedFrame& frame, gpu::IngestSpec spec,
                                                          const gpu::Tensor& rgb) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  spec.deband = wants_deband() && ops.debands_on_ingest();
  if (auto ok = ops.ingest(frame, spec, rgb); !ok) return std::unexpected(std::move(ok.error()));
  return spec.deband ? std::expected<bool, Refusal>{true} : deband(rgb);
}

std::expected<bool, Refusal> TemporalIngest::deband(const gpu::Tensor& rgb) {
  if (!wants_deband()) return false;
  auto ok = setup_.backend->kernels()->deband(rgb);
  if (ok) return true;
  if (ok.error().code != RefusalCode::FormatUnsupported) return std::unexpected(std::move(ok.error()));
  deband_op_ = false;  // the display debands instead
  return false;
}

bool TemporalIngest::wants_deband() const {
  return deband_op_ && setup_.engine != nullptr && setup_.live && setup_.live->deband_source();
}

// --- Stabilization ---

bool TemporalIngest::defers() const {
  return setup_.temporal_fix != nullptr && setup_.engine != nullptr && !shared_.engines.drba() &&
         !setup_.drba_by_shot && !setup_.smooth_drawings && setup_.gmfss.use == GmfssUse::Off;
}

const gpu::Tensor& TemporalIngest::decision_source(const gpu::Tensor& t) const {
  if (setup_.temporal_fix == nullptr) return t;
  const auto raw = buffers_.origin_of(t);
  return raw ? buffers_.rgb[*raw]->tensor() : t;
}

std::expected<void, Refusal> TemporalIngest::allocate(std::size_t frames_ahead) {
  if (setup_.temporal_fix == nullptr) return {};
  if (setup_.temporal_encoder == nullptr || setup_.temporal_features <= 0)
    return refuse(RefusalCode::ModelMismatch, "temporal stabilization: encoder or features missing");
  frames_ahead_ = frames_ahead;
  // From the head minus the radius to the furthest frame read ahead, plus a spare buffer.
  const std::size_t capacity = kRadius + 1 + frames_ahead + 1;
  buffers_.window = TemporalWindow(capacity);
  buffers_.rgb.clear();
  buffers_.features.clear();
  const gpu::Shape features{.dims = {1, setup_.temporal_features, setup_.work_height, setup_.work_width}};
  for (std::size_t i = 0; i < capacity; ++i) {
    auto tensor =
        setup_.backend->alloc_tensor(gpu::TensorType::F16, planes3(setup_.work_width, setup_.work_height));
    if (!tensor) return std::unexpected(std::move(tensor.error()));
    buffers_.rgb.push_back(std::move(*tensor));
    auto encoded = setup_.backend->alloc_tensor(gpu::TensorType::F16, features);
    if (!encoded) return std::unexpected(std::move(encoded.error()));
    buffers_.features.push_back(std::move(*encoded));
  }
  const std::span<const std::string> names = setup_.temporal_fix->input_names();
  const std::size_t expected = 2 * kFrames;
  if (names.size() != expected) {
    return refuse(RefusalCode::ModelMismatch,
                  std::format("temporal stabilization: {} inputs instead of {}", names.size(), expected));
  }
  // Engine input k (in the order of input_names) reads the frame, or the features, at rank r of the window.
  for (std::size_t k = 0; k < names.size(); ++k) {
    std::size_t slot = 2 * kFrames;
    for (int r = 0; r < kTemporalFixFrames; ++r) {
      const auto rank = static_cast<std::size_t>(r);
      if (names[k] == onnx::frame_input_name(kTemporalFixInput, r)) slot = rank;
      if (names[k] == onnx::feature_input_name(kTemporalFixFeatures, r)) slot = kFrames + rank;
    }
    if (slot == 2 * kFrames) {
      return refuse(RefusalCode::ModelMismatch,
                    std::format("temporal stabilization: unknown input \"{}\"", names[k]));
    }
    buffers_.inputs[k] = slot;
  }
  log_channel("gpu")->info(
      "temporal stabilization: {} buffers of {}x{} (features with {} channels), {} frames ahead", capacity,
      setup_.work_width, setup_.work_height, setup_.temporal_features, frames_ahead);
  return {};
}

std::expected<bool, Refusal> TemporalIngest::ingest(const DecodedFrame& frame, gpu::IngestSpec spec,
                                                    const gpu::Tensor& rgb) {
  if (setup_.temporal_fix == nullptr || frame.pts_us == kNoPts || !shared_.engines.temporal_wanted(frame)) {
    buffers_.forget_origin(rgb);
    return ingest_plain(frame, spec, rgb);
  }
  const std::size_t rank = rank_of(frame, frames_ahead_, shared_.next);
  TemporalWindow& window = buffers_.window;
  const auto raw = [&](const DecodedFrame& source) -> std::expected<std::size_t, Refusal> {
    if (auto found = window.find(source, spec.reduce)) return *found;
    // The buffer is reserved before ingestion: a refusal forgets the whole window.
    const std::size_t index = window.claim(source, spec.reduce, false);
    auto debanded = ingest_plain(source, spec, buffers_.rgb[index]->tensor());
    if (!debanded) {
      window.clear();
      return std::unexpected(std::move(debanded.error()));
    }
    window.set_debanded(index, *debanded);
    buffers_.fresh.push_back(index);
    ++buffers_.raws;
    return index;
  };
  buffers_.fresh.clear();
  auto center = raw(frame);
  if (!center) return std::unexpected(std::move(center.error()));
  for (std::size_t k = 1; k <= kRadius; ++k) {
    const DecodedFrame* after = shared_.next(rank + k);
    if (!same_source_size(after, setup_.source_width, setup_.source_height)) break;
    if (auto ok = raw(*after); !ok) return std::unexpected(std::move(ok.error()));
  }
  bool mirrored = false;
  const std::array<std::size_t, kTemporalFixFrames> chosen = window.window(*center, &mirrored);
  std::array<gpu::Tensor, std::size_t{2} * kTemporalFixFrames> slots{};
  const std::span<gpu::Tensor> inputs(slots.data(), setup_.temporal_fix->input_names().size());
  for (std::size_t k = 0; k < inputs.size(); ++k) {
    const std::size_t slot = buffers_.inputs[k];
    inputs[k] = slot < kFrames ? buffers_.rgb[chosen[slot]]->tensor()
                               : buffers_.features[chosen[slot - kFrames]]->tensor();
  }
  std::array outputs{rgb};
  const gpu::Lane before = shared_.lane.now();
  shared_.lane.use(gpu::Lane::Upscale);
  // The frames ingested for this pass are encoded once, on the lane of the window that reads them; the others
  // take over their kept features (onnx/onnx_cache.h).
  std::expected<void, Refusal> ok;
  for (const std::size_t index : buffers_.fresh) {
    std::array encode_in{buffers_.rgb[index]->tensor()};
    std::array encode_out{buffers_.features[index]->tensor()};
    ok = setup_.backend->enqueue(*setup_.temporal_encoder, encode_in, encode_out);
    if (!ok) break;
  }
  const bool defer = ok && defers();
  if (defer) {
    TemporalBuffers::Deferred& d = buffers_.deferred.emplace(TemporalBuffers::Deferred{});
    d.id = frame.id;
    d.epoch = frame.epoch;
    d.count = inputs.size();
    d.mirrored = mirrored;
    std::ranges::copy(inputs, d.inputs.begin());
  } else if (ok) {
    ok = setup_.backend->enqueue(*setup_.temporal_fix, inputs, outputs);
  }
  shared_.lane.use(before);
  if (!ok) {
    window.clear();  // features maybe not written: nothing is taken over
    return std::unexpected(std::move(blame_stage(std::move(ok), kTemporalRefusalKey).error()));
  }
  if (!defer) {
    ++buffers_.runs;
    if (mirrored) ++buffers_.mirrored;
  }
  buffers_.note_origin(rgb, *center, frame);
  return window.raw(*center).debanded;
}

std::expected<void, Refusal> TemporalIngest::settle(const DecodedFrame& frame, bool skip) {
  auto deferred = std::exchange(buffers_.deferred, std::nullopt);
  if (!deferred || deferred->id != frame.id || deferred->epoch != frame.epoch) return {};
  // The inputs have not moved since ingestion: no other frame is ingested between the two.
  const gpu::Tensor& out = shared_.frames.now().rgb->tensor();
  const gpu::Lane before = shared_.lane.now();
  shared_.lane.use(gpu::Lane::Upscale);
  std::expected<void, Refusal> ok;
  if (skip) {
    ok = setup_.backend->kernels()->resample(shared_.frames.before().rgb->tensor(), kernels::Filter::Area,
                                             out);
  } else {
    std::array outputs{out};
    ok = setup_.backend->enqueue(*setup_.temporal_fix,
                                 std::span<const gpu::Tensor>(deferred->inputs.data(), deferred->count),
                                 outputs);
  }
  shared_.lane.use(before);
  if (!ok) {
    buffers_.window.clear();
    return std::unexpected(std::move(blame_stage(std::move(ok), kTemporalRefusalKey).error()));
  }
  ++(skip ? buffers_.held : buffers_.runs);
  if (!skip && deferred->mirrored) ++buffers_.mirrored;
  return {};
}

void TemporalIngest::log() const {
  if (setup_.temporal_fix == nullptr) return;
  log_channel("gpu")->info(
      "temporal stabilization: {} passes, {} avoided on a reused held drawing, {} mirrored at an edge, "
      "{} "
      "raw ingestions encoded once",
      buffers_.runs, buffers_.held, buffers_.mirrored, buffers_.raws);
}

}  // namespace kirari::app::play
