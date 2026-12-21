// The passes of the native kernels' verdict (verdict_probes.h).
#include "app/play/engines/verdict_probes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <optional>
#include <span>
#include <utility>

#include "app/play/engines/kernel_verdict.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/span_tiles.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::app::play {

namespace {

using Buffer = std::unique_ptr<gpu::TensorBuffer>;

std::size_t element_size(gpu::TensorType type) {
  return type == gpu::TensorType::F16 ? 2U : 4U;
}

// The instants of the interpolation passes: one on each side of the middle (DistilDRBA changes its central
// image at ½).
constexpr std::array<float, 2> kInstants{0.25F, 0.75F};

}  // namespace

// --- Tensors ---

std::expected<Buffer, Refusal> verdict_tensor(gpu::Backend& backend, int channels, int width, int height,
                                              gpu::TensorType type) {
  return backend.alloc_tensor(type, gpu::Shape{.dims = {1, channels, height, width}});
}

std::expected<void, Refusal> put_verdict_image(gpu::Backend& backend, const gpu::Tensor& tensor,
                                               const kernels::RgbImage& image) {
  gpu::KernelOps* ops = backend.kernels();
  if (ops == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: no KernelOps"});
  if (tensor.shape.dims[1] != 3 || tensor.shape.dims[2] != image.height() ||
      tensor.shape.dims[3] != image.width())
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid, "verdict: image and tensor of different shapes"});
  return ops->write_tensor(tensor, tensor_bytes(image, tensor.type));
}

std::expected<kernels::RgbImage, Refusal> take_verdict_image(gpu::Backend& backend,
                                                             const gpu::Tensor& tensor) {
  gpu::KernelOps* ops = backend.kernels();
  if (ops == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: no KernelOps"});
  if (tensor.shape.dims[1] != 3)
    return std::unexpected(Refusal{RefusalCode::ShapeInvalid, "verdict: an image has three planes"});
  const auto width = static_cast<int>(tensor.shape.dims[3]);
  const auto height = static_cast<int>(tensor.shape.dims[2]);
  backend.drain();  // the work of the other lanes too (GMFSS's pair, TemporalFix's encoder)
  std::vector<std::byte> bytes(3 * static_cast<std::size_t>(width) * static_cast<std::size_t>(height) *
                               element_size(tensor.type));
  if (auto read = ops->read_tensor(tensor, bytes); !read) return std::unexpected(std::move(read.error()));
  return image_from_bytes(bytes, width, height, tensor.type);
}

// --- SPAN ---

std::expected<kernels::RgbImage, Refusal> run_for_verdict(gpu::Backend& backend, gpu::Engine& engine,
                                                          const kernels::RgbImage& input, int out_width,
                                                          int out_height, gpu::TensorType type) {
  backend.use_lane(gpu::Lane::Upscale);
  auto in = verdict_tensor(backend, 3, input.width(), input.height(), type);
  if (!in) return std::unexpected(std::move(in.error()));
  auto out = verdict_tensor(backend, 3, out_width, out_height, type);
  if (!out) return std::unexpected(std::move(out.error()));
  if (auto written = put_verdict_image(backend, (*in)->tensor(), input); !written)
    return std::unexpected(std::move(written.error()));
  const std::array inputs{(*in)->tensor()};
  std::array outputs{(*out)->tensor()};
  if (auto ran = backend.enqueue(engine, inputs, outputs); !ran)
    return std::unexpected(std::move(ran.error()));
  return take_verdict_image(backend, (*out)->tensor());
}

namespace {

// The disc of the second input: a moving drawing in the middle of a still background, what the tiles
// recompute.
struct Disc {
  float cx = 0;
  float cy = 0;
  float radius = 0;
};
Disc span_disc(int width, int height) {
  return {.cx = static_cast<float>(width) * 0.5F,
          .cy = static_cast<float>(height) * 0.5F,
          .radius = static_cast<float>(std::min(width, height)) / 8.0F};
}

// The core of the moving tiles: the tiles that the disc's box touches, dilated by the network's reach (the
// outputs it changes), in the engine's grid.
std::vector<std::uint8_t> disc_core(const kernels::SpanTileGrid& grid, const Disc& disc) {
  std::vector<std::uint8_t> core(static_cast<std::size_t>(grid.count()), 0);
  const int x0 = static_cast<int>(std::floor(disc.cx - disc.radius)) / grid.tile_w - grid.reach_cols;
  const int x1 = static_cast<int>(std::ceil(disc.cx + disc.radius)) / grid.tile_w + grid.reach_cols;
  const int y0 = static_cast<int>(std::floor(disc.cy - disc.radius)) / grid.tile_h - grid.reach_rows;
  const int y1 = static_cast<int>(std::ceil(disc.cy + disc.radius)) / grid.tile_h + grid.reach_rows;
  for (int row = std::max(0, y0); row <= std::min(grid.rows - 1, y1); ++row)
    for (int col = std::max(0, x0); col <= std::min(grid.cols - 1, x1); ++col)
      core[static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.cols) +
           static_cast<std::size_t>(col)] = 1;
  return core;
}

// A ring slot written then read back, on its timeline: each write waits for the previous read (even value)
// and signals an odd one, each read waits for it and frees the slot (core/ring.h).
struct SlotTimeline {
  const RingSlotDesc* slot = nullptr;
  std::uint64_t value = 0;
  gpu::RingTarget target() const {
    return {.slot = slot, .sync = {.wait_value = value, .signal_value = value + 1}};
  }
};

std::expected<kernels::RgbImage, Refusal> read_slot(gpu::Backend& backend, SlotTimeline& timeline,
                                                    const gpu::Tensor& rgb) {
  const gpu::RingWrite sync{.wait_value = timeline.value + 1, .signal_value = timeline.value + 2};
  timeline.value += 2;
  if (auto read = backend.kernels()->read_ring(*timeline.slot, sync, rgb); !read)
    return std::unexpected(std::move(read.error()));
  return take_verdict_image(backend, rgb);
}

}  // namespace

std::vector<kernels::RgbImage> span_verdict_inputs(int width, int height) {
  std::vector<kernels::RgbImage> inputs{verdict_image(width, height)};
  kernels::RgbImage moved = inputs.front();
  const Disc disc = span_disc(width, height);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const float d = std::hypot(static_cast<float>(x) - disc.cx, static_cast<float>(y) - disc.cy);
      if (d >= disc.radius) continue;
      constexpr std::array<float, 3> kSkin{0.97F, 0.80F, 0.70F};
      for (std::size_t c = 0; c < 3; ++c)
        moved.planes[c].at(x, y) = d < disc.radius - 2.0F ? kSkin[c] : 0.05F;
    }
  }
  inputs.push_back(std::move(moved));
  return inputs;
}

std::expected<VerdictShots, Refusal> span_reference_pass(gpu::Backend& backend, gpu::Engine& engine,
                                                         int width, int height, int factor,
                                                         gpu::TensorType type) {
  VerdictShots shots;
  for (const kernels::RgbImage& input : span_verdict_inputs(width, height)) {
    auto out = run_for_verdict(backend, engine, input, width * factor, height * factor, type);
    if (!out) return std::unexpected(std::move(out.error()));
    shots.push_back({.what = "whole", .reference = shots.size(), .image = std::move(*out)});
  }
  return shots;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
namespace {

// The tensors and the slot of the SPAN playback pass.
struct SpanPlayback {
  gpu::Backend& backend;
  gpu::Engine& engine;
  std::array<Buffer, 2> ins;
  Buffer out;
  Buffer readback;  // the slot read back, when SPAN writes the ring
  SlotTimeline timeline;
  bool ring = false;

  std::expected<void, Refusal> run(std::size_t input, bool with_output) {
    const std::array inputs{ins[input]->tensor()};
    std::array outputs{out->tensor()};
    const std::span<gpu::Tensor> written =
        with_output ? std::span<gpu::Tensor>(outputs) : std::span<gpu::Tensor>();
    auto ran = ring ? backend.enqueue_ring(engine, inputs, written, timeline.target())
                    : backend.enqueue(engine, inputs, written);
    if (!ran) return std::unexpected(std::move(ran.error()));
    return {};
  }
  std::expected<kernels::RgbImage, Refusal> read_ring() {
    return read_slot(backend, timeline, readback->tensor());
  }
};

std::expected<SpanPlayback, Refusal> span_playback(gpu::Backend& backend, gpu::Engine& engine, int width,
                                                   int height, int factor, const RingSlotDesc* slot) {
  SpanPlayback run{.backend = backend, .engine = engine, .timeline = {.slot = slot}};
  run.ring = slot != nullptr && backend.capabilities().ring_targets;
  const std::vector<kernels::RgbImage> images = span_verdict_inputs(width, height);
  for (std::size_t i = 0; i < run.ins.size(); ++i) {
    auto made = verdict_tensor(backend, 3, width, height);
    if (!made) return std::unexpected(std::move(made.error()));
    run.ins[i] = std::move(*made);
    if (auto put = put_verdict_image(backend, run.ins[i]->tensor(), images[i]); !put)
      return std::unexpected(std::move(put.error()));
  }
  auto out = verdict_tensor(backend, 3, width * factor, height * factor);
  if (!out) return std::unexpected(std::move(out.error()));
  run.out = std::move(*out);
  if (run.ring) {
    auto made = verdict_tensor(backend, 3, width * factor, height * factor);
    if (!made) return std::unexpected(std::move(made.error()));
    run.readback = std::move(*made);
  }
  return run;
}

// A source frame: SPAN and the slot write in one call, the output tensor written too.
std::expected<void, Refusal> source_frame_shots(SpanPlayback& run, VerdictShots& shots) {
  if (auto ran = run.run(0, true); !ran) return ran;
  if (run.ring) {
    auto read = run.read_ring();
    if (!read) return std::unexpected(std::move(read.error()));
    shots.push_back({.what = "ring", .reference = 0, .image = std::move(*read), .clamped = true});
  }
  auto whole = take_verdict_image(run.backend, run.out->tensor());
  if (!whole) return std::unexpected(std::move(whole.error()));
  shots.push_back(
      {.what = run.ring ? "output beside the ring" : "whole", .reference = 0, .image = std::move(*whole)});
  return {};
}

// An intermediate frame: the slot alone, without an output tensor (upscale_span.cpp, finish). An engine
// that does not offer it says so by a refusal of format or input.
std::expected<void, Refusal> ring_only_shot(SpanPlayback& run, VerdictShots& shots) {
  if (auto only = run.run(0, false); !only) {
    const RefusalCode code = only.error().code;
    if (code == RefusalCode::FormatUnsupported || code == RefusalCode::InputMismatch) return {};
    return only;
  }
  auto read = run.read_ring();
  if (!read) return std::unexpected(std::move(read.error()));
  shots.push_back(
      {.what = "ring without an output", .reference = 0, .image = std::move(*read), .clamped = true});
  return {};
}

// The moving tiles: the output holds the first frame's, the second frame differs by its disc; only the
// tiles the disc reaches are computed, the others kept.
std::expected<void, Refusal> moving_tiles_shot(SpanPlayback& run, const kernels::SpanTileGrid& grid,
                                               int width, int height, VerdictShots& shots) {
  const std::vector<std::uint8_t> core = disc_core(grid, span_disc(width, height));
  if (!run.engine.next_span_tiles(core, 0, 0, nullptr)) return {};
  if (auto ran = run.run(1, true); !ran) {
    static_cast<void>(run.engine.next_span_tiles({}, 0, 0, nullptr));
    return ran;
  }
  auto read = run.ring ? run.read_ring() : take_verdict_image(run.backend, run.out->tensor());
  if (!read) return std::unexpected(std::move(read.error()));
  shots.push_back({.what = "moving tiles", .reference = 1, .image = std::move(*read), .clamped = run.ring});
  return {};
}

}  // namespace

std::expected<VerdictShots, Refusal> span_playback_pass(gpu::Backend& backend, gpu::Engine& engine, int width,
                                                        int height, int factor, const RingSlotDesc* slot) {
  if (backend.kernels() == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: no KernelOps"});
  backend.use_lane(gpu::Lane::Upscale);
  auto run = span_playback(backend, engine, width, height, factor, slot);
  if (!run) return std::unexpected(std::move(run.error()));
  VerdictShots shots;
  if (auto done = source_frame_shots(*run, shots); !done) return std::unexpected(std::move(done.error()));
  const kernels::SpanTileGrid grid = engine.span_tile_grid();
  if (run->ring && grid.usable()) {
    if (auto done = ring_only_shot(*run, shots); !done) return std::unexpected(std::move(done.error()));
  }
  if (grid.usable()) {
    if (auto done = moving_tiles_shot(*run, grid, width, height, shots); !done)
      return std::unexpected(std::move(done.error()));
  }
  backend.drain();
  return shots;
}

// --- RIFE ---

namespace {

std::expected<std::vector<Buffer>, Refusal> scene_tensors(gpu::Backend& backend, int count, int width,
                                                          int height) {
  std::vector<Buffer> frames;
  for (int i = 0; i < count; ++i) {
    auto made = verdict_tensor(backend, 3, width, height);
    if (!made) return std::unexpected(std::move(made.error()));
    if (auto put = put_verdict_image(backend, (*made)->tensor(), verdict_scene_frame(i, width, height)); !put)
      return std::unexpected(std::move(put.error()));
    frames.push_back(std::move(*made));
  }
  return frames;
}

// The output of an interpolation pass: the padded image, or the flow (1 × 4) and mask (1 × 1).
struct MotionOutputs {
  Buffer image;
  Buffer flow;
  Buffer mask;
  std::vector<gpu::Tensor> tensors;
};

std::expected<MotionOutputs, Refusal> motion_outputs(gpu::Backend& backend, const kernels::RifeGeometry& g,
                                                     bool motion) {
  MotionOutputs out;
  if (motion) {
    auto flow = verdict_tensor(backend, 4, g.padded_width, g.padded_height);
    if (!flow) return std::unexpected(std::move(flow.error()));
    auto mask = verdict_tensor(backend, 1, g.padded_width, g.padded_height);
    if (!mask) return std::unexpected(std::move(mask.error()));
    out.flow = std::move(*flow);
    out.mask = std::move(*mask);
    out.tensors = {out.flow->tensor(), out.mask->tensor()};
  } else {
    auto image = verdict_tensor(backend, 3, g.padded_width, g.padded_height);
    if (!image) return std::unexpected(std::move(image.error()));
    out.image = std::move(*image);
    out.tensors = {out.image->tensor()};
  }
  return out;
}

// The frame of an interpolation pass as the stage takes it: the padded image cropped, or the motion applied
// to a and b at instant t, estimated at the output's instant (at_instant, like direct RIFE and DistilDRBA).
std::expected<kernels::RgbImage, Refusal> finish_motion(gpu::Backend& backend, const MotionOutputs& out,
                                                        const kernels::RifeGeometry& g, int width, int height,
                                                        const gpu::Tensor& a, const gpu::Tensor& b, float t) {
  gpu::KernelOps& ops = *backend.kernels();
  auto result = verdict_tensor(backend, 3, width, height);
  if (!result) return std::unexpected(std::move(result.error()));
  if (out.image) {
    if (auto cropped = ops.rife_crop(out.image->tensor(), (*result)->tensor()); !cropped)
      return std::unexpected(std::move(cropped.error()));
  } else {
    const gpu::Motion motion{
        .flow = out.flow->tensor(),
        .mask = out.mask->tensor(),
        .area = kernels::Window{.x = g.left, .y = g.top, .width = width, .height = height},
        .at_instant = true};
    if (auto blended = ops.warp_blend(a, b, motion, t, (*result)->tensor()); !blended)
      return std::unexpected(std::move(blended.error()));
  }
  return take_verdict_image(backend, (*result)->tensor());
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<VerdictShots, Refusal> rife_verdict_pass(gpu::Backend& backend, gpu::Engine& engine,
                                                       const RifeProbe& probe) {
  if (backend.kernels() == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: no KernelOps"});
  gpu::KernelOps& ops = *backend.kernels();
  const kernels::RifeGeometry& g = probe.geometry;
  backend.use_lane(gpu::Lane::Interpolate);
  auto frames = scene_tensors(backend, 3, probe.width, probe.height);
  if (!frames) return std::unexpected(std::move(frames.error()));
  auto input = verdict_tensor(backend, probe.planes, g.padded_width, g.padded_height);
  if (!input) return std::unexpected(std::move(input.error()));
  auto out = motion_outputs(backend, g, probe.motion);
  if (!out) return std::unexpected(std::move(out.error()));
  VerdictShots shots;
  // Pairs (0, 1) then (1, 2): the second takes over the first's B, its encoding reused by the engines that
  // keep it (next_pair_follows) and its input refilled by rife_pair where the backend has it.
  for (int pair = 0; pair < 2; ++pair) {
    const gpu::Tensor& a = (*frames)[static_cast<std::size_t>(pair)]->tensor();
    const gpu::Tensor& b = (*frames)[static_cast<std::size_t>(pair) + 1]->tensor();
    for (std::size_t i = 0; i < kInstants.size(); ++i) {
      const float t = kInstants[i];
      std::expected<void, Refusal> filled;
      if (i == 0 && pair == 1) {
        engine.next_pair_follows();
        filled = ops.rife_pair(a, b, t, (*input)->tensor());
        if (!filled && filled.error().code == RefusalCode::FormatUnsupported)
          filled = ops.rife_input(a, b, t, (*input)->tensor());
      } else if (i == 0) {
        filled = ops.rife_input(a, b, t, (*input)->tensor());
      } else {
        // The next instant of the same pair: only its time planes change.
        filled = ops.rife_time((*input)->tensor(), t);
        if (filled)
          engine.next_times_only();
        else if (filled.error().code == RefusalCode::FormatUnsupported)
          filled = ops.rife_input(a, b, t, (*input)->tensor());
      }
      if (!filled) return std::unexpected(std::move(filled.error()));
      const std::array inputs{(*input)->tensor()};
      std::vector<gpu::Tensor> outputs = out->tensors;
      if (auto ran = backend.enqueue(engine, inputs, outputs); !ran)
        return std::unexpected(std::move(ran.error()));
      auto image = finish_motion(backend, *out, g, probe.width, probe.height, a, b, t);
      if (!image) return std::unexpected(std::move(image.error()));
      shots.push_back({.what = std::format("pair {} t {:.2f}", pair, t),
                       .reference = shots.size(),
                       .image = std::move(*image)});
    }
  }
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return shots;
}

// --- DistilDRBA ---

std::expected<VerdictShots, Refusal> drba_verdict_pass(gpu::Backend& backend, gpu::Engine& engine,
                                                       const DrbaProbe& probe) {
  if (backend.kernels() == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: no KernelOps"});
  gpu::KernelOps& ops = *backend.kernels();
  const kernels::RifeGeometry& g = probe.geometry;
  backend.use_lane(gpu::Lane::Interpolate);
  auto frames = scene_tensors(backend, 4, probe.width, probe.height);
  if (!frames) return std::unexpected(std::move(frames.error()));
  auto pair01 = verdict_tensor(backend, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height);
  if (!pair01) return std::unexpected(std::move(pair01.error()));
  auto pair12 = verdict_tensor(backend, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height);
  if (!pair12) return std::unexpected(std::move(pair12.error()));
  auto out = motion_outputs(backend, g, probe.motion);
  if (!out) return std::unexpected(std::move(out.error()));
  VerdictShots shots;
  // Images 0 to 3, a = 1 and b = 2: before ½ centred on a (img0 the image before), from ½ on b (img2 the
  // image after), the warp reading the centre image then the other (upscale_drba.cpp).
  for (const float t : kInstants) {
    const kernels::DrbaCall call = kernels::drba_call(t);
    const gpu::Tensor& a = (*frames)[1]->tensor();
    const gpu::Tensor& b = (*frames)[2]->tensor();
    const gpu::Tensor& img0 = call.on_b ? a : (*frames)[0]->tensor();
    const gpu::Tensor& img1 = call.on_b ? b : a;
    const gpu::Tensor& img2 = call.on_b ? (*frames)[3]->tensor() : b;
    if (auto ok = ops.rife_input(img0, img1, call.u, (*pair01)->tensor()); !ok)
      return std::unexpected(std::move(ok.error()));
    if (auto ok = ops.rife_input(img1, img2, call.u, (*pair12)->tensor()); !ok)
      return std::unexpected(std::move(ok.error()));
    const std::array inputs{(*pair01)->tensor(), (*pair12)->tensor()};
    std::vector<gpu::Tensor> outputs = out->tensors;
    if (auto ran = backend.enqueue(engine, inputs, outputs); !ran)
      return std::unexpected(std::move(ran.error()));
    auto image = call.on_b ? finish_motion(backend, *out, g, probe.width, probe.height, b, a, 1.0F - t)
                           : finish_motion(backend, *out, g, probe.width, probe.height, a, b, t);
    if (!image) return std::unexpected(std::move(image.error()));
    shots.push_back(
        {.what = std::format("t {:.2f}", t), .reference = shots.size(), .image = std::move(*image)});
  }
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return shots;
}

// --- TemporalFix ---

std::expected<VerdictShots, Refusal> tfix_verdict_pass(gpu::Backend& backend, gpu::Engine& encoder,
                                                       gpu::Engine& window, const TfixProbe& probe) {
  constexpr auto kFrames = static_cast<std::size_t>(kernels::kTfixFrames);
  if (encoder.input_names().size() != 1 || window.input_names().size() != 2 * kFrames)
    return std::unexpected(Refusal{RefusalCode::ModelMismatch, "verdict: TemporalFix of another shape"});
  backend.use_lane(gpu::Lane::Upscale);
  auto frames = scene_tensors(backend, static_cast<int>(kFrames), probe.width, probe.height);
  if (!frames) return std::unexpected(std::move(frames.error()));
  std::vector<Buffer> packed;
  std::vector<gpu::Tensor> inputs(2 * kFrames);
  for (std::size_t k = 0; k < kFrames; ++k) {
    auto made = verdict_tensor(backend, probe.packed_planes, probe.width, probe.height);
    if (!made) return std::unexpected(std::move(made.error()));
    packed.push_back(std::move(*made));
    const std::array encode_in{(*frames)[k]->tensor()};
    std::array encode_out{packed.back()->tensor()};
    if (auto encoded = backend.enqueue(encoder, encode_in, encode_out); !encoded)
      return std::unexpected(std::move(encoded.error()));
    inputs[k] = (*frames)[k]->tensor();
    inputs[kFrames + k] = packed.back()->tensor();
  }
  auto out = verdict_tensor(backend, 3, probe.width, probe.height);
  if (!out) return std::unexpected(std::move(out.error()));
  std::array outputs{(*out)->tensor()};
  if (auto ran = backend.enqueue(window, inputs, outputs); !ran)
    return std::unexpected(std::move(ran.error()));
  auto image = take_verdict_image(backend, (*out)->tensor());
  if (!image) return std::unexpected(std::move(image.error()));
  VerdictShots shots;
  shots.push_back({.what = "middle frame", .reference = 0, .image = std::move(*image)});
  return shots;
}

// --- GMFSS ---

namespace {

// The pair's outputs and the fusion's inputs by name, as upscale_gmfss.cpp holds them (a single set).
struct NamedTensors {
  std::vector<std::pair<std::string, Buffer>> tensors;

  const gpu::Tensor* at(const std::string& name) const {
    const auto found = std::ranges::find(tensors, name, [](const auto& entry) { return entry.first; });
    return found == tensors.end() ? nullptr : &found->second->tensor();
  }
  std::expected<std::vector<gpu::Tensor>, Refusal> ordered(std::span<const std::string> names) const {
    std::vector<gpu::Tensor> out;
    for (const std::string& name : names) {
      const gpu::Tensor* tensor = at(name);
      if (tensor == nullptr)
        return std::unexpected(
            Refusal{RefusalCode::ModelMismatch, std::format("verdict: GMFSS tensor {}", name)});
      out.push_back(*tensor);
    }
    return out;
  }
};

std::expected<NamedTensors, Refusal> gmfss_tensors(gpu::Backend& backend, const kernels::RifeGeometry& g) {
  NamedTensors named;
  std::optional<Refusal> refused;
  const auto add = [&](std::string name, int channels, int scale) {
    if (refused) return;
    auto made = verdict_tensor(backend, channels, g.padded_width / scale, g.padded_height / scale);
    if (!made) {
      refused = std::move(made.error());
      return;
    }
    named.tensors.emplace_back(std::move(name), std::move(*made));
  };
  for (int side = 0; side < 2; ++side) {
    add(std::format("half{}", side), kernels::kGmfssImagePlanes, 2);
    add(std::format("feature{}_1", side), kernels::kGmfssFeaturePlanes, 2);
    for (int level = 1; level <= kernels::kGmfssLevels; ++level) {
      const int channels = kernels::gmfss_warped_channels(level);
      if (level > 1) add(std::format("source{}_{}", side, level), channels, 1 << level);
      add(std::format("motion{}_{}", side, level), kernels::kGmfssMotionChannels, 1 << level);
      add(std::format("warped{}_{}", side, level), channels, 1 << level);
    }
  }
  if (!refused) {
    auto time = verdict_tensor(backend, 1, 1, 1);
    if (time)
      named.tensors.emplace_back("time", std::move(*time));
    else
      refused = std::move(time.error());
  }
  if (refused) return std::unexpected(std::move(*refused));
  return named;
}

// Planes [first, first + count) of a 1 × c × h × w F16 tensor.
gpu::Tensor channel_slice(const gpu::Tensor& whole, std::int64_t first, std::int64_t count) {
  gpu::Tensor slice = whole;
  const std::int64_t plane = whole.shape.dims[2] * whole.shape.dims[3];
  slice.shape.dims[1] = count;
  slice.offset += static_cast<std::uint64_t>(first * plane) * sizeof(std::uint16_t);
  return slice;
}

// The eight splats of an instant: per side, the image and the level-1 features, then levels 2 and 3.
std::vector<gpu::KernelOps::SplatJob> splat_jobs(const NamedTensors& named, float t) {
  std::vector<gpu::KernelOps::SplatJob> jobs;
  for (int side = 0; side < 2; ++side) {
    const float s = kernels::gmfss_side_time(side, t);
    for (int level = 1; level <= kernels::kGmfssLevels; ++level) {
      const gpu::Tensor motion = *named.at(std::format("motion{}_{}", side, level));
      const gpu::Tensor warped = *named.at(std::format("warped{}_{}", side, level));
      if (level > 1) {
        jobs.push_back({.source = *named.at(std::format("source{}_{}", side, level)),
                        .motion = motion,
                        .s = s,
                        .out = warped});
        continue;
      }
      jobs.push_back({.source = *named.at(std::format("half{}", side)),
                      .motion = motion,
                      .s = s,
                      .out = channel_slice(warped, 0, kernels::kGmfssImagePlanes)});
      jobs.push_back(
          {.source = *named.at(std::format("feature{}_1", side)),
           .motion = motion,
           .s = s,
           .out = channel_slice(warped, kernels::kGmfssImagePlanes, kernels::kGmfssFeaturePlanes)});
    }
  }
  return jobs;
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<VerdictShots, Refusal> gmfss_verdict_pass(gpu::Backend& backend, gpu::Engine& pair,
                                                        gpu::Engine& fusion, const GmfssProbe& probe) {
  if (backend.kernels() == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: no KernelOps"});
  if (pair.input_names().size() != 1 || fusion.output_names().size() != 1)
    return std::unexpected(Refusal{RefusalCode::ModelMismatch, "verdict: GMFSS of another shape"});
  gpu::KernelOps& ops = *backend.kernels();
  const kernels::RifeGeometry& g = probe.geometry;
  auto named = gmfss_tensors(backend, g);
  if (!named) return std::unexpected(std::move(named.error()));
  auto pair_outputs = named->ordered(pair.output_names());
  if (!pair_outputs) return std::unexpected(std::move(pair_outputs.error()));
  auto fusion_inputs = named->ordered(fusion.input_names());
  if (!fusion_inputs) return std::unexpected(std::move(fusion_inputs.error()));
  const gpu::Tensor time = *named->at("time");
  auto images = scene_tensors(backend, 2, probe.width, probe.height);
  if (!images) return std::unexpected(std::move(images.error()));
  auto frames = verdict_tensor(backend, kernels::kGmfssFramePlanes, g.padded_width, g.padded_height);
  if (!frames) return std::unexpected(std::move(frames.error()));
  auto padded = verdict_tensor(backend, 3, g.padded_width, g.padded_height);
  if (!padded) return std::unexpected(std::move(padded.error()));
  auto cropped = verdict_tensor(backend, 3, probe.width, probe.height);
  if (!cropped) return std::unexpected(std::move(cropped.error()));
  backend.use_lane(gpu::Lane::Pair);
  if (auto ok = ops.gmfss_frames((*images)[0]->tensor(), (*images)[1]->tensor(), (*frames)->tensor()); !ok)
    return std::unexpected(std::move(ok.error()));
  static_cast<void>(pair.next_gmfss_pair(false));  // a first pair: nothing to take over
  const std::array pair_in{(*frames)->tensor()};
  if (auto paired = backend.enqueue(pair, pair_in, *pair_outputs); !paired)
    return std::unexpected(std::move(paired.error()));
  VerdictShots shots;
  backend.use_lane(gpu::Lane::Interpolate);
  for (const float t : {0.25F, 0.5F}) {
    const std::vector<gpu::KernelOps::SplatJob> jobs = splat_jobs(*named, t);
    std::array results{(*padded)->tensor()};
    // Like fuse_gmfss: the splats written into the fusion's input when the backend can, otherwise the splats
    // then the fusion.
    auto fused = ops.gmfss_fuse_splats(fusion, jobs, time, t, *fusion_inputs, results);
    if (!fused && fused.error().code == RefusalCode::FormatUnsupported) {
      fused = ops.soft_splat_fill(jobs, time, t);
      if (fused) fused = backend.enqueue(fusion, *fusion_inputs, results);
    }
    if (!fused) return std::unexpected(std::move(fused.error()));
    if (auto ok = ops.rife_crop((*padded)->tensor(), (*cropped)->tensor()); !ok)
      return std::unexpected(std::move(ok.error()));
    auto image = take_verdict_image(backend, (*cropped)->tensor());
    if (!image) return std::unexpected(std::move(image.error()));
    shots.push_back(
        {.what = std::format("t {:.2f}", t), .reference = shots.size(), .image = std::move(*image)});
  }
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return shots;
}

}  // namespace kirari::app::play
