// The passes of the native kernels' verdict (verdict_probes.h).
#include "app/play/engines/verdict_probes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "app/play/engines/frame_color.h"
#include "app/play/engines/kernel_verdict.h"
#include "kernels/ref/half.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/gmfss_poses.h"
#include "kernels/spec/span_tiles.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::app::play {

namespace {

using Buffer = std::unique_ptr<gpu::TensorBuffer>;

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
  return ops->write_tensor(tensor, tensor_image(image, tensor.type).bytes);
}

std::expected<TensorImage, Refusal> take_verdict_image(gpu::Backend& backend, const gpu::Tensor& tensor) {
  gpu::KernelOps* ops = backend.kernels();
  if (ops == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: no KernelOps"});
  if (tensor.shape.dims[1] != 3)
    return std::unexpected(Refusal{RefusalCode::ShapeInvalid, "verdict: an image has three planes"});
  TensorImage image{.width = static_cast<int>(tensor.shape.dims[3]),
                    .height = static_cast<int>(tensor.shape.dims[2]),
                    .type = tensor.type};
  image.bytes.resize(3 * image.plane_bytes());
  backend.drain();  // the work of the other lanes too (GMFSS's pair, TemporalFix's encoder)
  if (auto read = ops->read_tensor(tensor, image.bytes); !read)
    return std::unexpected(std::move(read.error()));
  return image;
}

// --- Ingestion ---

namespace {

// A YUV frame in host memory, as software decoding returns it: luma, then the chroma, interleaved (NV12,
// P010) or in two planes, 8- or 16-bit samples, rows with a margin.
class HostYuvFrame final : public FrameData {
 public:
  explicit HostYuvFrame(const kernels::YuvImage& image)
      : sample_(static_cast<std::size_t>(kernels::info(image.format).bytes)) {
    const auto width = static_cast<std::size_t>(image.y.width);
    const auto height = static_cast<std::size_t>(image.y.height);
    plane(width, height,
          [&](std::size_t x, std::size_t y) { return image.y.at(static_cast<int>(x), static_cast<int>(y)); });
    const auto chroma_width = static_cast<std::size_t>(image.u.width);
    const auto chroma_height = static_cast<std::size_t>(image.u.height);
    if (kernels::info(image.format).interleaved) {
      plane(2 * chroma_width, chroma_height, [&](std::size_t x, std::size_t y) {
        const kernels::PlaneU16& chroma = x % 2 == 0 ? image.u : image.v;
        return chroma.at(static_cast<int>(x / 2), static_cast<int>(y));
      });
      return;
    }
    for (const kernels::PlaneU16* chroma : {&image.u, &image.v}) {
      plane(chroma_width, chroma_height, [&](std::size_t x, std::size_t y) {
        return chroma->at(static_cast<int>(x), static_cast<int>(y));
      });
    }
  }
  FrameMemory memory() const override { return FrameMemory::Host; }
  int plane_count() const override { return static_cast<int>(bytes_.size()); }
  std::span<const std::byte> host_plane(int plane) const override {
    return bytes_[static_cast<std::size_t>(plane)];
  }
  std::size_t host_stride(int plane) const override { return strides_[static_cast<std::size_t>(plane)]; }
  std::uintptr_t native_plane(int /*plane*/) const override { return 0; }
  std::size_t native_pitch(int /*plane*/) const override { return 0; }
  std::uintptr_t ready_event() const override { return 0; }
  std::uint64_t ready_value() const override { return 0; }

 private:
  template <class Sample>
  void plane(std::size_t samples, std::size_t rows, const Sample& sample) {
    constexpr std::size_t kMargin = 32;
    const std::size_t stride = samples * sample_ + kMargin;
    std::vector<std::byte> bytes(stride * rows);
    for (std::size_t y = 0; y < rows; ++y) {
      for (std::size_t x = 0; x < samples; ++x) {
        const std::uint16_t value = sample(x, y);
        const std::size_t at = y * stride + x * sample_;
        bytes[at] = static_cast<std::byte>(value & 0xFFU);
        if (sample_ == 2) bytes[at + 1] = static_cast<std::byte>(value >> 8U);
      }
    }
    bytes_.push_back(std::move(bytes));
    strides_.push_back(stride);
  }
  std::size_t sample_ = 1;
  std::vector<std::vector<std::byte>> bytes_;
  std::vector<std::size_t> strides_;
};

// A format the ingestion is judged on: the decoder's, the reference's, the shot's name.
struct IngestFormat {
  PixelFormat decoded = PixelFormat::Nv12;
  kernels::Format kernel = kernels::Format::Nv12;
  std::string_view name;
};
constexpr std::array kInterleaved{
    IngestFormat{.decoded = PixelFormat::Nv12, .kernel = kernels::Format::Nv12, .name = "NV12"},
    IngestFormat{.decoded = PixelFormat::P010, .kernel = kernels::Format::P010, .name = "P010"}};
constexpr std::array kPlanar{
    IngestFormat{
        .decoded = PixelFormat::Yuv420p10, .kernel = kernels::Format::Yuv420p10, .name = "planar 4:2:0"},
    IngestFormat{
        .decoded = PixelFormat::Yuv444p16, .kernel = kernels::Format::Yuv444p16, .name = "planar 4:4:4"}};

}  // namespace

std::expected<VerdictShots, Refusal> ingest_verdict_pass(gpu::Backend& backend, const IngestProbe& probe) {
  gpu::KernelOps* ops = backend.kernels();
  if (ops == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: no KernelOps"});
  backend.use_lane(gpu::Lane::Upscale);
  const kernels::RgbImage image = verdict_image(probe.width, probe.height);
  VerdictShots shots;
  std::vector<IngestFormat> formats(kInterleaved.begin(), kInterleaved.end());
  std::ranges::copy_if(kPlanar, std::back_inserter(formats),
                       [&](const IngestFormat& f) { return f.decoded == probe.planar; });
  std::uint32_t id = 1;
  for (const IngestFormat& format : formats) {
    auto yuv = kernels::ref::rgb_to_yuv(image, format.kernel, kernel_color(probe.color));
    if (!yuv) return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, "verdict: YUV of the ingestion"});
    const DecodedFrame frame{.id = SourceId{id++},
                             .width = probe.width,
                             .height = probe.height,
                             .format = format.decoded,
                             .color = probe.color,
                             .data = std::make_shared<HostYuvFrame>(*yuv)};
    auto rgb = verdict_tensor(backend, 3, probe.out_width, probe.out_height);
    if (!rgb) return std::unexpected(std::move(rgb.error()));
    // Like TemporalIngest::ingest_plain: fused where the backend can, otherwise after.
    gpu::IngestSpec spec = probe.spec;
    spec.deband = probe.deband && ops->debands_on_ingest();
    if (auto ingested = ops->ingest(frame, spec, (*rgb)->tensor()); !ingested)
      return std::unexpected(std::move(ingested.error()));
    if (probe.deband && !spec.deband) {
      if (auto debanded = ops->deband((*rgb)->tensor()); !debanded)
        return std::unexpected(std::move(debanded.error()));
    }
    auto out = take_verdict_image(backend, (*rgb)->tensor());
    if (!out) return std::unexpected(std::move(out.error()));
    shots.push_back({.what = std::string(format.name), .reference = shots.size(), .image = std::move(*out)});
  }
  backend.drain();
  return shots;
}

// --- SPAN ---

std::expected<TensorImage, Refusal> run_for_verdict(gpu::Backend& backend, gpu::Engine& engine,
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

std::expected<TensorImage, Refusal> read_slot(gpu::Backend& backend, SlotTimeline& timeline,
                                              const gpu::Tensor& rgb) {
  const gpu::RingWrite sync{.wait_value = timeline.value + 1, .signal_value = timeline.value + 2};
  timeline.value += 2;
  if (auto read = backend.kernels()->read_ring(*timeline.slot, sync, rgb); !read)
    return std::unexpected(std::move(read.error()));
  return take_verdict_image(backend, rgb);
}

}  // namespace

std::vector<kernels::RgbImage> span_verdict_inputs(int width, int height) {
  std::vector<kernels::RgbImage> inputs(2, verdict_image(width, height));
  draw_disc(inputs.back(), span_disc(width, height));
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
  std::expected<TensorImage, Refusal> read_ring() { return read_slot(backend, timeline, readback->tensor()); }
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

// image as a tensor of its size.
std::expected<Buffer, Refusal> tensor_of(gpu::Backend& backend, const kernels::RgbImage& image) {
  auto made = verdict_tensor(backend, 3, image.width(), image.height());
  if (!made) return std::unexpected(std::move(made.error()));
  if (auto put = put_verdict_image(backend, (*made)->tensor(), image); !put)
    return std::unexpected(std::move(put.error()));
  return std::move(*made);
}

// The first count frames of the scene, as tensors; the background drawn once for all of them.
std::expected<std::vector<Buffer>, Refusal> scene_tensors(gpu::Backend& backend, int count, int width,
                                                          int height,
                                                          VerdictCells cells = VerdictCells::kAlike) {
  const std::vector<kernels::RgbImage> images = verdict_scene_frames(0, count, width, height, cells);
  std::vector<Buffer> frames;
  for (const kernels::RgbImage& image : images) {
    auto made = tensor_of(backend, image);
    if (!made) return std::unexpected(std::move(made.error()));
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

// The motion of out as playback's warp reads it: the flow's window of width × height in the padded planes and
// play's filter; at_instant: estimated at the output's instant (direct RIFE, DistilDRBA), otherwise in the
// middle of the pair (the law from the middle). Without the global motion, judged apart
// (global_motion_shots).
gpu::Motion played_motion(const MotionOutputs& out, const kernels::RifeGeometry& g, int width, int height,
                          const WarpPlay& play, bool at_instant) {
  return {.flow = out.flow->tensor(),
          .mask = out.mask->tensor(),
          .area = kernels::Window{.x = g.left, .y = g.top, .width = width, .height = height},
          .warp = play.warp,
          .at_instant = at_instant};
}

// The frame warp_blend makes of a and b (of the output's size, which can be larger than the flow's window:
// the warp scales the motion).
std::expected<TensorImage, Refusal> warp_shot(gpu::Backend& backend, const gpu::Motion& motion,
                                              const gpu::Tensor& a, const gpu::Tensor& b, float t) {
  auto result =
      verdict_tensor(backend, 3, static_cast<int>(a.shape.dims[3]), static_cast<int>(a.shape.dims[2]));
  if (!result) return std::unexpected(std::move(result.error()));
  if (auto blended = backend.kernels()->warp_blend(a, b, motion, t, (*result)->tensor()); !blended)
    return std::unexpected(std::move(blended.error()));
  return take_verdict_image(backend, (*result)->tensor());
}

// A frame at twice its size: playback warps SPAN's output, the frame that the motion was found on, enlarged.
// The scene drawn at that size is another image, whose flat areas and lines are elsewhere: a motion that
// changes nothing of the small frame changes that one.
std::expected<Buffer, Refusal> doubled_frame(gpu::Backend& backend, const gpu::Tensor& frame) {
  auto small = take_verdict_image(backend, frame);
  if (!small) return std::unexpected(std::move(small.error()));
  auto large = verdict_tensor(backend, 3, 2 * small->width, 2 * small->height, small->type);
  if (!large) return std::unexpected(std::move(large.error()));
  if (auto put = backend.kernels()->write_tensor((*large)->tensor(), doubled_image(*small).bytes); !put)
    return std::unexpected(std::move(put.error()));
  return std::move(*large);
}

// The same warp of a and b at twice their size.
std::expected<TensorImage, Refusal> doubled_warp_shot(gpu::Backend& backend, const gpu::Motion& motion,
                                                      const gpu::Tensor& a, const gpu::Tensor& b, float t) {
  const auto large_a = doubled_frame(backend, a);
  if (!large_a) return std::unexpected(large_a.error());
  const auto large_b = doubled_frame(backend, b);
  if (!large_b) return std::unexpected(large_b.error());
  return warp_shot(backend, motion, (*large_a)->tensor(), (*large_b)->tensor(), t);
}

// The same frame written by warp_blend_ring into the slot of timeline, read back.
std::expected<TensorImage, Refusal> ring_warp_shot(gpu::Backend& backend, SlotTimeline& timeline,
                                                   const gpu::Motion& motion, const gpu::Tensor& a,
                                                   const gpu::Tensor& b, float t) {
  auto readback =
      verdict_tensor(backend, 3, static_cast<int>(a.shape.dims[3]), static_cast<int>(a.shape.dims[2]));
  if (!readback) return std::unexpected(std::move(readback.error()));
  if (auto written = backend.kernels()->warp_blend_ring(a, b, motion, t, timeline.target()); !written)
    return std::unexpected(std::move(written.error()));
  return read_slot(backend, timeline, (*readback)->tensor());
}

// The instant of the global motion's warps: off the middle, to tell the two frames apart, and near enough for
// the estimate to take over a still flow, up to a pan of 1.6 pixels.
constexpr float kPanInstant = 0.4F;

// A point of the motion given to those warps: the flow of gpu::Motion, and the mask.
struct GivenPoint {
  std::array<float, 4> flow;
  float mask;
};
// The global motion takes it over; its mask is far from the cross-fade of a slow pan, to show that fade too.
constexpr GivenPoint kStill{.flow = {0.0F, 0.0F, 0.0F, 0.0F}, .mask = 0.0625F};
// It keeps this one: as slow, but against the pan, more than a pixel away from it.
constexpr GivenPoint kAgainst{.flow = {1.0F, 0.5F, -1.5F, -0.75F}, .mask = 0.5F};

// kStill over the F16 planes of out, and kAgainst over their lower right quarter.
std::expected<void, Refusal> give_motion(gpu::Backend& backend, const MotionOutputs& out) {
  const gpu::Tensor& mask = out.mask->tensor();
  const auto width = static_cast<std::size_t>(mask.shape.dims[3]);
  const auto height = static_cast<std::size_t>(mask.shape.dims[2]);
  const std::size_t points = width * height;
  // gpu::Motion: the four values of a point side by side under CUDA, in four planes elsewhere.
  const bool side_by_side = backend.capabilities().name == "cuda";
  std::vector<std::uint16_t> flows(4 * points);
  std::vector<std::uint16_t> masks(points);
  const auto fill = [&](const GivenPoint& given, std::size_t left, std::size_t top) {
    std::array<std::uint16_t, 4> flow{};
    std::ranges::transform(given.flow, flow.begin(), kernels::ref::float_to_half);
    const std::uint16_t weight = kernels::ref::float_to_half(given.mask);
    for (std::size_t y = top; y < height; ++y)
      for (std::size_t x = left; x < width; ++x) {
        const std::size_t i = y * width + x;
        for (std::size_t c = 0; c < 4; ++c) flows[side_by_side ? 4 * i + c : c * points + i] = flow[c];
        masks[i] = weight;
      }
  };
  fill(kStill, 0, 0);
  fill(kAgainst, width / 2, height / 2);
  if (auto put = backend.kernels()->write_tensor(out.flow->tensor(), std::as_bytes(std::span(flows))); !put)
    return put;
  return backend.kernels()->write_tensor(mask, std::as_bytes(std::span(masks)));
}

// The global motion (kernels/spec/warp_pan.h), which every warp of playback adds but the poses': it replaces
// the flow, all at once, under a pixel away from the pair's translation. On a network's flow, the rounding of
// a right kernel decides that for some pixels. So the motion is given, and the pair is a slow pan. out: the
// outputs of the pass, that no shot reads any more, written over. laws: at_instant of each warp. In play's
// ring slot, as playback's intermediate frames, when it has one.
std::expected<void, Refusal> global_motion_shots(gpu::Backend& backend, const WarpPlay& play,
                                                 const MotionOutputs& out, const kernels::RifeGeometry& g,
                                                 const gpu::Tensor& a, const gpu::Tensor& next,
                                                 std::span<const bool> laws, VerdictShots& shots) {
  const auto after = take_verdict_image(backend, next);
  if (!after) return std::unexpected(after.error());
  const auto b = tensor_of(backend, verdict_slow_pan(float_image(*after)));
  if (!b) return std::unexpected(b.error());
  if (auto given = give_motion(backend, out); !given) return given;
  const bool ring = play.slot != nullptr && backend.capabilities().ring_targets;
  SlotTimeline timeline{.slot = play.slot};
  for (const bool at_instant : laws) {
    gpu::Motion motion = played_motion(out, g, after->width, after->height, play, at_instant);
    motion.pan_lock = true;
    auto image = ring ? ring_warp_shot(backend, timeline, motion, a, (*b)->tensor(), kPanInstant)
                      : warp_shot(backend, motion, a, (*b)->tensor(), kPanInstant);
    if (!image) return std::unexpected(std::move(image.error()));
    shots.push_back({.what = std::format("{}global motion{} t {:.2f}", ring ? "ring, " : "",
                                         at_instant ? "" : " from the middle", kPanInstant),
                     .reference = shots.size(),
                     .image = std::move(*image),
                     .clamped = ring,
                     .floors = kWarpVerdictFloors});
  }
  return {};
}

// The frame of an interpolation pass as the stage takes it: the padded image cropped, or the motion applied
// to a and b at instant t, estimated at the output's instant (at_instant, like direct RIFE and DistilDRBA).
std::expected<TensorImage, Refusal> finish_motion(gpu::Backend& backend, const MotionOutputs& out,
                                                  const kernels::RifeGeometry& g, int width, int height,
                                                  const WarpPlay& play, const gpu::Tensor& a,
                                                  const gpu::Tensor& b, float t) {
  if (out.image) {
    auto result = verdict_tensor(backend, 3, width, height);
    if (!result) return std::unexpected(std::move(result.error()));
    if (auto cropped = backend.kernels()->rife_crop(out.image->tensor(), (*result)->tensor()); !cropped)
      return std::unexpected(std::move(cropped.error()));
    return take_verdict_image(backend, (*result)->tensor());
  }
  return warp_shot(backend, played_motion(out, g, width, height, play, true), a, b, t);
}

// The instant of RIFE's warps from the middle: away from ½, where the law from the middle differs most from a
// plain read of the flow.
constexpr float kFromMiddle = 1.0F / 3.0F;

// RIFE's middle of a pair: the estimate at ½ by the call that only changes the instant, as playback makes it
// after the pair's other instants; its flow and mask copied apart, so that the next pair keeps it as the
// previous middle of the poses.
std::expected<void, Refusal> rife_middle(gpu::Backend& backend, gpu::Engine& engine, const gpu::Tensor& a,
                                         const gpu::Tensor& b, const gpu::Tensor& input,
                                         const MotionOutputs& out) {
  gpu::KernelOps& ops = *backend.kernels();
  auto filled = ops.rife_time(input, 0.5F);
  if (filled)
    engine.next_times_only();
  else if (filled.error().code == RefusalCode::FormatUnsupported)
    filled = ops.rife_input(a, b, 0.5F, input);
  if (!filled) return std::unexpected(std::move(filled.error()));
  const std::array inputs{input};
  std::vector<gpu::Tensor> outputs = out.tensors;
  return backend.enqueue(engine, inputs, outputs);
}

// The warps of playback beyond the instant's estimate, from the middle of the last pair (a, b): the poses
// from the previous pair's middle, and the law from the middle on frames at twice the size.
std::expected<void, Refusal> rife_played_warps(gpu::Backend& backend, const RifeProbe& probe,
                                               const MotionOutputs& middle, const MotionOutputs& previous,
                                               const gpu::Tensor& a, const gpu::Tensor& b,
                                               VerdictShots& shots) {
  const kernels::RifeGeometry& g = probe.geometry;
  const gpu::Motion from_middle = played_motion(middle, g, probe.width, probe.height, probe.play, false);
  const gpu::Motion before = played_motion(previous, g, probe.width, probe.height, probe.play, false);
  auto result = verdict_tensor(backend, 3, probe.width, probe.height);
  if (!result) return std::unexpected(std::move(result.error()));
  if (auto posed =
          backend.kernels()->warp_blend_poses(a, b, from_middle, &before, kFromMiddle, (*result)->tensor());
      !posed)
    return std::unexpected(std::move(posed.error()));
  auto posed = take_verdict_image(backend, (*result)->tensor());
  if (!posed) return std::unexpected(std::move(posed.error()));
  shots.push_back({.what = std::format("poses t {:.2f}", kFromMiddle),
                   .reference = shots.size(),
                   .image = std::move(*posed)});
  if (probe.play.doubled) {
    auto doubled = doubled_warp_shot(backend, from_middle, a, b, kFromMiddle);
    if (!doubled) return std::unexpected(std::move(doubled.error()));
    shots.push_back({.what = std::format("frames x2 t {:.2f}", kFromMiddle),
                     .reference = shots.size(),
                     .image = std::move(*doubled)});
  }
  return {};
}

// What RIFE's input keeps of the previous call: nothing, its second frame (the pair that follows, whose
// encoding the engines that keep it reuse), or the pair (the next instant, whose time planes alone change).
enum class RifeReuse : std::uint8_t { Nothing, Frame, Pair };

// RIFE's input at t, from the pair a, b, as playback makes it: the frames left where they are for a motion,
// where the backend can; filled whole where it cannot keep a part of it.
std::expected<void, Refusal> rife_input(gpu::KernelOps& ops, gpu::Engine& engine, RifeReuse reuse,
                                        bool motion, const gpu::Tensor& a, const gpu::Tensor& b, float t,
                                        const gpu::Tensor& input) {
  const auto done = [](const std::expected<void, Refusal>& filled) {
    return filled || filled.error().code != RefusalCode::FormatUnsupported;
  };
  if (reuse == RifeReuse::Frame) engine.next_pair_follows();
  if (reuse == RifeReuse::Pair) {
    auto kept = ops.rife_time(input, t);
    if (kept) engine.next_times_only();
    if (done(kept)) return kept;
  } else if (motion) {
    if (auto placed = ops.rife_frames(a, b, t, input); done(placed)) return placed;
  }
  if (reuse == RifeReuse::Frame) {
    if (auto kept = ops.rife_pair(a, b, t, input); done(kept)) return kept;
  }
  return ops.rife_input(a, b, t, input);
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<VerdictShots, Refusal> rife_verdict_pass(gpu::Backend& backend, gpu::Engine& engine,
                                                       const RifeProbe& probe) {
  if (backend.kernels() == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: no KernelOps"});
  gpu::KernelOps& ops = *backend.kernels();
  const kernels::RifeGeometry& g = probe.geometry;
  backend.use_lane(probe.lane);
  auto frames = scene_tensors(backend, 3, probe.width, probe.height);
  if (!frames) return std::unexpected(std::move(frames.error()));
  auto input = verdict_tensor(backend, probe.planes, g.padded_width, g.padded_height);
  if (!input) return std::unexpected(std::move(input.error()));
  auto out = motion_outputs(backend, g, probe.motion);
  if (!out) return std::unexpected(std::move(out.error()));
  // The middles of the two pairs, for the warps from the middle and the poses.
  std::array<MotionOutputs, 2> middles;
  if (probe.motion) {
    for (MotionOutputs& middle : middles) {
      auto made = motion_outputs(backend, g, true);
      if (!made) return std::unexpected(std::move(made.error()));
      middle = std::move(*made);
    }
  }
  VerdictShots shots;
  // Pairs (0, 1) then (1, 2): the second takes over the first's B, its encoding reused by the engines that
  // keep it (next_pair_follows) and its input refilled by rife_frames or rife_pair where the backend has
  // them.
  for (int pair = 0; pair < 2; ++pair) {
    const gpu::Tensor& a = (*frames)[static_cast<std::size_t>(pair)]->tensor();
    const gpu::Tensor& b = (*frames)[static_cast<std::size_t>(pair) + 1]->tensor();
    for (std::size_t i = 0; i < kInstants.size(); ++i) {
      const float t = kInstants[i];
      const auto reuse = i > 0 ? RifeReuse::Pair : pair > 0 ? RifeReuse::Frame : RifeReuse::Nothing;
      if (auto filled = rife_input(ops, engine, reuse, probe.motion, a, b, t, (*input)->tensor()); !filled)
        return std::unexpected(std::move(filled.error()));
      const std::array inputs{(*input)->tensor()};
      std::vector<gpu::Tensor> outputs = out->tensors;
      if (auto ran = backend.enqueue(engine, inputs, outputs); !ran)
        return std::unexpected(std::move(ran.error()));
      auto image = finish_motion(backend, *out, g, probe.width, probe.height, probe.play, a, b, t);
      if (!image) return std::unexpected(std::move(image.error()));
      shots.push_back({.what = std::format("pair {} t {:.2f}", pair, t),
                       .reference = shots.size(),
                       .image = std::move(*image)});
    }
    if (probe.motion) {
      if (auto ok =
              rife_middle(backend, engine, a, b, (*input)->tensor(), middles[static_cast<std::size_t>(pair)]);
          !ok)
        return std::unexpected(std::move(ok.error()));
    }
  }
  if (probe.motion) {
    if (auto ok = rife_played_warps(backend, probe, middles[1], middles[0], (*frames)[1]->tensor(),
                                    (*frames)[2]->tensor(), shots);
        !ok)
      return std::unexpected(std::move(ok.error()));
  }
  for (VerdictShot& shot : shots) shot.floors = kRifeVerdictFloors;
  if (probe.motion) {
    if (auto ok = global_motion_shots(backend, probe.play, *out, g, (*frames)[1]->tensor(),
                                      (*frames)[2]->tensor(), std::array{false, true}, shots);
        !ok)
      return std::unexpected(std::move(ok.error()));
  }
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return shots;
}

// --- DistilDRBA ---

namespace {

// DistilDRBA's two inputs at u, from the images img0, img1, img2, which stay where they are for a motion
// where the backend can; times_only: the same images as the previous call, only their time planes rewritten
// where the backend has it (then Engine::next_times_only).
std::expected<void, Refusal> drba_inputs(gpu::KernelOps& ops, gpu::Engine& engine, bool motion,
                                         const std::array<gpu::Tensor, 3>& images, float u, bool times_only,
                                         const gpu::Tensor& pair01, const gpu::Tensor& pair12) {
  if (times_only) {
    auto timed = ops.rife_time(pair01, u);
    if (timed) timed = ops.rife_time(pair12, u);
    if (timed) {
      engine.next_times_only();
      return {};
    }
    if (timed.error().code != RefusalCode::FormatUnsupported) return timed;
  }
  const auto fill = [&](const gpu::Tensor& first, const gpu::Tensor& second, const gpu::Tensor& input) {
    if (motion) {
      auto placed = ops.rife_frames(first, second, u, input);
      if (placed || placed.error().code != RefusalCode::FormatUnsupported) return placed;
    }
    return ops.rife_input(first, second, u, input);
  };
  if (auto ok = fill(images[0], images[1], pair01); !ok) return ok;
  return fill(images[1], images[2], pair12);
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<VerdictShots, Refusal> drba_verdict_pass(gpu::Backend& backend, gpu::Engine& engine,
                                                       const DrbaProbe& probe) {
  if (backend.kernels() == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: no KernelOps"});
  gpu::KernelOps& ops = *backend.kernels();
  const kernels::RifeGeometry& g = probe.geometry;
  backend.use_lane(probe.lane);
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
  // image after), the warp reading the centre image then the other (upscale_drba.cpp). Between the two
  // instants, one before ½ that only changes the time planes (×5 and more in playback); its shot goes after
  // the two others. The last one only has a new image, as all of them at ×2.
  constexpr float kTimesOnly = 0.4F;
  std::optional<VerdictShot> times_only;
  for (const float t : {kInstants[0], kTimesOnly, kInstants[1]}) {
    const kernels::DrbaCall call = kernels::drba_call(t);
    const gpu::Tensor& a = (*frames)[1]->tensor();
    const gpu::Tensor& b = (*frames)[2]->tensor();
    const gpu::Tensor& img0 = call.on_b ? a : (*frames)[0]->tensor();
    const gpu::Tensor& img1 = call.on_b ? b : a;
    const gpu::Tensor& img2 = call.on_b ? (*frames)[3]->tensor() : b;
    if (auto filled = drba_inputs(ops, engine, probe.motion, {img0, img1, img2}, call.u, t == kTimesOnly,
                                  (*pair01)->tensor(), (*pair12)->tensor());
        !filled)
      return std::unexpected(std::move(filled.error()));
    if (call.on_b) engine.next_pair_follows();
    const std::array inputs{(*pair01)->tensor(), (*pair12)->tensor()};
    std::vector<gpu::Tensor> outputs = out->tensors;
    if (auto ran = backend.enqueue(engine, inputs, outputs); !ran)
      return std::unexpected(std::move(ran.error()));
    auto image = call.on_b
                     ? finish_motion(backend, *out, g, probe.width, probe.height, probe.play, b, a, 1.0F - t)
                     : finish_motion(backend, *out, g, probe.width, probe.height, probe.play, a, b, t);
    if (!image) return std::unexpected(std::move(image.error()));
    VerdictShot shot{.what = std::format("t {:.2f}", t), .image = std::move(*image)};
    if (t == kTimesOnly) {
      shot.what += " (times only)";
      times_only = std::move(shot);
      continue;
    }
    shot.reference = shots.size();
    shots.push_back(std::move(shot));
  }
  if (times_only) {
    times_only->reference = shots.size();
    shots.push_back(std::move(*times_only));
  }
  // The last motion (t from b) at twice the flow's size, as after SPAN.
  if (probe.motion && probe.play.doubled) {
    const float t = kInstants[1];
    auto doubled =
        doubled_warp_shot(backend, played_motion(*out, g, probe.width, probe.height, probe.play, true),
                          (*frames)[2]->tensor(), (*frames)[1]->tensor(), 1.0F - t);
    if (!doubled) return std::unexpected(std::move(doubled.error()));
    shots.push_back({.what = std::format("frames x2 t {:.2f}", t),
                     .reference = shots.size(),
                     .image = std::move(*doubled)});
  }
  for (VerdictShot& shot : shots) shot.floors = kDrbaVerdictFloors;
  if (probe.motion) {
    if (auto ok = global_motion_shots(backend, probe.play, *out, g, (*frames)[1]->tensor(),
                                      (*frames)[2]->tensor(), std::array{true}, shots);
        !ok)
      return std::unexpected(std::move(ok.error()));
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

// The motion1_1 of the second pair: its poses also read the first one's.
constexpr const char* kNextMotion = "motion1_1#1";

// pushed: with those of the splats that the fusion reads. posed{k}_{l}: the motions that keep the poses.
std::expected<NamedTensors, Refusal> gmfss_tensors(gpu::Backend& backend, const kernels::RifeGeometry& g,
                                                   bool pushed) {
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
      add(std::format("posed{}_{}", side, level), kernels::kGmfssMotionChannels, 1 << level);
      if (pushed) add(std::format("warped{}_{}", side, level), channels, 1 << level);
    }
  }
  add(kNextMotion, kernels::kGmfssMotionChannels, 2);
  add("ratios", kernels::kGmfssRatioPlanes, 2);
  if (!refused && pushed) {
    auto time = verdict_tensor(backend, 1, 1, 1);
    if (time)
      named.tensors.emplace_back("time", std::move(*time));
    else
      refused = std::move(time.error());
  }
  if (refused) return std::unexpected(std::move(*refused));
  return named;
}

// The eight splats of an instant: per side, the image and the level-1 features, then levels 2 and 3. motions:
// what their tensors are called, "motion" or "posed".
std::vector<gpu::KernelOps::SplatJob> splat_jobs(const NamedTensors& named, float t,
                                                 std::string_view motions) {
  std::vector<gpu::KernelOps::SplatJob> jobs;
  for (int side = 0; side < 2; ++side) {
    const float s = kernels::gmfss_side_time(side, t);
    for (int level = 1; level <= kernels::kGmfssLevels; ++level) {
      const gpu::Tensor motion = *named.at(std::format("{}{}_{}", motions, side, level));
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

// The motions of the second pair at instant t, its poses kept from the first one (upscale_gmfss.cpp).
std::expected<void, Refusal> keep_poses(gpu::KernelOps& ops, const NamedTensors& named, float t) {
  const gpu::Tensor& ratios = *named.at("ratios");
  if (auto ok = ops.gmfss_pose_ratios(*named.at("motion1_1"), *named.at("motion0_1"), *named.at(kNextMotion),
                                      ratios);
      !ok)
    return ok;
  std::vector<gpu::KernelOps::PosedMotion> motions;
  for (int side = 0; side < 2; ++side) {
    for (int level = 1; level <= kernels::kGmfssLevels; ++level) {
      const std::string name = std::format("{}_{}", side, level);
      motions.push_back({.side = side,
                         .motion = *named.at(name == "1_1" ? kNextMotion : "motion" + name),
                         .out = *named.at("posed" + name)});
    }
  }
  return ops.gmfss_pose_motions(ratios, motions, t);
}

// What a pair writes and what its fusion reads.
struct GmfssWires {
  std::vector<gpu::Tensor> pair_outputs;
  std::vector<gpu::Tensor> fusion_inputs;
};

// posed: the second pair, which keeps its poses as playback does by default. It writes its motion beside the
// first one's, which its ratios read, and its fusion reads the posed motions.
std::expected<GmfssWires, Refusal> gmfss_wires(const NamedTensors& named, const gpu::Engine& pair,
                                               const gpu::Engine& fusion, bool posed) {
  std::vector<std::string> written(pair.output_names().begin(), pair.output_names().end());
  std::vector<std::string> read(fusion.input_names().begin(), fusion.input_names().end());
  if (posed) {
    std::ranges::replace(written, std::string("motion1_1"), std::string(kNextMotion));
    for (std::string& name : read)
      if (name.starts_with("motion")) name.replace(0, std::string_view("motion").size(), "posed");
  }
  auto outputs = named.ordered(written);
  if (!outputs) return std::unexpected(std::move(outputs.error()));
  auto inputs = named.ordered(read);
  if (!inputs) return std::unexpected(std::move(inputs.error()));
  return GmfssWires{.pair_outputs = std::move(*outputs), .fusion_inputs = std::move(*inputs)};
}

// Where a created image goes: whole, then without its padding.
struct GmfssImage {
  gpu::Tensor padded;
  gpu::Tensor cropped;
};

// The image at instant t of the pair whose outputs are in named.
std::expected<TensorImage, Refusal> gmfss_image(gpu::Backend& backend, gpu::Engine& fusion,
                                                const NamedTensors& named, const GmfssWires& wires,
                                                const GmfssImage& to, float t, bool posed) {
  gpu::KernelOps& ops = *backend.kernels();
  if (posed) {
    if (auto ok = keep_poses(ops, named, t); !ok) return std::unexpected(std::move(ok.error()));
  }
  if (!fusion.next_instant(t)) {
    if (auto ok = ops.soft_splat_fill(splat_jobs(named, t, posed ? "posed" : "motion"), *named.at("time"), t);
        !ok)
      return std::unexpected(std::move(ok.error()));
  }
  std::array results{to.padded};
  if (auto ok = backend.enqueue(fusion, wires.fusion_inputs, results); !ok)
    return std::unexpected(std::move(ok.error()));
  if (auto ok = ops.rife_crop(to.padded, to.cropped); !ok) return std::unexpected(std::move(ok.error()));
  return take_verdict_image(backend, to.cropped);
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
  // A fusion that does the splats itself has neither their planes nor the instant among its inputs.
  const bool pushed = std::ranges::contains(fusion.input_names(), "time");
  auto named = gmfss_tensors(backend, g, pushed);
  if (!named) return std::unexpected(std::move(named.error()));
  const auto first = gmfss_wires(*named, pair, fusion, false);
  if (!first) return std::unexpected(first.error());
  const auto second = gmfss_wires(*named, pair, fusion, true);
  if (!second) return std::unexpected(second.error());
  auto images = scene_tensors(backend, 3, probe.width, probe.height, VerdictCells::kApart);
  if (!images) return std::unexpected(std::move(images.error()));
  auto frames = verdict_tensor(backend, kernels::kGmfssFramePlanes, g.padded_width, g.padded_height);
  if (!frames) return std::unexpected(std::move(frames.error()));
  auto padded = verdict_tensor(backend, 3, g.padded_width, g.padded_height);
  if (!padded) return std::unexpected(std::move(padded.error()));
  auto cropped = verdict_tensor(backend, 3, probe.width, probe.height);
  if (!cropped) return std::unexpected(std::move(cropped.error()));
  VerdictShots shots;
  // Pair (0, 1) at two instants, then pair (1, 2) at one: the second takes over the first one's B, its
  // features reused where the engine keeps them (the CUDA pair engine).
  constexpr std::array<std::array<float, 2>, 2> kPairInstants{{{0.25F, 0.5F}, {0.25F, 0.0F}}};
  for (std::size_t pair_index = 0; pair_index < 2; ++pair_index) {
    backend.use_lane(probe.pair_lane);
    if (auto ok = ops.gmfss_frames((*images)[pair_index]->tensor(), (*images)[pair_index + 1]->tensor(),
                                   (*frames)->tensor());
        !ok)
      return std::unexpected(std::move(ok.error()));
    static_cast<void>(pair.next_gmfss_pair(pair_index > 0));
    const std::array pair_in{(*frames)->tensor()};
    const bool posed = pair_index > 0;
    GmfssWires wires = posed ? *second : *first;
    if (auto paired = backend.enqueue(pair, pair_in, wires.pair_outputs); !paired)
      return std::unexpected(std::move(paired.error()));
    backend.use_lane(probe.fusion_lane);
    for (const float t : kPairInstants[pair_index]) {
      if (t <= 0.0F) continue;
      auto image = gmfss_image(backend, fusion, *named, wires,
                               {.padded = (*padded)->tensor(), .cropped = (*cropped)->tensor()}, t, posed);
      if (!image) return std::unexpected(std::move(image.error()));
      // The first pair's shots keep their names ("t 0.25"), the cross parity's rows.
      shots.push_back({.what = pair_index == 0 ? std::format("t {:.2f}", t)
                                               : std::format("pair {} t {:.2f}", pair_index, t),
                       .reference = shots.size(),
                       .image = std::move(*image),
                       .floors = gmfss_verdict_floors(probe.width, probe.height)});
    }
  }
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return shots;
}

}  // namespace kirari::app::play
