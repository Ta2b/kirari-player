// Sections: Key; Creation; Frames; Check on the card.
#include "gpu/vulkan/backend/nets/artcnn/engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <utility>

#include "core/charconv.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/nets/artcnn/pack.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/ref/half.h"
#include "kirari_vk_backend_spirv.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::string_view kKeyPrefix = "artcnn-vk:";

// The push constants of the kernel (artcnn_group.glsl, Frame).
struct FramePush {
  std::int32_t height = 0;
  std::int32_t width = 0;
  std::int32_t rows = 0;
  float luma_r = 0.F, luma_g = 0.F, luma_b = 0.F;
  float red = 0.F, blue = 0.F;
  float low = 0.F, high = 1.F;
};
static_assert(sizeof(FramePush) == 40);

// The planes of a height × width frame in float16, rounded to the words that the backend allocates.
VkDeviceSize frame_bytes(std::int64_t height, std::int64_t width) {
  return static_cast<VkDeviceSize>((3 * height * width * 2 + 3) / 4 * 4);
}

std::expected<BufferView, Refusal> view_of(const Tensor& t, const Shape& want, std::string_view what) {
  if (t.type != TensorType::F16 || !(t.shape == want) || t.handle == 0)
    return refuse(RefusalCode::InputMismatch, std::format("ArtCNN: {} of an unexpected type or shape", what));
  return BufferView{.buffer = detail::to_buffer(t.handle),
                    .offset = t.offset,
                    .size = frame_bytes(want.dims[2], want.dims[3])};
}

}  // namespace

// --- Key ---

std::string artcnn_artifact_key(const artcnn::Frame& frame, const artcnn::Plan& plan) {
  return std::format("{}{}x{}:{}:{}:{}:{}:{}", kKeyPrefix, frame.height, frame.width, plan.shader(),
                     plan.ahead, plan.strip, plan.subgroup, plan.rows);
}

std::optional<artcnn::Frame> artcnn_artifact_key_parse(std::string_view text) {
  if (!text.starts_with(kKeyPrefix)) return std::nullopt;
  text.remove_prefix(kKeyPrefix.size());
  const std::string_view size = text.substr(0, text.find(':'));
  const std::size_t cross = size.find('x');
  if (cross == std::string_view::npos) return std::nullopt;
  const std::optional<int> height = core::parse_int(size.substr(0, cross));
  const std::optional<int> width = core::parse_int(size.substr(cross + 1));
  if (!height || !width || *height <= 0 || *width <= 0) return std::nullopt;
  return artcnn::Frame{.height = static_cast<std::uint32_t>(*height),
                       .width = static_cast<std::uint32_t>(*width)};
}

// --- Creation ---

ArtcnnEngine::ArtcnnEngine(VkContext& context, MemoryAllocator& memory, Buffer weights)
    : context_(context),
      memory_(memory),
      weights_(std::move(weights)),
      runs_(context.destroyed(), net::NetEngine::kMaxRecordings) {}

std::expected<std::unique_ptr<ArtcnnEngine>, Refusal> ArtcnnEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const onnx::ArtcnnNative& net,
    const artcnn::Plan& plan, const artcnn::Frame& frame) {
  // The green comes back from the luma and from the two other colours.
  const auto& luma = net.luma;
  if (std::abs(luma[0] + luma[1] + luma[2] - 1.F) > 1e-3F || luma[1] <= 0.F)
    return refuse(RefusalCode::FormatUnsupported, "ArtCNN: a luma whose weights do not add up to 1");
  const std::vector<std::uint32_t> words = artcnn::pack(net, plan.sums);
  const auto bytes = std::as_bytes(std::span(words));
  auto weights = Buffer::create(context, memory, bytes.size(), MemoryUse::Device);
  if (!weights) return std::unexpected(std::move(weights.error()));
  if (auto ok = upload(context, memory, *weights, 0, bytes); !ok) return std::unexpected(ok.error());
  std::unique_ptr<ArtcnnEngine> engine(new ArtcnnEngine(context, memory, std::move(*weights)));

  const std::string_view shader = plan.shader();
  const std::array constants{plan.strip, plan.lanes(), plan.ahead};
  auto pipeline = pipelines.get({.shader = shader,
                                 .constants = constants,
                                 .buffers = 3,
                                 .push_bytes = sizeof(FramePush),
                                 .spirv = net::spirv::words(shader),
                                 .subgroup_size = plan.subgroup});
  if (!pipeline) return std::unexpected(std::move(pipeline.error()));
  engine->pipeline_ = *pipeline;
  const FramePush push{.height = static_cast<std::int32_t>(frame.height),
                       .width = static_cast<std::int32_t>(frame.width),
                       .rows = static_cast<std::int32_t>(plan.rows),
                       .luma_r = luma[0],
                       .luma_g = luma[1],
                       .luma_b = luma[2],
                       .red = -luma[0] / luma[1],
                       .blue = -luma[2] / luma[1],
                       .low = net.low,
                       .high = net.high};
  const auto pushed = std::as_bytes(std::span(&push, 1));
  engine->push_.assign(pushed.begin(), pushed.end());
  engine->groups_ = {plan.strips, plan.pieces, 1};
  engine->input_ = Shape{.dims = {1, 3, frame.height, frame.width}};
  engine->output_ = Shape{.dims = {1, 3, 2 * std::int64_t{frame.height}, 2 * std::int64_t{frame.width}}};
  engine->inputs_ = {net.input};
  engine->outputs_ = {net.output};
  return engine;
}

// --- Frames ---

std::expected<std::unique_ptr<Recording>, Refusal> ArtcnnEngine::record(const BufferView& source,
                                                                        const BufferView& enlarged) const {
  auto recorder = Recorder::begin(context_, memory_);
  if (!recorder) return std::unexpected(std::move(recorder.error()));
  const std::array views{source, enlarged, weights_.view()};
  if (auto ok = recorder->dispatch(*pipeline_, views, {}, push_, groups_); !ok)
    return std::unexpected(ok.error());
  return recorder->finish();
}

std::expected<void, Refusal> ArtcnnEngine::enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                                   std::span<const Tensor> outputs) {
  runs_.forget_destroyed(retired_);
  if (inputs.size() != 1 || outputs.size() != 1)
    return refuse(RefusalCode::InputMismatch, "ArtCNN: one input and one output expected");
  const auto source = view_of(inputs[0], input_, "input");
  if (!source) return std::unexpected(source.error());
  const auto enlarged = view_of(outputs[0], output_, "output");
  if (!enlarged) return std::unexpected(enlarged.error());
  const std::array io{*source, *enlarged};
  Run* run = runs_.find(io);
  if (run == nullptr) {
    auto recording = record(*source, *enlarged);
    if (!recording) return std::unexpected(std::move(recording.error()));
    auto made = std::make_unique<Run>();
    made->io = io;
    made->recording = std::move(*recording);
    run = runs_.keep(std::move(made), retired_);
  }
  return queue.submit(*run->recording);
}

// --- Check on the card ---

bool ArtcnnCheck::passes() const {
  return db >= net::kGateInvisibleDb && worst <= 4.0 / 255.0;
}

std::expected<ArtcnnCheck, Refusal> check_artcnn(VkContext& context, MemoryAllocator& memory,
                                                 PipelineCache& pipelines, const onnx::ArtcnnNative& net,
                                                 const artcnn::Plan& plan, const artcnn::Frame& frame) {
  constexpr std::uint32_t kRows = 12;  // of a piece
  const artcnn::Frame small{.height = 2 * kRows - frame.height % 2,
                            .width = plan.strip + 2 - frame.width % 2};
  auto engine = ArtcnnEngine::create(context, memory, pipelines, net, artcnn::cut(plan, small, kRows), small);
  if (!engine) return std::unexpected(std::move(engine.error()));

  std::vector<float> rgb;
  for (int c = 0; c < 3; ++c)
    for (std::uint32_t y = 0; y < small.height; ++y)
      for (std::uint32_t x = 0; x < small.width; ++x) rgb.push_back(net::gate_drawing(c, y, x));
  std::vector<std::uint16_t> halves(rgb.size());
  kernels::ref::floats_to_halves(rgb, halves);
  kernels::ref::halves_to_floats(halves, rgb);
  const std::vector<float> truth =
      onnx::artcnn_forward(net, rgb, static_cast<int>(small.height), static_cast<int>(small.width));

  auto source = Buffer::create(context, memory, frame_bytes(small.height, small.width), MemoryUse::Device);
  if (!source) return std::unexpected(std::move(source.error()));
  halves.resize(source->size() / sizeof(std::uint16_t));
  if (auto ok = upload(context, memory, *source, 0, std::as_bytes(std::span(halves))); !ok)
    return std::unexpected(ok.error());
  auto enlarged = Buffer::create(context, memory, truth.size() * sizeof(std::uint16_t), MemoryUse::Readback);
  if (!enlarged) return std::unexpected(std::move(enlarged.error()));
  auto recording = (*engine)->record(source->view(), enlarged->view());
  if (!recording) return std::unexpected(std::move(recording.error()));
  if (auto ok = context.submit(**recording); !ok) return std::unexpected(ok.error());
  // A software device compiles the kernel at its first run: about ten seconds.
  if (auto ok = context.wait_on_host((*recording)->last_run(), std::chrono::minutes(1)); !ok)
    return std::unexpected(ok.error());

  halves.resize(truth.size());
  std::memcpy(halves.data(), enlarged->mapped(), truth.size() * sizeof(std::uint16_t));
  std::vector<float> made(truth.size());
  kernels::ref::halves_to_floats(halves, made);
  ArtcnnCheck check;
  double squares = 0.0;
  for (std::size_t i = 0; i < truth.size(); ++i) {
    const double off = std::abs(double{made[i]} - double{truth[i]});
    if (!std::isfinite(off)) return ArtcnnCheck{.db = -std::numeric_limits<double>::infinity(), .worst = off};
    squares += off * off;
    check.worst = std::max(check.worst, off);
  }
  check.db = std::min(net::kGateExactDb, 10.0 * std::log10(static_cast<double>(truth.size()) / squares));
  return check;
}

}  // namespace kirari::gpu::vk
