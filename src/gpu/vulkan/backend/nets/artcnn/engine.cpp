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
// Before the numbers of the push block, the addresses of the single kernel on held weights: the source, the
// weights, the enlarged frame.
using Reached = std::array<VkDeviceAddress, 3>;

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

std::string artcnn_artifact_key(const ArtcnnKey& key) {
  return std::format("{}{}x{}:{}:{}", kKeyPrefix, key.frame.height, key.frame.width, key.cut, key.form);
}

std::optional<ArtcnnKey> artcnn_artifact_key_parse(std::string_view text) {
  if (!text.starts_with(kKeyPrefix)) return std::nullopt;
  text.remove_prefix(kKeyPrefix.size());
  // The number before `end`, which it takes off the text.
  const auto number = [&text](char end) -> std::optional<std::uint32_t> {
    const std::size_t at = text.find(end);
    if (at == std::string_view::npos) return std::nullopt;
    const std::optional<int> value = core::parse_int(text.substr(0, at));
    text.remove_prefix(at + 1);
    if (!value || *value <= 0) return std::nullopt;
    return static_cast<std::uint32_t>(*value);
  };
  const auto height = number('x');
  const auto width = height ? number(':') : std::nullopt;
  const auto cut = width ? number(':') : std::nullopt;
  if (!cut || text.empty()) return std::nullopt;
  return ArtcnnKey{.frame = {.height = *height, .width = *width}, .cut = *cut, .form = std::string(text)};
}

// --- Creation ---

ArtcnnEngine::ArtcnnEngine(VkContext& context, MemoryAllocator& memory, const artcnn::Form& form,
                           const artcnn::Frame& frame)
    : context_(context),
      memory_(memory),
      form_(form),
      frame_(frame),
      input_{.dims = {1, 3, frame.height, frame.width}},
      output_{.dims = {1, 3, 2 * std::int64_t{frame.height}, 2 * std::int64_t{frame.width}}},
      runs_(context.destroyed(), net::NetEngine::kMaxRecordings) {}

std::expected<std::unique_ptr<ArtcnnEngine>, Refusal> ArtcnnEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const onnx::ArtcnnNative& net,
    const artcnn::Form& form, const artcnn::Frame& frame, std::uint32_t cut) {
  // The green comes back from the luma and from the two other colours.
  const auto& luma = net.luma;
  if (std::abs(luma[0] + luma[1] + luma[2] - 1.F) > 1e-3F || luma[1] <= 0.F)
    return refuse(RefusalCode::FormatUnsupported, "ArtCNN: a luma whose weights do not add up to 1");
  // The kernel of the matrix units has the bounds of the shipped models written in it.
  if (form.inputs != 0 && (net.low != 0.F || net.high != 1.F))
    return refuse(RefusalCode::FormatUnsupported, "ArtCNN: bounds of the enlarged luma other than 0 and 1");
  std::unique_ptr<ArtcnnEngine> engine(new ArtcnnEngine(context, memory, form, frame));
  if (auto ok = engine->prepare(pipelines, net); !ok) return std::unexpected(std::move(ok.error()));
  engine->push_ = {.height = static_cast<std::int32_t>(frame.height),
                   .width = static_cast<std::int32_t>(frame.width),
                   .cut = static_cast<std::int32_t>(cut),
                   .luma_r = luma[0],
                   .luma_g = luma[1],
                   .luma_b = luma[2],
                   .red = -luma[0] / luma[1],
                   .blue = -luma[2] / luma[1],
                   .low = net.low,
                   .high = net.high};
  engine->inputs_ = {net.input};
  engine->outputs_ = {net.output};
  return engine;
}

// The weights on the card, and the pipelines.
std::expected<void, Refusal> ArtcnnEngine::prepare(PipelineCache& pipelines, const onnx::ArtcnnNative& net) {
  if (form_.held) {
    auto held = artcnn::HeldKernels::create(context_, memory_, pipelines, net, form_, frame_);
    if (!held) return std::unexpected(std::move(held.error()));
    held_ = std::move(*held);
    return {};
  }
  const std::vector<std::uint32_t> words =
      form_.whole ? artcnn::pack_held_whole(net) : artcnn::pack(net, form_);
  const auto bytes = std::as_bytes(std::span(words));
  auto weights = Buffer::create(context_, memory_, bytes.size(), MemoryUse::Device);
  if (!weights) return std::unexpected(std::move(weights.error()));
  if (auto ok = upload(context_, memory_, *weights, 0, bytes); !ok) return ok;
  weights_ = std::move(*weights);
  const std::string_view shader = form_.shader();
  const std::vector<std::uint32_t> constants = form_.constants();
  auto pipeline = pipelines.get(
      {.shader = shader,
       .constants = constants,
       .buffers = form_.whole ? 0U : 3U,
       .push_bytes = (form_.whole ? std::uint32_t{sizeof(Reached)} : 0U) + std::uint32_t{sizeof(Push)},
       .spirv = net::spirv::words(shader),
       .subgroup_size = form_.subgroup});
  if (!pipeline) return std::unexpected(std::move(pipeline.error()));
  pipeline_ = *pipeline;
  return {};
}

void ArtcnnEngine::set_cut(std::uint32_t cut) {
  push_.cut = static_cast<std::int32_t>(cut);
}

VkDeviceSize ArtcnnEngine::source_bytes(const artcnn::Frame& frame) {
  return frame_bytes(frame.height, frame.width);
}

VkDeviceSize ArtcnnEngine::enlarged_bytes(const artcnn::Frame& frame) {
  return frame_bytes(2 * std::int64_t{frame.height}, 2 * std::int64_t{frame.width});
}

// --- Frames ---

std::expected<std::unique_ptr<Recording>, Refusal> ArtcnnEngine::record(const BufferView& source,
                                                                        const BufferView& enlarged) const {
  auto recorder = Recorder::begin(context_, memory_);
  if (!recorder) return std::unexpected(std::move(recorder.error()));
  if (held_) {
    if (auto ok = held_->record(*recorder, context_, source, enlarged, push_); !ok)
      return std::unexpected(std::move(ok.error()));
    return recorder->finish();
  }
  if (!weights_) return refuse(RefusalCode::InputMismatch, "the network is not prepared");
  const std::array views{source, enlarged, weights_->view()};
  const artcnn::Groups groups = artcnn::groups_of(form_, frame_, static_cast<std::uint32_t>(push_.cut));
  if (form_.whole) {
    std::array<std::byte, sizeof(Reached) + sizeof(Push)> push{};
    const Reached reached{address_of(context_, source), address_of(context_, weights_->view()),
                          address_of(context_, enlarged)};
    std::memcpy(push.data(), reached.data(), sizeof(reached));
    std::memcpy(push.data() + sizeof(reached), &push_, sizeof(push_));
    const std::array reads{source, weights_->view()};
    if (auto ok = recorder->dispatch_reaching(*pipeline_, {.reads = reads, .writes = std::span(&enlarged, 1)},
                                              push, {groups.strips, groups.pieces, 1});
        !ok)
      return std::unexpected(ok.error());
    return recorder->finish();
  }
  if (auto ok = recorder->dispatch(*pipeline_, views, {}, std::as_bytes(std::span(&push_, 1)),
                                   {groups.strips, groups.pieces, 1});
      !ok)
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
                                                 const artcnn::Form& form, const artcnn::Frame& frame) {
  const auto [small, cut] = artcnn::sample_of(form, frame);
  auto engine = ArtcnnEngine::create(context, memory, pipelines, net, form, small, cut);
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
