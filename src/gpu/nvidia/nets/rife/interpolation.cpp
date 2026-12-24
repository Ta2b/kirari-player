#include "gpu/nvidia/nets/rife/interpolation.h"

#include <algorithm>
#include <array>
#include <format>
#include <utility>

#include "gpu/nvidia/sched/trial.h"
#include "gpu/nvidia/tensor_access.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::cuda {
namespace {

// The input and the place in it of an image, in the order of time.
struct Place {
  std::size_t input, of;
};
constexpr Place place(unsigned image) {
  return image == 0 ? Place{0, 0} : Place{image - 1, 1};
}

rife::Ring::Inputs addresses(std::span<const Tensor> inputs) {
  const auto at = [inputs](std::size_t i) {
    return i < inputs.size() ? inputs[i].handle + inputs[i].offset : 0;
  };
  return {at(0), at(1)};
}

// The windows of the inputs as one graph key word, like fused_key.
std::uintptr_t windows_key(std::span<const rife::Filled> filled) {
  std::uint64_t h = 14695981039346656037ULL;
  for (const rife::Filled& input : filled)
    for (const int side : {input.window.x, input.window.y, input.window.width, input.window.height})
      h = (h ^ static_cast<std::uint32_t>(side)) * 1099511628211ULL;
  return static_cast<std::uintptr_t>(h);
}

}  // namespace

// --- Loading ---

std::int64_t InterpolationEngine::lay_out(const std::array<int, rife::kFlowTables>& scales) {
  std::size_t end = 0;
  const auto place = [&end](std::size_t bytes) {
    const std::size_t at = end;
    end += kernels::fused_align(bytes);
    return at;
  };
  std::size_t finest = 0;  // a value per texel of the last table
  layout_.scales = scales;
  for (std::size_t i = 0; i < scales.size(); ++i) {
    finest = plane() / static_cast<std::size_t>(scales[i] * scales[i]);
    layout_.flow[i] = place(4 * finest);
  }
  layout_.features = place(8 * finest);
  layout_.mask = place(finest);
  return static_cast<std::int64_t>(end);
}

rife::Tables InterpolationEngine::tables(std::byte* area) const {
  rife::Tables tables;
  for (std::size_t i = 0; i < layout_.scales.size(); ++i)
    tables.flow[i] = {.data = area + layout_.flow[i],
                      .height = is_.height / layout_.scales[i],
                      .width = is_.width / layout_.scales[i]};
  tables.features = area + layout_.features;
  tables.mask = area + layout_.mask;
  return tables;
}

std::expected<void, Refusal> InterpolationEngine::try_out(const std::shared_ptr<SharedActivations>& shared,
                                                          std::int64_t work_bytes, bool motion) {
  work_bytes_ = static_cast<std::int64_t>(kernels::fused_align(static_cast<std::size_t>(work_bytes)));
  const std::array sizes{static_cast<std::size_t>(is_.planes) * plane(), 5 * plane()};
  // A capture refused during the trial leaves the chain running without a graph: it is not a refusal. The
  // failure streaks start from zero, and its notice goes with them.
  const auto forget = [this] {
    graphs_.clear();
    static_cast<void>(graphs_.take_notice());
    ring_.forget();
  };
  return trial_on_zeros(
      is_.name, sizes,
      [&](cudaStream_t stream, std::span<void* const> buffers) -> std::expected<void, Refusal> {
        const auto in = reinterpret_cast<std::uintptr_t>(buffers[0]);
        const auto out = reinterpret_cast<std::uintptr_t>(buffers[1]);
        const std::vector<Tensor> inputs(is_.inputs.size(),
                                         fused_tensor(in, 0, is_.planes, is_.height, is_.width));
        std::vector<Tensor> outputs{fused_tensor(out, 0, motion ? 4 : 3, is_.height, is_.width)};
        if (motion) outputs.push_back(fused_tensor(out, 4 * plane(), 1, is_.height, is_.width));
        return enqueue(stream, shared, inputs, outputs);
      },
      forget);
}

// --- Images ---

rife::Source InterpolationEngine::source(std::span<const Tensor> inputs, std::span<const rife::Filled> filled,
                                         unsigned image) const {
  const auto [input, of] = place(image);
  if (input < filled.size() && filled[input].in_place())
    return {.planes = tensor_address(filled[input].frames[of]), .window = filled[input].window};
  return {.planes = static_cast<const std::byte*>(tensor_address(inputs[input])) + 3 * of * plane(),
          .window = {.x = 0, .y = 0, .width = is_.width, .height = is_.height}};
}

InterpolationEngine::Frames InterpolationEngine::frames_read(std::span<const Tensor> inputs,
                                                             std::span<const rife::Filled> filled) const {
  Frames read;
  const rife::Ring::Pass pass = ring_.coming(addresses(inputs));
  for (unsigned i = 0; i < is_.images; ++i) {
    const auto [input, of] = place(i);
    if (input < filled.size() && ring_.encodes(pass, i)) read[i] = filled[input].frames[of];
  }
  return read;
}

// --- Calls ---

std::expected<bool, Refusal> InterpolationEngine::gives_motion(std::span<const Tensor> inputs,
                                                               std::span<const Tensor> outputs) const {
  const auto matches = [this](const Tensor& t, std::int64_t channels) {
    return t.type == TensorType::F16 && t.shape == Shape{.dims = {1, channels, is_.height, is_.width}} &&
           t.handle != 0;
  };
  if (inputs.size() != is_.inputs.size() || outputs.empty() || outputs.size() > 2)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("{}: number of inputs or outputs different from the engine", is_.name));
  const bool motion = outputs.size() == 2;
  if (!std::ranges::all_of(inputs, [&](const Tensor& t) { return matches(t, is_.planes); }) ||
      !(motion ? matches(outputs[0], 4) && matches(outputs[1], 1) : matches(outputs[0], 3)))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("{}: input or output of a shape or type different from the engine", is_.name));
  return motion;
}

std::expected<void, Refusal> InterpolationEngine::enqueue(cudaStream_t stream,
                                                          const std::shared_ptr<SharedActivations>& arena,
                                                          std::span<const Tensor> inputs,
                                                          std::span<const Tensor> outputs,
                                                          std::span<const rife::Filled> filled) {
  auto queued = queue(stream, arena, inputs, outputs, filled);
  // After a refusal, even before the chain, its announcement does not go to the next call.
  if (!queued) ring_.forget();
  return queued;
}

std::expected<void, Refusal> InterpolationEngine::queue(cudaStream_t stream,
                                                        const std::shared_ptr<SharedActivations>& arena,
                                                        std::span<const Tensor> inputs,
                                                        std::span<const Tensor> outputs,
                                                        std::span<const rife::Filled> filled) {
  if (!arena) return refuse(RefusalCode::GraphInvalid, std::format("{}: activation area missing", is_.name));
  const auto motion = gives_motion(inputs, outputs);
  if (!motion) return std::unexpected(motion.error());
  if (!*motion && std::ranges::any_of(filled, &rife::Filled::in_place))
    return refuse(RefusalCode::FormatUnsupported,
                  std::format("{}: an image is made from the planes of the input", is_.name));
  // The motion of an image, which goes from the last block to the warp, after the rest.
  const std::int64_t bytes = work_bytes_ + (*motion ? 0 : static_cast<std::int64_t>(5 * plane()));
  if (auto ok = arena->reserve(bytes); !ok) return ok;
  if (arena != zone_ || arena->generation() != zone_generation_) {
    zone_ = arena;
    zone_generation_ = arena->generation();
    graphs_.clear();  // captured on another address
  }
  Call call{.inputs = inputs,
            .window = filled.empty()
                          ? kernels::Window{.x = 0, .y = 0, .width = is_.width, .height = is_.height}
                          : filled[0].window,
            .area = static_cast<std::byte*>(arena->data())};
  for (unsigned i = 0; i < is_.images; ++i) call.images[i] = source(inputs, filled, i);
  if (*motion) {
    call.motion = {.flow = tensor_address(outputs[0]), .mask = tensor_address(outputs[1])};
  } else {
    std::byte* const after = call.area + work_bytes_;
    call.motion = {.flow = after, .mask = after + 4 * plane()};
    call.image = tensor_address(outputs[0]);
  }
  const Frames frames = frames_read(inputs, filled);
  call.pass = ring_.next(addresses(inputs));
  const FusedGraphs::Key key{
      fused_key(inputs),
      fused_key(outputs),
      windows_key(filled),
      reinterpret_cast<std::uintptr_t>(arena->data()),
      static_cast<std::uintptr_t>(arena->generation()),
      static_cast<std::uintptr_t>(call.pass.encode) | static_cast<std::uintptr_t>(call.pass.first) << 8U,
      fused_key(frames)};
  return graphs_.launch(stream, key, [&] { return chain(stream, call); });
}

}  // namespace kirari::gpu::cuda
