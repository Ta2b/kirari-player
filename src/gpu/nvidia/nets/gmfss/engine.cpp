// The GMFSS fusion engine under CUDA (engine.h, GmfssFusedEngine): the splats of an instant, the native IFNet
// and GridNet of GMFSS Fortuna Union on what the pair wrote. Reference: GMFSS Fortuna Union, the fusion
// exported by tools/gmfss/export_gmfss.py.
#include "gpu/nvidia/nets/gmfss/engine.h"

#include <format>
#include <utility>

#include "core/trace.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/tensor_access.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::cuda {
namespace {

// The names and shapes of the fourteen inputs, in the order of GmfssFusedEngine::Input: those of the pair's
// outputs.
void add_side(GmfssContract& contract, int side, int height, int width) {
  const auto add = [&](std::string name, int planes, int level) {
    contract.inputs.push_back(std::move(name));
    contract.input_shapes.push_back({.dims = {1, planes, height >> level, width >> level}});
  };
  add(std::format("half{}", side), kernels::kGmfssImagePlanes, 0);
  add(std::format("feature{}_1", side), kernels::kGmfssFeaturePlanes, 0);
  for (int level = 1; level < splat::kLevels; ++level)
    add(std::format("source{}_{}", side, level + 1), kernels::gmfss_warped_channels(level + 1), level);
  for (int level = 0; level < splat::kLevels; ++level)
    add(std::format("motion{}_{}", side, level + 1), kernels::kGmfssMotionChannels, level);
}

}  // namespace

std::expected<std::unique_ptr<GmfssFusedEngine>, Refusal> GmfssFusedEngine::load_direct(
    const onnx::GmfssGrid& grid, const std::array<RifeNativePiece, 4>& ifnet, int h, int w,
    cudaStream_t stream) {
  std::string error;
  auto native_ifnet = GmfssIfnetNative::create(ifnet, h, w, stream, error);
  if (!native_ifnet) return refuse(RefusalCode::FormatUnsupported, "CUDA GMFSS IFNet: " + error);
  auto native = GmfssNativeNet::create(grid, h, w, stream, error);
  if (!native) return refuse(RefusalCode::FormatUnsupported, "CUDA GMFSS GridNet: " + error);
  auto engine = std::unique_ptr<GmfssFusedEngine>(new GmfssFusedEngine());
  engine->native_ifnet_ = std::move(native_ifnet);
  engine->native_ = std::move(native);
  for (int side = 0; side < 2; ++side) add_side(engine->contract_, side, h, w);
  engine->contract_.outputs = {"out"};
  engine->contract_.output_shapes = {Shape{.dims = {1, 3, 2 * std::int64_t{h}, 2 * std::int64_t{w}}}};
  return engine;
}

std::span<const std::string> GmfssFusedEngine::input_names() const {
  return contract_.inputs;
}

std::span<const std::string> GmfssFusedEngine::output_names() const {
  return contract_.outputs;
}

std::expected<void, Refusal> GmfssFusedEngine::enqueue(cudaStream_t stream, std::span<const Tensor> inputs,
                                                       std::span<const Tensor> outputs) {
  if (inputs.size() != kInputs || outputs.size() != 1)
    return refuse(RefusalCode::ShapeInvalid, "native GMFSS: fourteen inputs and one output expected");
  // The kernels read and write the planes without any other guard: each tensor at the shape of the contract.
  const auto matches = [](const Tensor& t, const Shape& shape) {
    return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
  };
  const Tensor& out = outputs[0];
  bool good = matches(out, contract_.output_shapes[0]);
  for (std::size_t i = 0; i < inputs.size(); ++i)
    good = good && matches(inputs[i], contract_.input_shapes[i]);
  if (!good) return refuse(RefusalCode::ShapeInvalid, "native GMFSS: input or output shape");

  std::array<splat::Side, 2> sides;
  for (std::size_t side = 0; side < sides.size(); ++side) {
    const std::span<const Tensor> from = inputs.subspan(side * kSide, kSide);
    sides[side].image = tensor_address(from[kHalf]);
    for (std::size_t level = 0; level < splat::kLevels; ++level) {
      sides[side].features[level] = tensor_address(from[kFeatures + level]);
      sides[side].motions[level] = tensor_address(from[kMotions + level]);
    }
  }
  if (auto ok = cuda_check(native_->inputs().index(stream, sides, instant_), "native GMFSS: splats"); !ok)
    return ok;
  // Not the motions: only the index above reads them, outside the graph. The poses put others in their place
  // (nets/gmfss/poses.h), pair by pair.
  std::array<Tensor, kInputs> seen;
  std::ranges::copy(inputs, seen.begin());
  for (std::size_t side = 0; side < sides.size(); ++side)
    std::ranges::fill_n(seen.begin() + static_cast<std::ptrdiff_t>(side * kSide + kMotions), splat::kLevels,
                        Tensor{});
  const FusedGraphs::Key key{fused_key(seen), fused_key(outputs)};
  return graphs_.launch(stream, key, [&] { return enqueue_native(stream, sides, out); });
}

std::expected<void, Refusal> GmfssFusedEngine::enqueue_native(cudaStream_t stream,
                                                              const std::array<splat::Side, 2>& sides,
                                                              const Tensor& out) const {
  {
    KIRARI_TRACE("gmfss.fusion.ifnet.cuda");
    const splat::GridInputs& grid = native_->inputs();
    if (auto ok = cuda_check(
            native_ifnet_->run(stream, sides[0].image, sides[1].image, grid.instant(), grid.middle()),
            "native GMFSS: IFNet");
        !ok)
      return ok;
  }
  KIRARI_TRACE("gmfss.fusion.gridnet");
  return cuda_check(native_->run(stream, sides, tensor_address(out)), "native GMFSS: GridNet");
}

}  // namespace kirari::gpu::cuda
