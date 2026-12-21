// The GMFSS fusion engine under CUDA (engine.h, GmfssFusedEngine): the native IFNet and GridNet of GMFSS
// Fortuna Union on the inputs the pair and the splats wrote, and the GridNet slices the splats can write
// directly (packed_splats). Reference: GMFSS Fortuna Union, the fusion exported by
// tools/gmfss/export_gmfss.py.
#include "gpu/nvidia/nets/gmfss/engine.h"

#include <algorithm>
#include <cstdint>
#include <format>
#include <string_view>
#include <utility>

#include "core/trace.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/tensor_access.h"

namespace kirari::gpu::cuda {
namespace {

// The inputs of the fusion exported by tools/gmfss/export_gmfss.py, in the order of GmfssFusedEngine::Input.
constexpr std::array<std::string_view, 9> kNames{
    "half0", "half1", "time", "warped0_1", "warped0_2", "warped0_3", "warped1_1", "warped1_2", "warped1_3"};

// The planes of each input and its size, as a fraction of the fusion (0: 1 × 1, the instant).
struct Expected {
  std::int64_t planes = 0;
  int shift = 0;
};
constexpr std::array<Expected, 9> kExpected{{{3, 0},
                                             {3, 0},
                                             {1, -1},
                                             {3 + onnx::kGmfssFeatureChannels, 0},
                                             {128, 1},
                                             {192, 2},
                                             {3 + onnx::kGmfssFeatureChannels, 0},
                                             {128, 1},
                                             {192, 2}}};

Shape expected_shape(std::size_t input, int height, int width) {
  const Expected& e = kExpected[input];
  if (e.shift < 0) return {.dims = {1, 1, 1, 1}};
  return {.dims = {1, e.planes, height >> e.shift, width >> e.shift}};
}

}  // namespace

GmfssFusedEngine::~GmfssFusedEngine() {
  if (rife_ != nullptr) static_cast<void>(cudaFree(rife_));
}

std::expected<std::unique_ptr<GmfssFusedEngine>, Refusal> GmfssFusedEngine::load_direct(
    const onnx::GmfssGrid& grid, const std::array<RifeNativePiece, 4>& ifnet, int h, int w,
    cudaStream_t stream, bool direct_splats) {
  std::string error;
  auto native_ifnet = GmfssIfnetNative::create(ifnet, h, w, stream, error);
  if (!native_ifnet) return refuse(RefusalCode::FormatUnsupported, "CUDA GMFSS IFNet: " + error);
  auto native = GmfssNativeNet::create(grid, h, w, stream, error, direct_splats);
  if (!native) return refuse(RefusalCode::FormatUnsupported, "CUDA GMFSS GridNet: " + error);
  auto engine = std::unique_ptr<GmfssFusedEngine>(new GmfssFusedEngine());
  engine->height_ = h;
  engine->width_ = w;
  engine->native_ifnet_ = std::move(native_ifnet);
  engine->native_ = std::move(native);
  engine->direct_splats_ = direct_splats;
  engine->features_c8_ = direct_splats;
  engine->native_->use_tail(true);
  engine->contract_.inputs.assign(kNames.begin(), kNames.end());
  for (std::size_t i = 0; i < kInputs; ++i) engine->contract_.input_shapes.push_back(expected_shape(i, h, w));
  engine->contract_.outputs = {"out"};
  engine->contract_.output_shapes = {Shape{.dims = {1, 3, 2 * std::int64_t{h}, 2 * std::int64_t{w}}}};
  const auto bytes =
      std::size_t{3} * static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * sizeof(std::uint16_t);
  if (auto ok = cuda_check(cudaMalloc(&engine->rife_, bytes), "CUDA GMFSS: IFNet frame"); !ok)
    return std::unexpected(std::move(ok.error()));
  engine->native_->trim();
  return engine;
}

std::span<const std::string> GmfssFusedEngine::input_names() const {
  return contract_.inputs;
}

std::span<const std::string> GmfssFusedEngine::output_names() const {
  return contract_.outputs;
}

std::expected<void, Refusal> GmfssFusedEngine::enqueue(cudaStream_t stream, std::span<const Tensor> inputs,
                                                       std::span<const Tensor> outputs,
                                                       bool packed_features) {
  if (inputs.size() != kInputs || outputs.size() != 1)
    return refuse(RefusalCode::ShapeInvalid, "native GMFSS: nine inputs and one output expected");
  const Tensor& out = outputs[0];
  const FusedGraphs::Key key{fused_key(inputs), fused_key(std::span(&out, 1)),
                             static_cast<std::uintptr_t>(packed_features)};
  return graphs_.launch(stream, key, [&] { return enqueue_native(stream, inputs, out, packed_features); });
}

std::optional<std::array<GmfssFusedEngine::SplatTarget, 6>> GmfssFusedEngine::packed_splats(
    std::span<const Tensor> inputs) const {
  if (!direct_splats_ || inputs.size() != kInputs) return std::nullopt;
  std::array<SplatTarget, 6> targets;
  const auto planes = native_->feature_inputs();
  for (std::size_t s = 0; s < 2; ++s) {
    for (std::size_t l = 0; l < planes.size(); ++l) {
      const auto at = kW01 + s * planes.size() + l;
      Tensor warped = inputs[at];
      const Shape& wanted = contract_.input_shapes[at];
      if (warped.type != TensorType::F16 || warped.handle == 0 || !(warped.shape == wanted))
        return std::nullopt;
      if (l == 0) {
        constexpr std::uint64_t kRgbBytes = 3U * sizeof(std::uint16_t);
        warped.offset += kRgbBytes * static_cast<std::uint64_t>(height_) * static_cast<std::uint64_t>(width_);
        warped.shape.dims[1] -= 3;
      }
      const auto channels = static_cast<int>(warped.shape.dims[1]);
      const auto cells = features_c8_ ? static_cast<std::size_t>(warped.shape.dims[2] * warped.shape.dims[3])
                                      : std::size_t{1};
      void* to = static_cast<std::byte*>(planes[l]) +
                 s * static_cast<std::size_t>(channels) * cells * sizeof(std::uint16_t);
      targets[s * planes.size() + l] = {
          .planar = warped, .pixels = to, .pitch = features_c8_ ? -2 * channels : 2 * channels};
    }
  }
  return targets;
}

std::expected<void, Refusal> GmfssFusedEngine::enqueue_native(cudaStream_t stream,
                                                              std::span<const Tensor> inputs,
                                                              const Tensor& out, bool packed_features) {
  // The kernels read and write the planes without any other guard: each tensor at the shape of the whole
  // engine.
  const auto matches = [](const Tensor& t, const Shape& shape) {
    return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
  };
  bool good = matches(out, contract_.output_shapes[0]);
  for (std::size_t i = 0; i < inputs.size(); ++i)
    good = good && matches(inputs[i], contract_.input_shapes[i]);
  if (!good) return refuse(RefusalCode::ShapeInvalid, "native GMFSS: input or output shape");
  {
    KIRARI_TRACE("gmfss.fusion.ifnet.cuda");
    if (auto ok = cuda_check(
            native_ifnet_->run(stream, tensor_address(inputs[kHalf0]), tensor_address(inputs[kHalf1]),
                               tensor_address(inputs[kTime]), rife_),
            "native GMFSS: IFNet");
        !ok)
      return ok;
  }
  GmfssNativeInputs in;
  for (std::size_t level = 0; level < 3; ++level) {
    in.warped0[level] = tensor_address(inputs[kW01 + level]);
    in.warped1[level] = tensor_address(inputs[kW11 + level]);
  }
  in.rife = rife_;
  in.packed_features = packed_features;
  KIRARI_TRACE("gmfss.fusion.gridnet");
  return cuda_check(native_->run(stream, in, tensor_address(out)), "native GMFSS: GridNet");
}

}  // namespace kirari::gpu::cuda
