#include "gpu/nvidia/nets/gmfss/engine.h"

#include <algorithm>
#include <cstdint>
#include <format>
#include <string_view>
#include <utility>

#include "core/trace.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/sched/graphs.h"

namespace kirari::gpu::cuda {
namespace {

// Les entrées de la fusion exportée par tools/gmfss/export_gmfss.py, dans l'ordre de GmfssFusedEngine::Input.
constexpr std::array<std::string_view, 9> kNames{
    "half0", "half1", "time", "warped0_1", "warped0_2", "warped0_3", "warped1_1", "warped1_2", "warped1_3"};

// Les plans de chaque entrée et sa taille, en fraction de la fusion (0 : 1 × 1, l'instant).
struct Expected {
  std::int64_t planes = 0;
  int shift = 0;
};
constexpr std::array<Expected, 9> kExpected{{{3, 0},
                                             {3, 0},
                                             {1, -1},
                                             {3 + prepare::kGmfssFeatureChannels, 0},
                                             {128, 1},
                                             {192, 2},
                                             {3 + prepare::kGmfssFeatureChannels, 0},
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
    const prepare::GmfssGrid& grid, const std::array<RifeNativePiece, 4>& ifnet, int h, int w,
    cudaStream_t stream, bool direct_splats) {
  std::string error;
  auto native_ifnet = GmfssIfnetNative::create(ifnet, h, w, stream, error, false);
  if (!native_ifnet) return refuse(RefusalCode::FormatUnsupported, "IFNet GMFSS CUDA : " + error);
  auto native = GmfssNativeNet::create(grid, h, w, stream, error, direct_splats, false);
  if (!native) return refuse(RefusalCode::FormatUnsupported, "GridNet GMFSS CUDA : " + error);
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
  if (auto ok = cuda_check(cudaMalloc(&engine->rife_, bytes), "GMFSS CUDA : image IFNet"); !ok)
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
    return refuse(RefusalCode::ShapeInvalid, "GMFSS natif : neuf entrées et une sortie attendues");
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
  // Les noyaux lisent et écrivent les plans sans autre garde : chaque tenseur à la forme du moteur entier.
  const auto matches = [](const Tensor& t, const Shape& shape) {
    return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
  };
  bool good = matches(out, contract_.output_shapes[0]);
  for (std::size_t i = 0; i < inputs.size(); ++i)
    good = good && matches(inputs[i], contract_.input_shapes[i]);
  if (!good) return refuse(RefusalCode::ShapeInvalid, "GMFSS natif : forme d'entrée ou de sortie");
  {
    KIRARI_TRACE("gmfss.fusion.ifnet.cuda");
    if (auto ok =
            cuda_check(native_ifnet_->run(stream, fused_address(inputs[kHalf0]),
                                          fused_address(inputs[kHalf1]), fused_address(inputs[kTime]), rife_),
                       "GMFSS natif : IFNet");
        !ok)
      return ok;
  }
  GmfssNativeInputs in;
  for (std::size_t level = 0; level < 3; ++level) {
    in.warped0[level] = fused_address(inputs[kW01 + level]);
    in.warped1[level] = fused_address(inputs[kW11 + level]);
  }
  in.rife = rife_;
  in.packed_features = packed_features;
  KIRARI_TRACE("gmfss.fusion.gridnet");
  return cuda_check(native_->run(stream, in, fused_address(out)), "GMFSS natif : GridNet");
}

}  // namespace kirari::gpu::cuda
