// Parity of fused DistilDRBA's kernels dedicated to 1920 × 1088 (nets/drba/net.h: batched encoder, coarse
// blocks, the last block with its fused glue, shared finish) against the common convolution engine
// (RifeNativeNet::create_drba), whose every layer is tuned and checked bit for bit against the reference
// shape at load time; then of both with their residual layers in f16 sums (kernels/conv/residual.h). The
// engines load the same pieces of the player's model and run the same pairs; the image is judged like the
// cross parity (cross_parity.h: PSNR and worst tile), one report row per instant. With the player's model:
// `kirari_backend_cuda_tests "[parity]"`.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/utf8_path.h"
#include "cross_parity.h"
#include "gpu/nvidia/nets/drba/engine.h"
#include "gpu/nvidia/sched/activations.h"
#include "kernels/ref/half.h"
#include "kernels/ref/rife.h"
#include "kernels/spec/distil_drba.h"
#include "onnx/drba_split.h"
#include "onnx/model_source.h"
#include "onnx/rife_native.h"

namespace kirari::test {
namespace {

namespace fs = std::filesystem;
namespace cuda = gpu::cuda;
constexpr int kWidth = 1920;
constexpr int kHeight = 1088;

class Device {
 public:
  explicit Device(std::size_t bytes) {
    REQUIRE(cudaMalloc(&ptr_, bytes) == cudaSuccess);
    REQUIRE(cudaMemset(ptr_, 0, bytes) == cudaSuccess);
  }
  ~Device() { cudaFree(ptr_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void* get() const { return ptr_; }

 private:
  void* ptr_ = nullptr;
};

gpu::Tensor tensor_of(const Device& device, int planes) {
  return {.type = gpu::TensorType::F16,
          .shape = {.dims = {1, planes, kHeight, kWidth}},
          .handle = reinterpret_cast<std::uintptr_t>(device.get())};
}

// The four pieces of the manifest, read as the backend reads them (nets/drba/backend.cpp, direct_recipe).
std::array<cuda::RifeNativePiece, 4> recipe_of(const fs::path& manifest_path) {
  const auto manifest = onnx::load_drba_manifest(manifest_path);
  REQUIRE(manifest);
  REQUIRE(manifest->pieces.size() == 4);
  std::array<cuda::RifeNativePiece, 4> recipe;
  for (std::size_t i = 0; i < recipe.size(); ++i) {
    auto bytes =
        onnx::read_onnx_bytes(manifest_path.parent_path() / core::path_from_utf8(manifest->pieces[i]));
    REQUIRE(bytes);
    auto layers = onnx::rife_native_layers(*bytes);
    REQUIRE(layers);
    for (auto& layer : *layers) {
      recipe[i].push_back({.transposed = layer.transposed,
                           .cin = layer.cin,
                           .cout = layer.cout,
                           .stride = layer.stride,
                           .weights = std::move(layer.weights),
                           .bias = std::move(layer.bias),
                           .slope = std::move(layer.slope),
                           .scale = std::move(layer.scale)});
    }
  }
  return recipe;
}

// The engine's input: the planes 0 to 6 of RIFE's (two frames, then u, kernels::drba_call).
void upload_pair(const Device& device, const kernels::RgbImage& a, const kernels::RgbImage& b, float u) {
  const auto planes = kernels::ref::rife_input(a, b, u);
  REQUIRE(planes);
  std::vector<std::uint16_t> halves;
  halves.reserve(static_cast<std::size_t>(kernels::kDistilDrbaInputPlanes) * kWidth * kHeight);
  for (int c = 0; c < kernels::kDistilDrbaInputPlanes; ++c)
    for (const float v : (*planes)[static_cast<std::size_t>(c)].data)
      halves.push_back(kernels::ref::float_to_half(v));
  REQUIRE(cudaMemcpy(device.get(), halves.data(), halves.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
}

kernels::RgbImage download_image(const Device& device) {
  std::vector<std::uint16_t> halves(3U * kWidth * kHeight);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(halves.data(), device.get(), halves.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
  kernels::RgbImage image(kWidth, kHeight);
  std::size_t at = 0;
  for (kernels::PlaneF& plane : image.planes)
    for (float& v : plane.data) v = kernels::ref::half_to_float(halves[at++]);
  return image;
}

TEST_CASE("DistilDRBA parity: the dedicated 1080p kernels against the common engine",
          "[backend_cuda][cuda][drba][parity]") {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "distil_drba_v2_lite.onnx";
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) SKIP("no CUDA device");
  const auto manifest = onnx::derive_drba_fused(onnx, cross::derived_dir(), kHeight, kWidth);
  INFO((manifest ? "" : manifest.error().detail));
  REQUIRE(manifest);
  const auto recipe = recipe_of(*manifest);
  const auto loaded = onnx::load_drba_manifest(*manifest);
  REQUIRE(loaded);
  const cuda::DrbaFusedKey key{.height = kHeight, .width = kWidth, .plan = loaded->plan};

  const auto zone = std::make_shared<cuda::SharedActivations>();
  const auto load = [&](bool fast, bool common) {
    auto engine = cuda::DrbaFusedEngine::load_cuda(key, zone, recipe, fast, common);
    INFO((engine ? "" : engine.error().detail));
    REQUIRE(engine);
    return std::move(*engine);
  };
  const auto reference = load(false, true);
  REQUIRE(reference->generic());
  struct Judged {
    std::string name;
    std::unique_ptr<cuda::DrbaFusedEngine> engine;
  };
  std::array<Judged, 3> judged{{{.name = "dedicated", .engine = load(false, false)},
                                {.name = "dedicated.fast", .engine = load(true, false)},
                                {.name = "common.fast", .engine = load(true, true)}}};
  // An export whose pieces do not have the dedicated shapes falls back to the common engine: nothing to
  // judge.
  if (judged[0].engine->generic()) SKIP("the model's pieces do not have the dedicated shapes");

  std::array<kernels::RgbImage, 3> frames{cross::scene_frame(0, kWidth, kHeight),
                                          cross::scene_frame(1, kWidth, kHeight),
                                          cross::scene_frame(2, kWidth, kHeight)};
  const Device pair01(static_cast<std::size_t>(kernels::kDistilDrbaInputPlanes) * kWidth * kHeight * 2U);
  const Device pair12(static_cast<std::size_t>(kernels::kDistilDrbaInputPlanes) * kWidth * kHeight * 2U);
  const Device out(3U * kWidth * kHeight * 2U);
  const std::array inputs{tensor_of(pair01, kernels::kDistilDrbaInputPlanes),
                          tensor_of(pair12, kernels::kDistilDrbaInputPlanes)};
  const std::array outputs{tensor_of(out, 3)};
  // An instant on each side of ½: the glue reads the first or the last frame.
  for (const float t : {0.25F, 0.75F}) {
    const kernels::DrbaCall call = kernels::drba_call(t);
    upload_pair(pair01, frames[0], frames[1], call.u);
    upload_pair(pair12, frames[1], frames[2], call.u);
    const auto image = [&](cuda::DrbaFusedEngine& engine) {
      const auto ran = engine.enqueue(nullptr, zone, inputs, outputs);
      INFO((ran ? "" : ran.error().detail));
      REQUIRE(ran);
      return download_image(out);
    };
    const kernels::RgbImage want = image(*reference);
    for (const Judged& j : judged)
      cross::judge(std::format("distil_drba.{}.1920x1088.t{:.2f}", j.name, t), want, image(*j.engine));
  }
}

}  // namespace
}  // namespace kirari::test
