// La parité croisée de RIFE (4.25, 4.22 lite) et de DistilDRBA (cross_parity.h) : le même ONNX coupé en
// moteur fusionné (manifestes « .rifefused », « .drbafused »), que les deux backends construisent et
// chargent, puis mené comme l'étage gpu le mène (chain/run/upscale_motion.cpp, upscale_drba.cpp) : rife_input
// depuis les images de travail, une passe du moteur, puis l'image recadrée (rife_crop) ou, en variante
// mouvement, le warp et le mélange des deux images à l'instant (warp_blend). Test caché, sur la carte NVIDIA
// et les modèles du lecteur : kirari_backend_cuda_tests "[.parite_croisee]".
#include <array>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "cross_parity.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/rife.h"
#include "onnx/drba_split.h"
#include "onnx/rife_split.h"

namespace kirari::test::cross {
namespace {

namespace fs = std::filesystem;

// Les instants mesurés : un de chaque côté du milieu (DistilDRBA change d'image centrale à ½).
constexpr std::array<float, 2> kInstants{0.25F, 0.75F};

// Les images de travail de la scène, dans des tenseurs du backend.
std::vector<std::unique_ptr<gpu::TensorBuffer>> scene(gpu::Backend& backend, int count) {
  std::vector<std::unique_ptr<gpu::TensorBuffer>> frames;
  for (int i = 0; i < count; ++i) {
    frames.push_back(alloc(backend, 3, kWidth, kHeight));
    put(backend, frames.back()->tensor(), scene_frame(i));
  }
  return frames;
}

// La sortie d'une passe, prise comme l'étage la prend : l'image remplie recadrée, ou le mouvement appliqué
// aux images a et b à l'instant t (lu tel quel : estimé à l'instant de la sortie).
struct Outputs {
  std::unique_ptr<gpu::TensorBuffer> image;  // remplie, 1 × 3 × ph × pw ; nulle en variante mouvement
  std::unique_ptr<gpu::TensorBuffer> flow;   // 1 × 4 × ph × pw
  std::unique_ptr<gpu::TensorBuffer> mask;   // 1 × 1 × ph × pw
  std::vector<gpu::Tensor> tensors;
};

Outputs outputs_for(gpu::Backend& backend, const kernels::RifeGeometry& g, bool motion) {
  Outputs out;
  if (motion) {
    out.flow = alloc(backend, 4, g.padded_width, g.padded_height);
    out.mask = alloc(backend, 1, g.padded_width, g.padded_height);
    out.tensors = {out.flow->tensor(), out.mask->tensor()};
  } else {
    out.image = alloc(backend, 3, g.padded_width, g.padded_height);
    out.tensors = {out.image->tensor()};
  }
  return out;
}

kernels::RgbImage finish(gpu::Backend& backend, const Outputs& out, const kernels::RifeGeometry& g,
                         const gpu::Tensor& a, const gpu::Tensor& b, float t) {
  gpu::KernelOps& ops = *backend.kernels();
  const auto result = alloc(backend, 3, kWidth, kHeight);
  if (out.image) {
    REQUIRE(ops.rife_crop(out.image->tensor(), result->tensor()));
  } else {
    const gpu::Motion motion{
        .flow = out.flow->tensor(),
        .mask = out.mask->tensor(),
        .area = kernels::Window{.x = g.left, .y = g.top, .width = kWidth, .height = kHeight},
        .at_instant = true};
    const auto blended = ops.warp_blend(a, b, motion, t, result->tensor());
    INFO((blended ? "" : blended.error().detail));
    REQUIRE(blended);
  }
  return take(backend, result->tensor());
}

// --- RIFE ---

// RIFE fusionné d'un côté : une passe par instant de kInstants sur la paire (0, 1).
std::vector<kernels::RgbImage> rife_side(Side side, const fs::path& onnx, bool motion) {
  const auto loaded = open_side(side);
  gpu::Backend& backend = *loaded->backend;
  REQUIRE(backend.capabilities().rife_fused);
  const kernels::RifeGeometry g = kernels::rife_geometry(kWidth, kHeight);
  const auto manifest =
      onnx::derive_rife_fused(onnx, derived_dir(), g.padded_height, g.padded_width,
                              motion ? onnx::RifeFusedOutput::Motion : onnx::RifeFusedOutput::Image);
  INFO((manifest ? "" : manifest.error().detail));
  REQUIRE(manifest);
  const auto engine =
      build_engine(backend, *manifest,
                   gpu::Shape{.dims = {1, kernels::kRifeInputChannels, g.padded_height, g.padded_width}},
                   gpu::Lane::Interpolate);
  const auto frames = scene(backend, 2);
  const auto input = alloc(backend, kernels::kRifeInputChannels, g.padded_width, g.padded_height);
  const Outputs out = outputs_for(backend, g, motion);
  std::vector<kernels::RgbImage> results;
  backend.use_lane(gpu::Lane::Interpolate);
  for (const float t : kInstants) {
    const gpu::Tensor& a = frames[0]->tensor();
    const gpu::Tensor& b = frames[1]->tensor();
    REQUIRE(backend.kernels()->rife_input(a, b, t, input->tensor()));
    const std::array inputs{input->tensor()};
    std::vector<gpu::Tensor> outputs = out.tensors;
    const auto ran = backend.enqueue(*engine, inputs, outputs);
    INFO((ran ? "" : ran.error().detail));
    REQUIRE(ran);
    results.push_back(finish(backend, out, g, a, b, t));
  }
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return results;
}

void rife_parity(const std::string& file, const std::string& network, bool motion) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / file;
  if (!fs::is_regular_file(onnx)) SKIP("modèle absent : " << onnx.string());
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  const std::vector<kernels::RgbImage> reference = rife_side(Side::VulkanReference, onnx, motion);
  const std::vector<kernels::RgbImage> cuda = rife_side(Side::Cuda, onnx, motion);
  REQUIRE(cuda.size() == reference.size());
  for (std::size_t i = 0; i < kInstants.size(); ++i)
    judge(std::format("{}.{}.t{:.2f}", network, motion ? "mouvement" : "image", kInstants[i]), reference[i],
          cuda[i]);
}

// --- DistilDRBA ---

// DistilDRBA fusionné d'un côté sur les images 0 à 3, a = 1 et b = 2 : avant ½, centré sur a (img0 = l'image
// d'avant) ; à partir de ½, centré sur b (img2 = l'image d'après).
std::vector<kernels::RgbImage> drba_side(Side side, const fs::path& onnx, bool motion) {
  const auto loaded = open_side(side);
  gpu::Backend& backend = *loaded->backend;
  REQUIRE(backend.capabilities().drba_fused);
  const kernels::RifeGeometry g = kernels::rife_geometry(kWidth, kHeight);
  const auto manifest = onnx::derive_drba_fused(onnx, derived_dir(), g.padded_height, g.padded_width);
  INFO((manifest ? "" : manifest.error().detail));
  REQUIRE(manifest);
  const gpu::Shape shape{.dims = {1, kernels::kDistilDrbaInputPlanes, g.padded_height, g.padded_width}};
  const auto engine = build_engine(backend, *manifest, shape, gpu::Lane::Interpolate);
  const auto names = engine->input_names();
  REQUIRE(names.size() == 2);
  CHECK(names[0] == "pair01");
  CHECK(names[1] == "pair12");
  const auto frames = scene(backend, 4);
  const auto pair01 = alloc(backend, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height);
  const auto pair12 = alloc(backend, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height);
  const Outputs out = outputs_for(backend, g, motion);
  gpu::KernelOps& ops = *backend.kernels();
  std::vector<kernels::RgbImage> results;
  backend.use_lane(gpu::Lane::Interpolate);
  for (const float t : kInstants) {
    const kernels::DrbaCall call = kernels::drba_call(t);
    const gpu::Tensor& a = frames[1]->tensor();
    const gpu::Tensor& b = frames[2]->tensor();
    const gpu::Tensor& img0 = call.on_b ? a : frames[0]->tensor();
    const gpu::Tensor& img1 = call.on_b ? b : a;
    const gpu::Tensor& img2 = call.on_b ? frames[3]->tensor() : b;
    REQUIRE(ops.rife_input(img0, img1, call.u, pair01->tensor()));
    REQUIRE(ops.rife_input(img1, img2, call.u, pair12->tensor()));
    const std::array inputs{pair01->tensor(), pair12->tensor()};
    std::vector<gpu::Tensor> outputs = out.tensors;
    const auto ran = backend.enqueue(*engine, inputs, outputs);
    INFO((ran ? "" : ran.error().detail));
    REQUIRE(ran);
    // Le warp lit l'image du centre puis celle du côté choisi : b puis a à partir de ½ (upscale_drba.cpp).
    results.push_back(call.on_b ? finish(backend, out, g, b, a, 1.0F - t) : finish(backend, out, g, a, b, t));
  }
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return results;
}

void drba_parity(bool motion) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "distil_drba_v2_lite.onnx";
  if (!fs::is_regular_file(onnx)) SKIP("modèle absent : " << onnx.string());
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  const std::vector<kernels::RgbImage> reference = drba_side(Side::VulkanReference, onnx, motion);
  const std::vector<kernels::RgbImage> cuda = drba_side(Side::Cuda, onnx, motion);
  REQUIRE(cuda.size() == reference.size());
  for (std::size_t i = 0; i < kInstants.size(); ++i)
    judge(std::format("distil_drba.{}.t{:.2f}", motion ? "mouvement" : "image", kInstants[i]), reference[i],
          cuda[i]);
}

}  // namespace

TEST_CASE("Parité croisée : RIFE fusionné, CUDA contre la référence Vulkan",
          "[.parite_croisee][backend_cuda][cuda][parite]") {
  SECTION("4.25, image") {
    rife_parity("rife_v4.25.onnx", "rife_4.25", false);
  }
  SECTION("4.25, flot et masque") {
    rife_parity("rife_v4.25.onnx", "rife_4.25", true);
  }
  SECTION("4.22 lite, image") {
    rife_parity("rife_v4.22_lite.onnx", "rife_4.22_lite", false);
  }
  SECTION("4.22 lite, flot et masque") {
    rife_parity("rife_v4.22_lite.onnx", "rife_4.22_lite", true);
  }
}

TEST_CASE("Parité croisée : DistilDRBA fusionné, CUDA contre la référence Vulkan",
          "[.parite_croisee][backend_cuda][cuda][parite]") {
  SECTION("image") {
    drba_parity(false);
  }
  SECTION("flot et masque") {
    drba_parity(true);
  }
}

}  // namespace kirari::test::cross
