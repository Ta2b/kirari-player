// Banc caché des files de calcul : DistilDRBA v2 lite et RIFE 4.25 fusionnés à 1920 × 1088, porte stricte,
// sur chaque file de calcul de l'appareil (famille, rangs 0 à 3), puis sur la voie de l'interpolation du
// backend à trois files. Le lecteur prend le rang 1 d'une famille de libplacebo, les voies de GMFSS les deux
// suivants (app/play/screen/placebo_open.cpp) : ce banc dit si une file coûte plus qu'une autre au même
// travail.
//   kirari_vk_backend_tests "[.files_banc]"
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "onnx/drba_split.h"
#include "onnx/rife_split.h"
#include "onnx/sha256.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;
constexpr int kHeight = 1088;
constexpr int kWidth = 1920;
constexpr int kPasses = 60;

struct Times {
  double full = 0.0;        // nouvelle paire à chaque passe
  double times_only = 0.0;  // le même instant rejoué
};

std::unique_ptr<Engine> engine(VulkanBackend& backend, const fs::path& manifest, const Shape& shape) {
  auto sha = onnx::sha256_file(manifest);
  REQUIRE(sha);
  const ModelSpec spec{
      .id = manifest.stem().string(), .onnx_path = manifest, .sha256 = *sha, .precision = TensorType::F16};
  Progress progress;
  auto artifact = backend.build(spec, {.min = shape, .opt = shape, .max = shape}, progress);
  if (!artifact) FAIL(artifact.error().detail);
  auto loaded = backend.load(*artifact);
  if (!loaded) FAIL(loaded.error().detail);
  return std::move(*loaded);
}

// Le temps moyen d'une passe, files vidées avant et après (la relecture d'un tenseur attend tout).
Times timed(VulkanBackend& backend, Engine& net, std::span<const Tensor> inputs, std::span<Tensor> outputs) {
  const auto measure = [&](bool times_only) {
    const auto pass = [&] {
      if (times_only) net.next_times_only();
      REQUIRE(backend.enqueue(net, inputs, outputs));
    };
    for (int i = 0; i < 12; ++i) pass();
    (void)read_tensor(backend, outputs[0], 2);
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kPasses; ++i) pass();
    (void)read_tensor(backend, outputs[0], 2);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
           kPasses;
  };
  const double full = measure(false);
  return Times{.full = full, .times_only = measure(true)};
}

Times drba(VulkanBackend& backend, const fs::path& manifest) {
  const Shape shape{.dims = {1, 7, kHeight, kWidth}};
  const auto net = engine(backend, manifest, shape);
  std::array<std::unique_ptr<TensorBuffer>, 2> pairs;
  for (std::size_t k = 0; k < pairs.size(); ++k) {
    pairs[k] = rgb_tensor(backend, kWidth, kHeight, TensorType::F16, 7);
    std::vector<kernels::PlaneF> planes;
    for (int c = 0; c < 7; ++c) {
      kernels::PlaneF plane(kWidth, kHeight, 0.0F);
      for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x)
          plane.at(x, y) =
              c == 6 ? 0.25F : static_cast<float>(((x + 3 * static_cast<int>(k) + c) ^ y) & 255) / 255.0F;
      planes.push_back(std::move(plane));
    }
    write_tensor(backend, pairs[k]->tensor(), planes_bytes(planes, TensorType::F16));
  }
  auto flow = rgb_tensor(backend, kWidth, kHeight, TensorType::F16, 4);
  auto mask = rgb_tensor(backend, kWidth, kHeight, TensorType::F16, 1);
  const std::array inputs{pairs[0]->tensor(), pairs[1]->tensor()};
  std::array outputs{flow->tensor(), mask->tensor()};
  return timed(backend, *net, inputs, outputs);
}

Times rife(VulkanBackend& backend, const fs::path& manifest) {
  const Shape shape{.dims = {1, 11, kHeight, kWidth}};
  const auto net = engine(backend, manifest, shape);
  auto a = rgb_tensor(backend, kWidth, kHeight, TensorType::F16);
  auto b = rgb_tensor(backend, kWidth, kHeight, TensorType::F16);
  write_tensor(backend, a->tensor(), rgb_bytes(synthetic_rgb(kWidth, kHeight, 1), TensorType::F16));
  write_tensor(backend, b->tensor(), rgb_bytes(synthetic_rgb(kWidth, kHeight, 2), TensorType::F16));
  auto made = backend.alloc_tensor(TensorType::F16, shape);
  REQUIRE(made);
  const std::unique_ptr<TensorBuffer> input = std::move(*made);
  REQUIRE(backend.kernels()->rife_input(a->tensor(), b->tensor(), 0.5F, input->tensor()));
  auto out = rgb_tensor(backend, kWidth, kHeight, TensorType::F16);
  const std::array inputs{input->tensor()};
  std::array outputs{out->tensor()};
  return timed(backend, *net, inputs, outputs);
}

}  // namespace

TEST_CASE("Files de calcul : le même réseau sur chaque file", "[.files_banc]") {
  const fs::path models = KIRARI_RIFE_MODEL_DIR;
  if (!fs::is_regular_file(models / "distil_drba_v2_lite.onnx") ||
      !fs::is_regular_file(models / "rife_v4.25.onnx"))
    SKIP("modèles absents : " << models.string());
  TempDir dir("kirari-files-banc");
  const auto drba_manifest =
      onnx::derive_drba_fused(models / "distil_drba_v2_lite.onnx", dir.path(), kHeight, kWidth);
  REQUIRE(drba_manifest);
  const auto rife_manifest = onnx::derive_rife_fused(models / "rife_v4.25.onnx", dir.path(), kHeight, kWidth,
                                                     onnx::RifeFusedOutput::Image);
  REQUIRE(rife_manifest);
  const auto report = [](const std::string& where, const Times& d, const Times& r) {
    std::cout << std::format(
        "== {} : DistilDRBA {:.3f} ms (paire neuve), {:.3f} ms (instant seul) ; RIFE 4.25 {:.3f} ms, {:.3f} "
        "ms "
        "==\n",
        where, d.full, d.times_only, r.full, r.times_only);
  };
  // Le cache partagé : les artefacts se construisent une fois, les files suivantes les relisent.
  const BackendInit init{.cache_dir = dir.path() / "cache", .trials = kStrictPrecision};
  for (std::uint32_t family = 0; family < 8; ++family) {
    for (std::uint32_t index = 0; index < 4; ++index) {
      auto created =
          VulkanBackend::create(init, {.queue = CreateOptions::Queue{.family = family, .index = index}});
      if (!created) continue;  // pas de file de calcul à ce rang
      std::unique_ptr<VulkanBackend> backend = std::move(*created);
      report(std::format("file {}.{}", family, index), drba(*backend, *drba_manifest),
             rife(*backend, *rife_manifest));
    }
  }
  // Le backend à trois files : la voie de l'interpolation sur la deuxième file de la famille.
  auto created = VulkanBackend::create(init, {});
  REQUIRE(created);
  std::unique_ptr<VulkanBackend> backend = std::move(*created);
  if (backend->capabilities().lanes < 2) SKIP("une seule file de calcul");
  backend->use_lane(Lane::Interpolate);
  report("voie de l'interpolation", drba(*backend, *drba_manifest), rife(*backend, *rife_manifest));
  backend->use_lane(Lane::Upscale);
}

}  // namespace kirari::gpu::vk::test
