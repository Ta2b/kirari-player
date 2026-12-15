// Banc caché du DistilDRBA v2 lite fusionné à la taille de la lecture (1920 × 1088) : le temps d'une passe en
// régime établi, nouvelle paire à chaque passe puis le même instant rejoué (next_times_only : encodeur et pré
// sautés), et le profil des dispatchs des réseaux au journal. L'écart entre la passe entière et la somme des
// réseaux est ce que coûtent les noyaux de colle et les trous entre soumissions.
//   kirari_vk_backend_tests "[.drba_fused_banc]"
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_rig.h"
#include "onnx/drba_split.h"
#include "onnx/sha256.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;
constexpr int kHeight = 1088;
constexpr int kWidth = 1920;
constexpr int kPasses = 120;

}  // namespace

TEST_CASE("DistilDRBA fusionné : temps d'une passe à 1920 × 1088", "[.drba_fused_banc]") {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "distil_drba_v2_lite.onnx";
  if (!fs::is_regular_file(onnx)) SKIP("modèle absent : " << onnx.string());
  TempDir dir("kirari-drba-fused-banc");
  // Comme la lecture : le choix des tables ou le choix déduit, sans mesure ; le profil des dispatchs au
  // journal.
  // Avec et sans matrices coopératives (--vk-no-matrix) ; avec matrices, la recette de la lecture, le bloc 2
  // hors porte stricte (sommes float16 permises, comme la queue du natif CUDA) ou les poids en colonnes
  // (--vk-weights-columns) ; l'image, ou la variante mouvement (le flot et le masque, celle de la lecture
  // quand SPAN suit).
  const bool matrices = GENERATE(true, false);
  const int recipe = GENERATE(0, 1, 2);
  const bool motion = GENERATE(false, true);
  if (!matrices && recipe != 0) SKIP("recette des matrices seulement");
  const bool sums16 = recipe == 1;
  const std::uint32_t trials =
      (matrices ? 0U : kTrialVkNoMatrix) | (recipe == 2 ? kTrialVkWeightsColumns : 0U);
  const bool profile = true;
  // Le journal du backend sur la sortie : le profil des dispatchs y passe au déchargement.
  auto created = VulkanBackend::create(
      BackendInit{.cache_dir = dir.path() / "cache",
                  .log = [](BackendLogLevel, std::string_view line) { std::cout << line << '\n'; },
                  .trials = trials},
      {.autotune = true,
       .profile_dispatches = profile,
       .strict_precision = true,
       .drba_tail_sums16 = sums16});
  if (!created) SKIP("pas de Vulkan : " << created.error().detail);
  std::unique_ptr<VulkanBackend> backend = std::move(*created);
  if (!backend->capabilities().drba_fused) SKIP("appareil sans stockage 16 bits");
  const Shape input_shape{.dims = {1, 7, kHeight, kWidth}};
  Progress progress;
  const auto manifest = onnx::derive_drba_fused(onnx, dir.path(), kHeight, kWidth);
  REQUIRE(manifest);
  auto sha = onnx::sha256_file(*manifest);
  REQUIRE(sha);
  const ModelSpec spec{
      .id = manifest->stem().string(), .onnx_path = *manifest, .sha256 = *sha, .precision = TensorType::F16};
  auto artifact =
      backend->build(spec, {.min = input_shape, .opt = input_shape, .max = input_shape}, progress);
  if (!artifact) FAIL(artifact.error().detail);
  auto loaded = backend->load(*artifact);
  if (!loaded) FAIL(loaded.error().detail);

  std::array<std::unique_ptr<TensorBuffer>, 2> pairs;
  for (int k = 0; k < 2; ++k) {
    pairs[static_cast<std::size_t>(k)] = rgb_tensor(*backend, kWidth, kHeight, TensorType::F16, 7);
    std::vector<kernels::PlaneF> planes;
    for (int c = 0; c < 7; ++c) {
      kernels::PlaneF plane(kWidth, kHeight, 0.0F);
      for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x)
          plane.at(x, y) = c == 6 ? 0.25F : static_cast<float>(((x + 3 * k + c) ^ y) & 255) / 255.0F;
      planes.push_back(std::move(plane));
    }
    write_tensor(*backend, pairs[static_cast<std::size_t>(k)]->tensor(),
                 planes_bytes(planes, TensorType::F16));
  }
  const std::array inputs{pairs[0]->tensor(), pairs[1]->tensor()};
  auto out = rgb_tensor(*backend, kWidth, kHeight, TensorType::F16, motion ? 4 : 3);
  auto mask = rgb_tensor(*backend, kWidth, kHeight, TensorType::F16, 1);
  std::vector<Tensor> outs{out->tensor()};
  if (motion) outs.push_back(mask->tensor());
  const auto timed = [&](bool times_only) {
    const auto drain = [&] { (void)read_tensor(*backend, out->tensor(), 2); };
    const auto pass = [&] {
      if (times_only) (*loaded)->next_times_only();
      REQUIRE(backend->enqueue(**loaded, inputs, outs));
    };
    REQUIRE(backend->enqueue(**loaded, inputs, outs));
    for (int i = 0; i < 12; ++i) pass();
    drain();
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kPasses; ++i) pass();
    drain();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
           kPasses;
  };
  const double full = timed(false);
  const double times_only = timed(true);
  std::cout << std::format(
      "\n== DistilDRBA v2 lite fusionné {}×{}, {}, {}, {} : {:.3f} ms par passe (paire neuve), {:.3f} ms à "
      "instant seul ==\n",
      kWidth, kHeight, matrices ? "matrices" : "sans matrices",
      std::array{"lecture", "bloc 2 en sommes fp16", "poids en colonnes"}[static_cast<std::size_t>(recipe)],
      motion ? "mouvement" : "image", full, times_only);
  loaded->reset();  // le profil des réseaux s'écrit au journal quand ils se déchargent
}

}  // namespace kirari::gpu::vk::test
