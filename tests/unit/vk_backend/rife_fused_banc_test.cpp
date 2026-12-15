// Banc caché du RIFE fusionné (4.25 et 4.22 lite) à la taille de la lecture (1920 × 1088) : le temps d'une
// image en régime établi, encodeur compris une fois sur trois (facteur 3 : la paire qui suit garde l'encodage
// de B), puis sans encodeur, et le profil des dispatchs des réseaux au journal. L'écart entre l'image entière
// et la somme des réseaux est ce que coûtent les noyaux de colle et les trous entre soumissions. L'image, ou
// la variante mouvement (le flot et le masque), celle de la lecture quand le warp suit SPAN. Le second
// banc prend deux tailles que les tables ne relèvent pas (1280 × 768, 3840 × 2176) : les choix déduits y
// servent.
//   kirari_vk_backend_tests "[.rife_fused_banc]"
//   kirari_vk_backend_tests "[.rife_fused_banc_tailles]"
#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_rig.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "onnx/rife_split.h"
#include "onnx/sha256.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;
constexpr int kFrames = 120;

// Le temps d'une image de name à width × height, comme la lecture : le choix des tables ou le choix déduit,
// sans mesure ; le profil sur demande ; avec ou sans matrices coopératives (--vk-no-matrix).
void bench(const std::string& name, int width, int height, bool matrices, bool profile,
           onnx::RifeFusedOutput output = onnx::RifeFusedOutput::Image) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / (name + ".onnx");
  if (!fs::is_regular_file(onnx)) SKIP("modèle absent : " << onnx.string());
  TempDir dir("kirari-rife-fused-banc");
  std::unique_ptr<VulkanBackend> backend =
      make_backend(dir.path() / "cache", {.autotune = true, .profile_dispatches = profile},
                   matrices ? 0U : kTrialVkNoMatrix);
  if (!backend->capabilities().rife_fused) SKIP("appareil sans stockage 16 bits");
  const Shape input_shape{.dims = {1, 11, height, width}};
  Progress progress;
  const auto manifest = onnx::derive_rife_fused(onnx, dir.path(), height, width, output);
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
  auto* fused = dynamic_cast<RifeFusedEngine*>(loaded->get());
  REQUIRE(fused != nullptr);

  auto a = rgb_tensor(*backend, width, height, TensorType::F16);
  auto b = rgb_tensor(*backend, width, height, TensorType::F16);
  write_tensor(*backend, a->tensor(), rgb_bytes(synthetic_rgb(width, height, 1), TensorType::F16));
  write_tensor(*backend, b->tensor(), rgb_bytes(synthetic_rgb(width, height, 2), TensorType::F16));
  std::array<std::unique_ptr<TensorBuffer>, 2> inputs;
  for (auto& input : inputs) {
    auto made = backend->alloc_tensor(TensorType::F16, input_shape);
    REQUIRE(made);
    input = std::move(*made);
  }
  const bool motion = output == onnx::RifeFusedOutput::Motion;
  auto out = rgb_tensor(*backend, width, height, TensorType::F16, motion ? 4 : 3);
  auto mask = rgb_tensor(*backend, width, height, TensorType::F16, 1);
  std::vector<Tensor> outs{out->tensor()};
  if (motion) outs.push_back(mask->tensor());

  // Une image : nouvelle paire tous les trois appels (encodeur de B seul), sinon l'instant seul.
  const auto frame = [&](int i, bool encode) {
    const Tensor& input = inputs[static_cast<std::size_t>((i / 3) % 2)]->tensor();
    const float t = 0.25F * static_cast<float>(1 + i % 3);
    if (encode && i % 3 == 0) {
      REQUIRE(backend->kernels()->rife_input(a->tensor(), b->tensor(), t, input));
      if (i > 0) fused->next_pair_follows();
    } else {
      REQUIRE(backend->kernels()->rife_time(input, t));
      if (i > 0) fused->next_times_only();
    }
    const std::array ins{input};
    REQUIRE(backend->enqueue(*fused, ins, outs));
  };
  const auto timed = [&](bool encode) {
    // La lecture d'un tenseur attend tout ce que les files du backend ont reçu.
    const auto drain = [&] { (void)read_tensor(*backend, out->tensor(), 2); };
    for (int i = 0; i < 12; ++i) frame(i, encode);
    drain();
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kFrames; ++i) frame(i, encode);
    drain();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
           kFrames;
  };
  const double with_encoder = timed(true);
  const double without_encoder = timed(false);
  std::cout << std::format(
      "\n== {} fusionné {}×{}{}{}{} : {:.3f} ms par image (encodeur une fois sur trois), "
      "{:.3f} ms sans encodeur ==\n",
      name, width, height, motion ? ", mouvement" : "", matrices ? "" : ", sans matrices",
      profile ? ", profil des dispatchs" : "", with_encoder, without_encoder);
  loaded->reset();  // le profil des réseaux s'écrit au journal quand ils se déchargent
}

}  // namespace

TEST_CASE("RIFE fusionné : temps d'une image à 1920 × 1088", "[.rife_fused_banc]") {
  const std::string name = GENERATE(as<std::string>{}, "rife_v4.25", "rife_v4.22_lite");
  const bool matrices = GENERATE(true, false);
  const bool profile = GENERATE(false, true);
  const auto output = GENERATE(onnx::RifeFusedOutput::Image, onnx::RifeFusedOutput::Motion);
  if (!matrices && output == onnx::RifeFusedOutput::Motion) SKIP("mouvement : avec matrices seulement");
  bench(name, 1920, 1088, matrices, profile, output);
}

TEST_CASE("RIFE fusionné : temps d'une image hors des tailles des tables", "[.rife_fused_banc_tailles]") {
  const std::string name = GENERATE(as<std::string>{}, "rife_v4.25", "rife_v4.22_lite");
  const auto [width, height] = GENERATE(std::pair{1280, 768}, std::pair{3840, 2176});
  const bool profile = GENERATE(false, true);
  bench(name, width, height, true, profile);
}

}  // namespace kirari::gpu::vk::test
