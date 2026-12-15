// Banc caché du TemporalFix fusionné à 1920 × 1080, comme la chaîne le mène (chain/run/upscale_temporal.cpp)
// : la fenêtre sur sept images encodées une fois, et l'encodeur d'une image, en demi-taille et en pleine
// taille ; le profil des dispatchs des réseaux au journal, à comparer au graphe CUDA nœud par nœud du banc
// croisé.
//   kirari_vk_backend_tests "[.tfix_fused_banc]"
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_rig.h"
#include "kernels/spec/tfix_fused.h"
#include "onnx/sha256.h"
#include "onnx/tfix_split.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;
constexpr int kHeight = 1080;
constexpr int kWidth = 1920;
constexpr int kPasses = 60;
constexpr auto kFrames = static_cast<std::size_t>(kernels::kTfixFrames);

std::unique_ptr<Engine> built(VulkanBackend& backend, const fs::path& manifest, const Shape& shape) {
  const auto sha = onnx::sha256_file(manifest);
  REQUIRE(sha);
  Progress progress;
  auto artifact = backend.build(ModelSpec{.id = manifest.stem().string(),
                                          .onnx_path = manifest,
                                          .sha256 = *sha,
                                          .precision = TensorType::F16},
                                ShapeSet{.min = shape, .opt = shape, .max = shape}, progress);
  if (!artifact) FAIL(artifact.error().detail);
  auto engine = backend.load(*artifact);
  if (!engine) FAIL(engine.error().detail);
  return std::move(*engine);
}

// Le temps moyen d'une passe, files vidées avant et après (la relecture d'un tenseur attend tout).
double timed(VulkanBackend& backend, Engine& engine, std::span<const Tensor> inputs,
             std::span<Tensor> outputs) {
  const auto pass = [&] { REQUIRE(backend.enqueue(engine, inputs, outputs)); };
  for (int i = 0; i < 12; ++i) pass();
  (void)read_tensor(backend, outputs[0], 2);
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < kPasses; ++i) pass();
  (void)read_tensor(backend, outputs[0], 2);
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
         kPasses;
}

}  // namespace

TEST_CASE("TemporalFix fusionné : temps de la fenêtre à 1920 × 1080", "[.tfix_fused_banc]") {
  const fs::path model = fs::path(KIRARI_TFIX_MODEL_DIR) / "temporalfix_s2_v1_op18_fp16.onnx";
  if (!fs::is_regular_file(model)) SKIP("modèle TemporalFix absent : " << model.string());
  const bool half = GENERATE(true, false);
  TempDir dir("kirari-tfix-fused-banc");
  // Comme la lecture : le choix des tables ou le choix déduit, sans mesure ; le journal du backend sur la
  // sortie, où le profil des dispatchs passe au déchargement des réseaux.
  auto created = VulkanBackend::create(
      BackendInit{.cache_dir = dir.path() / "cache",
                  .log = [](BackendLogLevel, std::string_view line) { std::cout << line << '\n'; }},
      {.autotune = true, .profile_dispatches = true});
  if (!created) SKIP("pas de Vulkan : " << created.error().detail);
  std::unique_ptr<VulkanBackend> backend = std::move(*created);
  const int net_height = half ? kHeight / 2 : kHeight;
  const int net_width = half ? kWidth / 2 : kWidth;
  const auto derive = [&](onnx::TfixRole role) {
    auto manifest = onnx::derive_tfix_fused(model, dir.path(), role, net_height, net_width, half);
    REQUIRE(manifest);
    return *manifest;
  };
  const Shape image{.dims = {1, kernels::kTfixImage, kHeight, kWidth}};
  auto encoder = built(*backend, derive(onnx::TfixRole::Encoder), image);
  auto window = built(*backend, derive(onnx::TfixRole::Window), image);
  const int packed_planes = kernels::tfix_packed_planes(net_height, net_width, half);
  std::vector<std::unique_ptr<TensorBuffer>> frames;
  std::vector<std::unique_ptr<TensorBuffer>> packed;
  std::array<Tensor, 2 * kFrames> inputs;
  for (std::size_t k = 0; k < kFrames; ++k) {
    frames.push_back(rgb_tensor(*backend, kWidth, kHeight, TensorType::F16));
    write_tensor(
        *backend, frames[k]->tensor(),
        rgb_bytes(synthetic_rgb(kWidth, kHeight, static_cast<std::uint32_t>(k + 1)), TensorType::F16));
    packed.push_back(rgb_tensor(*backend, kWidth, kHeight, TensorType::F16, packed_planes));
    inputs[k] = frames[k]->tensor();
    inputs[kFrames + k] = packed[k]->tensor();
    const std::array encode_in{frames[k]->tensor()};
    std::array encode_out{packed[k]->tensor()};
    REQUIRE(backend->enqueue(*encoder, encode_in, encode_out));
  }
  double encode = 0.0;
  {
    const std::array encode_in{frames[0]->tensor()};
    std::array encode_out{packed[0]->tensor()};
    encode = timed(*backend, *encoder, encode_in, encode_out);
  }
  auto out = rgb_tensor(*backend, kWidth, kHeight, TensorType::F16);
  std::array outputs{out->tensor()};
  const double full = timed(*backend, *window, inputs, outputs);
  std::cout << std::format("\n== TemporalFix fusionné {}×{}, {} : fenêtre {:.3f} ms, encodeur {:.3f} ms ==\n",
                           kWidth, kHeight, half ? "demi-taille" : "pleine taille", full, encode);
  window.reset();  // le profil des réseaux s'écrit au journal quand ils se déchargent
  encoder.reset();
}

}  // namespace kirari::gpu::vk::test
