// Parité du même TemporalFix TensorRT : la table des adresses est réécrite avant chaque appel, y
// compris le rejeu. Deux fenêtres distinctes, des sorties rotatives, un changement de voie et le
// contenu de l'image changé à la même adresse. Les traits, Y2 et la confiance sont contrôlés aussi.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "core/utf8_path.h"
#include "gpu/cuda/backend/tfix_fused_engine.h"
#include "gpu/cuda_trials.h"
#include "prepare/sha256.h"
#include "prepare/tfix_split.h"

namespace kirari::test {
namespace {
namespace fs = std::filesystem;

std::size_t elements(const gpu::Shape& shape) {
  std::size_t n = 1;
  for (const auto dim : shape.dims) n *= static_cast<std::size_t>(dim);
  return n;
}

std::vector<std::uint16_t> read(const gpu::Tensor& t) {
  std::vector<std::uint16_t> values(elements(t.shape));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(values.data(), reinterpret_cast<const void*>(t.handle + t.offset), values.size() * 2U,
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  return values;
}

void poison(const gpu::Tensor& t) {
  REQUIRE(cudaMemset(reinterpret_cast<void*>(t.handle + t.offset), 0xFF, elements(t.shape) * 2U) ==
          cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
}

std::unique_ptr<gpu::Engine> fused(gpu::Backend& backend, const fs::path& model, prepare::TfixRole role,
                                   int h, int w, bool half, const gpu::Shape& input) {
  const auto dir = fs::temp_directory_path() / "kirari-tfix-fused-test";
  fs::create_directories(dir);
  const auto manifest = prepare::derive_tfix_fused(model, dir, role, h, w, half);
  REQUIRE(manifest);
  const auto sha = prepare::sha256_file(*manifest);
  REQUIRE(sha);
  gpu::Progress progress;
  auto artifact = backend.build(
      gpu::ModelSpec{.id = core::to_utf8(manifest->stem()), .onnx_path = *manifest, .sha256 = *sha},
      gpu::ShapeSet{.min = input, .opt = input, .max = input}, progress);
  REQUIRE(artifact);
  auto engine = backend.load(*artifact);
  REQUIRE(engine);
  return std::move(*engine);
}

std::vector<float> drawing(int h, int w, int frame) {
  std::vector<float> values(static_cast<std::size_t>(3 * h * w));
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const int u = x - frame * 2;
        const bool box = u > w / 4 && u < w / 2 && y > h / 3 && y < 3 * h / 4;
        const int n = (x * 17 + y * 11 + frame * 7 + c * 5) % 29;
        values[static_cast<std::size_t>((c * h + y) * w + x)] =
            (box ? 0.75F : 0.2F) + 0.035F * static_cast<float>(c) + 0.002F * static_cast<float>(n);
      }
  return values;
}

using Snapshots = std::vector<std::vector<std::uint16_t>>;

Snapshots run_windows(const fs::path& model, bool half, std::uint32_t trials) {
  Loaded loaded(false, trials);
  REQUIRE(loaded.backend != nullptr);
  auto& backend = *loaded.backend;
  backend.use_lane(gpu::Lane::Upscale);
  constexpr int h = 48, w = 64;
  const int wh = half ? 2 * h : h;
  const int ww = half ? 2 * w : w;
  const gpu::Shape image_shape{.dims = {1, kernels::kTfixImage, wh, ww}};
  const gpu::Shape packed_shape{.dims = {1, kernels::tfix_packed_planes(h, w, half), wh, ww}};
  const auto encode = fused(backend, model, prepare::TfixRole::Encoder, h, w, half, image_shape);
  const auto window = fused(backend, model, prepare::TfixRole::Window, h, w, half, image_shape);
  auto* e = static_cast<gpu::cuda::TfixEncoderEngine*>(encode.get());
  auto* f = static_cast<gpu::cuda::TfixWindowEngine*>(window.get());
  REQUIRE(e->trial_clean());
  REQUIRE(f->trial_clean());
  if ((trials & gpu::kTrialTfixNative) == 0) {
    REQUIRE_FALSE(e->native());
    REQUIRE_FALSE(f->native());
  }
  const auto alloc = [&](const gpu::Shape& shape) {
    auto buffer = backend.alloc_tensor(gpu::TensorType::F16, shape);
    REQUIRE(buffer);
    return std::move(*buffer);
  };
  constexpr int frames = kernels::kTfixFrames + 2;
  std::array<std::unique_ptr<gpu::TensorBuffer>, frames> images;
  std::array<std::unique_ptr<gpu::TensorBuffer>, frames> packed;
  std::array outputs{alloc(image_shape), alloc(image_shape), alloc(image_shape)};
  Snapshots results;
  const auto encode_frame = [&](std::size_t i, int content) {
    upload(images[i]->tensor(), drawing(wh, ww, content));
    poison(packed[i]->tensor());
    const std::array ins{images[i]->tensor()};
    std::array outs{packed[i]->tensor()};
    REQUIRE(backend.enqueue(*encode, ins, outs));
    auto snapshot = read(outs[0]);
    // Le tampon packed est potentiellement rembourré. Sa portion utile contient les traits
    // et la pyramide ; la comparaison bit à bit inclut les octets de padding initialisés.
    results.push_back(std::move(snapshot));
  };
  for (std::size_t i = 0; i < images.size(); ++i) {
    images[i] = alloc(image_shape);
    packed[i] = alloc(packed_shape);
    encode_frame(i, static_cast<int>(i));
  }
  const auto before = f->graph_counters();
  for (std::size_t pass = 0; pass < 15; ++pass) {
    INFO("fenêtre " << pass);
    if (pass == 5U) backend.use_lane(gpu::Lane::Interpolate);
    if (pass == 10U) {
      backend.use_lane(gpu::Lane::Upscale);
      encode_frame(0, 19);  // contenu neuf à la même adresse
    }
    const auto first = pass % 2U == 0U ? 0U : 2U;
    std::array<gpu::Tensor, 2 * kernels::kTfixFrames> ins;
    for (std::size_t k = 0; k < static_cast<std::size_t>(kernels::kTfixFrames); ++k) {
      ins[k] = images[first + k]->tensor();
      ins[k + static_cast<std::size_t>(kernels::kTfixFrames)] = packed[first + k]->tensor();
    }
    const auto target = pass % outputs.size();
    const auto guard = (target + 1U) % outputs.size();
    poison(outputs[target]->tensor());
    poison(outputs[guard]->tensor());
    std::array outs{outputs[target]->tensor()};
    REQUIRE(backend.enqueue(*window, ins, outs));
    auto image = read(outs[0]);
    CHECK(std::ranges::none_of(image, [](auto v) { return v == 0xFFFFU; }));
    const auto untouched = read(outputs[guard]->tensor());
    CHECK(std::ranges::all_of(untouched, [](auto v) { return v == 0xFFFFU; }));
    results.push_back(std::move(image));
    for (const auto& intermediate : f->diagnostic_intermediates()) results.push_back(read(intermediate));
  }
  const auto after = f->graph_counters();
  if ((trials & gpu::kTrialNoFusedGraphs) != 0) {
    CHECK(after.forced_direct > before.forced_direct);
    CHECK(after.replays == before.replays);
  } else {
    CHECK(after.replays > before.replays);
    CHECK(after.captures > before.captures);
    CHECK(after.preparation_failures == before.preparation_failures);
  }
  return results;
}

}  // namespace

TEST_CASE("TemporalFix : table mobile, traits, Y2 et tête exacts en direct et rejeu",
          "[.tfix_fused][backend_tensorrt][cuda]") {
  const auto model = fs::path(KIRARI_TFIX_MODEL_DIR) / "temporalfix_s3_v1_op18_fp16.onnx";
  if (!fs::is_regular_file(model)) SKIP("modèle TemporalFix Strong absent");
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  for (const bool half : {true, false}) {
    INFO("demi-taille : " << half);
    const auto direct = run_windows(model, half, gpu::kTrialNoFusedGraphs);
    CHECK(run_windows(model, half, 0U) == direct);
  }
}

TEST_CASE("TemporalFix : chargement des essais natifs et retour à la voie de lecture",
          "[.tfix_native_trials][backend_tensorrt][cuda]") {
  const auto model = fs::path(KIRARI_TFIX_MODEL_DIR) / "temporalfix_s3_v1_op18_fp16.onnx";
  if (!fs::is_regular_file(model)) SKIP("modèle TemporalFix Strong absent");
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  // La qualité et la marge de gain sont testées au chargement. Une route native peut être refusée.
  CHECK_FALSE(run_windows(model, true, gpu::kTrialTfixNative).empty());
}

}  // namespace kirari::test
