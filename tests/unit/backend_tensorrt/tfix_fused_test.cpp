// TemporalFix Strong : le découpage TensorRT + CUDA contre le graphe ONNX
// entier en TensorRT, puis les mêmes fenêtres à des adresses rotatives, après
// un changement de voie et à contenu modifié à la même adresse. Interface
// publique uniquement, sans forcer la capture ou le rejeu.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "core/utf8_path.h"
#include "kernels/spec/tfix_fused.h"
#include "prepare/model_source.h"
#include "prepare/onnx_cache.h"
#include "prepare/onnx_frames.h"
#include "prepare/sha256.h"
#include "prepare/tfix_split.h"

namespace kirari::test {
namespace {
namespace fs = std::filesystem;
using Halves = std::vector<std::uint16_t>;
constexpr int kH = 48,
              kW = 64; // taille du réseau, pas celle de l'image en demi-taille
constexpr std::size_t kFrames = kernels::kTfixFrames;
constexpr std::size_t kPool = kFrames + 2;
constexpr std::uint16_t kPoison = 0xFFFFU;

std::size_t elements(const gpu::Tensor &t) {
  return static_cast<std::size_t>(gpu::dense_tensor_bytes(t.type, t.shape) /
                                  sizeof(std::uint16_t));
}

Halves read(const gpu::Tensor &t) {
  REQUIRE(t.type == gpu::TensorType::F16);
  Halves values(elements(t));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(values.data(),
                     reinterpret_cast<const void *>(t.handle + t.offset),
                     values.size() * sizeof(std::uint16_t),
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  return values;
}

void poison(const gpu::Tensor &t) {
  REQUIRE(t.type == gpu::TensorType::F16);
  REQUIRE(cudaMemset(reinterpret_cast<void *>(t.handle + t.offset), 0xFF,
                     elements(t) * sizeof(std::uint16_t)) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
}

void finite(std::span<const std::uint16_t> values) {
  CHECK(std::ranges::all_of(values,
                            [](auto v) { return (v & 0x7C00U) != 0x7C00U; }));
}

void finite_packed(const Halves &values, bool half) {
  const auto layout = kernels::tfix_packed(kH, kW, half);
  const auto check = [&](std::size_t offset, std::int64_t count) {
    const auto n = static_cast<std::size_t>(count);
    REQUIRE(offset + n <= values.size());
    finite(std::span(values).subspan(offset, n));
  };
  // Ne pas lire de valeur dans le padding entre les régions : il n'est pas
  // spécifié.
  if (half)
    check(layout.image,
          kernels::TfixDims{kernels::kTfixImage, kH, kW}.elements());
  check(layout.traits,
        kernels::TfixDims{kernels::kTfixTraits, kH, kW}.elements());
  for (int l = 0; l < kernels::kTfixLevels; ++l)
    check(layout.pyramid[static_cast<std::size_t>(l)],
          kernels::tfix_level(l, kH, kW).elements());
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
            (box ? 0.75F : 0.2F) + 0.035F * static_cast<float>(c) +
            0.002F * static_cast<float>(n);
      }
  return values;
}

std::unique_ptr<gpu::Engine> build(gpu::Backend &backend, const fs::path &model,
                                   const gpu::Shape &shape, bool whole) {
  const auto sha = prepare::sha256_file(model);
  REQUIRE(sha);
  auto min = shape;
  // Même profil que le lecteur pour le graphe entier : ne pas figer les grilles
  // dans l'ONNX.
  if (whole)
    min.dims[3] -= 8;
  gpu::Progress progress;
  auto artifact = backend.build(
      gpu::ModelSpec{.id = core::to_utf8(model.stem()),
                     .onnx_path = model,
                     .sha256 = *sha,
                     .tuned = !whole},
      gpu::ShapeSet{.min = min, .opt = shape, .max = shape}, progress);
  INFO((artifact ? "" : artifact.error().detail));
  REQUIRE(artifact);
  auto engine = backend.load(*artifact);
  INFO((engine ? "" : engine.error().detail));
  REQUIRE(engine);
  return std::move(*engine);
}

fs::path whole_graph(const fs::path &model, const fs::path &dir, bool half) {
  const auto bytes = prepare::read_onnx_bytes(model);
  REQUIRE(bytes);
  const auto graph =
      prepare::with_frame_inputs(*bytes, prepare::FrameSplit{.half = half});
  REQUIRE(graph);
  const auto sha = prepare::sha256_file(model);
  REQUIRE(sha);
  const auto path = dir / (std::string("tfix-whole-") +
                           (half ? "half-" : "full-") + *sha + ".onnx");
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  REQUIRE(out.good());
  out.write(reinterpret_cast<const char *>(graph->data()),
            static_cast<std::streamsize>(graph->size()));
  out.close();
  REQUIRE(out.good());
  return path;
}

void enqueue(gpu::Backend &backend, gpu::Engine &engine,
             std::span<const gpu::Tensor> inputs, const gpu::Tensor &output) {
  std::array outputs{output};
  const auto result = backend.enqueue(engine, inputs, outputs);
  INFO((result ? "" : result.error().detail));
  REQUIRE(result);
}

// PSNR par image, y compris le pixel de coin que la voie fusionnée ne reproduit
// pas exactement. La porte publiée (docs/temporalfix.md) est de 52 dB face au
// graphe entier.
void compare(const Halves &got, const Halves &want) {
  REQUIRE(got.size() == want.size());
  double square = 0.0, worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = static_cast<double>(kernels::ref::half_to_float(got[i])) -
                     static_cast<double>(kernels::ref::half_to_float(want[i]));
    square += d * d;
    worst = std::max(worst, std::abs(d));
  }
  const double score =
      10.0 * std::log10(static_cast<double>(got.size()) / square);
  INFO("PSNR contre le graphe entier : " << score << " dB, écart maximal "
                                         << worst);
  CHECK(score >= 52.0);
}

void run_windows(const fs::path &model, bool half) {
  Loaded loaded;
  INFO(loaded.refusal.detail);
  REQUIRE(loaded.backend != nullptr);
  auto &backend = *loaded.backend;
  backend.use_lane(gpu::Lane::Upscale);
  const int h = half ? 2 * kH : kH, w = half ? 2 * kW : kW;
  const gpu::Shape image_shape{.dims = {1, kernels::kTfixImage, h, w}};
  const gpu::Shape packed_shape{
      .dims = {1, kernels::tfix_packed_planes(kH, kW, half), h, w}};
  const auto dir = loaded.cache / "tfix-fused-models";
  fs::create_directories(dir);
  const auto alloc = [&](const gpu::Shape &shape) {
    auto buffer = backend.alloc_tensor(gpu::TensorType::F16, shape);
    REQUIRE(buffer);
    return std::move(*buffer);
  };
  std::array<std::unique_ptr<gpu::TensorBuffer>, kPool> images, packed;
  for (std::size_t i = 0; i < kPool; ++i) {
    images[i] = alloc(image_shape);
    packed[i] = alloc(packed_shape);
    upload(images[i]->tensor(), drawing(h, w, static_cast<int>(i)));
  }
  std::array outputs{alloc(image_shape), alloc(image_shape),
                     alloc(image_shape)};
  constexpr std::size_t kChanged = kernels::kTfixCenter;
  // Quatre témoins distincts : deux fenêtres chevauchantes avant et après la
  // modification du contenu d'une image (le centre de la première fenêtre), à
  // la même adresse.
  std::array<Halves, 4> references;
  {
    const auto whole =
        build(backend, whole_graph(model, dir, half), image_shape, true);
    REQUIRE(whole->input_names().size() == kFrames);
    REQUIRE(whole->output_names().size() == 1);
    for (std::size_t state = 0; state < references.size(); ++state) {
      if (state == 2U)
        upload(images[kChanged]->tensor(), drawing(h, w, 19));
      const auto first = (state % 2U) * 2U;
      std::array<gpu::Tensor, kFrames> inputs;
      // Le graphe entier peut énumérer les entrées dans un autre ordre : lier
      // par nom.
      for (std::size_t k = 0; k < kFrames; ++k) {
        const auto name =
            prepare::frame_input_name("input", static_cast<int>(k));
        const auto it = std::ranges::find(whole->input_names(), name);
        REQUIRE(it != whole->input_names().end());
        inputs[static_cast<std::size_t>(it - whole->input_names().begin())] =
            images[first + k]->tensor();
      }
      poison(outputs[0]->tensor());
      enqueue(backend, *whole, inputs, outputs[0]->tensor());
      references[state] = read(outputs[0]->tensor());
      finite(references[state]);
    }
  }
  REQUIRE_FALSE(references[0] == references[1]);
  REQUIRE_FALSE(references[0] == references[2]);
  upload(images[kChanged]->tensor(), drawing(h, w, static_cast<int>(kChanged)));

  const auto encoder_path = prepare::derive_tfix_fused(
      model, dir, prepare::TfixRole::Encoder, kH, kW, half);
  const auto window_path = prepare::derive_tfix_fused(
      model, dir, prepare::TfixRole::Window, kH, kW, half);
  REQUIRE(encoder_path);
  REQUIRE(window_path);
  const auto encoder = build(backend, *encoder_path, image_shape, false);
  const auto window = build(backend, *window_path, image_shape, false);
  REQUIRE(encoder->input_names().size() == 1);
  REQUIRE(encoder->output_names().size() == 1);
  REQUIRE(window->input_names().size() == 2 * kFrames);
  REQUIRE(window->output_names().size() == 1);
  for (std::size_t k = 0; k < kFrames; ++k) {
    REQUIRE(window->input_names()[k] ==
            prepare::frame_input_name("input", static_cast<int>(k)));
    REQUIRE(window->input_names()[kFrames + k] ==
            prepare::feature_input_name("features", static_cast<int>(k)));
  }

  std::array<Halves, kPool> source_snapshot, packed_snapshot;
  const auto encode_frame = [&](std::size_t i) {
    source_snapshot[i] = read(images[i]->tensor());
    poison(packed[i]->tensor());
    const std::array inputs{images[i]->tensor()};
    enqueue(backend, *encoder, inputs, packed[i]->tensor());
    packed_snapshot[i] = read(packed[i]->tensor());
    finite_packed(packed_snapshot[i], half);
    CHECK(read(images[i]->tensor()) == source_snapshot[i]);
  };
  for (std::size_t i = 0; i < kPool; ++i)
    encode_frame(i);

  // Répéter chaque état plusieurs fois avec des sorties rotatives et deux
  // voies. Le backend choisit lui-même le lancement direct, la capture ou le
  // rejeu ; les sorties sont observables.
  std::array<Halves, 4> seen;
  for (std::size_t pass = 0; pass < 18U; ++pass) {
    INFO("fenêtre " << pass);
    if (pass == 6U)
      backend.use_lane(gpu::Lane::Interpolate);
    if (pass == 12U) {
      backend.use_lane(gpu::Lane::Upscale);
      upload(images[kChanged]->tensor(), drawing(h, w, 19));
      encode_frame(kChanged);
    }
    const auto first = (pass % 2U) * 2U;
    const auto state = (pass >= 12U ? 2U : 0U) + pass % 2U;
    std::array<gpu::Tensor, 2 * kFrames> inputs;
    for (std::size_t k = 0; k < kFrames; ++k) {
      inputs[k] = images[first + k]->tensor();
      inputs[kFrames + k] = packed[first + k]->tensor();
    }
    const auto target = pass % outputs.size();
    for (const auto &out : outputs)
      poison(out->tensor());
    enqueue(backend, *window, inputs, outputs[target]->tensor());
    auto result = read(outputs[target]->tensor());
    finite(result);
    if (seen[state].empty()) {
      compare(result, references[state]);
      seen[state] = std::move(result);
    } else {
      CHECK(result == seen[state]);
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      if (i != target)
        CHECK(std::ranges::all_of(read(outputs[i]->tensor()),
                                  [](auto v) { return v == kPoison; }));
    }
    for (std::size_t i = 0; i < images.size(); ++i) {
      CHECK(read(images[i]->tensor()) == source_snapshot[i]);
      CHECK(read(packed[i]->tensor()) == packed_snapshot[i]);
    }
  }
  CHECK_FALSE(seen[0] == seen[1]);
  CHECK_FALSE(seen[0] == seen[2]);
}

} // namespace

TEST_CASE("TemporalFix Strong fusionné : graphe entier, fenêtres et adresses "
          "rotatives",
          "[.tfix_fused][backend_tensorrt][cuda]") {
  const auto model =
      fs::path(KIRARI_TFIX_MODEL_DIR) / "temporalfix_s3_v1_op18_fp16.onnx";
  if (!fs::is_regular_file(model))
    SKIP("modèle TemporalFix Strong absent : " << core::to_utf8(model));
  if (!has_cuda())
    SKIP("pas de GPU NVIDIA");
  for (const bool half : {true, false}) {
    INFO("demi-taille : " << half);
    run_windows(model, half);
  }
}

} // namespace kirari::test
