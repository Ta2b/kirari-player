// TemporalFix fusionné de bout en bout sur le backend Vulkan, en test caché (un vrai modèle lu en place) :
// les manifestes dérivés (prepare/tfix_split.h, encodeur et fenêtre) construits et chargés, contre le graphe
// entier (sept images, prepare/onnx_frames.h) sur le même backend, à demi-taille et à pleine taille, sur une
// fenêtre d'images synthétiques qui bougent. La porte publiée (docs/temporalfix.md) : 52 dB contre le graphe
// entier.
//   kirari_vk_backend_tests "[.tfix_fused]"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "kernels/ref/half.h"
#include "kernels/spec/tfix_fused.h"
#include "prepare/model_source.h"
#include "prepare/onnx_frames.h"
#include "prepare/sha256.h"
#include "prepare/tfix_split.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;

constexpr int kH = 48;  // le réseau
constexpr int kW = 64;
constexpr std::size_t kFrames = kernels::kTfixFrames;

// Un dessin qui avance de deux pixels par image, avec un grain qui change d'une image à l'autre.
std::vector<std::byte> drawing(int h, int w, int frame) {
  std::vector<std::byte> bytes(static_cast<std::size_t>(3 * h * w) * 2);
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const int u = x - frame * 2;
        const bool box = u > w / 4 && u < w / 2 && y > h / 3 && y < 3 * h / 4;
        const int n = (x * 17 + y * 11 + frame * 7 + c * 5) % 29;
        const float v =
            (box ? 0.75F : 0.2F) + 0.035F * static_cast<float>(c) + 0.002F * static_cast<float>(n);
        const std::uint16_t half = kernels::ref::float_to_half(v);
        std::memcpy(bytes.data() + static_cast<std::size_t>(((c * h + y) * w + x) * 2), &half, 2);
      }
  return bytes;
}

std::unique_ptr<Engine> built(VulkanBackend& backend, const fs::path& model, const Shape& shape) {
  const auto sha = prepare::sha256_file(model);
  REQUIRE(sha);
  Progress progress;
  auto artifact = backend.build(
      ModelSpec{
          .id = model.stem().string(), .onnx_path = model, .sha256 = *sha, .precision = TensorType::F16},
      ShapeSet{.min = shape, .opt = shape, .max = shape}, progress);
  INFO((artifact ? "" : artifact.error().detail));
  REQUIRE(artifact);
  auto engine = backend.load(*artifact);
  INFO((engine ? "" : engine.error().detail));
  REQUIRE(engine);
  return std::move(*engine);
}

fs::path whole_graph(const fs::path& model, const fs::path& dir, bool half) {
  const auto bytes = prepare::read_onnx_bytes(model);
  REQUIRE(bytes);
  const auto graph = prepare::with_frame_inputs(*bytes, prepare::FrameSplit{.half = half});
  REQUIRE(graph);
  const auto path = dir / (std::string("tfix-whole-") + (half ? "half" : "full") + ".onnx");
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(graph->data()), static_cast<std::streamsize>(graph->size()));
  out.close();
  REQUIRE(out.good());
  return path;
}

double psnr(const std::vector<std::byte>& got, const std::vector<std::byte>& want) {
  REQUIRE(got.size() == want.size());
  double square = 0.0;
  const std::size_t n = got.size() / 2;
  for (std::size_t i = 0; i < n; ++i) {
    std::uint16_t a = 0;
    std::uint16_t b = 0;
    std::memcpy(&a, got.data() + 2 * i, 2);
    std::memcpy(&b, want.data() + 2 * i, 2);
    const double d = static_cast<double>(kernels::ref::half_to_float(a)) - kernels::ref::half_to_float(b);
    square += d * d;
  }
  return square == 0.0 ? 200.0 : 10.0 * std::log10(static_cast<double>(n) / square);
}

void run(const fs::path& model, bool half) {
  TempDir dir("kirari-tfix-fused");
  auto backend = make_backend(dir.path() / "cache");
  const int h = half ? 2 * kH : kH;
  const int w = half ? 2 * kW : kW;
  const Shape image_shape{.dims = {1, kernels::kTfixImage, h, w}};
  const Shape packed_shape{.dims = {1, kernels::tfix_packed_planes(kH, kW, half), h, w}};
  const std::size_t image_bytes = static_cast<std::size_t>(3 * h * w) * 2;
  std::array<std::unique_ptr<TensorBuffer>, kFrames> images;
  std::array<std::unique_ptr<TensorBuffer>, kFrames> packed;
  for (std::size_t i = 0; i < kFrames; ++i) {
    auto image = backend->alloc_tensor(TensorType::F16, image_shape);
    auto features = backend->alloc_tensor(TensorType::F16, packed_shape);
    REQUIRE(image);
    REQUIRE(features);
    images[i] = std::move(*image);
    packed[i] = std::move(*features);
    write_tensor(*backend, images[i]->tensor(), drawing(h, w, static_cast<int>(i)));
  }
  auto want_out = backend->alloc_tensor(TensorType::F16, image_shape);
  auto got_out = backend->alloc_tensor(TensorType::F16, image_shape);
  REQUIRE(want_out);
  REQUIRE(got_out);

  // Le graphe entier : ses sept entrées liées par nom (input_0 à input_6).
  const auto whole = built(*backend, whole_graph(model, dir.path(), half), image_shape);
  REQUIRE(whole->input_names().size() == kFrames);
  std::array<Tensor, kFrames> whole_in;
  for (std::size_t i = 0; i < kFrames; ++i) {
    const std::string& name = whole->input_names()[i];
    const std::size_t r = static_cast<std::size_t>(name.back() - '0');
    REQUIRE(r < kFrames);
    whole_in[i] = images[r]->tensor();
  }
  std::array whole_out{(*want_out)->tensor()};
  REQUIRE(backend->enqueue(*whole, whole_in, whole_out));

  const fs::path derived = dir.path() / "derived";
  fs::create_directories(derived);
  const auto manifest = [&](prepare::TfixRole role) {
    auto path = prepare::derive_tfix_fused(model, derived, role, kH, kW, half);
    INFO((path ? "" : path.error().detail));
    REQUIRE(path);
    return *path;
  };
  const auto encoder = built(*backend, manifest(prepare::TfixRole::Encoder), image_shape);
  const auto window = built(*backend, manifest(prepare::TfixRole::Window), image_shape);
  for (std::size_t i = 0; i < kFrames; ++i) {
    const std::array in{images[i]->tensor()};
    std::array out{packed[i]->tensor()};
    REQUIRE(backend->enqueue(*encoder, in, out));
  }
  std::vector<Tensor> window_in;
  for (std::size_t i = 0; i < kFrames; ++i) window_in.push_back(images[i]->tensor());
  for (std::size_t i = 0; i < kFrames; ++i) window_in.push_back(packed[i]->tensor());
  std::array window_out{(*got_out)->tensor()};
  REQUIRE(backend->enqueue(*window, window_in, window_out));

  const double score = psnr(read_tensor(*backend, (*got_out)->tensor(), image_bytes),
                            read_tensor(*backend, (*want_out)->tensor(), image_bytes));
  WARN((half ? "demi-taille" : "taille pleine") << " : PSNR " << score << " dB contre le graphe entier");
  CHECK(score >= 52.0);
}

}  // namespace

TEST_CASE("TemporalFix fusionné Vulkan : contre le graphe entier", "[vk_backend][.tfix_fused]") {
  const fs::path model = fs::path(KIRARI_TFIX_MODEL_DIR) / "temporalfix_s2_v1_op18_fp16.onnx";
  if (!fs::is_regular_file(model)) SKIP("modèle TemporalFix absent : " << model.string());
  for (const bool half : {true, false}) {
    INFO("demi-taille : " << half);
    run(model, half);
  }
}

}  // namespace kirari::gpu::vk::test
