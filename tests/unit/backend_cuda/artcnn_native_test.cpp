// ArtCNN natif (nets/artcnn) dans le backend CUDA : les deux ArtCNN livrés (tools/upscale/models), passés
// en copie « .artcnn » comme le lecteur les passe, se construisent sans trtexec, se chargent (l'essai contre
// le processeur compris) et rendent l'image de l'interpréteur de l'IR sur le graphe tel quel ; un fichier qui
// n'est pas ArtCNN est refusé à la construction. Sans GPU NVIDIA, SKIP.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "backend_fixture.h"
#include "lower/import.h"
#include "lower/interpreter.h"
#include "lower/shape.h"

namespace kirari::test {
namespace {

namespace fs = std::filesystem;

struct Scratch {
  Scratch() {
    std::random_device random;
    do {
      root = kirari::test::scratch_root() /
             ("kirari-artcnn-native-" + std::to_string(random()) + "-" + std::to_string(random()));
    } while (!fs::create_directory(root));
  }
  ~Scratch() {
    std::error_code ignored;
    fs::remove_all(root, ignored);
  }
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
  fs::path root;
};

gpu::ShapeSet fixed(int h, int w) {
  const gpu::Shape shape{.dims = {1, 3, h, w}};
  return {.min = shape, .opt = shape, .max = shape};
}

// Aplats, dégradé et traits, arrondis en FP16 comme l'entrée du réseau.
std::vector<float> drawing(int h, int w) {
  std::vector<float> rgb(static_cast<std::size_t>(3 * h * w));
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        float v = 0.2F + 0.15F * static_cast<float>(c);
        if (x > w / 3 && y > h / 4) v = 0.75F - 0.2F * static_cast<float>(c);
        v += 0.2F * static_cast<float>(y) / static_cast<float>(h);
        if ((x + 2 * y) % 23 < 2) v = 0.05F;
        rgb[static_cast<std::size_t>((c * h + y) * w + x)] =
            kernels::ref::round_to_half(std::clamp(v, 0.F, 1.F));
      }
  return rgb;
}

std::vector<float> reference(const fs::path& onnx, const std::vector<float>& rgb, int h, int w) {
  auto graph = lower::load_onnx_file(onnx);
  REQUIRE(graph);
  const std::vector<lower::InputShape> shapes{{.name = "input", .dims = {1, 3, h, w}}};
  REQUIRE(lower::infer_shapes(*graph, shapes));
  const lower::Value input{.type = lower::DataType::F16, .dims = {1, 3, h, w}, .f = rgb, .i = {}};
  auto ran = lower::run(*graph, std::vector<lower::NamedValue>{{.name = "input", .value = input}});
  REQUIRE(ran);
  return (*ran)[0].value.f;
}

}  // namespace

TEST_CASE("Backend CUDA : ArtCNN natif rend l'image du graphe livré, sans trtexec",
          "[backend_cuda][cuda][artcnn]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  const Scratch scratch;
  gpu::Progress progress;
  // 18 × 26 : moins qu'une découpe d'essai ; 72 × 120 : au-delà, et la largeur n'est pas un multiple de 32.
  for (const char* file : {"2x_ArtCNN_C4F32_rgb_fp16.onnx", "2x_ArtCNN_C4F16_rgb_fp16.onnx"}) {
    const fs::path onnx = fs::path(KIRARI_ARTCNN_MODEL_DIR) / file;
    const fs::path copy = scratch.root / fs::path(file).replace_extension(".artcnn");
    fs::copy_file(onnx, copy);
    for (const auto& [h, w] : {std::array{18, 26}, std::array{72, 120}}) {
      INFO(file << " à " << w << "x" << h);
      auto artifact =
          loaded.backend->build({.id = "artcnn", .onnx_path = copy, .sha256 = "0"}, fixed(h, w), progress);
      REQUIRE(artifact);
      auto engine = loaded.backend->load(*artifact);
      REQUIRE(engine);
      auto input = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
      auto output = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, 2 * h, 2 * w}});
      REQUIRE(input);
      REQUIRE(output);
      const std::vector<float> rgb = drawing(h, w);
      upload((*input)->tensor(), rgb);
      const std::array inputs{(*input)->tensor()};
      std::array outputs{(*output)->tensor()};
      REQUIRE(loaded.backend->enqueue(**engine, inputs, outputs));
      const std::vector<float> got = download((*output)->tensor());
      const std::vector<float> want = reference(onnx, rgb, h, w);
      REQUIRE(got.size() == want.size());
      double sum = 0.0;
      float worst = 0.F;
      for (std::size_t i = 0; i < got.size(); ++i) {
        const float d = std::abs(got[i] - want[i]);
        worst = std::max(worst, d);
        sum += static_cast<double>(d) * d;
      }
      const double psnr = 10.0 * std::log10(static_cast<double>(got.size()) / std::max(sum, 1e-20));
      WARN("écart maximal " << worst << ", PSNR " << psnr << " dB");
      CHECK(psnr > 50.0);
      CHECK(worst < 0.05F);
    }
  }
}

TEST_CASE("Backend CUDA : une copie « .artcnn » qui n'est pas ArtCNN est refusée à la construction",
          "[backend_cuda][cuda][artcnn]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  const Scratch scratch;
  gpu::Progress progress;
  const fs::path missing = scratch.root / "absent.artcnn";
  CHECK_FALSE(
      loaded.backend->build({.id = "a", .onnx_path = missing, .sha256 = "0"}, fixed(64, 64), progress));
  const fs::path other = scratch.root / "autre.artcnn";
  fs::copy_file(fs::path(KIRARI_ARTCNN_MODEL_DIR) / "ArtCNN-LICENSE.txt", other);
  const auto refused =
      loaded.backend->build({.id = "b", .onnx_path = other, .sha256 = "0"}, fixed(64, 64), progress);
  CHECK_FALSE(refused);
}

}  // namespace kirari::test
