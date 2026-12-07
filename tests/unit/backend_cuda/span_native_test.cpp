// Le SPAN FP16 natif (docs/moteurs.md) dans le backend CUDA, par son paquet « .span8 » : refus nommés d'un
// paquet inutilisable (sans passer par les noyaux), même image rejouée par graphe qu'en lancement direct, et
// tuiles qui bougent reprises avec un nouveau fond.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "../../support/span_fp8_synthetic.h"
#include "backend_fixture.h"
#include "gpu/span_fp8/package.h"

namespace kirari::test {
namespace {

namespace fs = std::filesystem;

struct Scratch {
  Scratch() {
    const auto parent = kirari::test::scratch_root();
    std::random_device random;
    do {
      root =
          parent / ("kirari-span-fp8-backend-" + std::to_string(random()) + "-" + std::to_string(random()));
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

void write_bytes(const fs::path& path, const std::vector<std::byte>& bytes) {
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

gpu::ModelSpec spec_of(const fs::path& path) {
  return gpu::ModelSpec{.id = path.stem().string(), .onnx_path = path, .sha256 = "0"};
}

gpu::ShapeSet fixed(int h, int w) {
  const gpu::Shape shape{.dims = {1, 3, h, w}};
  return {.min = shape, .opt = shape, .max = shape};
}

// Une image qui ressemble à du dessin : aplats, aplat dégradé, traits nets et un peu de grain.
std::vector<float> drawing(int h, int w) {
  std::vector<float> plane(static_cast<std::size_t>(3 * h * w));
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        float v = 0.25F + 0.1F * static_cast<float>(c);
        if (x > w / 3 && x < 2 * w / 3 && y > h / 4) v = 0.7F - 0.1F * static_cast<float>(c);
        if (y > h / 2) v += 0.25F * static_cast<float>(x) / static_cast<float>(w);  // dégradé
        if ((x + 2 * y) % 97 < 2) v = 0.05F;                                        // traits
        v += 0.004F * static_cast<float>((x * 7 + y * 13 + c * 5) % 5);             // grain
        plane[static_cast<std::size_t>((c * h + y) * w + x)] = std::clamp(v, 0.F, 1.F);
      }
    }
  }
  return plane;
}

}  // namespace

TEST_CASE("Backend CUDA : un paquet SPAN inutilisable est refusé par son nom, sans noyau lancé",
          "[backend_cuda][cuda][span_native]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  const Scratch scratch;
  gpu::Progress progress;

  auto package = gpu::span_fp8::testing::synthetic();
  package.fp16 = true;
  const fs::path good = scratch.root / "modele-fp16-0123456789abcdef.span8";
  write_bytes(good, gpu::span_fp8::serialize(package));
  const bool supported = loaded.backend->capabilities().span_fp16_cutlass;

  // Un fichier absent, tronqué ou abîmé : jamais une construction réussie.
  CHECK_FALSE(loaded.backend->build(spec_of(scratch.root / "absent-fp16-0123456789abcdef.span8"),
                                    fixed(1088, 1920), progress));
  std::vector<std::byte> bytes = gpu::span_fp8::serialize(package);
  bytes.resize(bytes.size() / 2);
  const fs::path truncated = scratch.root / "tronque-fp16-0123456789abcdef.span8";
  write_bytes(truncated, bytes);
  CHECK_FALSE(loaded.backend->build(spec_of(truncated), fixed(1088, 1920), progress));

  // Une taille que les noyaux ne prennent pas (541x960 : hauteur impaire, le dégroupage 2x2 l'exige paire ;
  // depuis l'étape 3.1 toute taille paire passe, 540x960 comprise) ; une forme libre.
  const auto odd = loaded.backend->build(spec_of(good), fixed(541, 960), progress);
  REQUIRE_FALSE(odd);
  CHECK(odd.error().code == RefusalCode::FormatUnsupported);
  const gpu::Shape low{.dims = {1, 3, 544, 960}}, high{.dims = {1, 3, 1088, 1920}};
  CHECK_FALSE(loaded.backend->build(spec_of(good), {.min = low, .opt = low, .max = high}, progress));

  // Un ancien paquet FP8 (sans le drapeau fp16) : refusé, plus aucun noyau ne le calcule.
  const fs::path fp8 = scratch.root / "ancien-fp8c-0123456789abcdef.span8";
  write_bytes(fp8, gpu::span_fp8::serialize(gpu::span_fp8::testing::synthetic()));
  const auto old = loaded.backend->build(spec_of(fp8), fixed(1088, 1920), progress);
  REQUIRE_FALSE(old);
  CHECK(old.error().code == RefusalCode::FormatUnsupported);

  // Une taille prise : construit si le GPU prend le SPAN FP16 natif, refus nommé sinon.
  const auto built = loaded.backend->build(spec_of(good), fixed(1088, 1920), progress);
  CHECK(built.has_value() == supported);
  if (!built) {
    CHECK(built.error().code == RefusalCode::FormatUnsupported);
    CHECK_FALSE(built.error().detail.empty());
  }
}

TEST_CASE("Backend CUDA : le SPAN natif rejoué par graphe rend la même image que le lancement direct",
          "[backend_cuda][cuda][span_native]") {
  // Étape 3.3 : premier lancement direct, deuxième capturé puis rejoué, troisième rejoué ; octet pour octet.
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  if (!loaded.backend->capabilities().span_fp16_cutlass) SKIP("appareil sans SPAN FP16 natif");
  Scratch scratch;
  const fs::path package = scratch.root / "synthetique.span8";
  auto weights = gpu::span_fp8::testing::synthetic();
  weights.fp16 = true;
  write_bytes(package, gpu::span_fp8::serialize(weights));
  constexpr int h = 96, w = 160;
  gpu::Progress progress;
  auto artifact = loaded.backend->build(spec_of(package), fixed(h, w), progress);
  REQUIRE(artifact);
  auto span = loaded.backend->load(*artifact);
  REQUIRE(span);
  auto input = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  REQUIRE(input);
  upload((*input)->tensor(), drawing(h, w));
  const std::array inputs{(*input)->tensor()};
  std::vector<std::vector<float>> outputs;
  for (int pass = 0; pass < 3; ++pass) {
    auto out = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, 2 * h, 2 * w}});
    REQUIRE(out);
    std::array targets{(*out)->tensor()};
    REQUIRE(loaded.backend->enqueue(**span, inputs, targets));
    outputs.push_back(download((*out)->tensor()));
  }
  REQUIRE(outputs[0].size() == outputs[1].size());
  CHECK(std::memcmp(outputs[0].data(), outputs[1].data(), outputs[0].size() * sizeof(float)) == 0);
  CHECK(std::memcmp(outputs[0].data(), outputs[2].data(), outputs[0].size() * sizeof(float)) == 0);
}

TEST_CASE("Backend CUDA : le SPAN reprend un même masque avec un nouveau fond",
          "[backend_cuda][cuda][span_native]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  if (!loaded.backend->capabilities().span_fp16_cutlass) SKIP("appareil sans SPAN FP16 natif");
  const Scratch scratch;
  const fs::path model = scratch.root / "tuiles.span8";
  auto package = gpu::span_fp8::testing::synthetic(0.F, 2);
  package.fp16 = true;
  std::ranges::fill(package.pixel.bias, 0.125F);
  write_bytes(model, gpu::span_fp8::serialize(package));
  constexpr int h = 32, w = 128;
  constexpr std::size_t count = 3U * 2 * h * 2 * w;
  gpu::Progress progress;
  auto artifact = loaded.backend->build(spec_of(model), fixed(h, w), progress);
  REQUIRE(artifact);
  auto span = loaded.backend->load(*artifact);
  REQUIRE(span);
  const auto grid = (*span)->span_tile_grid();
  REQUIRE(grid.count() > 1);
  auto input = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  auto output = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, 2 * h, 2 * w}});
  auto previous = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, 2 * h, 2 * w}});
  REQUIRE(input);
  REQUIRE(output);
  REQUIRE(previous);
  upload((*input)->tensor(), drawing(h, w));
  const std::array inputs{(*input)->tensor()};
  std::array outputs{(*output)->tensor()};
  for (int pass = 0; pass < 4; ++pass) {
    const int selected = pass == 2 ? grid.count() - 1 : 0;
    const float background = 0.25F + 0.125F * static_cast<float>(pass);
    std::vector<std::uint8_t> core(static_cast<std::size_t>(grid.count()));
    core[static_cast<std::size_t>(selected)] = 1;
    upload((*previous)->tensor(), std::vector<float>(count, background));
    REQUIRE((*span)->next_span_tiles(core, 0, 0, &(*previous)->tensor()));
    REQUIRE(loaded.backend->enqueue(**span, inputs, outputs));
    const auto got = download((*output)->tensor());
    REQUIRE(got.size() == count);
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const int col = static_cast<int>(i % (2 * w)) / (grid.tile_w * grid.scale);
      const int row = static_cast<int>((i / (2 * w)) % (2 * h)) / (grid.tile_h * grid.scale);
      wrong += got[i] != (row * grid.cols + col == selected ? 0.125F : background);
    }
    CHECK(wrong == 0);
  }
}

}  // namespace kirari::test
