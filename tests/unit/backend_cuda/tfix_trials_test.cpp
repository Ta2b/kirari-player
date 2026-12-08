// Les essais des noyaux de TemporalFix natif (docs/moteurs.md) contre le chemin par défaut, au bit près, sur
// des poids et des tampons tirés au sort (sans modèle) : --tfix-tile48 sur le bloc 2, --tfix-conf-fused de la
// colle fondue du niveau 2 jusqu'au mélange, et la garde des confiances non finies du mélange. Le test caché
// [.tfix_fused] refait la comparaison des essais sur la fenêtre entière d'un vrai TemporalFix.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "core/utf8_path.h"
#include "gpu/nvidia/nets/tfix/tfix_fused_kernels.h"
#include "gpu/nvidia/nets/tfix/tfix_native_net.h"
#include "kernels/ref/half.h"
#include "kernels/spec/tfix_fused.h"
#include "onnx/sha256.h"
#include "onnx/tfix_split.h"

namespace kirari::test {
namespace {

namespace fs = std::filesystem;
using gpu::cuda::ConvSums;
using gpu::cuda::RifeNativeConv;
using gpu::cuda::RifeNativePiece;
using gpu::cuda::TfixNativeNet;
using gpu::cuda::TfixNativeTrials;
using Halves = std::vector<std::uint16_t>;

// --- Tampons et tirages ---

class Device {
 public:
  explicit Device(std::size_t bytes) : bytes_(bytes) { REQUIRE(cudaMalloc(&ptr_, bytes) == cudaSuccess); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { static_cast<void>(cudaFree(ptr_)); }
  void* get() const { return ptr_; }
  std::byte* at(std::size_t elements) const { return static_cast<std::byte*>(ptr_) + elements * 2U; }
  void put(const Halves& values, std::size_t elements = 0) const {
    REQUIRE((elements + values.size()) * 2U <= bytes_);
    REQUIRE(cudaMemcpy(at(elements), values.data(), values.size() * 2U, cudaMemcpyHostToDevice) ==
            cudaSuccess);
  }
  Halves take(std::size_t elements, std::size_t count) const {
    Halves values(count);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    REQUIRE(cudaMemcpy(values.data(), at(elements), count * 2U, cudaMemcpyDeviceToHost) == cudaSuccess);
    return values;
  }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

Halves random_halves(std::size_t count, std::mt19937& rng, float low, float high) {
  std::uniform_real_distribution<float> pick(low, high);
  Halves values(count);
  for (auto& v : values) v = kernels::ref::float_to_half(pick(rng));
  return values;
}

bool finite(std::span<const std::uint16_t> values) {
  return std::ranges::all_of(values, [](auto v) { return (v & 0x7C00U) != 0x7C00U; });
}

// Une convolution 3 × 3 tirée au sort, d'écart type 1 / √(9 · cin) : les activations gardent leur échelle.
RifeNativeConv conv(int cin, int cout, int stride, bool activation, bool residual, std::mt19937& rng) {
  std::normal_distribution<float> weight(0.F, 1.F / std::sqrt(9.F * static_cast<float>(cin)));
  std::uniform_real_distribution<float> small(-0.1F, 0.1F);
  RifeNativeConv c{.cin = cin, .cout = cout, .stride = stride};
  c.weights.resize(static_cast<std::size_t>(cout) * 9 * static_cast<std::size_t>(cin));
  for (auto& w : c.weights) w = weight(rng);
  c.bias.resize(static_cast<std::size_t>(cout));
  for (auto& b : c.bias) b = small(rng);
  if (activation) c.slope.assign(static_cast<std::size_t>(cout), 0.2F);
  if (residual) c.scale.assign(static_cast<std::size_t>(cout), 0.5F);
  return c;
}

// La forme des blocs de TemporalFix (kernels/spec/tfix_fused.h) : deux convolutions de pas 2, quatre
// résiduelles, la sortie de 11 canaux ; c = 96, 64, 48. Puis la tête 25 → 32 → 32 → 1. L'encodeur reste vide
// : le réseau est celui d'une fenêtre.
std::vector<RifeNativePiece> window_pieces(std::mt19937& rng) {
  std::vector<RifeNativePiece> pieces(2 + kernels::kTfixLevels);
  constexpr std::array<int, kernels::kTfixLevels> kWidth{96, 64, 48};
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    const int c = kWidth[static_cast<std::size_t>(b)];
    RifeNativePiece& piece = pieces[static_cast<std::size_t>(b) + 1];
    piece.push_back(conv(b == 0 ? kernels::kTfixX0 : kernels::kTfixX, c / 2, 2, true, false, rng));
    piece.push_back(conv(c / 2, c, 2, true, false, rng));
    for (int r = 0; r < 4; ++r) piece.push_back(conv(c, c, 1, true, true, rng));
    piece.push_back(conv(c, kernels::kTfixY, 1, false, false, rng));
  }
  pieces.back() = {conv(kernels::kTfixConf, 32, 1, true, false, rng), conv(32, 32, 1, true, false, rng),
                   conv(32, 1, 1, false, false, rng)};
  return pieces;
}

std::unique_ptr<TfixNativeNet> make_net(const std::vector<RifeNativePiece>& pieces, int h, int w,
                                        TfixNativeTrials trials) {
  std::string error;
  auto net = TfixNativeNet::create(pieces, h, w, ConvSums::kF16, error, trials);
  INFO(error);
  REQUIRE(net != nullptr);
  return net;
}

// --- Une fenêtre tirée au sort ---

// Les sept images et leurs tampons gardés, communs à toutes les zones ; une zone par chemin, remplie du même
// tirage, avec sa table et sa sortie.
struct Window {
  int h, w;
  kernels::TfixLayout layout;
  std::vector<std::unique_ptr<Device>> images, packed;
  std::array<std::unique_ptr<Device>, 2> zones, outs;

  Window(int height, int width, std::mt19937& rng)
      : h(height), w(width), layout(kernels::tfix_layout(height, width, false, true)) {
    const auto plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
    const std::size_t packed_elements = kernels::tfix_packed(h, w, false).elements;
    for (int r = 0; r < kernels::kTfixFrames; ++r) {
      images.push_back(std::make_unique<Device>(kernels::kTfixImage * plane * 2U));
      images.back()->put(random_halves(kernels::kTfixImage * plane, rng, 0.F, 1.F));
      packed.push_back(std::make_unique<Device>(packed_elements * 2U));
      packed.back()->put(random_halves(packed_elements, rng, 0.F, 1.F));
    }
    // Les flots tirés jusqu'à ±3 points : des appuis déplacés, quelques-uns hors de l'image.
    const Halves fill = random_halves(layout.elements, rng, -3.F, 3.F);
    for (std::size_t z = 0; z < zones.size(); ++z) {
      zones[z] = std::make_unique<Device>(layout.bytes());
      zones[z]->put(fill);
      outs[z] = std::make_unique<Device>(kernels::kTfixImage * plane * 2U);
      gpu::cuda::TfixTable table;
      for (int r = 0; r < kernels::kTfixFrames; ++r) {
        table.rgb[r] = images[static_cast<std::size_t>(r)]->get();
        table.packed[r] = packed[static_cast<std::size_t>(r)]->get();
      }
      table.out = outs[z]->get();
      REQUIRE(cudaMemcpy(zones[z]->at(layout.table), &table, sizeof(table), cudaMemcpyHostToDevice) ==
              cudaSuccess);
    }
  }
  gpu::cuda::TfixShape shape(std::size_t z) const {
    return gpu::cuda::tfix_shape(h, w, false, zones[z]->get(), true);
  }
  std::size_t level2_points() const {
    return static_cast<std::size_t>(kernels::tfix_level(2, h, w).plane()) * kernels::kTfixSupports;
  }
};

}  // namespace

// --- --tfix-tile48 ---

TEST_CASE("TemporalFix natif, --tfix-tile48 : les blocs 0 et 2 au bit près",
          "[backend_cuda][cuda][parite][tfix_trials]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  std::mt19937 rng(48);
  const auto pieces = window_pieces(rng);
  constexpr int kH = 1080, kW = 1920;  // la pleine taille de Tatoub : 135 × 240 aux couches de 48 sorties
  const auto plain = make_net(pieces, kH, kW, {});
  const auto wide = make_net(pieces, kH, kW, {.tile48 = true});
  CHECK(plain->tile48_layers() == 0);
  // Bloc 0 : sa conv. de pas 2 vers 48 canaux (la moitié de 96) ; bloc 2 : la conv. de pas 2 vers 48 et les
  // quatre résiduelles. Les couches de 96 gardent la tuile de 32, qui les divise.
  CHECK(wide->tile48_layers() == 6);

  const Device work(static_cast<std::size_t>(std::max(plain->workspace_bytes(), wide->workspace_bytes())));
  for (const int block : {0, 2}) {
    INFO("bloc " << block);
    const kernels::TfixDims x = kernels::tfix_block_x(block, kH, kW);
    const kernels::TfixDims y = kernels::tfix_block_y(block, kH, kW);
    const auto in_ld = static_cast<std::size_t>(kernels::tfix_in_ld(x.channels, true));
    const auto out_ld = static_cast<std::size_t>(kernels::tfix_out_ld(y.channels, true));
    const std::size_t points = static_cast<std::size_t>(x.plane()) * kernels::kTfixSupports;
    Halves input = random_halves(points * in_ld, rng, -1.F, 1.F);
    for (std::size_t p = 0; p < points; ++p)
      for (std::size_t c = static_cast<std::size_t>(x.channels); c < in_ld; ++c) input[p * in_ld + c] = 0;
    const Device in(input.size() * 2U);
    in.put(input);
    const std::size_t y_count = static_cast<std::size_t>(y.plane()) * kernels::kTfixSupports * out_ld;
    const Device out_plain(y_count * 2U), out_wide(y_count * 2U);
    REQUIRE(plain->window(nullptr, block, in.get(), out_plain.get(), work.get()) == cudaSuccess);
    const Halves want = out_plain.take(0, y_count);
    REQUIRE(wide->window(nullptr, block, in.get(), out_wide.get(), work.get()) == cudaSuccess);
    const Halves got = out_wide.take(0, y_count);
    CHECK(finite(want));
    CHECK(std::ranges::any_of(want, [](auto v) { return (v & 0x7FFFU) != 0; }));
    CHECK(got == want);
  }
}

// --- --tfix-conf-fused ---

TEST_CASE("TemporalFix natif, --tfix-conf-fused : colle du niveau 2, tête et mélange au bit près",
          "[backend_cuda][cuda][parite][tfix_trials]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  std::mt19937 rng(24);
  const auto pieces = window_pieces(rng);
  // Des niveaux impairs (135 × 240, 68 × 120, 34 × 60) : les bords des tuiles comptent.
  constexpr int kH = 270, kW = 480;
  const auto plain = make_net(pieces, kH, kW, {});
  const auto fused = make_net(pieces, kH, kW, {.conf_fused = true});
  REQUIRE(plain->glues(2));
  REQUIRE(fused->glues(2));
  CHECK(plain->head_in_ld() == 32);
  REQUIRE(fused->head_in_ld() == 24);
  Window win(kH, kW, rng);
  const Device work(static_cast<std::size_t>(std::max(plain->workspace_bytes(), fused->workspace_bytes())));
  std::array<gpu::cuda::TfixShape, 2> shapes{win.shape(0), win.shape(1)};
  shapes[1].flow_compact = true;
  shapes[1].conf_ld = fused->head_in_ld();
  const std::array<const TfixNativeNet*, 2> nets{plain.get(), fused.get()};
  for (std::size_t z = 0; z < 2; ++z) {
    const auto& s = shapes[z];
    REQUIRE(nets[z]->window_glued(nullptr, 2, s, win.zones[z]->at(win.layout.y[2]), work.get()) ==
            cudaSuccess);
    REQUIRE(gpu::cuda::launch_tfix_conf(s, nullptr) == cudaSuccess);
    REQUIRE(nets[z]->window(nullptr, kernels::kTfixLevels, win.zones[z]->at(win.layout.conf_in),
                            win.zones[z]->at(win.layout.conf_out), work.get()) == cudaSuccess);
    REQUIRE(gpu::cuda::launch_tfix_blend(s, nullptr) == cudaSuccess);
  }
  const std::size_t points = win.level2_points();
  const auto pick = [&](std::size_t z, std::size_t offset, std::size_t ld, std::size_t first,
                        std::size_t count) {
    const Halves all = win.zones[z]->take(offset, points * ld);
    Halves kept;
    for (std::size_t p = 0; p < points; ++p)
      for (std::size_t c = first; c < first + count; ++c) kept.push_back(all[p * ld + c]);
    return kept;
  };
  // Le flot : canaux 24 et 25 de X2, ou à part.
  CHECK(pick(1, win.layout.x[2], 2, 0, 2) == pick(0, win.layout.x[2], 32, 24, 2));
  const kernels::TfixDims y2 = kernels::tfix_block_y(2, kH, kW);
  const std::size_t y_count = static_cast<std::size_t>(y2.plane()) * kernels::kTfixSupports * 16U;
  CHECK(win.zones[1]->take(win.layout.y[2], y_count) == win.zones[0]->take(win.layout.y[2], y_count));
  // L'entrée de la tête : ses 24 premiers canaux ; le 25e, le temps, que la tête refait.
  const Halves want = pick(0, win.layout.conf_in, 32, 0, 24);
  CHECK(finite(want));
  CHECK(pick(1, win.layout.conf_in, 24, 0, 24) == want);
  const Halves times = pick(0, win.layout.conf_in, 32, 24, 1);
  const std::size_t plane = points / kernels::kTfixSupports;
  for (std::size_t p = 0; p < points; p += 997)
    CHECK(times[p] == kernels::ref::float_to_half(kernels::kTfixTime[p / plane]));
  CHECK(win.zones[1]->take(win.layout.mask_half, points) == win.zones[0]->take(win.layout.mask_half, points));
  CHECK(pick(1, win.layout.conf_out, 8, 0, 8) == pick(0, win.layout.conf_out, 8, 0, 8));
  const std::size_t out_count = static_cast<std::size_t>(kernels::kTfixImage) * kH * kW;
  const Halves out = win.outs[0]->take(0, out_count);
  CHECK(finite(out));
  CHECK(win.outs[1]->take(0, out_count) == out);
}

// --- La garde des confiances non finies ---

TEST_CASE("TemporalFix natif : une confiance NaN rend l'image d'entrée",
          "[backend_cuda][cuda][tfix_trials]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  std::mt19937 rng(7);
  constexpr int kH = 64, kW = 96;
  Window win(kH, kW, rng);
  const std::size_t points = win.level2_points();
  const std::size_t out_count = static_cast<std::size_t>(kernels::kTfixImage) * kH * kW;
  const Halves center = win.images[kernels::kTfixCenter]->take(0, out_count);
  constexpr std::uint16_t kNan = 0x7E00U;
  constexpr std::uint16_t kInf = 0x7C00U;

  SECTION("tous les appuis : la sortie est l'image du milieu, au bit près") {
    win.zones[0]->put(Halves(points * 8U, kNan), win.layout.conf_out);
    REQUIRE(gpu::cuda::launch_tfix_blend(win.shape(0), nullptr) == cudaSuccess);
    CHECK(win.outs[0]->take(0, out_count) == center);
  }
  SECTION("un appui NaN, un autre infini : la sortie reste finie") {
    const std::size_t plane = points / kernels::kTfixSupports;
    Halves conf = random_halves(points * 8U, rng, -2.F, 2.F);
    for (std::size_t p = 0; p < plane; ++p) {
      conf[p * 8U] = kNan;
      conf[(plane + p) * 8U] = kInf;
    }
    win.zones[0]->put(conf, win.layout.conf_out);
    REQUIRE(gpu::cuda::launch_tfix_blend(win.shape(0), nullptr) == cudaSuccess);
    CHECK(finite(win.outs[0]->take(0, out_count)));
  }
}

// --- La fenêtre entière d'un vrai TemporalFix ---

namespace {

std::unique_ptr<gpu::Engine> build_fused(gpu::Backend& backend, const fs::path& model,
                                         const gpu::Shape& shape) {
  const auto sha = onnx::sha256_file(model);
  REQUIRE(sha);
  gpu::Progress progress;
  auto artifact =
      backend.build(gpu::ModelSpec{.id = core::to_utf8(model.stem()), .onnx_path = model, .sha256 = *sha},
                    gpu::ShapeSet{.min = shape, .opt = shape, .max = shape}, progress);
  INFO((artifact ? "" : artifact.error().detail));
  REQUIRE(artifact);
  auto engine = backend.load(*artifact);
  INFO((engine ? "" : engine.error().detail));
  REQUIRE(engine);
  return std::move(*engine);
}

// La sortie d'une fenêtre sur sept dessins, encodeur compris, sous les essais trials.
Halves whole_window(const fs::path& model, std::uint32_t trials, int h, int w) {
  Loaded loaded(trials, fs::path(KIRARI_TEST_CACHE_DIR) / ("tfix-trials-" + std::to_string(trials)));
  INFO(loaded.refusal.detail);
  REQUIRE(loaded.backend != nullptr);
  auto& backend = *loaded.backend;
  backend.use_lane(gpu::Lane::Upscale);
  const gpu::Shape image{.dims = {1, kernels::kTfixImage, h, w}};
  const gpu::Shape kept{.dims = {1, kernels::tfix_packed_planes(h, w, false), h, w}};
  const auto dir = loaded.cache / "models";
  fs::create_directories(dir);
  const auto encoder_path = onnx::derive_tfix_fused(model, dir, onnx::TfixRole::Encoder, h, w, false);
  const auto window_path = onnx::derive_tfix_fused(model, dir, onnx::TfixRole::Window, h, w, false);
  REQUIRE(encoder_path);
  REQUIRE(window_path);
  const auto encoder = build_fused(backend, *encoder_path, image);
  const auto window = build_fused(backend, *window_path, image);
  std::vector<std::unique_ptr<gpu::TensorBuffer>> buffers;
  std::array<gpu::Tensor, 2 * kernels::kTfixFrames> inputs;
  for (int r = 0; r < kernels::kTfixFrames; ++r) {
    auto rgb = backend.alloc_tensor(gpu::TensorType::F16, image);
    auto pack = backend.alloc_tensor(gpu::TensorType::F16, kept);
    REQUIRE(rgb);
    REQUIRE(pack);
    std::vector<float> drawing(static_cast<std::size_t>(3 * h * w));
    for (std::size_t i = 0; i < drawing.size(); ++i) {
      const auto x = static_cast<int>(i % static_cast<std::size_t>(w)) - 3 * r;
      drawing[i] = (x / 37 + static_cast<int>(i / static_cast<std::size_t>(w)) / 29) % 2 != 0 ? 0.8F : 0.15F;
    }
    upload((*rgb)->tensor(), drawing);
    const std::array encode_in{(*rgb)->tensor()};
    std::array encode_out{(*pack)->tensor()};
    REQUIRE(backend.enqueue(*encoder, encode_in, encode_out));
    inputs[static_cast<std::size_t>(r)] = (*rgb)->tensor();
    inputs[static_cast<std::size_t>(kernels::kTfixFrames + r)] = (*pack)->tensor();
    buffers.push_back(std::move(*rgb));
    buffers.push_back(std::move(*pack));
  }
  auto out = backend.alloc_tensor(gpu::TensorType::F16, image);
  REQUIRE(out);
  std::array outputs{(*out)->tensor()};
  REQUIRE(backend.enqueue(*window, inputs, outputs));
  std::vector<float> values = download((*out)->tensor());
  Halves bits(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) bits[i] = kernels::ref::float_to_half(values[i]);
  return bits;
}

}  // namespace

TEST_CASE("TemporalFix fusionné : la fenêtre entière sous les essais, au bit près",
          "[.tfix_fused][backend_cuda][cuda][parite]") {
  const auto model = fs::path(KIRARI_TFIX_MODEL_DIR) / "temporalfix_s3_v1_op18_fp16.onnx";
  if (!fs::is_regular_file(model)) SKIP("modèle TemporalFix Strong absent : " << core::to_utf8(model));
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  constexpr int kH = 540, kW = 960;  // 68 × 120 aux couches de 48 sorties : la tuile de 48 y est prise
  const Halves want = whole_window(model, 0, kH, kW);
  CHECK(finite(want));
  CHECK(whole_window(model, gpu::kTrialTfixTile48, kH, kW) == want);
  CHECK(whole_window(model, gpu::kTrialTfixConfFused, kH, kW) == want);
  CHECK(whole_window(model, gpu::kTrialTfixTile48 | gpu::kTrialTfixConfFused, kH, kW) == want);
}

}  // namespace kirari::test
