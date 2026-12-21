// Native TemporalFix, the head's compact input (block 2's flow stored apart, the head at stride 24) against
// the interleaved path (stride 32), to the bit, on randomly drawn weights and buffers (without a model): from
// the fused level-2 glue to the blend, then the whole window on the compact zone the plan lays out. The
// head's stride follows the level-2 glue on this card's plan. And the blend's guard against non-finite
// confidences.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "gpu/nvidia/nets/tfix/tfix_fused_kernels.h"
#include "gpu/nvidia/nets/tfix/tfix_native_net.h"
#include "gpu/nvidia/nets/tfix/tfix_window_chain.h"
#include "kernels/ref/half.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::test {
namespace {

using gpu::cuda::ConvSums;
using gpu::cuda::RifeNativeConv;
using gpu::cuda::RifeNativePiece;
using gpu::cuda::TfixNativeNet;
using Halves = std::vector<std::uint16_t>;

// --- Buffers and draws ---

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

// A randomly drawn 3 × 3 convolution, with standard deviation 1 / √(9 · cin): the activations keep their
// scale.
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

// The shape of TemporalFix's blocks (kernels/spec/tfix_fused.h): two stride-2 convolutions, four residual
// ones, the 11-channel output; c = 96, 64, 48. Then the head 25 → 32 → 32 → 1. The encoder stays empty: the
// network is a window's.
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
                                        bool compact_head) {
  std::string error;
  auto net = TfixNativeNet::create(pieces, h, w, ConvSums::kF16, error, compact_head);
  INFO(error);
  REQUIRE(net != nullptr);
  return net;
}

// --- A randomly drawn window ---

// The seven images and their kept buffers, shared by all zones; one zone per path, filled with the same draw,
// with its table and its output.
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
    // The flows drawn up to ±3 points: moved supports, a few outside the image.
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

// The whole window (run_tfix_window) of net on win's frames, in a zone laid out as its plan wants
// (tfix_window_compact) and filled with a draw of seed: every buffer read is written first, so the output
// does not depend on the layout.
Halves whole_window(const TfixNativeNet& net, const Window& win, std::uint32_t seed) {
  const kernels::TfixCompact compact = gpu::cuda::tfix_window_compact(net);
  const kernels::TfixLayout layout = kernels::tfix_layout(win.h, win.w, false, true, 0, compact);
  std::mt19937 rng(seed);
  const Device zone(layout.bytes());
  zone.put(random_halves(layout.elements, rng, -3.F, 3.F));
  const std::size_t out_count = static_cast<std::size_t>(kernels::kTfixImage) *
                                static_cast<std::size_t>(win.h) * static_cast<std::size_t>(win.w);
  const Device out(out_count * 2U);
  gpu::cuda::TfixTable table;
  for (int r = 0; r < kernels::kTfixFrames; ++r) {
    table.rgb[r] = win.images[static_cast<std::size_t>(r)]->get();
    table.packed[r] = win.packed[static_cast<std::size_t>(r)]->get();
  }
  table.out = out.get();
  REQUIRE(cudaMemcpy(zone.at(layout.table), &table, sizeof(table), cudaMemcpyHostToDevice) == cudaSuccess);
  const Device work(static_cast<std::size_t>(std::max<std::int64_t>(net.workspace_bytes(), 256)));
  const gpu::cuda::TfixShape shape = gpu::cuda::tfix_shape(win.h, win.w, false, zone.get(), true, compact);
  REQUIRE(gpu::cuda::run_tfix_window(net, shape, work.get(), nullptr) == cudaSuccess);
  return out.take(0, out_count);
}

}  // namespace

// --- The head's stride and the compact zone ---

TEST_CASE("Native TemporalFix: the head's input stride follows the level 2 glue",
          "[backend_cuda][cuda][parity][tfix_compact]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  std::mt19937 rng(11);
  const auto pieces = window_pieces(rng);
  // 144 × 128: on 60 SMs (RTX 4070 Ti), block 2's first layer splits K and its glue is not fused; 270 × 480:
  // fused. tests/unit/gpu/tfix_plan_test.cpp replays other cards.
  for (const auto& [h, w] : {std::array{144, 128}, std::array{180, 240}, std::array{270, 480}}) {
    INFO(w << "x" << h);
    const auto net = make_net(pieces, h, w, true);
    CHECK(net->head_in_ld() == (net->glues(2) ? kernels::kTfixHeadCompactLd : 32));
    // The whole window, compact head and zone or not: the same output, to the bit.
    const auto plain = make_net(pieces, h, w, false);
    Window win(h, w, rng);
    const Halves want = whole_window(*plain, win, 5);
    CHECK(finite(want));
    CHECK(whole_window(*net, win, 6) == want);
  }
}

// --- The head's compact input ---

TEST_CASE("Native TemporalFix, compact head input: level 2 glue, head and blend to the bit",
          "[backend_cuda][cuda][parity][tfix_compact]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  std::mt19937 rng(24);
  const auto pieces = window_pieces(rng);
  // Odd levels (135 × 240, 68 × 120, 34 × 60): the tile borders matter.
  constexpr int kH = 270, kW = 480;
  const auto plain = make_net(pieces, kH, kW, false);
  const auto fused = make_net(pieces, kH, kW, true);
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
  // The flow: channels 24 and 25 of X2, or apart.
  CHECK(pick(1, win.layout.x[2], 2, 0, 2) == pick(0, win.layout.x[2], 32, 24, 2));
  const kernels::TfixDims y2 = kernels::tfix_block_y(2, kH, kW);
  const std::size_t y_count = static_cast<std::size_t>(y2.plane()) * kernels::kTfixSupports * 16U;
  CHECK(win.zones[1]->take(win.layout.y[2], y_count) == win.zones[0]->take(win.layout.y[2], y_count));
  // The head's input: its first 24 channels; the 25th, the time, which the head redoes.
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

// --- The guard against non-finite confidences ---

TEST_CASE("Native TemporalFix: a NaN confidence renders the input frame",
          "[backend_cuda][cuda][tfix_compact]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  std::mt19937 rng(7);
  constexpr int kH = 64, kW = 96;
  Window win(kH, kW, rng);
  const std::size_t points = win.level2_points();
  const std::size_t out_count = static_cast<std::size_t>(kernels::kTfixImage) * kH * kW;
  const Halves center = win.images[kernels::kTfixCenter]->take(0, out_count);
  constexpr std::uint16_t kNan = 0x7E00U;
  constexpr std::uint16_t kInf = 0x7C00U;

  SECTION("all the taps: the output is the middle frame, to the bit") {
    win.zones[0]->put(Halves(points * 8U, kNan), win.layout.conf_out);
    REQUIRE(gpu::cuda::launch_tfix_blend(win.shape(0), nullptr) == cudaSuccess);
    CHECK(win.outs[0]->take(0, out_count) == center);
  }
  SECTION("one NaN tap, another infinite: the output stays finite") {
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

}  // namespace kirari::test
