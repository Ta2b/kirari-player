// DistilDRBA fusionné (kernels/spec/drba_fused.h) dans le backend CUDA : les noyaux de réduction (pre et
// post, des moyennes 2 × 2 exactes) contre un calcul sur l'hôte, bit à bit.
#include "kernels/spec/drba_fused.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_fixture.h"
#include "gpu/nvidia/nets/drba/kernels.h"
#include "kernels/ref/half.h"

namespace kirari::test {
namespace {

using gpu::cuda::DrbaPostParams;
using gpu::cuda::DrbaPreParams;

// Un tampon d'appareil libéré à la sortie.
class Device {
 public:
  explicit Device(std::size_t bytes) {
    REQUIRE(cudaMalloc(&ptr_, bytes) == cudaSuccess);
    REQUIRE(cudaMemset(ptr_, 0, bytes) == cudaSuccess);
  }
  ~Device() { cudaFree(ptr_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void* get() const { return ptr_; }

 private:
  void* ptr_ = nullptr;
};

using Halves = std::vector<std::uint16_t>;

Halves random_halves(std::size_t count, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
  Halves out(count);
  for (std::uint16_t& v : out) v = kernels::ref::float_to_half(unit(rng));
  return out;
}

void upload_halves(void* device, const Halves& values, std::size_t first = 0) {
  REQUIRE(cudaMemcpy(static_cast<std::uint16_t*>(device) + first, values.data(), values.size() * 2,
                     cudaMemcpyHostToDevice) == cudaSuccess);
}

Halves download_halves(const void* device, std::size_t first, std::size_t count) {
  Halves out(count);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(out.data(), static_cast<const std::uint16_t*>(device) + first, count * 2,
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  return out;
}

// La moyenne 2 × 2 en FP32 arrondie en FP16 du pixel (y0, x0) d'un plan de largeur w.
std::uint16_t mean2x2(const std::uint16_t* plane, int w, int y0, int x0) {
  const auto at = [&](int y, int x) {
    return kernels::ref::half_to_float(
        plane[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)]);
  };
  return kernels::ref::float_to_half((at(y0, x0) + at(y0, x0 + 1) + at(y0 + 1, x0) + at(y0 + 1, x0 + 1)) *
                                     0.25F);
}

TEST_CASE("DistilDRBA fusionné : les noyaux de réduction sont exacts", "[backend_cuda][cuda][drba_fused]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  // La seconde taille exerce les grilles de réduction à limites partielles après l'encodeur ×4.
  const auto [h, w] = GENERATE((std::array{128, 256}), (std::array{512, 1024}));
  for (const int tail : {4, 8}) {
    INFO("réduction " << tail);
    const kernels::DrbaFusedPlan plan{.tail = tail};
    REQUIRE(kernels::drba_fused_size_valid(plan, h, w));
    const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
    const Halves pair01 = random_halves(7 * area, 1);
    const Halves pair12 = random_halves(7 * area, 2);
    const kernels::DrbaFusedLayout layout = kernels::drba_fused_layout(plan, h, w);
    Device d01(7 * area * 2), d12(7 * area * 2), scratch(layout.bytes);
    upload_halves(d01.get(), pair01);
    upload_halves(d12.get(), pair12);
    auto* base = static_cast<std::byte*>(scratch.get());
    void* x[3]{base + layout.x[0], base + layout.x[1],
               base + layout.x[2]};  // NOLINT(modernize-avoid-c-arrays)

    REQUIRE(gpu::cuda::launch_drba_pre({.height = h,
                                        .width = w,
                                        .reduce0 = kernels::drba_fused_reduce(plan, 0),
                                        .reduce1 = kernels::drba_fused_reduce(plan, 1),
                                        .reduce2 = kernels::drba_fused_reduce(plan, 2),
                                        .pair01 = d01.get(),
                                        .pair12 = d12.get(),
                                        .x0 = x[0],
                                        .x1 = x[1],
                                        .x2 = x[2]},
                                       nullptr) == cudaSuccess);
    for (int k = 0; k < 3; ++k) {
      const int s = kernels::drba_fused_reduce(plan, k);
      const int oh = h / s;
      const int ow = w / s;
      const std::size_t plane = static_cast<std::size_t>(oh) * static_cast<std::size_t>(ow);
      const Halves got = download_halves(x[k], 0, 10 * plane);
      // Neuf plans d'images : img0 = pair01[0..2], img1 = pair01[3..5], img2 = pair12[3..5].
      std::size_t wrong = 0;
      for (int c = 0; c < 9; ++c) {
        const std::uint16_t* src = c < 3 ? pair01.data() + static_cast<std::size_t>(c) * area
                                         : (c < 6 ? pair01.data() + static_cast<std::size_t>(c) * area
                                                  : pair12.data() + static_cast<std::size_t>(c - 3) * area);
        for (int y = 0; y < oh; ++y)
          for (int xx = 0; xx < ow; ++xx)
            wrong +=
                got[static_cast<std::size_t>(c) * plane +
                    static_cast<std::size_t>(y) * static_cast<std::size_t>(ow) +
                    static_cast<std::size_t>(xx)] != mean2x2(src, w, s * y + s / 2 - 1, s * xx + s / 2 - 1);
      }
      CHECK(wrong == 0);
      // Le plan du temps (canal 95 de X1 et X2, 57 de X0) : u × 2, un pixel sur s de pair01[6].
      const int time_channel = k == 0 ? 57 : 95;
      const Halves time = download_halves(x[k], static_cast<std::size_t>(time_channel) * plane, plane);
      std::size_t wrong_time = 0;
      for (int y = 0; y < oh; ++y)
        for (int xx = 0; xx < ow; ++xx) {
          const float u = kernels::ref::half_to_float(
              pair01[6 * area + static_cast<std::size_t>(s * y) * static_cast<std::size_t>(w) +
                     static_cast<std::size_t>(s * xx)]);
          wrong_time += time[static_cast<std::size_t>(y) * static_cast<std::size_t>(ow) +
                             static_cast<std::size_t>(xx)] != kernels::ref::float_to_half(2.0F * u);
        }
      CHECK(wrong_time == 0);
    }

    // Le plan reste hétérogène mais seule sa première valeur a été réécrite par rife_time. Le moteur
    // peut reprendre les images ou refaire une exécution entière sur une autre zone d'activations.
    const Halves scalar{kernels::ref::float_to_half(0.375F)};
    upload_halves(d01.get(), scalar, 6 * area);
    for (const bool times_only : {false, true}) {
      REQUIRE(cudaMemset(base, 0, layout.bytes) == cudaSuccess);
      REQUIRE(gpu::cuda::launch_drba_pre({.height = h,
                                          .width = w,
                                          .reduce0 = kernels::drba_fused_reduce(plan, 0),
                                          .reduce1 = kernels::drba_fused_reduce(plan, 1),
                                          .reduce2 = kernels::drba_fused_reduce(plan, 2),
                                          .pair01 = d01.get(),
                                          .pair12 = d12.get(),
                                          .x0 = x[0],
                                          .x1 = x[1],
                                          .x2 = x[2],
                                          .times_only = times_only,
                                          .scalar_time = true},
                                         nullptr) == cudaSuccess);
      for (int k = 0; k < kernels::kDrbaFusedBlocks; ++k) {
        const auto dims = kernels::drba_fused_x(plan, k, h, w);
        const auto plane = static_cast<std::size_t>(dims.width) * static_cast<std::size_t>(dims.height);
        const int channel = k == 0 ? 57 : kernels::kDrbaFusedTimeChannel;
        const auto time = download_halves(x[k], static_cast<std::size_t>(channel) * plane, plane);
        const auto expected = kernels::ref::float_to_half(k == 0 ? 0.75F : 0.0F);
        CHECK(std::ranges::all_of(time, [&](std::uint16_t v) { return v == expected; }));
      }
      for (int k : {1, 2}) {
        const auto dims = kernels::drba_fused_x(plan, k, h, w);
        const auto plane = static_cast<std::size_t>(dims.width) * static_cast<std::size_t>(dims.height);
        const gpu::cuda::DrbaGlueParams glue{
            .height = dims.height,
            .width = dims.width,
            .y = base + layout.y[static_cast<std::size_t>(k) - 1U],
            .pair01 = d01.get(),
            .full_height = h,
            .full_width = w,
            .x = x[k],
            .scalar_time = true,
        };
        const auto expected = kernels::ref::float_to_half(0.75F);
        REQUIRE(gpu::cuda::launch_drba_glue(glue, nullptr) == cudaSuccess);
        const auto time = download_halves(x[k], 95U * plane, plane);
        CHECK(std::ranges::all_of(time, [&](std::uint16_t v) { return v == expected; }));
        if (k != 2) continue;
        // Avec un plan NCHW volontairement différent, le rangement HWC8 doit lire le scalaire lui aussi.
        Device packed(112U * plane * 2U);
        Halves obsolete(plane, 0);
        upload_halves(x[k], obsolete, 95U * plane);
        auto packed_glue = glue;
        packed_glue.packed_x2 = packed.get();
        REQUIRE(gpu::cuda::launch_drba_glue(packed_glue, nullptr) == cudaSuccess);
        const auto values = download_halves(packed.get(), 0, 112U * plane);
        std::size_t wrong = 0;
        for (std::size_t i = 0; i < plane; ++i) wrong += values[112U * i + 95U] != expected;
        CHECK(wrong == 0);
      }
    }

    // Les encodages (sortie de l'encodeur, 48 plans au plan 9 de X2) réduits au demi et au quart.
    const int eh = h / tail;
    const int ew = w / tail;
    const std::size_t enc_area = static_cast<std::size_t>(eh) * static_cast<std::size_t>(ew);
    const Halves encodings = random_halves(48 * enc_area, 3);
    upload_halves(x[2], encodings, 9 * enc_area);
    REQUIRE(gpu::cuda::launch_drba_post(
                {.enc_height = eh, .enc_width = ew, .x2 = x[2], .x1 = x[1], .x0 = x[0]}, nullptr) ==
            cudaSuccess);
    for (const int d : {2, 4}) {
      const int oh = eh / d;
      const int ow = ew / d;
      const std::size_t plane = static_cast<std::size_t>(oh) * static_cast<std::size_t>(ow);
      void* target = d == 2 ? x[1] : x[0];
      const Halves got = download_halves(target, 9 * plane, 48 * plane);
      std::size_t wrong = 0;
      for (int c = 0; c < 48; ++c)
        for (int y = 0; y < oh; ++y)
          for (int xx = 0; xx < ow; ++xx)
            wrong += got[static_cast<std::size_t>(c) * plane +
                         static_cast<std::size_t>(y) * static_cast<std::size_t>(ow) +
                         static_cast<std::size_t>(xx)] !=
                     mean2x2(encodings.data() + static_cast<std::size_t>(c) * enc_area, ew, d * y + d / 2 - 1,
                             d * xx + d / 2 - 1);
      CHECK(wrong == 0);
    }
  }
}

}  // namespace

}  // namespace kirari::test
