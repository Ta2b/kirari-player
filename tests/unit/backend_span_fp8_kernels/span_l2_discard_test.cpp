// L'essai --span-l2-discard (SpanFp8Weights::l2_discard, nets/span/l2_discard.cuh) : abandonner dans le L2
// les lignes mortes de T1, T2, X0 et X1 ne change pas un bit de la sortie. discard.global.L2 rend une ligne
// indéterminée : relue par erreur, elle reviendrait de la mémoire. La zone de travail de l'essai est donc
// remplie de 0x7d (un NaN en FP16), puis le L2 est vidé par une écriture deux fois plus grande que lui : une
// ligne vivante abandonnée se relirait en NaN. Petites images (toutes les formes, bandes courtes), puis le
// 1080p du lecteur sur Ada (b8f64 déroulé, porte finale et conv_cat fondues ; b5f48 Sharp1). Sans GPU : SKIP.
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "gpu/nvidia/nets/span/net.h"
#include "gpu/nvidia/nets/span/view.h"
#include "gpu/span_fp8/package.h"
#include "span_random.h"

namespace kirari::gpu::cuda {
namespace {

struct DeviceBytes {
  void* data = nullptr;
  explicit DeviceBytes(std::size_t bytes) { REQUIRE(cudaMalloc(&data, bytes) == cudaSuccess); }
  DeviceBytes(const DeviceBytes&) = delete;
  DeviceBytes& operator=(const DeviceBytes&) = delete;
  ~DeviceBytes() { cudaFree(data); }
};

// Vrai si le SPAN FP16 natif tourne ici et si discard.global.L2 existe (sm 8.0 et plus) : sinon l'essai
// ne s'allume pas et le test ne dirait rien.
bool discard_device() {
  int count = 0;
  cudaDeviceProp props{};
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0 &&
         cudaGetDeviceProperties(&props, 0) == cudaSuccess &&
         SpanFp8Net::supported_fp16_device(props.major, props.minor) && props.major >= 8;
}

// Chasse du L2 tout ce qui y est sale : la mémoire tient alors ce qui a été écrit avant.
void flush_l2() {
  int device = 0, l2 = 0;
  REQUIRE(cudaGetDevice(&device) == cudaSuccess);
  REQUIRE(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) == cudaSuccess);
  DeviceBytes sweep(2 * static_cast<std::size_t>(l2));
  REQUIRE(cudaMemset(sweep.data, 0, 2 * static_cast<std::size_t>(l2)) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
}

struct Case {
  int height = 96, width = 160;
  int channels = 64, blocks = 8;
  SpanWinograd winograd = SpanWinograd::Off;
  SpanNativeSums sums = SpanNativeSums::F16;
  int band = SpanFp8Weights::kBandAuto;
};

// Deux images de suite (la seconde suit ce que la première a abandonné), leurs sorties FP16 bout à bout.
std::vector<std::uint16_t> run(const span_fp8::Package& package, const Case& c, bool discard,
                               const DeviceBytes& in) {
  SpanFp8Weights weights = span_fp8_view(package);
  weights.fp16 = true;
  weights.sums = c.sums;
  weights.winograd = c.winograd;
  weights.band = c.band;
  weights.l2_discard = discard;
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string error;
  const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, c.height, c.width, status, error);
  INFO(error);
  REQUIRE(net != nullptr);
  const auto bytes = static_cast<std::size_t>(net->workspace_bytes());
  DeviceBytes workspace(bytes);
  REQUIRE(cudaMemset(workspace.data, 0x7d, bytes) == cudaSuccess);
  flush_l2();
  net->bind(workspace.data);
  const std::size_t out_count =
      std::size_t{12} * static_cast<std::size_t>(c.height) * static_cast<std::size_t>(c.width);
  DeviceBytes out(out_count * sizeof(__half));
  std::vector<std::uint16_t> bits(2 * out_count);
  for (int frame = 0; frame < 2; ++frame) {
    REQUIRE(net->launch(nullptr, in.data, out.data, error));
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    REQUIRE(cudaMemcpy(bits.data() + static_cast<std::size_t>(frame) * out_count, out.data,
                       out_count * sizeof(__half), cudaMemcpyDeviceToHost) == cudaSuccess);
  }
  return bits;
}

void check_same_bits(const Case& c) {
  Random random;
  const span_fp8::Package package = random_package(random, c.channels, c.blocks);
  const std::size_t in_count =
      std::size_t{3} * static_cast<std::size_t>(c.height) * static_cast<std::size_t>(c.width);
  std::vector<__half> image(in_count);
  for (__half& value : image) value = __float2half(random.next() + 0.5F);
  DeviceBytes in(in_count * sizeof(__half));
  REQUIRE(cudaMemcpy(in.data, image.data(), in_count * sizeof(__half), cudaMemcpyHostToDevice) ==
          cudaSuccess);
  const std::vector<std::uint16_t> kept = run(package, c, false, in);
  const std::vector<std::uint16_t> dropped = run(package, c, true, in);
  std::size_t differences = 0;
  for (std::size_t i = 0; i < kept.size(); ++i) differences += kept[i] != dropped[i];
  CHECK(differences == 0);
}

}  // namespace

TEST_CASE("SPAN FP16 natif : abandonner les lignes mortes dans le L2 garde la sortie au bit près",
          "[cuda][span_fp8][parite]") {
  if (!discard_device()) SKIP("pas de GPU sm 8.0 ou plus où le SPAN FP16 natif tourne");
  const auto [channels, winograd] =
      GENERATE(std::pair(64, SpanWinograd::Off), std::pair(64, SpanWinograd::On),
               std::pair(64, SpanWinograd::Vertical), std::pair(64, SpanWinograd::VerticalUnrolled),
               std::pair(48, SpanWinograd::Vertical), std::pair(48, SpanWinograd::VerticalSecondDirect));
  const int band = GENERATE(0, 5, 8, 16);
  INFO(channels << " canaux, Winograd " << static_cast<int>(winograd) << ", bande " << band);
  check_same_bits(
      Case{.channels = channels, .blocks = channels == 48 ? 5 : 8, .winograd = winograd, .band = band});
  if (winograd == SpanWinograd::Off)
    check_same_bits(Case{.channels = channels, .blocks = 8, .sums = SpanNativeSums::F32, .band = band});
}

// Le chemin du lecteur : 1920 × 1080, bandes de auto_band ; sur Ada, Winograd vertical déroulé avec la porte
// finale et conv_cat fondues (b8f64) ou la deuxième 3×3 directe (b5f48 Sharp1).
TEST_CASE("SPAN FP16 natif : abandon dans le L2 au bit près en 1080p", "[cuda][span_fp8][parite]") {
  if (!discard_device()) SKIP("pas de GPU sm 8.0 ou plus où le SPAN FP16 natif tourne");
  const auto [channels, winograd] =
      GENERATE(std::pair(64, SpanWinograd::VerticalUnrolled),
               std::pair(48, SpanWinograd::VerticalSecondDirect), std::pair(64, SpanWinograd::Off));
  INFO(channels << " canaux, Winograd " << static_cast<int>(winograd));
  check_same_bits(Case{.height = 1080,
                       .width = 1920,
                       .channels = channels,
                       .blocks = channels == 48 ? 5 : 8,
                       .winograd = winograd});
}

}  // namespace kirari::gpu::cuda
