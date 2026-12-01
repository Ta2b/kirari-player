#include "gpu/cuda/backend/gmfss_split_guard.h"

#if defined(__linux__) && defined(__x86_64__) && defined(KIRARI_GMFSS_SPLIT_ORACLE_PATH)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <format>
#include <vector>

#include "core/inflate.h"
#include "gpu/cuda/backend/cuda_status.h"
#include "gpu/cuda/backend/fused_graphs.h"
#include "gpu/cuda/backend/fused_trial_refusal.h"
#include "gpu/cuda/backend/gmfss_fused_engine.h"
#include "gpu/cuda/backend/gmfss_trial.h"
#include "prepare/sha256.h"
#include KIRARI_GMFSS_SPLIT_BOUNDS_HEADER

// La ressource est liée au module (pas de fichier à installer ni de plan externe).
asm(".pushsection .rodata\n"
    ".balign 16\n"
    ".global kirari_gmfss_oracle_begin\n.hidden kirari_gmfss_oracle_begin\n"
    "kirari_gmfss_oracle_begin:\n"
    ".incbin \"" KIRARI_GMFSS_SPLIT_ORACLE_PATH
    "\"\n"
    ".global kirari_gmfss_oracle_end\n.hidden kirari_gmfss_oracle_end\n"
    "kirari_gmfss_oracle_end:\n.popsection\n");
extern "C" const unsigned char kirari_gmfss_oracle_begin[], kirari_gmfss_oracle_end[];

namespace kirari::gpu::cuda {
namespace {
constexpr int kH = 576, kW = 960;
constexpr std::size_t kPlane = 4ULL * kH * kW, kPixels = 3 * kPlane;
struct Input {
  int c, h, w;
  std::string_view sha;
};
constexpr std::array<Input, 9> kInputs{{
    {3, kH, kW, "cc2e5df08e010b96ec7479be79cfa25bb8931f48bf5f9793306f182291c3c3a1"},
    {3, kH, kW, "1f50fc217f397566753074a9160c5c94d8f02cc7de4df251bd20afdbc583351b"},
    {1, 1, 1, "195f58bc6d6b7b36335c95e08343825a7ae6f30437b4a7e6fa7b89d76907570a"},
    {67, kH, kW, "37f830440d86f1a59834c27b83885bf4605d01913282f6d1b67f34cea4fe1d04"},
    {128, kH / 2, kW / 2, "8ebe8a2540a57ef3be5f1a753a30e33409a5247b487e9f6abd6db2a824eeb9da"},
    {192, kH / 4, kW / 4, "8f468368a4f317c9f1475c36df6e98aa070f5c10db6d342efe5211c69f704f4b"},
    {67, kH, kW, "81f38697f24b1e2d8b5c5dae69ab8f0ac30c78e0e22e7c5c0c06ae534a700766"},
    {128, kH / 2, kW / 2, "1ba0e1f026273ddc9eef0b531567a8f38ce184bde3a769b0cda7bcaf535c49f5"},
    {192, kH / 4, kW / 4, "145e5896fcc3c98b9dc3644dfd37472f4a0942aa1123f2b6fd2fa4957edbae28"},
}};

std::string bytes_sha(const void* data, std::size_t size) {
  return prepare::sha256_hex({static_cast<const char*>(data), size});
}

// Réplique entière et dyadique de generate_oracle.py. Les coordonnées actives sont toutes >= 0.
std::vector<__half> make_input(int i, const Input& in) {
  std::vector<__half> data(static_cast<std::size_t>(in.c) * static_cast<std::size_t>(in.h) *
                           static_cast<std::size_t>(in.w));
  const int side = i == 1 || i >= 6;
  std::size_t at = 0;
  for (int c = 0; c < in.c; ++c)
    for (int y = 0; y < in.h; ++y)
      for (int x = 0; x < in.w; ++x) {
        const int xx = x * (kW / in.w) - 5 * side, yy = y * (kH / in.h) - 3 * side;
        const bool active = (xx >= 432 && xx < 528 && yy >= 240 && yy < 336) ||
                            (xx >= 0 && xx < 64 && yy >= 0 && yy < 64) ||
                            (xx >= 896 && xx < 960 && yy >= 512 && yy < 576);
        const bool rgb = c < 3 && (i == 0 || i == 1 || i == 3 || i == 6);
        int num = i == 2 ? 8 : (rgb ? 4 + c : 0);
        if (active && i != 2)
          num = rgb ? (xx / 8 + 2 * (yy / 8) + 3 * c) % 12 + 2 : (xx / 8 + 3 * (yy / 8) + 7 * c + i) % 17 - 8;
        data[at++] = __float2half_rn(static_cast<float>(num) / 16.F);
      }
  return data;
}

std::expected<std::vector<float>, Refusal> oracle(const std::stop_token& stop) {
  const auto* data = kirari_gmfss_oracle_begin;
  const auto size = reinterpret_cast<std::uintptr_t>(kirari_gmfss_oracle_end) -
                    reinterpret_cast<std::uintptr_t>(kirari_gmfss_oracle_begin);
  if (size != 5824371 || bytes_sha(data, size) != gmfss_split_bounds::compressed_sha)
    return refuse(RefusalCode::ModelMismatch, "GMFSS séparé : oracle compressé modifié");
  std::vector<float> values(kPixels);
  auto raw = std::as_writable_bytes(std::span(values));
  std::size_t input = 0, output = 0;
  auto count = core::inflate_raw(
      [&](std::span<std::uint8_t> buffer) {
        const auto n = std::min(buffer.size(), size - input);
        std::memcpy(buffer.data(), data + input, n);
        input += n;
        return n;
      },
      [&](std::span<const std::uint8_t> bytes) {
        if (stop.stop_requested() || bytes.size() > raw.size() - output) return false;
        std::memcpy(raw.data() + output, bytes.data(), bytes.size());
        output += bytes.size();
        return true;
      });
  if (!count) return std::unexpected(std::move(count.error()));
  if (output != raw.size() || *count != raw.size() ||
      bytes_sha(raw.data(), raw.size()) != gmfss_split_bounds::oracle_sha)
    return refuse(RefusalCode::ModelMismatch, "GMFSS séparé : oracle FP32 incomplet");
  return values;
}

std::expected<GmfssSplitQuality, Refusal> compare(std::span<const float> ref,
                                                  std::span<const __half> candidate) {
  std::array<double, 3> mse{};
  float peak = 0.F;
  std::vector<float> errors(kPixels);
  for (std::size_t i = 0; i < kPixels; ++i) {
    const float value = __half2float(candidate[i]);
    if (!std::isfinite(value) || value < 0.F || value > 1.F)
      return refuse(RefusalCode::ModelMismatch, "GMFSS séparé : sortie non finie ou hors [0,1]");
    const float delta = std::abs(ref[i] - value);
    if (!std::isfinite(delta)) return refuse(RefusalCode::ModelMismatch, "GMFSS séparé : oracle non fini");
    errors[i] = delta;
    peak = std::max(peak, delta);
    mse[i / kPlane] += static_cast<double>(delta * delta);
  }
  constexpr double q = 0.99 * static_cast<double>(kPixels - 1);
  constexpr std::size_t lo = static_cast<std::size_t>(q);
  std::nth_element(errors.begin(), errors.begin() + lo, errors.end());
  const double a = errors[lo];
  std::nth_element(errors.begin() + lo + 1, errors.begin() + lo + 1, errors.end());
  const double p99 = a + (q - static_cast<double>(lo)) * (static_cast<double>(errors[lo + 1]) - a);
  std::array<double, 3> db{};
  bool accepted = peak <= 1.1 * gmfss_split_bounds::maximum && p99 <= 1.1 * gmfss_split_bounds::p99;
  for (std::size_t c = 0; c < 3; ++c) {
    db[c] = -10.0 * std::log10(mse[c] / static_cast<double>(kPlane));
    accepted = accepted && db[c] >= std::max(73.0, gmfss_split_bounds::psnr[c] - 0.25);
  }
  if (!accepted)
    return refuse(RefusalCode::ModelMismatch,
                  std::format("GMFSS séparé : garde RGB {:.3f}/{:.3f}/{:.3f} dB, max {:.6g}, p99 {:.6g}",
                              db[0], db[1], db[2], peak, p99));
  return GmfssSplitQuality{.psnr = db, .maximum = peak, .p99 = p99};
}

// Les tampons hôtes de garde sont paginables et libérés entrée par entrée.
// Le transfert est enfilé sur le même flux et sa fin est prouvée avant leur destruction.
std::expected<void, Refusal> guard_copy(void* to, const void* from, std::size_t bytes, cudaMemcpyKind kind,
                                        cudaStream_t stream, std::string_view call) {
  auto copied = cuda_check(cudaMemcpyAsync(to, from, bytes, kind, stream), call);
  return fused_trial::finish_outcome(std::move(copied), drain_trial(stream, call));
}
}  // namespace

bool gmfss_split_certificate_available() noexcept {
  return true;
}

std::expected<GmfssSplitQuality, Refusal> certify_gmfss_split115(GmfssFusedEngine& engine,
                                                                 const std::stop_token& stop) {
  if (!engine.split115()) return refuse(RefusalCode::ModelMismatch, "GMFSS : route de garde différente");
  auto reference = oracle(stop);
  if (!reference) return std::unexpected(std::move(reference.error()));
  gmfss_trial::Scratch scratch;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking),
                           "GMFSS séparé : voie de garde");
      !ok)
    return std::unexpected(std::move(ok.error()));
  scratch.buffers.resize(10, nullptr);
  std::array<Tensor, 9> inputs;
  for (std::size_t i = 0; i < kInputs.size(); ++i) {
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "GMFSS séparé : garde annulée");
    const Input& d = kInputs[i];
    auto host = make_input(static_cast<int>(i), d);
    const auto bytes = host.size() * sizeof(__half);
    if (bytes_sha(host.data(), bytes) != d.sha)
      return refuse(RefusalCode::ModelMismatch, "GMFSS séparé : dessin de garde différent");
    if (auto ok = cuda_check(cudaMalloc(&scratch.buffers[i], bytes), "GMFSS séparé : entrée de garde"); !ok)
      return std::unexpected(std::move(ok.error()));
    if (auto ok = guard_copy(scratch.buffers[i], host.data(), bytes, cudaMemcpyHostToDevice, scratch.stream,
                             "GMFSS séparé : copie de garde");
        !ok)
      return std::unexpected(std::move(ok.error()));
    inputs[i] = fused_tensor(reinterpret_cast<std::uintptr_t>(scratch.buffers[i]), 0, d.c, d.h, d.w);
  }
  auto& result = scratch.buffers.back();
  constexpr auto bytes = kPixels * sizeof(__half);
  if (auto ok = cuda_check(cudaMalloc(&result, bytes), "GMFSS séparé : sortie de garde"); !ok)
    return std::unexpected(std::move(ok.error()));
  const std::array outputs{fused_tensor(reinterpret_cast<std::uintptr_t>(result), 0, 3, 2 * kH, 2 * kW)};
  auto queued = cuda_check(cudaMemsetAsync(result, 0xff, bytes, scratch.stream), "GMFSS : garde NaN");
  if (queued) queued = engine.enqueue(scratch.stream, nullptr, inputs, outputs);
  auto done = fused_trial::finish_outcome(std::move(queued),
                                          drain_trial(scratch.stream, "GMFSS séparé : fin de garde"));
  if (!done) return std::unexpected(std::move(done.error()));
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "GMFSS séparé : garde annulée");
  std::vector<__half> host(kPixels);
  if (auto ok = guard_copy(host.data(), result, bytes, cudaMemcpyDeviceToHost, scratch.stream,
                           "GMFSS séparé : lecture de garde");
      !ok)
    return std::unexpected(std::move(ok.error()));
  return compare(*reference, host);
}
}  // namespace kirari::gpu::cuda

#else
namespace kirari::gpu::cuda {
bool gmfss_split_certificate_available() noexcept {
  return false;
}
std::expected<GmfssSplitQuality, Refusal> certify_gmfss_split115(GmfssFusedEngine&, const std::stop_token&) {
  return refuse(RefusalCode::FieldMissing, "GMFSS séparé : certificat autonome absent");
}
}  // namespace kirari::gpu::cuda
#endif
