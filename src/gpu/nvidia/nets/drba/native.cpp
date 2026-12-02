#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <format>
#include <vector>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/drba/engine.h"
#include "gpu/nvidia/verdict/fixed_choice.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"
#include "gpu/nvidia/verdict/gmfss_trial.h"

namespace kirari::gpu::cuda {
namespace {

constexpr int kInputPitch = 112;
constexpr int kTrtPitch = 56;
constexpr int kUsedChannels = 20;
constexpr int kOutputPitch = DrbaTailNative::kOutputPitch;

struct TailQuality {
  double snr = 0;
  double flow = 0;
  double mask = 0;
};

TailQuality tail_quality(std::span<const __half> reference, std::span<const __half> result) {
  double square = 0, power = 0, flow = 0, mask = 0;
  const std::size_t cells = result.size() / kOutputPitch;
  for (std::size_t px = 0; px < cells; ++px) {
    for (std::size_t c = 0; c < kUsedChannels; ++c) {
      const double a = __half2float(reference[px * kTrtPitch + c]);
      const double b = __half2float(result[px * kOutputPitch + c]);
      if (!std::isfinite(a) || !std::isfinite(b)) return {.snr = -1.0, .flow = 1.0, .mask = 1.0};
      const double error = a - b;
      power += a * a;
      square += error * error;
      auto& worst = c < 16 ? flow : mask;
      worst = std::max(worst, std::abs(error));
    }
  }
  return {.snr = square == 0.0 ? 200.0 : 10.0 * std::log10(power / square), .flow = flow, .mask = mask};
}

bool same_tail_fields(std::span<const __half> candidate, std::span<const __half> rebuilt) {
  for (std::size_t i = 0; i < candidate.size(); ++i)
    if (i % kOutputPitch < kUsedChannels && __half_as_ushort(candidate[i]) != __half_as_ushort(rebuilt[i]))
      return false;
  return true;
}

// Les mêmes 48 canaux fixes, puis un autre instant pour les entrées mobiles.
std::vector<__half> tail_mire(int height, int width, int instant) {
  std::vector<__half> data(static_cast<std::size_t>(height) * static_cast<std::size_t>(width) * kInputPitch);
  std::size_t index = 0;
  const float shift = static_cast<float>(instant) * 3.0F;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      for (int c = 0; c < kInputPitch; ++c) {
        float v = 0.0F;
        if (c < 109) {
          const float dx = static_cast<float>(x) + (c >= 57 ? shift : 0.0F);
          v = gmfss_trial::drawing(dx, static_cast<float>(y), c % 3, 0.0F);
          if (c >= 9 && c != 95) v = (v - 0.5F) * 0.5F;
          if (c == 95) v = 0.625F + static_cast<float>(instant) * 0.75F;
        }
        data[index++] = __float2half_rn(v);
      }
    }
  }
  return data;
}

struct TrialDrain {
  cudaStream_t stream;
  ~TrialDrain() { static_cast<void>(cudaStreamSynchronize(stream)); }
};

}  // namespace

std::expected<std::string, Refusal> DrbaFusedEngine::try_native_tail(
    cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
    std::span<const RifeNativeConv> recipe) {
  constexpr int kLast = kernels::kDrbaFusedBlocks - 1;
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(plan_, kLast, height_, width_);
  const kernels::DrbaFusedDims y = kernels::drba_fused_y(plan_, kLast, height_, width_);
  const auto elements = [](kernels::DrbaFusedDims dims, int pitch) {
    return static_cast<std::size_t>(dims.width) * static_cast<std::size_t>(dims.height) *
           static_cast<std::size_t>(pitch);
  };
  cudaError_t result = cudaSuccess;
  auto native = DrbaTailNative::create(recipe, stream, result);
  const auto reject = [&](Refusal reason) -> std::expected<std::string, Refusal> {
    auto drained = drain_trial(stream, "DistilDRBA : fin de l'essai du bloc natif");
    return fused_trial::finish_outcome(
        std::expected<std::string, Refusal>(std::unexpected(std::move(reason))), std::move(drained));
  };
  if (!native) return reject(trial_cuda_refusal(result, "DistilDRBA : préparation du bloc natif"));
  FusedScratch scratch;
  FusedGraphs graphs(3, "DistilDRBA : essai du bloc natif");
  const TrialDrain drain{stream};
  const std::array sizes{elements(x, kInputPitch), elements(y, kTrtPitch), elements(y, kOutputPitch)};
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    if (auto ok = cuda_check(cudaMalloc(&scratch.buffers[i], sizes[i] * sizeof(__half)),
                             "DistilDRBA : tampons de l'essai du bloc 2");
        !ok)
      return reject(std::move(ok.error()));
  }

  const auto input =
      fused_tensor(reinterpret_cast<std::uintptr_t>(scratch.buffers[0]), 0, x.channels, x.height, x.width);
  const auto output =
      fused_tensor(reinterpret_cast<std::uintptr_t>(scratch.buffers[1]), 0, y.channels, y.height, y.width);
  const auto trt_pass = [&] {
    return blocks_[kLast]->enqueue_plain(stream, arena, std::span(&input, 1), std::span(&output, 1));
  };
  const auto native_pass = [&](bool reuse) {
    return cuda_check(native->enqueue(stream, scratch.buffers[0], scratch.buffers[2], reuse),
                      "DistilDRBA : essai du bloc 2 natif");
  };
  const auto output_at = [&](std::size_t slot, std::vector<__half>& host) -> std::expected<void, Refusal> {
    auto error = cudaMemcpyAsync(host.data(), scratch.buffers[slot], sizes[slot] * sizeof(__half),
                                 cudaMemcpyDeviceToHost, stream);
    if (error != cudaSuccess)
      return std::unexpected(trial_cuda_refusal(error, "DistilDRBA : récupération du bloc 2"));
    return drain_trial(stream, "DistilDRBA : récupération du bloc 2");
  };
  const auto verify_pass = [&](std::size_t slot, auto&& pass, std::vector<__half>& host) {
    // Une valeur de sortie oubliée doit rester non finie, même si une passe précédente l'avait écrite.
    if (auto ok =
            cuda_check(cudaMemsetAsync(scratch.buffers[slot], 0xFF, sizes[slot] * sizeof(__half), stream),
                       "DistilDRBA : sortie d'essai du bloc 2 à NaN");
        !ok)
      return ok;
    if (auto ok = pass(); !ok) return ok;
    return output_at(slot, host);
  };
  std::vector<__half> reference(sizes[1]), candidate(sizes[2]), rebuilt(sizes[2]);
  TailQuality score{.snr = 200.0};
  for (const int instant : {0, 1}) {
    const auto mire = tail_mire(x.height, x.width, instant);
    if (auto ok = cuda_check(cudaMemcpyAsync(scratch.buffers[0], mire.data(), sizes[0] * sizeof(__half),
                                             cudaMemcpyHostToDevice, stream),
                             "DistilDRBA : mire du bloc 2");
        !ok)
      return reject(std::move(ok.error()));
    if (auto ok = drain_trial(stream, "DistilDRBA : copie de la mire"); !ok)
      return reject(std::move(ok.error()));
    if (auto ok = verify_pass(1, trt_pass, reference); !ok) return reject(std::move(ok.error()));
    if (auto ok = verify_pass(2, [&] { return native_pass(instant != 0); }, candidate); !ok)
      return reject(std::move(ok.error()));
    if (instant == 1) {
      if (auto ok = verify_pass(2, [&] { return native_pass(false); }, rebuilt); !ok)
        return reject(std::move(ok.error()));
      if (!same_tail_fields(candidate, rebuilt))
        return "DistilDRBA : bloc natif écarté, réemploi différent du recalcul";
    }
    const auto quality = tail_quality(reference, candidate);
    score.snr = std::min(score.snr, quality.snr);
    score.flow = std::max(score.flow, quality.flow);
    score.mask = std::max(score.mask, quality.mask);
  }
  if (!(score.snr >= 50.0) || std::max(score.flow, score.mask) > 0.0625)
    return std::format("DistilDRBA : bloc natif écarté, SNR {:.2f} dB, écarts flot {:.5f} et masque {:.5f}",
                       score.snr, score.flow, score.mask);

  const auto timed = gmfss_trial::times(
      stream, 3,
      [&](std::size_t mode) {
        return graphs.launch(stream, FusedGraphs::Key{mode},
                             [&] { return mode == 0 ? trt_pass() : native_pass(mode == 2); });
      },
      gmfss_trial::kPieceRounds);
  if (!timed) return reject(timed.error());
  const double trt = (*timed)[0], cold = (*timed)[1], reused = (*timed)[2];
  // Sur une architecture fixée (verdict/fixed_choice.h), les temps ne décident plus : seuls la justesse
  // et la capture des graphes comptent, pour que l'image ne change pas d'un lancement à l'autre.
  const bool fast = native_choice_fixed() || (cold <= 1.03 * trt && reused <= 0.95 * trt);
  const bool keep = graphs.counters().captures == 3 && fast;
  if (keep) tail_ = std::move(native);
  return std::format(
      "DistilDRBA : bloc natif {}, {:.2f} dB, écarts flot {:.5f} et masque {:.5f}, "
      "TensorRT {:.3f} ms, natif {:.3f} ms, avec réemploi {:.3f} ms",
      keep ? "retenu" : "écarté", score.snr, score.flow, score.mask, trt, cold, reused);
}

// La dernière passe de l'essai complet a rempli le cache natif sur ce même flux.
std::expected<void, Refusal> DrbaFusedEngine::verify_glue(cudaStream_t stream,
                                                          const std::shared_ptr<SharedActivations>& arena,
                                                          std::span<const Tensor> inputs,
                                                          std::span<const Tensor> outputs) {
  if (!packed_tail_ || plan_.tail != 4 || height_ != 1088 || width_ != 1920) return {};
  constexpr int last = kernels::kDrbaFusedBlocks - 1;
  const auto y = kernels::drba_fused_y(plan_, last, height_, width_);
  const std::size_t elements =
      static_cast<std::size_t>(y.width) * static_cast<std::size_t>(y.height) * kOutputPitch;
  const std::size_t bytes = elements * sizeof(__half);
  auto* const output = static_cast<std::byte*>(arena->data()) + scratch_offset_ + layout_.y[last];
  const auto fetch = [&](std::vector<__half>& host, bool reuse) -> std::expected<void, Refusal> {
    if (auto ok = cuda_check(cudaMemsetAsync(output, 0xFF, bytes, stream), "DistilDRBA : sentinelles Y2");
        !ok)
      return ok;
    if (auto ok = run(stream, arena, inputs, outputs, reuse, true); !ok) {
      return fused_trial::finish_outcome(std::move(ok),
                                         drain_trial(stream, "DistilDRBA : fin de l'essai de colle"));
    }
    auto result = cudaMemcpyAsync(host.data(), output, bytes, cudaMemcpyDeviceToHost, stream);
    if (result == cudaSuccess) return drain_trial(stream, "DistilDRBA : relire Y2 pour l'essai de colle");
    auto failed = fused_trial::Result(std::unexpected(trial_cuda_refusal(result, "DistilDRBA : relire Y2")));
    return fused_trial::finish_outcome(std::move(failed),
                                       drain_trial(stream, "DistilDRBA : fin de l'essai de colle"));
  };

  std::vector<__half> reference(elements), candidate(elements);
  const auto written = [](std::span<const __half> values) {
    for (std::size_t i = 0; i < values.size(); ++i)
      if (i % kOutputPitch < kUsedChannels && !std::isfinite(__half2float(values[i]))) return false;
    return true;
  };
  const auto try_mode = [&](bool& enabled, bool reuse) {
    enabled = true;
    auto result = fetch(candidate, reuse);
    enabled = result && same_tail_fields(reference, candidate);
    return result;
  };

  if (auto ok = fetch(reference, true); !ok) return ok;
  if (!written(reference)) return {};
  if (auto ok = try_mode(hot_glue_, true); !ok || !hot_glue_) return ok;
  if (auto ok = try_mode(hot_xor_, true); !ok || !hot_xor_) return ok;
  if (auto ok = fetch(reference, false); !ok) return ok;
  if (!written(reference)) return {};
  if (auto ok = try_mode(cold_glue_, false); !ok || !cold_glue_) return ok;
  // Le graphe suivant pourra reprendre les sommes écrites par la fusion froide.
  auto reused = fetch(candidate, true);
  cold_glue_ = reused && same_tail_fields(reference, candidate);
  return reused;
}

}  // namespace kirari::gpu::cuda
