#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <format>
#include <vector>

#include "gpu/cuda/backend/cuda_status.h"
#include "gpu/cuda/backend/drba_fused_engine.h"
#include "gpu/cuda/backend/fused_trial_guard.h"
#include "gpu/cuda/backend/gmfss_trial.h"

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
  std::unique_ptr<DrbaTailNative> native;
  FusedScratch scratch;
  FusedCapturedGraphs graphs(3, "DistilDRBA : essai du bloc natif");
  const std::array sizes{elements(x, kInputPitch), elements(y, kTrtPitch), elements(y, kOutputPitch)};
  // Les copies asynchrones de la mire et des résultats peuvent être inachevées sur un refus ; garder
  // aussi la mémoire hôte jusqu'au drain de cette frontière.
  std::vector<__half> mire, reference(sizes[1]), candidate(sizes[2]), rebuilt(sizes[2]);
  const std::array motors{blocks_[kLast].get()};
  // Le flux appartient à check_loaded, mais ni ses capsules ni ses adresses d'essai ne doivent
  // survivre à ces buffers/poids. Drainer aussi le contexte direct du bloc sur tout retour.
  fused_trial::Guard guard(graphs, motors, stream, trial_failure_, "fin du bloc 2 DistilDRBA");
  bool keep = false;
  auto tested = [&]() -> std::expected<std::string, Refusal> {
    cudaError_t result = cudaSuccess;
    native = DrbaTailNative::create(recipe, stream, result);
    if (!native) {
      constexpr std::string_view operation = "DistilDRBA : préparation du bloc natif";
      if (sticky(result)) return std::unexpected(cuda_refusal(result, operation));
      if (const auto lost = clear_error(); lost != cudaSuccess)
        return std::unexpected(lost_refusal(lost, operation));
      return std::unexpected(cuda_refusal(result, operation));
    }
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      if (auto ok = cuda_check(cudaMalloc(&scratch.buffers[i], sizes[i] * sizeof(__half)),
                               "DistilDRBA : tampons de l'essai du bloc 2");
          !ok)
        return std::unexpected(std::move(ok.error()));
    }

    const auto input =
        fused_tensor(reinterpret_cast<std::uintptr_t>(scratch.buffers[0]), 0, x.channels, x.height, x.width);
    const auto output =
        fused_tensor(reinterpret_cast<std::uintptr_t>(scratch.buffers[1]), 0, y.channels, y.height, y.width);
    const auto trt_body = [&](FusedCapturedGraphs::Dispatch& dispatch) {
      return blocks_[kLast]->dispatch_call(dispatch, stream, arena, std::span(&input, 1),
                                           std::span(&output, 1));
    };
    const auto trt_pass = [&] {
      arena->used(this, own_activation_);
      return graphs.direct(trt_body);
    };
    const auto native_pass = [&](bool reuse) {
      return cuda_check(native->enqueue(stream, scratch.buffers[0], scratch.buffers[2], reuse),
                        "DistilDRBA : essai du bloc 2 natif");
    };
    const auto output_at = [&](std::size_t slot, std::vector<__half>& host) -> std::expected<void, Refusal> {
      auto error = cudaMemcpyAsync(host.data(), scratch.buffers[slot], sizes[slot] * sizeof(__half),
                                   cudaMemcpyDeviceToHost, stream);
      if (error == cudaSuccess) error = cudaStreamSynchronize(stream);
      return cuda_check(error, "DistilDRBA : récupération du bloc 2");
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
    TailQuality score{.snr = 200.0};
    for (const int instant : {0, 1}) {
      mire = tail_mire(x.height, x.width, instant);
      if (auto ok = cuda_check(cudaMemcpyAsync(scratch.buffers[0], mire.data(), sizes[0] * sizeof(__half),
                                               cudaMemcpyHostToDevice, stream),
                               "DistilDRBA : mire du bloc 2");
          !ok)
        return std::unexpected(std::move(ok.error()));
      if (auto ok = cuda_check(cudaStreamSynchronize(stream), "DistilDRBA : copie de la mire"); !ok)
        return std::unexpected(std::move(ok.error()));
      if (auto ok = verify_pass(1, trt_pass, reference); !ok) return std::unexpected(std::move(ok.error()));
      if (auto ok = verify_pass(2, [&] { return native_pass(instant != 0); }, candidate); !ok)
        return std::unexpected(std::move(ok.error()));
      if (instant == 1) {
        if (auto ok = verify_pass(2, [&] { return native_pass(false); }, rebuilt); !ok)
          return std::unexpected(std::move(ok.error()));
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

    const auto graph_pass = [&](std::size_t mode) {
      arena->used(this, own_activation_);
      return graphs.launch(stream, arena, FusedCapturedGraphs::Key{.values = {mode}},
                           [&](FusedCapturedGraphs::Dispatch& dispatch) {
                             return mode == 0 ? trt_body(dispatch) : native_pass(mode == 2);
                           });
    };
    // Les trois variantes doivent réellement rejouer AVANT la mesure, sinon la règle historique
    // captures==3 ne permet pas de retenir le bloc. Le Warm asynchrone n'est pas un chrono.
    for (std::size_t mode = 0; mode < 3; ++mode) {
      for (int pass = 0; pass < 4; ++pass) {
        if (auto ok = graph_pass(mode); !ok) return std::unexpected(std::move(ok.error()));
        if (auto ok = cuda_check(cudaStreamSynchronize(stream), "DistilDRBA : chauffe hors chrono"); !ok)
          return std::unexpected(std::move(ok.error()));
      }
      const auto before = graphs.counters();
      if (auto ok = graph_pass(mode); !ok) return std::unexpected(std::move(ok.error()));
      if (auto ok = cuda_check(cudaStreamSynchronize(stream), "DistilDRBA : preuve de rejeu"); !ok)
        return std::unexpected(std::move(ok.error()));
      const auto after = graphs.counters();
      if (after.replays != before.replays + 1 || after.captures != before.captures ||
          after.launch_failures != before.launch_failures ||
          after.capture_failures != before.capture_failures)
        return "DistilDRBA : bloc natif écarté, comparaison de trois graphes non prouvée";
    }
    const auto before = graphs.counters();
    if (before.captures != 3 || before.capture_failures != 0 || before.launch_failures != 0)
      return "DistilDRBA : bloc natif écarté, comparaison de trois graphes non prouvée";
    std::uint64_t submitted = 0;
    const auto timed = gmfss_trial::times(
        stream, 3,
        [&](std::size_t mode) {
          ++submitted;
          return graph_pass(mode);
        },
        gmfss_trial::kPieceRounds);
    if (!timed) return std::unexpected(timed.error());
    const auto after = graphs.counters();
    if (after.replays != before.replays + submitted || after.captures != 3 ||
        after.launch_failures != before.launch_failures || after.capture_failures != before.capture_failures)
      return "DistilDRBA : bloc natif écarté, chrono mêlant direct et graphe refusé";
    const double trt = (*timed)[0], cold = (*timed)[1], reused = (*timed)[2];
    keep = cold <= 1.03 * trt && reused <= 0.95 * trt;
    return std::format(
        "DistilDRBA : bloc natif {}, {:.2f} dB, écarts flot {:.5f} et masque {:.5f}, "
        "TensorRT {:.3f} ms, natif {:.3f} ms, avec réemploi {:.3f} ms",
        keep ? "retenu" : "écarté", score.snr, score.flow, score.mask, trt, cold, reused);
  }();
  auto accepted = fused_trial::finish_outcome(std::move(tested), guard.finish());
  if (!accepted) return std::unexpected(std::move(accepted.error()));
  if (keep) tail_ = std::move(native);  // aucun graphe ou contexte direct d'essai ne garde les E/S
  return std::move(*accepted);
}

}  // namespace kirari::gpu::cuda
