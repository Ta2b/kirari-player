// L'essai de l'encodeur hybride de RIFE Lite (rife_native_trial.h).
#include "gpu/nvidia/verdict/rife_native_trial.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <format>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/rife/mix_choice.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"

namespace kirari::gpu::cuda {
namespace {

// Passes d'un morceau par graphe.
constexpr int kReps = 2;

std::unexpected<Refusal> failed(cudaError_t error, const char* step) {
  return std::unexpected(trial_cuda_refusal(error, std::format("RIFE natif : essai par morceau ({})", step)));
}

}  // namespace

RifeNativeTrial::RifeNativeTrial(RifeFusedEngine& engine, cudaStream_t stream,
                                 std::shared_ptr<SharedActivations> shared, const Tensor& input)
    : engine_(engine), stream_(stream), shared_(std::move(shared)), input_(input) {}

std::expected<std::string, Refusal> RifeNativeTrial::hybrid_encoder() {
  const auto plane = static_cast<std::size_t>(engine_.height_) * static_cast<std::size_t>(engine_.width_);
  const Tensor pair = input_;
  for (const std::size_t off : {std::size_t{0}, 6 * plane}) {
    input_.offset = pair.offset + off;
    engine_.encode_hybrid_ = false;
    auto trt = output(0, nullptr);
    if (!trt) return std::unexpected(std::move(trt.error()));
    engine_.encode_hybrid_ = true;
    auto hybrid = output(0, nullptr);
    if (!hybrid) return std::unexpected(std::move(hybrid.error()));
    if (!std::ranges::equal(*trt, *hybrid, [](float a, float b) {
          return std::isfinite(a) && std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
        }))
      return refuse(RefusalCode::FormatUnsupported, "l'encodage diffère de TensorRT");
  }
  input_ = pair;
  // Sans chrono (ADR 0017 §10.4) : les mêmes codes que TensorRT, et un graphe qui se capture.
  engine_.encode_hybrid_ = true;
  auto graph = capture(0, nullptr, "hybride");
  if (!graph) return std::unexpected(std::move(graph.error()));
  if (!*graph) return refuse(RefusalCode::FormatUnsupported, "graphe de l'encodeur hybride refusé");
  return std::format("RIFE Lite : encodeur hybride retenu, {} codes identiques à TensorRT, sans chrono",
                     8 * plane);
}

std::string RifeNativeTrial::piece_name(int piece) {
  return rife_mix::piece_name(piece);
}

RifeNativeTrial::Io RifeNativeTrial::io(int piece) const {
  auto* base = static_cast<std::byte*>(shared_->data()) + engine_.scratch_offset_;
  if (piece == 0) return {.in = fused_address(input_), .out = base + engine_.layout_.encode};
  const auto k = static_cast<std::size_t>(piece - 1);
  return {.in = base + engine_.layout_.x[k], .out = base + engine_.layout_.y[k]};
}

std::expected<std::vector<float>, Refusal> RifeNativeTrial::output(int piece, const RifeNativeNet* net) {
  auto queued = engine_.run_piece(stream_, shared_, input_, piece, net);
  auto checked =
      fused_trial::finish_outcome(std::move(queued), drain_trial(stream_, "RIFE natif : fin de la passe"));
  if (!checked) return std::unexpected(std::move(checked.error()));
  // L'encodage : 4 plans ; Y_k : par pixel au pas HWC8, dont les canaux de rembourrage sont écartés.
  const int h = engine_.height_;
  const int w = engine_.width_;
  const kernels::FusedDims y = piece == 0 ? kernels::FusedDims{.channels = 4, .height = h, .width = w}
                                          : kernels::rife_fused_y(engine_.plan_, piece - 1, h, w);
  const int pitch = piece == 0 ? 1 : engine_.pitch(y.channels);
  const auto pixels = static_cast<std::size_t>(y.height) * static_cast<std::size_t>(y.width);
  const std::size_t stored = piece == 0 ? 4 * pixels : static_cast<std::size_t>(pitch) * pixels;
  std::vector<__half> half(stored);
  if (const cudaError_t e = cudaMemcpy(half.data(), io(piece).out, stored * 2, cudaMemcpyDeviceToHost);
      e != cudaSuccess)
    return failed(e, "copie");
  if (piece == 0) {
    std::vector<float> out(stored);
    std::ranges::transform(half, out.begin(), [](__half v) { return __half2float(v); });
    return out;
  }
  std::vector<float> out;
  out.reserve(static_cast<std::size_t>(y.channels) * pixels);
  for (std::size_t q = 0; q < pixels; ++q)
    for (int c = 0; c < y.channels; ++c)
      out.push_back(__half2float(half[q * static_cast<std::size_t>(pitch) + static_cast<std::size_t>(c)]));
  return out;
}

std::expected<RifeNativeTrial::Exec, Refusal> RifeNativeTrial::capture(int piece, const RifeNativeNet* net,
                                                                       std::string_view who) {
  cudaGraph_t graph = nullptr;
  std::expected<void, Refusal> queued;
  cudaError_t e = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
  if (e == cudaSuccess) {
    for (int r = 0; r < kReps && queued; ++r)
      queued = engine_.run_piece(stream_, shared_, input_, piece, net);
    e = cudaStreamEndCapture(stream_, &graph);  // termine aussi une capture invalidée
  }
  cudaGraphExec_t exec = nullptr;
  if (queued && e == cudaSuccess) e = cudaGraphInstantiate(&exec, graph, 0);
  if (graph != nullptr) static_cast<void>(cudaGraphDestroy(graph));
  if (queued && e == cudaSuccess) return Exec(exec);
  // Une capture refusée sans perte du contexte : un graphe nul, et une note.
  if (sticky(e)) return failed(e, "capture");
  if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
    return std::unexpected(lost_refusal(lost, "RIFE natif : capture de l'essai"));
  if (!queued && fused_trial::fatal(queued.error().code)) return std::unexpected(std::move(queued.error()));
  notes_.push_back(std::format("RIFE natif : {} sans graphe par {} (capture refusée : {})", piece_name(piece),
                               who, queued ? cudaGetErrorName(e) : queued.error().detail));
  return Exec(nullptr);
}

}  // namespace kirari::gpu::cuda
