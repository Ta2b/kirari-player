#include "gpu/cuda/backend/drba4k_guard.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/cuda/backend/cuda_status.h"
#include "gpu/cuda/backend/trt_engine.h"
#include "kernels/ref/half.h"
#include "prepare/sha256.h"

namespace kirari::gpu::cuda {
namespace {

constexpr Shape kInput{{1, 7, 2176, 3840}};
constexpr Shape kOutput{{1, 3, 2176, 3840}};
constexpr std::size_t kInputElements = std::size_t{7} * 2176 * 3840;
constexpr std::size_t kOutputElements = std::size_t{3} * 2176 * 3840;
// Empreintes des plans RTX 4070 Ti / TRT 11.3 b99 qualifiés par l'oracle FP32 indépendant.
// Le rapport provient d'IEngineInspector sur le plan chargé, les mires sont identiques au témoin 5/3.
constexpr std::string_view kInspector = "6165c3487abcd1ad9bf360ed7e391e6f6b095b41c537ad4cae692a76a075e9a9";
constexpr std::array<std::string_view, 2> kOutputs{
    "f9c12f42e3e25ee6cbdf774cdbf5b43b784ba2fd25b724181beee0207b5e64bb",
    "9352ff3072e5de18107a17d8e17d6b4bf3f5ee41d7a16c51cc1b7119febf90f3"};
// Certificat candidat 11.5 b63, plan B : même modèle, oracle indépendant et deux mires différentes du 11.3.
constexpr std::string_view kInspector115 = "8e051b8d6d48526cf4b48e154a2a63df5e74830c0a8666e7e964f2eab6563af9";
constexpr std::array<std::string_view, 2> kOutputs115{
    "a226f0257319ed85f0c899b5a5e62cae2bb16844ec065dd3746234928f555960",
    "2a78ff7f110ceccee4bb7c145efe16e043505e994aab79d77c73ce63d16aa32b"};

std::expected<void, Refusal> trial_check(cudaError_t error, std::string_view name) {
  if (error == cudaSuccess) return {};
  return std::unexpected(trial_cuda_refusal(error, name));
}

struct ProbeBuffers {
  std::array<void*, 2> inputs{};
  void* output = nullptr;
  cudaStream_t stream = nullptr;
  ~ProbeBuffers() {
    if (stream != nullptr) cudaStreamDestroy(stream);
    for (void* input : inputs)
      if (input != nullptr) cudaFree(input);
    if (output != nullptr) cudaFree(output);
  }

  std::expected<void, Refusal> allocate() {
    for (void*& input : inputs)
      if (auto ok = trial_check(cudaMalloc(&input, kInputElements * 2), "DistilDRBA 4K : cudaMalloc"); !ok)
        return ok;
    if (auto ok = trial_check(cudaMalloc(&output, kOutputElements * 2), "DistilDRBA 4K : cudaMalloc"); !ok)
      return ok;
    return trial_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "DistilDRBA 4K : stream");
  }
};

void fill_pattern(std::span<std::uint16_t> values, std::string_view name, std::size_t pattern) {
  std::uint32_t state = 2166136261U;
  for (char c : name) state = (state ^ static_cast<unsigned char>(c)) * 16777619U;
  for (std::size_t j = 0; j < values.size(); ++j) {
    state = state * 1664525U + 1013904223U;
    const float value = pattern == 0 ? static_cast<float>(state >> 16U) / 65535.F
                                     : static_cast<float>((j + (j / 4096U) * 17U) % 4096U) / 4095.F;
    values[j] = kernels::ref::float_to_half(value);
  }
}

// Tous les transferts partagent un tampon hôte réutilisé : sa durée de vie ne doit jamais dépendre
// d'une synchronisation dont la fin n'est pas prouvée. Un tel refus rend l'appareil inutilisable.
std::expected<void, Refusal> transfer(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind,
                                      cudaStream_t stream) {
  if (const auto error = cudaMemcpyAsync(dst, src, bytes, kind, stream); error != cudaSuccess) {
    auto refusal = trial_cuda_refusal(error, "DistilDRBA 4K : transfert");
    if (refusal.code != RefusalCode::DeviceLost) {
      if (auto drained = drain_trial(stream, "DistilDRBA 4K : fin du transfert refusé"); !drained)
        return drained;
    }
    return std::unexpected(std::move(refusal));
  }
  return drain_trial(stream, "DistilDRBA 4K : fin du transfert");
}

std::expected<void, Refusal> upload_pattern(const TrtEngine& engine, const ProbeBuffers& buffers,
                                            std::vector<std::uint16_t>& values, std::size_t pattern,
                                            const std::stop_token& stop) {
  values.resize(kInputElements);
  for (std::size_t i = 0; i < buffers.inputs.size(); ++i) {
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "DistilDRBA 4K : contrôle annulé");
    fill_pattern(values, engine.input_names()[i], pattern);
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "DistilDRBA 4K : contrôle annulé");
    if (auto ok = transfer(buffers.inputs[i], values.data(), values.size() * 2, cudaMemcpyHostToDevice,
                           buffers.stream);
        !ok)
      return ok;
  }
  return {};
}

std::expected<void, Refusal> run_pattern(TrtEngine& engine, const ProbeBuffers& buffers,
                                         std::vector<std::uint16_t>& values, std::size_t pattern,
                                         std::string_view expected, const std::stop_token& stop) {
  if (auto ok = upload_pattern(engine, buffers, values, pattern, stop); !ok) return ok;
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "DistilDRBA 4K : contrôle annulé");
  const std::array<Tensor, 2> inputs{
      {{.shape = kInput, .handle = reinterpret_cast<std::uintptr_t>(buffers.inputs[0])},
       {.shape = kInput, .handle = reinterpret_cast<std::uintptr_t>(buffers.inputs[1])}}};
  const std::array<Tensor, 1> outputs{
      {{.shape = kOutput, .handle = reinterpret_cast<std::uintptr_t>(buffers.output)}}};
  if (auto ok = engine.enqueue_plain(buffers.stream, nullptr, inputs, outputs); !ok) {
    if (ok.error().code != RefusalCode::DeviceLost) {
      if (auto drained = drain_trial(buffers.stream, "DistilDRBA 4K : fin de l'essai refusé"); !drained)
        return drained;
    }
    return ok;
  }
  values.resize(kOutputElements);
  if (auto ok =
          transfer(values.data(), buffers.output, values.size() * 2, cudaMemcpyDeviceToHost, buffers.stream);
      !ok)
    return ok;
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "DistilDRBA 4K : contrôle annulé");
  prepare::Sha256 hash;
  hash.update(std::as_bytes(std::span<const std::uint16_t>(values)));
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "DistilDRBA 4K : contrôle annulé");
  if (hash.hex() != expected)
    return refuse(RefusalCode::ModelMismatch, "DistilDRBA 4K : mire numérique différente du plan qualifié");
  return {};
}

std::expected<void, Refusal> check_compact(TrtEngine& engine, const std::stop_token& stop,
                                           std::string_view inspector,
                                           const std::array<std::string_view, 2>& outputs) {
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "DistilDRBA 4K : contrôle annulé");
  if (engine.input_names().size() != 2 || engine.output_names().size() != 1 ||
      engine.input_shape(0) != kInput || engine.input_shape(1) != kInput ||
      engine.output_shape(0) != kOutput || engine.input_pitch(0) != 0 || engine.input_pitch(1) != 0 ||
      engine.output_pitch(0) != 0)
    return refuse(RefusalCode::ModelMismatch, "DistilDRBA 4K : liaisons différentes du plan qualifié");
  const auto report = engine.inspector_sha256();
  if (!report) return std::unexpected(report.error());
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "DistilDRBA 4K : contrôle annulé");
  if (*report != inspector)
    return refuse(RefusalCode::ModelMismatch, "DistilDRBA 4K : tactiques différentes du plan qualifié");
  try {
    ProbeBuffers buffers;
    if (auto ok = buffers.allocate(); !ok) return ok;
    std::vector<std::uint16_t> values;
    for (std::size_t pattern = 0; pattern < outputs.size(); ++pattern)
      if (auto ok = run_pattern(engine, buffers, values, pattern, outputs[pattern], stop); !ok) return ok;
  } catch (const std::bad_alloc&) {
    return refuse(RefusalCode::BuilderFailed,
                  "DistilDRBA 4K : mémoire hôte insuffisante pour la vérification");
  }
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "DistilDRBA 4K : contrôle annulé");
  return {};
}

}  // namespace

std::expected<void, Refusal> check_drba4k_compact(TrtEngine& engine, const std::stop_token& stop) {
  return check_compact(engine, stop, kInspector, kOutputs);
}

std::expected<void, Refusal> check_drba4k_compact_115(TrtEngine& engine, const std::stop_token& stop) {
  return check_compact(engine, stop, kInspector115, kOutputs115);
}

}  // namespace kirari::gpu::cuda
