// CUDA error codes as named refusals that cite the call.
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>
#include <expected>
#include <format>
#include <string_view>

#include "core/types.h"

namespace kirari::gpu::cuda {

// The errors that the CUDA documentation describes as leaving the process in an inconsistent state: the
// context is lost, every following CUDA call fails until the process ends. A Windows TDR or an Xid 79 (card
// fallen off the bus) also return cudaErrorUnknown (999), cudaErrorDevicesUnavailable (46) or
// cudaErrorExternalDevice (911); clear_error also recognizes any error that survives being read.
constexpr bool sticky(cudaError_t error) {
  switch (error) {
    case cudaErrorUnknown:
    case cudaErrorDevicesUnavailable:
    case cudaErrorExternalDevice:
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchTimeout:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorLaunchFailure:
    case cudaErrorHardwareStackError:
    case cudaErrorAssert:
    case cudaErrorECCUncorrectable:
    case cudaErrorContextIsDestroyed:
      return true;
    default:
      return false;
  }
}

// A failed runtime call also leaves its code pending on the thread, and every launcher of the module returns
// cudaGetLastError(), the oldest pending code: without this read, a refused allocation would fail the next
// kernel under the allocation's name. A sticky error does not clear and stays visible to the next call.
inline Refusal cuda_refusal(cudaError_t error, std::string_view call) {
  if (!sticky(error)) static_cast<void>(cudaGetLastError());
  if (sticky(error))
    return Refusal{RefusalCode::DeviceLost, std::format("CUDA context lost: restart the player ({}: {})",
                                                        call, cudaGetErrorName(error))};
  // A driver too old for the package's CUDA runtime is not fixed by reinstalling the engine: SdkRejected,
  // which the screen shows as "update the graphics driver".
  if (error == cudaErrorInsufficientDriver)
    return Refusal{
        RefusalCode::SdkRejected,
        std::format("{}: NVIDIA driver too old for the package's CUDA ({})", call, cudaGetErrorName(error))};
  if (error == cudaErrorNoDevice)
    return Refusal{RefusalCode::DeviceUnavailable,
                   std::format("{}: no CUDA card ({})", call, cudaGetErrorName(error))};
  // Full video memory (a game, another player) is shown as such on screen.
  if (error == cudaErrorMemoryAllocation)
    return Refusal{RefusalCode::GpuMemoryExhausted,
                   std::format("{}: video memory full ({})", call, cudaGetErrorName(error))};
  return Refusal{RefusalCode::VendorCallFailed,
                 std::format("{}: {} ({})", call, cudaGetErrorName(error), cudaGetErrorString(error))};
}

// Reads and clears the pending error, except a sticky error, which does not clear: it is returned
// (cudaSuccess otherwise). An error that reading does not clear (returned again at once) is sticky whatever
// its code: it is returned too.
inline cudaError_t clear_error() {
  const cudaError_t error = cudaGetLastError();
  if (error == cudaSuccess || sticky(error)) return error;
  const cudaError_t again = cudaGetLastError();
  return again == error ? error : cudaSuccess;
}

// The refusal of an error read by clear_error: a lost device for a code of the list as for an error that
// survived being read.
inline Refusal lost_refusal(cudaError_t error, std::string_view call) {
  if (sticky(error)) return cuda_refusal(error, call);
  return Refusal{RefusalCode::DeviceLost, std::format("CUDA context lost: restart the player ({}: {}, "
                                                      "error that does not clear)",
                                                      call, cudaGetErrorName(error))};
}

inline std::expected<void, Refusal> cuda_check(cudaError_t error, std::string_view call) {
  if (error == cudaSuccess) return {};
  return std::unexpected(cuda_refusal(error, call));
}

// The refusal of a part of a network that was not made: no kernel takes its layers (cudaErrorInvalidValue),
// or CUDA refused.
inline std::unexpected<Refusal> not_made(cudaError_t error, std::string_view part) {
  if (error == cudaErrorInvalidValue)
    return refuse(RefusalCode::FormatUnsupported, std::format("CUDA {}: outside the kernels", part));
  return std::unexpected(cuda_refusal(error, std::format("CUDA {}", part)));
}

// When a trial fails, keep the initial sticky code before reading the runtime state.
inline Refusal trial_cuda_refusal(cudaError_t error, std::string_view call) {
  if (sticky(error)) return cuda_refusal(error, call);
  if (const auto lost = clear_error(); lost != cudaSuccess) return lost_refusal(lost, call);
  return cuda_refusal(error, call);
}

// Mandatory end of a temporary trial before releasing weights, buffers and graphs. A stream that has not
// proven its end forbids reusing the shared backend, even with a non-sticky code.
inline std::expected<void, Refusal> trial_drain_result(cudaError_t drained, std::string_view call) {
  if (sticky(drained)) return std::unexpected(cuda_refusal(drained, call));
  if (const auto lost = clear_error(); lost != cudaSuccess) return std::unexpected(lost_refusal(lost, call));
  if (drained != cudaSuccess)
    return refuse(RefusalCode::DeviceLost,
                  std::format("{}: end of the CUDA trial not proven ({})", call, cudaGetErrorName(drained)));
  return {};
}

inline std::expected<void, Refusal> drain_trial(cudaStream_t stream, std::string_view call) {
  return stream == nullptr ? std::expected<void, Refusal>{}
                           : trial_drain_result(cudaStreamSynchronize(stream), call);
}

// The trial shares the area of the other lanes; before writing it, their end must be proven too.
inline std::expected<void, Refusal> drain_trial_device(std::string_view call) {
  return trial_drain_result(cudaDeviceSynchronize(), call);
}

// Read-back slot (device, host, done): takes each piece still missing. A partial failure (pinned memory
// refused once) keeps the pieces taken and retries the others at the next ticket, instead of keeping a
// half-ready slot for the whole session.
template <typename Slot>
std::expected<void, Refusal> reserve_readback(Slot& slot, std::size_t bytes) {
  if (slot.device == nullptr) {
    if (auto ok = cuda_check(cudaMalloc(reinterpret_cast<void**>(&slot.device), bytes), "cudaMalloc"); !ok)
      return ok;
  }
  if (slot.host == nullptr) {
    if (auto ok = cuda_check(cudaMallocHost(reinterpret_cast<void**>(&slot.host), bytes), "cudaMallocHost");
        !ok)
      return ok;
  }
  if (slot.done == nullptr)
    return cuda_check(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming), "cudaEventCreate");
  return {};
}

}  // namespace kirari::gpu::cuda
