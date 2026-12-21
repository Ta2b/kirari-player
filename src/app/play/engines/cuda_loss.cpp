// The classification of a device loss in playback (cuda_loss.h).
#include "app/play/engines/cuda_loss.h"

#include <array>
#include <cctype>

#include "app/play/ui/visible_error.h"

namespace kirari::app::play {

namespace {

// A name of the list followed by a letter or a digit is another error (cudaErrorIllegalAddressX).
bool names(std::string_view detail, std::string_view error) {
  for (std::size_t at = detail.find(error); at != std::string_view::npos; at = detail.find(error, at + 1)) {
    const std::size_t end = at + error.size();
    if (end == detail.size() || std::isalnum(static_cast<unsigned char>(detail[end])) == 0) return true;
  }
  return false;
}

}  // namespace

CudaFault cuda_fault(std::string_view detail) {
  // The errors the CUDA documentation attributes to the kernel that ran; cudaErrorLaunchFailure is left with
  // the environment: an Xid on a sound kernel returns it too.
  constexpr std::array kKernel{std::string_view("cudaErrorIllegalAddress"),
                               std::string_view("cudaErrorIllegalInstruction"),
                               std::string_view("cudaErrorMisalignedAddress"),
                               std::string_view("cudaErrorInvalidAddressSpace"),
                               std::string_view("cudaErrorInvalidPc"),
                               std::string_view("cudaErrorHardwareStackError"),
                               std::string_view("cudaErrorAssert")};
  for (const std::string_view error : kKernel)
    if (names(detail, error)) return CudaFault::Kernel;
  return detail.find("cudaError") != std::string_view::npos || detail.find("CUDA") != std::string_view::npos
             ? CudaFault::Environment
             : CudaFault::None;
}

LossVerdict classify_loss(const Refusal& lost, const LossFacts& facts) {
  // A lost window surface (screen unplugged) says nothing of the card.
  if (lost.code != RefusalCode::DeviceLost || lost.key == kSurfaceLostKey || !facts.cuda_chain ||
      facts.near_sleep)
    return LossVerdict::LostCard;
  if (!facts.screen_lost && cuda_fault(lost.detail) == CudaFault::Kernel) return LossVerdict::KernelCrash;
  return facts.seen_recently ? LossVerdict::LostTwice : LossVerdict::FirstLoss;
}

}  // namespace kirari::app::play
