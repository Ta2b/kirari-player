// A device lost in playback with a CUDA chain: what is held against our kernels
// (app/play/engines/cuda_loss.h).
#include "app/play/engines/cuda_loss.h"

#include <string>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

// The refusal gpu/nvidia/cuda_status.h builds for a sticky error.
Refusal cuda_lost(const char* error) {
  return Refusal{RefusalCode::DeviceLost,
                 std::string("CUDA context lost: restart the player (cudaStreamSynchronize: ") + error + ")"};
}

TEST_CASE("CUDA loss: the error named in the refusal says a kernel fault or the environment",
          "[app][cuda_loss]") {
  CHECK(cuda_fault(cuda_lost("cudaErrorIllegalAddress").detail) == CudaFault::Kernel);
  CHECK(cuda_fault(cuda_lost("cudaErrorMisalignedAddress").detail) == CudaFault::Kernel);
  CHECK(cuda_fault(cuda_lost("cudaErrorAssert").detail) == CudaFault::Kernel);
  CHECK(cuda_fault(cuda_lost("cudaErrorLaunchTimeout").detail) == CudaFault::Environment);
  CHECK(cuda_fault(cuda_lost("cudaErrorUnknown").detail) == CudaFault::Environment);
  CHECK(cuda_fault(cuda_lost("cudaErrorECCUncorrectable").detail) == CudaFault::Environment);
  CHECK(cuda_fault(cuda_lost("cudaErrorDevicesUnavailable").detail) == CudaFault::Environment);
  CHECK(cuda_fault("CUDA context lost: restart the player (x: cudaErrorIllegalAddressX, error that does not "
                   "clear)") == CudaFault::Environment);
  CHECK(cuda_fault("vkQueueSubmit: VK_ERROR_DEVICE_LOST") == CudaFault::None);
}

TEST_CASE("CUDA loss: a CUDA context lost on waking from sleep is not our crash (E52-01)",
          "[app][cuda_loss]") {
  const Refusal lost = cuda_lost("cudaErrorIllegalAddress");
  CHECK(classify_loss(lost, {.cuda_chain = true, .near_sleep = true}) == LossVerdict::LostCard);
  CHECK(classify_loss(lost, {.cuda_chain = true, .near_sleep = true, .seen_recently = true}) ==
        LossVerdict::LostCard);
  // The same error away from a sleep, on a screen that answers: our kernels.
  CHECK(classify_loss(lost, {.cuda_chain = true}) == LossVerdict::KernelCrash);
}

TEST_CASE("CUDA loss: the minute that follows a waking belongs to the sleep", "[app][cuda_loss]") {
  constexpr std::int64_t kWokeUs = 7'200'000'000;
  CHECK(loss_near_sleep(kWokeUs, kWokeUs + 2'000'000));
  CHECK(loss_near_sleep(kWokeUs, kWokeUs + kLossAfterSleepUs - 1));
  CHECK_FALSE(loss_near_sleep(kWokeUs, kWokeUs + kLossAfterSleepUs));
  CHECK_FALSE(loss_near_sleep(0, 2'000'000));  // no waking, right after the machine started
}

TEST_CASE("CUDA loss: a TDR is remembered, and moves the chain on its second time (E52-02, E57-01)",
          "[app][cuda_loss]") {
  // The adapter reset: the screen is lost too, whatever the error says.
  const Refusal screen{RefusalCode::DeviceLost, "vkQueueSubmit: VK_ERROR_DEVICE_LOST"};
  CHECK(classify_loss(screen, {.cuda_chain = true, .screen_lost = true}) == LossVerdict::FirstLoss);
  CHECK(classify_loss(screen, {.cuda_chain = true, .screen_lost = true, .seen_recently = true}) ==
        LossVerdict::LostTwice);
  CHECK(classify_loss(cuda_lost("cudaErrorIllegalAddress"), {.cuda_chain = true, .screen_lost = true}) ==
        LossVerdict::FirstLoss);
  // A timeout on a screen that answers (a game holds the GPU): not kept as our crash at once.
  const Refusal timeout = cuda_lost("cudaErrorLaunchTimeout");
  CHECK(classify_loss(timeout, {.cuda_chain = true}) == LossVerdict::FirstLoss);
  CHECK(classify_loss(timeout, {.cuda_chain = true, .seen_recently = true}) == LossVerdict::LostTwice);
}

TEST_CASE("CUDA loss: outside CUDA or without a lost device, nothing is held", "[app][cuda_loss]") {
  CHECK(classify_loss(cuda_lost("cudaErrorIllegalAddress"), {.cuda_chain = false}) == LossVerdict::LostCard);
  CHECK(classify_loss(Refusal{RefusalCode::GpuMemoryExhausted, "cudaMalloc"}, {.cuda_chain = true}) ==
        LossVerdict::LostCard);
  // A window surface lost (screen unplugged) is the screen's, not the card's.
  const Refusal surface{
      .code = RefusalCode::DeviceLost, .detail = "window surface lost", .key = "surface-lost"};
  CHECK(classify_loss(surface, {.cuda_chain = true, .seen_recently = true}) == LossVerdict::LostCard);
}

}  // namespace
}  // namespace kirari::app::play
