// What a loss of the device in playback says about our CUDA kernels, without the player: an error that names
// a fault of a kernel (an illegal address, an assert) on a screen that still answers is our crash; a TDR, an
// error of the environment (timeout, 999, ECC) or a loss with the screen is a crash only when it comes back
// with the same chain; a loss seen on waking from sleep is never one (the driver may drop the CUDA context
// there, NVreg_PreserveVideoMemoryAllocations=0). The codes come from gpu/nvidia/cuda_status.h, which names
// the CUDA error in the refusal's detail. The player's side, with the kept lines, is live/chain_verdict.h.
#pragma once

#include <cstdint>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

enum class CudaFault : std::uint8_t {
  None,         // no CUDA error named
  Kernel,       // an error of a kernel: illegal address or instruction, misaligned, invalid PC, assert
  Environment,  // every other sticky error: launch timeout (TDR), unknown (999), ECC, devices unavailable
};
CudaFault cuda_fault(std::string_view detail);

// After waking, the reopened chain meets the buffers the driver dropped: a loss within this delay belongs to
// the sleep, as one seen by after_gap.
inline constexpr std::int64_t kLossAfterSleepUs = 60'000'000;
// In playback or while the reopened chain loads. woke_us: Player::woke_us (0: no waking), on the clock of
// now_us, which counts the sleep.
constexpr bool loss_near_sleep(std::int64_t woke_us, std::int64_t now_us) {
  return woke_us != 0 && now_us - woke_us < kLossAfterSleepUs;
}

struct LossFacts {
  bool cuda_chain = false;     // the chain ran on the CUDA backend
  bool screen_lost = false;    // the screen's device is lost too (a TDR resets the whole adapter)
  bool near_sleep = false;     // seen on waking (after_gap) or within kLossAfterSleepUs of it
  bool seen_recently = false;  // a first loss kept for the same chain (VerdictState::LossSeen)
};

enum class LossVerdict : std::uint8_t {
  LostCard,     // nothing kept: the relaunch replays the chain
  FirstLoss,    // kept as a first loss: the relaunch replays the chain, a second one moves it to Vulkan
  KernelCrash,  // kept as our crash (VerdictState::Crashed): the relaunch plays under Vulkan
  LostTwice,    // kept as a repeated loss (VerdictState::LostTwice): the relaunch plays under Vulkan
};
LossVerdict classify_loss(const Refusal& lost, const LossFacts& facts);

}  // namespace kirari::app::play
