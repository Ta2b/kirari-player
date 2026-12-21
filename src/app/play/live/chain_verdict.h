// The verdict of the native CUDA kernels in the chain (engines/verdict_judge.h): every network loaded under
// CUDA (SPAN, TemporalFix, RIFE and its half-size pass, DistilDRBA, GMFSS) runs the verdict's frames through
// the calls of playback (engines/verdict_probes.h: SPAN's ring write and moving tiles included), and its
// output is compared with the same model under Vulkan in reference mode, at the same size. A refusal moves
// the whole chain to Vulkan, says so in the log, on screen and in the report, and is kept so as not to start
// again at each opening; a refusal kept for SPAN is read as soon as SPAN is loaded, before the other
// networks.
//
// A design choice, kept on measurement for SPAN: the verdict runs at opening, before playback, and not on a
// separate thread once playback has started. SPAN alone, cold: 1.1 s in 1080p and 0.7 s in 720p on an RTX
// 4070 Ti. Each other network adds the build of its Vulkan reference (its pieces cached on the disk like any
// Vulkan engine) and a few passes: not measured, paid once per verdict key (card, driver, module, model,
// size); a known key costs a read of kernel-verdicts.tsv. The references are built and run one network at a
// time in one Vulkan instance, each released before the next, so that the video memory holds one reference
// network beside the CUDA chain.
#pragma once

#include <expected>
#include <string_view>

#include "app/play/engines/verdict_judge.h"
#include "app/play/live/chain_setup.h"
#include "app/play/ui/visible_error.h"  // kCudaCrashKey

namespace kirari::app::play {

// The refusal prepare_chain_once returns after moving the chain to Vulkan: prepare_chain starts the round
// again on the Vulkan library, without remembering any stage refusal.
inline constexpr std::string_view kVerdictMovedKey = "kernel-verdict-moved";

// A refusal kept for c's SPAN on this card: read right after SPAN loads, before the other networks load for
// nothing under CUDA. False outside CUDA.
bool span_refusal_kept(Player& p, const gpu::BackendInit& init, const ChainEngines& c);

// The verdict of every network of c (loaded), with the log, the report's "Kernel verdict" fact, and the
// notice when no reference could be built; a crash kept for this chain (keep_cuda_loss) refuses it at once.
// Skipped outside the CUDA backend.
ChainJudgement check_chain_kernels(Player& p, const gpu::BackendInit& init, const ChainEngines& c,
                                   const PlaySettings& settings);

// A device lost in playback with a CUDA chain (engines/cuda_loss.h for the rules): kept under the chain's
// crash key (card, driver, module, SPAN model, work size, the networks under CUDA) as our kernels' crash,
// as a loss seen twice, or as a first loss; nothing for a loss near a sleep (near_sleep) or outside CUDA.
// True when the relaunch, which the dead CUDA context requires, must play this chain under Vulkan instead of
// losing the device again (kCudaCrashKey). The kept crash expires (kernel_verdict.h), and "Retry" forgets it
// (forget_kept_refusals).
bool keep_cuda_loss(const Player& p, const ChainEngines& c, const Refusal& lost, bool near_sleep);

// "Retry": the refusals, crashes and losses kept in kernel-verdicts.tsv are forgotten; the passed verdicts
// stay. Said in the log.
void forget_kept_refusals(const Player& p);

// The chain released (its engines, then its CUDA backend), a Vulkan backend created for the next round in
// p.spare_backend, p.library moved to Vulkan, the notice and the report's facts set (refused: what refused).
// Refusals: no Vulkan installed, or it refuses the device; c is then left as it was.
std::expected<void, Refusal> move_chain_to_vulkan(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                                  const ChainJudgement& refused);

}  // namespace kirari::app::play
