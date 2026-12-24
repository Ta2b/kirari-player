// The verdict of the native CUDA kernels in the chain (engines/verdict_judge.h): every network loaded under
// CUDA (SPAN, TemporalFix at half and full size, RIFE image and motion, DistilDRBA, GMFSS) runs the verdict's
// frames through the calls of playback (engines/verdict_probes.h: SPAN's ring write and moving tiles
// included), and its output is compared with the same model under Vulkan in reference mode, at the same size.
// A refusal moves the whole chain to Vulkan, says so in the log, on screen and in the report, and is kept so
// as not to start again at each opening; a refusal kept for SPAN is read as soon as SPAN is loaded, before
// the other networks.
//
// A design choice, kept on measurement: the verdict runs at opening, before playback, and not on a separate
// thread once playback has started. In 1080p, on an L4 with 12 processors, RIFE 4.25 takes 0.8 s for the
// reference's frames and passes, 0.3 s for CUDA's and 0.07 s to compare them; SPAN's reference, 0.5 s. Each
// network adds the build of its Vulkan reference (its pieces cached on the disk like any Vulkan engine). All
// this is paid once per verdict key (card, driver, module, model, size); a known key costs a read of
// kernel-verdicts.tsv. The references are built and run one network at a time in one Vulkan instance, each
// released before the next, so that the video memory holds one reference network beside the CUDA chain.
#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/engines/verdict_judge.h"
#include "app/play/live/chain_setup.h"
#include "app/play/ui/visible_error.h"  // kCudaCrashKey

namespace kirari::app::play {

// The refusal prepare_chain_once returns after moving the chain to Vulkan: prepare_chain starts the round
// again on the Vulkan library, without remembering any stage refusal.
inline constexpr std::string_view kVerdictMovedKey = "kernel-verdict-moved";

// --- Without the player ---

// What the verdict judges: SPAN (native and ingest empty), a native network loaded under CUDA, or the
// ingestion of the source's frames.
struct JudgedNetwork {
  VerdictNetwork network;
  std::optional<NativeNetwork> native;
  std::optional<IngestProbe> ingest;
};
// The networks of c to judge, each under base (card, driver, module, trials, bench) with its own network,
// model and size: every native network, none left unjudged.
struct VerdictPlan {
  std::vector<JudgedNetwork> networks;
};
// The warp playback gives the motion networks (ChainEngines::upscale): Catmull-Rom with cubic_warp when
// motion RIFE is loaded; no slot.
WarpPlay played_warp(const ChainEngines& c, const PlaySettings& settings);
// The reference's play on the CUDA side: the same, plus the ring slot. Both sides must give the same shots,
// or judge_networks refuses the network.
WarpPlay cuda_side(const WarpPlay& reference, const RingSlotDesc* slot);
// The ingestion as playback makes it for c: frames of the decoded source (width × height, color) into c's
// work size, with the downscale filter and, SPAN loaded, the debanding of settings. planar: the format of a
// source that NVDEC does not take.
IngestProbe played_ingest(const ChainEngines& c, const PlaySettings& settings, int width, int height,
                          const ColorInfo& color, std::optional<PixelFormat> planar = std::nullopt);
// A motion network judged through Catmull-Rom has its own key ("rife-motion-cubic"). ingest: the ingestion
// judged too, its settings in its key.
VerdictPlan plan_verdict(const KernelVerdictKey& base, const ChainEngines& c, const WarpPlay& play = {},
                         const std::optional<IngestProbe>& ingest = std::nullopt);

// The report's "Kernel verdict" fact: each judged network and its outcome (result, in plan's order).
std::string verdict_fact(const VerdictPlan& plan, const ChainJudgement& result);

// The opening's answer to a judgement: true when the chain must move to Vulkan (move_chain_to_vulkan).
bool moves_to_vulkan(const ChainJudgement& judged);
// The stage a refused verdict takes away when Vulkan cannot take the chain over: SPAN, and TemporalFix alone
// (StageFailure::temporal_fix), in the upscaling stage; RIFE, DistilDRBA and GMFSS in the interpolation.
// Nothing for the ingestion or a kept crash, which no stage carries.
std::optional<StageFailure> refused_stage(const VerdictPlan& plan, const ChainJudgement& judged);

// What the opening does once the verdict has moved the chain to Vulkan. In playback with a preset, the chain
// is derived again for Vulkan's tier (run_chain reopens it rederived): the CUDA tier is not prepared under
// Vulkan first, only to be thrown away. Custom, the export and the benchmark keep the requested chain: the
// same round again on Vulkan.
enum class AfterVulkanMove : std::uint8_t { SameRound, Rederive };
AfterVulkanMove after_vulkan_move(const PlaySettings& settings, bool playback);
// The failure prepare_chain_once returns once the chain has moved (kVerdictMovedKey), and the test of
// prepare_chain that starts the round again on Vulkan, without remembering any stage refusal.
StageFailure moved_to_vulkan_failure();
bool restarts_on_vulkan(const StageFailure& failure);

// --- With the player ---

// A refusal kept for c's SPAN on this card: read right after SPAN loads, before the other networks load for
// nothing under CUDA. False outside CUDA.
bool span_refusal_kept(Player& p, const gpu::BackendInit& init, const ChainEngines& c);

// The verdict of every network of c (loaded), with the log, the report's "Kernel verdict" fact, and the
// notice when no reference could be built, the video memory was full or the check is off; a crash kept for
// this chain (keep_cuda_loss) refuses it at once. Skipped outside the CUDA backend. The measures run off the
// window's thread. stage: refused_stage, for an opening without Vulkan.
struct ChainVerdict {
  ChainJudgement judgement;
  std::optional<StageFailure> stage;
};
ChainVerdict check_chain_kernels(Player& p, const gpu::BackendInit& init, const ChainEngines& c,
                                 const PlaySettings& settings);

// A loss of the device while the CUDA chain loads (a load-time check of the native kernels that faults): the
// key is the card, driver and module, SPAN's model and the work size, the networks not being known yet.
// preparation_crash_key needs c's backend. keep_preparation_loss classifies lost like a loss in playback and
// keeps it; true, with lost's key set to kCudaCrashKey, when the relaunch must play under Vulkan.
// preparation_crash_kept: a crash or a repeated loss kept under the key, read before loading anything.
KernelVerdictKey preparation_crash_key(const Player& p, const ChainEngines& c);
bool keep_preparation_loss(const Player& p, const KernelVerdictKey& key, Refusal& lost);
bool preparation_crash_kept(const Player& p, const KernelVerdictKey& key);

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
