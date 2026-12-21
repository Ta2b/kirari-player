// The decision of the native kernels' verdict over a whole chain: each network loaded under CUDA is judged
// against its Vulkan reference (kernel_verdict.h for the measurement and the cache, verdict_probes.h for the
// passes), once per key; one refused network refuses the chain, which then moves to Vulkan whole
// (live/chain_verdict.h). Without the player: the passes come in as functions, which the tests replace.
#pragma once

#include <cstdint>
#include <ctime>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "app/play/engines/kernel_verdict.h"
#include "app/play/engines/verdict_probes.h"
#include "core/types.h"

namespace kirari::app::play {

enum class KernelCheck : std::uint8_t {
  Passed,   // every network conforms, or was kept as conforming
  Refused,  // a wrong image, a kept refusal or a network that did not run: the chain must move to Vulkan
  Skipped,  // not under CUDA, turned off with no refusal kept, without a Vulkan reference, or memory full
};

struct VerdictNetwork {
  KernelVerdictKey key;
  std::string label;  // "SPAN b5f48 1920x1080", for the log and the notice
};

enum class NetworkOutcome : std::uint8_t {
  Passed,
  Refused,      // its image is wrong (or a refusal kept for it)
  DidNotRun,    // its CUDA pass failed: refused too, but not kept (a passing error must not stick)
  NoReference,  // its Vulkan reference was missing or refused (kept a day)
  MemoryFull,   // its CUDA pass or its reference ran out of video memory: neither judged, refused nor kept
  NotJudged,    // the check is turned off
};

struct NetworkJudgement {
  NetworkOutcome outcome = NetworkOutcome::NotJudged;
  bool cached = false;
  double score_db = 0.0;
  std::optional<VerdictMeasure> measure;  // the worst shot's, when the network was run
  std::string shot;                       // that shot ("ring", "pair 1 t 0.75")
  std::string reason;                     // the refused criterion, or the error
};

struct ChainJudgement {
  KernelCheck check = KernelCheck::Skipped;
  std::vector<NetworkJudgement> networks;  // in the order of the networks given
  bool new_no_reference = false;           // a NoReference was kept at this call (said once on screen)
  bool crashed = false;                    // a CUDA crash kept for the chain (live/chain_verdict.h)
  // The first refused network: its label and what refused it, for the notice and the report.
  std::string refused;
  std::string not_kept;  // why a verdict could not be written, if one could not
};

// The passes, by index into the networks. reference: the Vulkan reference pass of each network of indices,
// in their order, in one Vulkan instance (a refusal of the instance refuses them all); native: the CUDA pass
// of one network.
struct VerdictRuns {
  std::function<std::expected<std::vector<std::expected<VerdictShots, Refusal>>, Refusal>(
      std::span<const std::size_t> indices)>
      reference;
  std::function<std::expected<VerdictShots, Refusal>(std::size_t index)> native;
};

// Judges networks: a refusal kept in file refuses the chain without running anything, even with the check
// turned off (enabled false), which otherwise only reads the cache; the networks without a kept verdict run
// their two passes, and each verdict is kept (a pass that did not run and a full memory, on either side,
// are not).
ChainJudgement judge_networks(const std::filesystem::path& file, std::span<const VerdictNetwork> networks,
                              bool enabled, const VerdictRuns& runs, std::time_t now = std::time(nullptr));

// The worst measure of shots against the reference's images: each shot against reference[shot.reference],
// clamped to [0, 1] for a ring shot. The failing shot first; nothing if a shot names no reference image.
struct ShotsMeasure {
  VerdictMeasure measure;
  std::string shot;
  std::string failure;  // empty: every shot passes
};
std::optional<ShotsMeasure> measure_shots(const VerdictShots& reference, const VerdictShots& shots);

}  // namespace kirari::app::play
