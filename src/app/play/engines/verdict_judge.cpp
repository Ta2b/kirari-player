// The decision of the native kernels' verdict over a whole chain (verdict_judge.h).
#include "app/play/engines/verdict_judge.h"

#include <algorithm>
#include <tuple>
#include <utility>

#include "app/play/engines/cuda_loss.h"

namespace kirari::app::play {

namespace {

kernels::RgbImage clamped(kernels::RgbImage image) {
  for (kernels::PlaneF& plane : image.planes)
    for (float& value : plane.data) value = std::clamp(value, 0.0F, 1.0F);
  return image;
}

}  // namespace

std::optional<ShotsMeasure> measure_shots(const VerdictShots& reference, const VerdictShots& shots) {
  std::optional<ShotsMeasure> worst;
  for (const VerdictShot& shot : shots) {
    if (shot.reference >= reference.size()) return std::nullopt;
    const kernels::RgbImage& want = reference[shot.reference].image;
    const VerdictMeasure m =
        shot.clamped ? measure_verdict(clamped(want), shot.image) : measure_verdict(want, shot.image);
    std::string failure = verdict_failure(m, shot.line_min_db);
    // The failing shot wins; among passing ones, the lowest score.
    const bool worse =
        !worst || (!failure.empty() && worst->failure.empty()) ||
        (failure.empty() == worst->failure.empty() && verdict_score_db(m) < verdict_score_db(worst->measure));
    if (worse) worst = ShotsMeasure{.measure = m, .shot = shot.what, .failure = std::move(failure)};
  }
  if (!worst) return std::nullopt;  // no shot: nothing compared, which is not a pass
  return worst;
}

// --- Judging a chain ---

namespace {

// The verdicts already kept: filled into result, the indices of the networks still to run returned.
std::vector<std::size_t> read_kept(const std::filesystem::path& file,
                                   std::span<const VerdictNetwork> networks, std::time_t now,
                                   ChainJudgement& result) {
  std::vector<std::size_t> pending;
  for (std::size_t i = 0; i < networks.size(); ++i) {
    const std::optional<KernelVerdictRecord> kept = cached_verdict(file, networks[i].key, now);
    if (!kept || kept->state == VerdictState::LossSeen) {
      pending.push_back(i);
      continue;
    }
    NetworkJudgement& judged = result.networks[i];
    judged.cached = true;
    judged.score_db = kept->psnr_db;
    if (kept->state == VerdictState::Passed) {
      judged.outcome = NetworkOutcome::Passed;
    } else if (kept->state == VerdictState::NoReference) {
      judged.outcome = NetworkOutcome::NoReference;
      judged.reason = "no Vulkan reference (kept)";
    } else {  // Refused, or a crash of the pass kept (LossSeen went to pending above)
      judged.outcome = NetworkOutcome::Refused;
      judged.reason = kept->state == VerdictState::Crashed ? "crashed earlier on this card (verdict kept)"
                                                           : "refused earlier on this card (verdict kept)";
      if (result.refused.empty()) {
        result.refused = networks[i].label;
        result.refused_index = i;
      }
    }
  }
  std::vector<KernelVerdictKey> read;
  for (std::size_t i = 0; i < networks.size(); ++i)
    if (result.networks[i].cached) read.push_back(networks[i].key);
  // Not written: these verdicts may leave a full file earlier, and be redone then.
  std::ignore = refresh_verdicts(file, read);
  return pending;
}

// A network that refuses or did not run refuses the chain; anything else short of a pass leaves it unjudged.
ChainJudgement concluded(ChainJudgement result) {
  bool skipped = result.networks.empty();
  for (const NetworkJudgement& judged : result.networks) {
    if (judged.outcome == NetworkOutcome::Refused || judged.outcome == NetworkOutcome::DidNotRun) {
      result.check = KernelCheck::Refused;
      return result;
    }
    skipped = skipped || judged.outcome != NetworkOutcome::Passed;
  }
  result.check = skipped ? KernelCheck::Skipped : KernelCheck::Passed;
  return result;
}

// One network from its two passes: the record to keep, if any. A closed window keeps nothing (NotJudged).
std::optional<KernelVerdictRecord> judge_one(
    NetworkJudgement& judged, const std::expected<VerdictShots, Refusal>& reference,
    const std::function<std::expected<VerdictShots, Refusal>()>& native, const VerdictRuns& runs,
    std::time_t now) {
  if (!reference) {
    judged.reason = reference.error().detail;
    if (reference.error().code == RefusalCode::Cancelled) return std::nullopt;
    // The reference out of memory beside the loaded CUDA chain is as passing as the CUDA pass out of memory:
    // not kept, tried again at the next opening.
    if (reference.error().code == RefusalCode::GpuMemoryExhausted) {
      judged.outcome = NetworkOutcome::MemoryFull;
      return std::nullopt;
    }
    judged.outcome = NetworkOutcome::NoReference;
    return KernelVerdictRecord{.state = VerdictState::NoReference, .kept = now};
  }
  const auto shots = native();
  if (!shots) {
    judged.reason = shots.error().detail;
    if (shots.error().code == RefusalCode::Cancelled) return std::nullopt;
    // Memory taken by another program (a game) is not a defect of our kernels: CUDA stays, unjudged. A
    // context lost on an error of our kernels is kept as a crash: otherwise each launch would load CUDA,
    // lose the context again and only then move to Vulkan. Any other failure refuses without being kept:
    // the next opening tries again.
    judged.outcome = shots.error().code == RefusalCode::GpuMemoryExhausted ? NetworkOutcome::MemoryFull
                                                                           : NetworkOutcome::DidNotRun;
    if (shots.error().code == RefusalCode::DeviceLost &&
        cuda_fault(shots.error().detail) == CudaFault::Kernel)
      return KernelVerdictRecord{.state = VerdictState::Crashed, .kept = now};
    return std::nullopt;
  }
  std::optional<ShotsMeasure> measured;
  if (runs.measure) {
    auto done = runs.measure(*reference, *shots);
    if (!done) {
      judged.reason = done.error().detail;
      return std::nullopt;  // the window closed during the measure: nothing judged
    }
    measured = std::move(*done);
  } else {
    measured = measure_shots(*reference, *shots);
  }
  if (!measured) {
    judged.outcome = NetworkOutcome::DidNotRun;
    judged.reason = "no image to compare";
    return std::nullopt;
  }
  judged.measure = measured->measure;
  judged.shot = measured->shot;
  judged.reason = measured->failure;
  judged.score_db = verdict_score_db(measured->measure);
  const bool passed = measured->failure.empty();
  judged.outcome = passed ? NetworkOutcome::Passed : NetworkOutcome::Refused;
  return KernelVerdictRecord{.state = passed ? VerdictState::Passed : VerdictState::Refused,
                             .psnr_db = judged.score_db,
                             .kept = now};
}

}  // namespace

ChainJudgement judge_networks(const std::filesystem::path& file, std::span<const VerdictNetwork> networks,
                              bool enabled, const VerdictRuns& runs, std::time_t now) {
  ChainJudgement result;
  result.networks.resize(networks.size());
  const std::vector<std::size_t> pending = read_kept(file, networks, now, result);
  // A verdict that cannot be written is only redone at the next opening: said in the log, not a refusal.
  const auto keep = [&](std::size_t i, const KernelVerdictRecord& record) {
    if (record.state == VerdictState::NoReference) result.new_no_reference = true;
    if (auto kept = keep_verdict(file, networks[i].key, record); !kept && result.not_kept.empty())
      result.not_kept = kept.error().detail;
  };
  // A kept refusal is an image known to be wrong: it is not served again, whatever the setting.
  if (!result.refused.empty() || pending.empty() || !enabled) return concluded(std::move(result));

  auto references = runs.reference(pending);
  if (!references || references->size() != pending.size()) {
    // The window closed during the references: nothing judged, nothing kept. Memory full: nothing kept
    // either (judge_one).
    const bool closed = !references && references.error().code == RefusalCode::Cancelled;
    const bool memory = !references && references.error().code == RefusalCode::GpuMemoryExhausted;
    const std::string why = references ? "reference passes missing" : references.error().detail;
    for (const std::size_t i : pending) {
      result.networks[i].reason = why;
      if (closed) continue;
      if (memory) {
        result.networks[i].outcome = NetworkOutcome::MemoryFull;
        continue;
      }
      result.networks[i].outcome = NetworkOutcome::NoReference;
      keep(i, {.state = VerdictState::NoReference, .kept = now});
    }
    return concluded(std::move(result));
  }
  bool lost = false;  // a native pass lost the CUDA context
  for (std::size_t n = 0; n < pending.size(); ++n) {
    const std::size_t i = pending[n];
    NetworkJudgement& judged = result.networks[i];
    // Every later CUDA call returns the same error (gpu/nvidia/cuda_status.h): the networks left cannot run,
    // and a crash kept under their keys would refuse them alone at the next opening.
    if (lost) {
      judged.reason = "CUDA context lost by an earlier network";
      continue;
    }
    const auto native = [&] {
      auto shots = runs.native(i);
      lost = !shots && shots.error().code == RefusalCode::DeviceLost;
      return shots;
    };
    if (const auto record = judge_one(judged, (*references)[n], native, runs, now)) keep(i, *record);
    const bool refuses =
        judged.outcome == NetworkOutcome::Refused || judged.outcome == NetworkOutcome::DidNotRun;
    if (refuses && result.refused.empty()) {
      result.refused = networks[i].label;
      result.refused_index = i;
    }
  }
  return concluded(std::move(result));
}

}  // namespace kirari::app::play
