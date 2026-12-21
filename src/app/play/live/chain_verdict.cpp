// The verdict of the native CUDA kernels in the chain: the networks to judge, their Vulkan references, the
// CUDA passes, the switch (chain_verdict.h).
#include "app/play/live/chain_verdict.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "app/play/engines/cuda_loss.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/engine_screen.h"
#include "app/play/ui/first_run.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/tfix_fused.h"
#include "onnx/drba_split.h"
#include "onnx/rife_split.h"
#include "onnx/sha256.h"
#include "onnx/tfix_split.h"

namespace kirari::app::play {

namespace {

constexpr std::string_view kVerdictFile = "kernel-verdicts.tsv";

std::expected<std::shared_ptr<BackendLibrary>, Refusal> vulkan_library(const PlayerPaths& paths) {
  std::vector<std::filesystem::path> vulkan;
  for (const std::filesystem::path& library : backend_candidates(paths))
    if (engine_of_library(library) == core::EngineId::Vulkan) vulkan.push_back(library);
  return BackendLibrary::open(vulkan);
}

// --- The networks to judge ---

// What the verdict judges: SPAN (role empty), or a native network.
struct Judged {
  VerdictNetwork network;
  std::optional<NativeNetwork> native;  // nothing: SPAN
};

std::string_view network_name(const NativeNetwork& n) {
  switch (n.role) {
    case NativeRole::TemporalFix:
      return n.half ? "temporalfix-half" : "temporalfix-full";
    case NativeRole::RifeImage:
      return "rife-image";
    case NativeRole::RifeMotion:
      return "rife-motion";
    case NativeRole::RifeHalf:
      return "rife-half";
    case NativeRole::Drba:
      return n.motion ? "drba-motion" : "drba-image";
    case NativeRole::Gmfss:
      return "gmfss";
  }
  return "native";
}

std::string_view network_label(NativeRole role) {
  switch (role) {
    case NativeRole::TemporalFix:
      return "TemporalFix";
    case NativeRole::RifeImage:
      return "RIFE";
    case NativeRole::RifeMotion:
      return "RIFE motion";
    case NativeRole::RifeHalf:
      return "RIFE half-size motion";
    case NativeRole::Drba:
      return "DistilDRBA";
    case NativeRole::Gmfss:
      return "GMFSS";
  }
  return "network";
}

// The key shared by every network of the chain: card, driver, module as loaded, trial bits.
KernelVerdictKey chain_key(const Player& p, std::uint32_t trials, const ChainEngines& c) {
  const gpu::BackendCaps caps = c.backend->capabilities();
  // CUDA only gives its API version ("CUDA 13.0"), the same from a 580 driver to a 590: the full driver
  // version, read by Vulkan, replays the verdict after an update.
  return KernelVerdictKey{
      .card = caps.device_name,
      .driver = std::format("{} · {}", caps.driver_version, p.screen.device().driver_version),
      .module = p.library
                    ? module_stamp(p.library->path(), p.library->opened_size(), p.library->opened_time())
                    : std::string(),
      .trials = trials};
}

// A crash of our kernels kept for this chain: the card, driver and module, SPAN's model, the work size and
// the networks under CUDA, so that a crash in GMFSS does not send the RIFE chains to Vulkan. The trial bits
// are not known at the crash and do not enter it.
KernelVerdictKey crash_key(const Player& p, const ChainEngines& c) {
  KernelVerdictKey key = chain_key(p, 0, c);
  std::vector<std::string_view> names;
  if (c.engine && c.model) names.emplace_back("span");
  for (const NativeNetwork& n : c.native_networks) names.push_back(network_name(n));
  std::ranges::sort(names);
  const auto [first, last] = std::ranges::unique(names);
  names.erase(first, last);
  key.network = "crash";
  for (const std::string_view name : names) key.network += std::format(":{}", name);
  if (c.model) key.model = c.model->path;
  key.width = c.work.width;
  key.height = c.work.height;
  return key;
}

VerdictNetwork span_network(const KernelVerdictKey& base, const ChainEngines& c, const ModelChoice& model) {
  KernelVerdictKey key = base;
  key.network = "span";
  key.model = model.path;
  key.width = c.work.width;
  key.height = c.work.height;
  key.variant = c.span_variant ? static_cast<int>(c.span_variant->kind) : -1;
  return {
      .key = std::move(key),
      .label = std::format("SPAN {} {}x{}", core::to_utf8(model.path.stem()), c.work.width, c.work.height)};
}

std::vector<Judged> judged_networks(const Player& p, const gpu::BackendInit& init, const ChainEngines& c) {
  const auto log = log_channel("app");
  const KernelVerdictKey base = chain_key(p, init.trials, c);
  std::vector<Judged> judged;
  if (c.engine && c.model) judged.push_back({.network = span_network(base, c, *c.model)});
  for (const NativeNetwork& n : c.native_networks) {
    if (!n.unjudged.empty()) {
      log->info("kernel verdict: {} not judged ({})", network_label(n.role), n.unjudged);
      continue;
    }
    KernelVerdictKey key = base;
    key.network = network_name(n);
    key.model = n.model;
    key.width = n.size.width;
    key.height = n.size.height;
    judged.push_back(
        {.network = {.key = std::move(key),
                     .label = std::format("{} {} {}x{}", network_label(n.role), core::to_utf8(n.model.stem()),
                                          n.size.width, n.size.height)},
         .native = n});
  }
  return judged;
}

// --- The reference ---

// A network of the reference: built (ONNX or manifest) at its fixed shape in the reference instance, then
// loaded with its activations on lane. precision: F32 for SPAN, whose reference is the ONNX in float end to
// end; the default elsewhere, under the reference kernels' float sums, as the cross parity measures them.
std::expected<std::unique_ptr<gpu::Engine>, Refusal> reference_engine(
    gpu::Backend& backend, const std::filesystem::path& model, const gpu::Shape& shape, gpu::Lane lane,
    std::optional<gpu::TensorType> precision = std::nullopt) {
  auto sha = onnx::sha256_file_known(model);
  if (!sha) return std::unexpected(std::move(sha.error()));
  gpu::ModelSpec spec{.id = core::to_utf8(model.stem()), .onnx_path = model, .sha256 = *sha};
  if (precision) spec.precision = *precision;
  gpu::Progress progress;
  auto artifact = backend.build(spec, {.min = shape, .opt = shape, .max = shape}, progress);
  if (!artifact) return std::unexpected(std::move(artifact.error()));
  backend.use_lane(lane);
  auto engine = backend.load(*artifact);
  backend.use_lane(gpu::Lane::Upscale);
  return engine;
}

// What a reference pass needs, copied for the work thread.
struct ReferenceJob {
  std::optional<NativeNetwork> native;
  std::filesystem::path span_model;
  WorkSize work;
  int factor = 1;
};

// The reference pass of one network; its engines go at the end, before the next network's are built.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<VerdictShots, Refusal> reference_pass(gpu::Backend& backend, const ReferenceJob& job,
                                                    const std::filesystem::path& derived) {
  if (!job.native) {
    auto engine = reference_engine(backend, job.span_model, {.dims = {1, 3, job.work.height, job.work.width}},
                                   gpu::Lane::Upscale, gpu::TensorType::F32);
    if (!engine) return std::unexpected(std::move(engine.error()));
    return span_reference_pass(backend, **engine, job.work.width, job.work.height, job.factor,
                               gpu::TensorType::F32);
  }
  const NativeNetwork& n = *job.native;
  const kernels::RifeGeometry& g = n.geometry;
  switch (n.role) {
    case NativeRole::RifeImage:
    case NativeRole::RifeMotion:
    case NativeRole::RifeHalf: {
      auto manifest = onnx::derive_rife_fused(n.model, derived, g.padded_height, g.padded_width, n.output);
      if (!manifest) return std::unexpected(std::move(manifest.error()));
      auto engine = reference_engine(
          backend, *manifest, {.dims = {1, kernels::kRifeInputChannels, g.padded_height, g.padded_width}},
          gpu::Lane::Interpolate);
      if (!engine) return std::unexpected(std::move(engine.error()));
      return rife_verdict_pass(
          backend, **engine,
          {.geometry = g, .width = n.size.width, .height = n.size.height, .motion = n.motion});
    }
    case NativeRole::Drba: {
      auto manifest = onnx::derive_drba_fused(n.model, derived, g.padded_height, g.padded_width);
      if (!manifest) return std::unexpected(std::move(manifest.error()));
      auto engine = reference_engine(
          backend, *manifest, {.dims = {1, kernels::kDistilDrbaInputPlanes, g.padded_height, g.padded_width}},
          gpu::Lane::Interpolate);
      if (!engine) return std::unexpected(std::move(engine.error()));
      return drba_verdict_pass(
          backend, **engine,
          {.geometry = g, .width = n.size.width, .height = n.size.height, .motion = n.motion});
    }
    case NativeRole::TemporalFix: {
      const int net_height = n.half ? n.size.height / 2 : n.size.height;
      const int net_width = n.half ? n.size.width / 2 : n.size.width;
      const gpu::Shape shape{.dims = {1, kernels::kTfixImage, n.size.height, n.size.width}};
      auto encoder_manifest =
          onnx::derive_tfix_fused(n.model, derived, onnx::TfixRole::Encoder, net_height, net_width, n.half);
      if (!encoder_manifest) return std::unexpected(std::move(encoder_manifest.error()));
      auto window_manifest =
          onnx::derive_tfix_fused(n.model, derived, onnx::TfixRole::Window, net_height, net_width, n.half);
      if (!window_manifest) return std::unexpected(std::move(window_manifest.error()));
      auto encoder = reference_engine(backend, *encoder_manifest, shape, gpu::Lane::Upscale);
      if (!encoder) return std::unexpected(std::move(encoder.error()));
      auto window = reference_engine(backend, *window_manifest, shape, gpu::Lane::Upscale);
      if (!window) return std::unexpected(std::move(window.error()));
      return tfix_verdict_pass(backend, **encoder, **window,
                               {.width = n.size.width,
                                .height = n.size.height,
                                .packed_planes = kernels::tfix_packed_planes(net_height, net_width, n.half)});
    }
    case NativeRole::Gmfss: {
      auto pair = reference_engine(backend, n.model,
                                   {.dims = {1, kernels::kGmfssFramePlanes, g.padded_height, g.padded_width}},
                                   gpu::Lane::Pair);
      if (!pair) return std::unexpected(std::move(pair.error()));
      auto fusion =
          reference_engine(backend, n.fusion, {.dims = {1, 3, g.padded_height / 2, g.padded_width / 2}},
                           gpu::Lane::Interpolate);
      if (!fusion) return std::unexpected(std::move(fusion.error()));
      return gmfss_verdict_pass(backend, **pair, **fusion,
                                {.geometry = g, .width = n.size.width, .height = n.size.height});
    }
  }
  return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: unknown network"});
}

// --- The CUDA passes ---

// The chain's engine for a native network, or nothing if it is not loaded any more.
std::expected<VerdictShots, Refusal> native_pass(const ChainEngines& c, const NativeNetwork& n) {
  gpu::Backend& backend = *c.backend;
  const auto missing = [] {
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: engine not loaded"});
  };
  const RifeProbe rife{
      .geometry = n.geometry, .width = n.size.width, .height = n.size.height, .motion = n.motion};
  switch (n.role) {
    case NativeRole::RifeImage:
      if (!c.rife) return missing();
      return rife_verdict_pass(backend, *c.rife, rife);
    case NativeRole::RifeMotion:
      if (!c.rife_motion) return missing();
      return rife_verdict_pass(backend, *c.rife_motion, rife);
    case NativeRole::RifeHalf:
      if (!c.rife_motion_half) return missing();
      return rife_verdict_pass(backend, *c.rife_motion_half, rife);
    case NativeRole::Drba:
      if (!c.drba) return missing();
      return drba_verdict_pass(
          backend, *c.drba,
          {.geometry = n.geometry, .width = n.size.width, .height = n.size.height, .motion = n.motion});
    case NativeRole::TemporalFix:
      if (!c.temporal_fix || !c.temporal_encoder) return missing();
      return tfix_verdict_pass(
          backend, *c.temporal_encoder, *c.temporal_fix,
          {.width = n.size.width, .height = n.size.height, .packed_planes = c.temporal_features});
    case NativeRole::Gmfss:
      if (!c.gmfss_pair || !c.gmfss_fusion) return missing();
      return gmfss_verdict_pass(backend, *c.gmfss_pair, *c.gmfss_fusion,
                                {.geometry = n.geometry, .width = n.size.width, .height = n.size.height});
  }
  return missing();
}

// --- Log and report ---

std::string_view outcome_text(NetworkOutcome outcome) {
  switch (outcome) {
    case NetworkOutcome::Passed:
      return "passes";
    case NetworkOutcome::Refused:
      return "refused";
    case NetworkOutcome::DidNotRun:
      return "did not run";
    case NetworkOutcome::NoReference:
      return "no Vulkan reference";
    case NetworkOutcome::MemoryFull:
      return "video memory full, not judged";
    case NetworkOutcome::NotJudged:
      return "not judged";
  }
  return "";
}

void log_judgement(std::span<const Judged> judged, const ChainJudgement& result) {
  const auto log = log_channel("app");
  for (std::size_t i = 0; i < judged.size(); ++i) {
    const NetworkJudgement& n = result.networks[i];
    const std::string measure = n.measure ? ", " + verdict_measure_text(*n.measure) : std::string();
    const std::string shot = n.shot.empty() ? std::string() : std::format(" (worst: {})", n.shot);
    const std::string reason = n.reason.empty() ? std::string() : std::format(": {}", n.reason);
    const bool bad = n.outcome == NetworkOutcome::Refused || n.outcome == NetworkOutcome::DidNotRun;
    log->log(bad ? spdlog::level::warn : spdlog::level::info, "kernel verdict: {}{}{}{}: {}{}",
             judged[i].network.label, n.cached ? " (kept)" : "", measure, shot, outcome_text(n.outcome),
             reason);
  }
  if (!result.not_kept.empty()) log->warn("kernel verdict: not kept ({})", result.not_kept);
}

// The report's "Kernel verdict" fact: what the maintainer reads first when a CUDA picture is reported.
void note_verdict_fact(std::span<const Judged> judged, const ChainJudgement& result) {
  std::string text;
  for (std::size_t i = 0; i < judged.size(); ++i) {
    if (!text.empty()) text += "; ";
    const NetworkJudgement& n = result.networks[i];
    text += std::format("{} {}", judged[i].network.label, outcome_text(n.outcome));
    if (n.outcome == NetworkOutcome::Refused && !n.reason.empty()) text += std::format(" ({})", n.reason);
  }
  note_report_fact("Kernel verdict", text.empty() ? std::string("nothing in native CUDA") : text);
}

}  // namespace

bool span_refusal_kept(Player& p, const gpu::BackendInit& init, const ChainEngines& c) {
  if (c.backend_name != "cuda" || !c.engine || !c.model) return false;
  const std::optional<KernelVerdictRecord> kept = cached_verdict(
      p.paths.engines / kVerdictFile, span_network(chain_key(p, init.trials, c), c, *c.model).key);
  if (!kept || kept->state != VerdictState::Refused) return false;
  log_channel("app")->warn("kernel verdict: SPAN {}x{} refused on this card ({:.1f} dB, verdict kept)",
                           c.work.width, c.work.height, kept->psnr_db);
  return true;
}

ChainJudgement check_chain_kernels(Player& p, const gpu::BackendInit& init, const ChainEngines& c,
                                   const PlaySettings& settings) {
  if (c.backend_name != "cuda") return {};
  if (const auto crashed = cached_verdict(p.paths.engines / kVerdictFile, crash_key(p, c));
      crashed && (crashed->state == VerdictState::Crashed || crashed->state == VerdictState::LostTwice)) {
    const bool twice = crashed->state == VerdictState::LostTwice;
    const std::time_t left = crashed->kept + verdict_life_s(crashed->state).value_or(0) - std::time(nullptr);
    log_channel("app")->warn(
        "kernel verdict: {} with this chain on this card (kept {:.1f} more days, or "
        "\"Retry\")",
        twice ? "the device was lost twice" : "our CUDA kernels crashed",
        static_cast<double>(left) / (24.0 * 3600.0));
    note_report_fact("Kernel verdict", twice ? "refused: two device losses kept for this chain"
                                             : "refused: CUDA crash kept for this chain");
    return {.check = KernelCheck::Refused, .crashed = true, .refused = "a CUDA crash in playback (kept)"};
  }
  const std::vector<Judged> judged = judged_networks(p, init, c);
  std::vector<VerdictNetwork> networks;
  networks.reserve(judged.size());
  for (const Judged& j : judged) networks.push_back(j.network);
  std::vector<std::vector<RingSlotDesc>> rings;  // SPAN's verification slot, alive during its pass
  bool shown = false;
  const auto show = [&] {
    if (!std::exchange(shown, true)) show_loading(p.screen, p.ui, i18n::ui_tr("Checking the CUDA kernels"));
  };
  const VerdictRuns runs{
      .reference = [&](std::span<const std::size_t> indices)
          -> std::expected<std::vector<std::expected<VerdictShots, Refusal>>, Refusal> {
        show();
        auto library = vulkan_library(p.paths);
        if (!library) return std::unexpected(std::move(library.error()));
        gpu::BackendInit reference_init = init;
        reference_init.trials |= gpu::kReferenceKernels;
        std::vector<ReferenceJob> jobs;
        for (const std::size_t i : indices) {
          ReferenceJob job{.native = judged[i].native, .work = c.work, .factor = c.factor};
          if (!job.native) job.span_model = c.model->path;
          jobs.push_back(std::move(job));
        }
        using Shots = std::vector<std::expected<VerdictShots, Refusal>>;
        // One instance on the work thread, its artifacts apart (gpu::kReferenceKernels); each network built,
        // run, then released before the next.
        return run_pumped<Shots>(
            "verdict",
            [library = *library, reference_init, jobs = std::move(jobs),
             derived = paths::derived_models(p.paths)]() -> std::expected<Shots, Refusal> {
              auto backend = BackendLibrary::create(library, reference_init);
              if (!backend) return std::unexpected(std::move(backend.error()));
              Shots shots;
              for (const ReferenceJob& job : jobs) shots.push_back(reference_pass(**backend, job, derived));
              (*backend)->drain();
              return shots;
            });
      },
      .native = [&](std::size_t i) -> std::expected<VerdictShots, Refusal> {
        show();
        const RingSlotDesc* slot = nullptr;
        if (!judged[i].native) {
          // SPAN's verification slot, on the screen like the playback ring; without it (no exported memory),
          // the ring write is not judged, the tensor output is.
          auto ring = p.screen.create_ring(c.work.width * c.factor, c.work.height * c.factor, 1, true);
          if (ring && !ring->empty()) {
            rings.push_back(std::move(*ring));
            slot = &rings.back().front();
          } else {
            log_channel("app")->info("kernel verdict: no verification ring ({}), SPAN judged without it",
                                     ring ? "empty" : ring.error().detail);
          }
        }
        // The window pumped meanwhile; the chain's engines are borrowed until the pass returns.
        return run_pumped_borrowing<VerdictShots>(
            "verdict-cuda", [&c, native = judged[i].native, slot]() -> std::expected<VerdictShots, Refusal> {
              if (native) return native_pass(c, *native);
              return span_playback_pass(*c.backend, *c.engine, c.work.width, c.work.height, c.factor, slot);
            });
      }};
  const bool enabled = p.options.kernel_check && settings.kernel_check;
  ChainJudgement result = judge_networks(p.paths.engines / kVerdictFile, networks, enabled, runs);
  log_judgement(judged, result);
  note_verdict_fact(judged, result);
  // Nothing was checked and nothing will be for a day: said once, so that a CUDA picture is not believed
  // checked.
  if (result.new_no_reference && result.check != KernelCheck::Refused) {
    const i18n::Translated said =
        i18n::ui_tr("The CUDA kernels could not be checked against Vulkan on this card (see log)");
    p.notice = p.notice.empty() ? said : p.notice + i18n::Translated::data(" · ") + said;
  }
  return result;
}

std::expected<void, Refusal> move_chain_to_vulkan(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                                  const ChainJudgement& refused) {
  auto library = vulkan_library(p.paths);
  if (!library) return std::unexpected(std::move(library.error()));
  auto backend = run_pumped<BackendLibrary::Instance>(
      "backend", [library = *library, init] { return BackendLibrary::create(library, init); });
  if (!backend) return std::unexpected(std::move(backend.error()));
  {
    // The work still queued finishes, then the engines go, then their backend (~ChainEngines and the order
    // of its members).
    const ChainEngines released = std::move(c);
  }
  p.spare_backend = std::move(*backend);  // the next round's backend
  p.library = std::move(*library);
  p.cuda_set_aside = true;
  bool ran = !refused.crashed;
  for (const NetworkJudgement& n : refused.networks) ran = ran && n.outcome != NetworkOutcome::DidNotRun;
  // A crash already said by the relaunch notice (player_notices.cpp) is not said twice.
  const i18n::Translated said =
      refused.crashed ? i18n::Translated{}
      : ran ? i18n::ui_tr("Our CUDA kernels gave a wrong image on this card: Vulkan takes over (see log)")
            : i18n::ui_tr("Our CUDA kernels did not run on this card: Vulkan takes over (see log)");
  if (!said.empty()) p.notice = p.notice.empty() ? said : p.notice + i18n::Translated::data(" · ") + said;
  note_report_fact("Kernel verdict", std::format("refused: {}; the chain moved to {}", refused.refused,
                                                 core::to_utf8(p.library->path().filename())));
  note_engine_facts(core::to_utf8(p.library->path().filename()), p.library->passed_over());
  log_channel("app")->warn("kernel verdict: {} refused, the chain moves to {}", refused.refused,
                           core::to_utf8(p.library->path().filename()));
  return {};
}

bool keep_cuda_loss(const Player& p, const ChainEngines& c, const Refusal& lost, bool near_sleep) {
  const bool cuda = c.backend_name == "cuda" && c.backend;
  const std::filesystem::path file = p.paths.engines / kVerdictFile;
  const KernelVerdictKey key = cuda ? crash_key(p, c) : KernelVerdictKey{};
  const auto seen = cuda ? cached_verdict(file, key) : std::nullopt;
  const LossVerdict verdict =
      classify_loss(lost, {.cuda_chain = cuda,
                           .screen_lost = p.screen.device_lost().has_value(),
                           .near_sleep = near_sleep,
                           .seen_recently = seen && seen->state == VerdictState::LossSeen});
  const auto log = log_channel("app");
  if (verdict == LossVerdict::LostCard) {
    if (cuda && near_sleep && lost.code == RefusalCode::DeviceLost)
      log->warn("device lost around a sleep ({}): not held against the CUDA chain", lost.detail);
    return false;
  }
  const VerdictState state = verdict == LossVerdict::KernelCrash ? VerdictState::Crashed
                             : verdict == LossVerdict::LostTwice ? VerdictState::LostTwice
                                                                 : VerdictState::LossSeen;
  if (auto kept = keep_verdict(file, key, {.state = state}); !kept) {
    log->warn("device loss not kept ({}): treated as a lost card", kept.error().detail);
    return false;
  }
  switch (verdict) {
    case LossVerdict::KernelCrash:
      log->error(
          "our CUDA kernels crashed, the screen's device answers ({}): crash kept for {} days, the "
          "chain {}x{} plays under Vulkan until then (or \"Retry\")",
          lost.detail, kVerdictCrashDays, c.work.width, c.work.height);
      note_report_fact("Kernel verdict", std::format("CUDA crash in playback: {}", lost.detail));
      return true;
    case LossVerdict::LostTwice:
      log->error(
          "device lost again with the same CUDA chain ({}): kept for {} days, the chain {}x{} plays "
          "under Vulkan until then (or \"Retry\")",
          lost.detail, kVerdictLostTwiceDays, c.work.width, c.work.height);
      note_report_fact("Kernel verdict", std::format("device lost twice with CUDA: {}", lost.detail));
      return true;
    case LossVerdict::FirstLoss:
    case LossVerdict::LostCard:
      log->warn(
          "device lost with the CUDA chain ({}): kept as a first loss, a second one within {} min "
          "moves the chain to Vulkan",
          lost.detail, kVerdictLossWindowS / 60);
      return false;
  }
  return false;
}

void forget_kept_refusals(const Player& p) {
  const auto log = log_channel("app");
  if (auto forgotten = forget_refusals(p.paths.engines / kVerdictFile); !forgotten)
    log->warn("retry: kept CUDA refusals not forgotten ({})", forgotten.error().detail);
  else
    log->info("retry: kept CUDA refusals, crashes and losses forgotten");
}

}  // namespace kirari::app::play
