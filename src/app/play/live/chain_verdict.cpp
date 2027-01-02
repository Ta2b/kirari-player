// The verdict of the native CUDA kernels in the chain: the networks to judge, their Vulkan references, the
// CUDA passes, the switch (chain_verdict.h).
#include "app/play/live/chain_verdict.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "app/play/engines/cuda_loss.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/engines/frame_color.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/bench_env.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/sleep_watch.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/engine_screen.h"
#include "app/play/ui/first_run.h"
#include "chain/run/live_settings.h"
#include "core/log.h"
#include "core/sha256.h"
#include "core/utf8_path.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/tfix_fused.h"
#include "media/track.h"
#include "onnx/drba_split.h"
#include "onnx/rife_split.h"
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

std::string_view network_name(const NativeNetwork& n) {
  switch (n.role) {
    case NativeRole::TemporalFix:
      return n.half ? "temporalfix-half" : "temporalfix-full";
    case NativeRole::RifeImage:
      return "rife-image";
    case NativeRole::RifeMotion:
      return "rife-motion";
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
    case NativeRole::Drba:
      return "DistilDRBA";
    case NativeRole::Gmfss:
      return "GMFSS";
  }
  return "network";
}

// The Vulkan module the reference would be built with, as it is on the disk: a corrected Vulkan module
// replays the verdicts its predecessor judged. Empty without one.
std::string vulkan_stamp(const PlayerPaths& paths) {
  std::error_code error;
  for (const std::filesystem::path& library : backend_candidates(paths))
    if (engine_of_library(library) == core::EngineId::Vulkan &&
        std::filesystem::is_regular_file(library, error))
      return verdict_file_stamp(library);
  return {};
}

// The key shared by every network of the chain: card, driver, CUDA module as loaded and the Vulkan module of
// the reference, trial bits, bench variables.
KernelVerdictKey chain_key(const Player& p, std::uint32_t trials, const ChainEngines& c) {
  const gpu::BackendCaps caps = c.backend->capabilities();
  std::string module =
      p.library ? module_stamp(p.library->path(), p.library->opened_size(), p.library->opened_time())
                : std::string();
  if (const std::string vulkan = vulkan_stamp(p.paths); !vulkan.empty()) module += " + " + vulkan;
  // CUDA only gives its API version ("CUDA 13.0"), the same from a 580 driver to a 590: the full driver
  // version, read by Vulkan, replays the verdict after an update.
  return KernelVerdictKey{
      .card = caps.device_name,
      .driver = std::format("{} · {}", caps.driver_version, p.screen.device().driver_version),
      .module = std::move(module),
      .trials = trials,
      .bench = cuda_bench_text()};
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

// --- The reference ---

// A network of the reference: built (ONNX or manifest) at its fixed shape in the reference instance, then
// loaded with its activations on lane. precision: F32 for SPAN, whose reference is the ONNX in float end to
// end; the default elsewhere, under the reference kernels' float sums, as the cross parity measures them.
std::expected<std::unique_ptr<gpu::Engine>, Refusal> reference_engine(
    gpu::Backend& backend, const std::filesystem::path& model, const gpu::Shape& shape, gpu::Lane lane,
    std::optional<gpu::TensorType> precision = std::nullopt) {
  auto sha = core::sha256_file_known(model);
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
  std::optional<IngestProbe> ingest;
  std::filesystem::path span_model;
  WorkSize work;
  int factor = 1;
  WarpPlay play;  // without a slot: the reference writes no ring
};

// The reference pass of one network; its engines go at the end, before the next network's are built.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<VerdictShots, Refusal> reference_pass(gpu::Backend& backend, const ReferenceJob& job,
                                                    const std::filesystem::path& derived) {
  if (job.ingest) return ingest_verdict_pass(backend, *job.ingest);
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
    case NativeRole::RifeMotion: {
      auto manifest = onnx::derive_rife_fused(n.model, derived, g.padded_height, g.padded_width, n.output);
      if (!manifest) return std::unexpected(std::move(manifest.error()));
      auto engine = reference_engine(
          backend, *manifest, {.dims = {1, kernels::kRifeInputChannels, g.padded_height, g.padded_width}},
          gpu::Lane::Interpolate);
      if (!engine) return std::unexpected(std::move(engine.error()));
      return rife_verdict_pass(backend, **engine,
                               {.geometry = g,
                                .width = n.size.width,
                                .height = n.size.height,
                                .motion = n.motion,
                                .play = job.play});
    }
    case NativeRole::Drba: {
      auto manifest = onnx::derive_drba_fused(n.model, derived, g.padded_height, g.padded_width);
      if (!manifest) return std::unexpected(std::move(manifest.error()));
      auto engine = reference_engine(
          backend, *manifest, {.dims = {1, kernels::kDistilDrbaInputPlanes, g.padded_height, g.padded_width}},
          gpu::Lane::Interpolate);
      if (!engine) return std::unexpected(std::move(engine.error()));
      return drba_verdict_pass(backend, **engine,
                               {.geometry = g,
                                .width = n.size.width,
                                .height = n.size.height,
                                .motion = n.motion,
                                .play = job.play});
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
      return tfix_verdict_pass(
          backend, **encoder, **window,
          {.width = n.size.width,
           .height = n.size.height,
           .packed_planes = kernels::tfix_packed_planes(net_height, net_width, n.half, false)});
    }
    case NativeRole::Gmfss: {
      auto fixed =
          static_gmfss({.pair = n.model, .fusion = n.fusion}, g.padded_width, g.padded_height, derived);
      if (!fixed) return std::unexpected(std::move(fixed.error()));
      auto pair = reference_engine(backend, fixed->pair,
                                   {.dims = {1, kernels::kGmfssFramePlanes, g.padded_height, g.padded_width}},
                                   gpu::Lane::Pair);
      if (!pair) return std::unexpected(std::move(pair.error()));
      auto fusion =
          reference_engine(backend, fixed->fusion, {.dims = {1, 3, g.padded_height / 2, g.padded_width / 2}},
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
std::expected<VerdictShots, Refusal> native_pass(const ChainEngines& c, const NativeNetwork& n,
                                                 const WarpPlay& play) {
  gpu::Backend& backend = *c.backend;
  const auto missing = [] {
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: engine not loaded"});
  };
  const gpu::Lane motion_lane = played_lane(gpu::Lane::Interpolate, c.one_lane);
  const RifeProbe rife{.geometry = n.geometry,
                       .width = n.size.width,
                       .height = n.size.height,
                       .motion = n.motion,
                       .play = play,
                       .lane = motion_lane};
  switch (n.role) {
    case NativeRole::RifeImage:
      if (!c.rife) return missing();
      return rife_verdict_pass(backend, *c.rife, rife);
    case NativeRole::RifeMotion:
      if (!c.rife_motion) return missing();
      return rife_verdict_pass(backend, *c.rife_motion, rife);
    case NativeRole::Drba:
      if (!c.drba) return missing();
      return drba_verdict_pass(backend, *c.drba,
                               {.geometry = n.geometry,
                                .width = n.size.width,
                                .height = n.size.height,
                                .motion = n.motion,
                                .play = play,
                                .lane = motion_lane});
    case NativeRole::TemporalFix:
      if (!c.temporal_fix || !c.temporal_encoder) return missing();
      return tfix_verdict_pass(
          backend, *c.temporal_encoder, *c.temporal_fix,
          {.width = n.size.width, .height = n.size.height, .packed_planes = c.temporal_features});
    case NativeRole::Gmfss:
      if (!c.gmfss_pair || !c.gmfss_fusion) return missing();
      return gmfss_verdict_pass(backend, *c.gmfss_pair, *c.gmfss_fusion,
                                {.geometry = n.geometry,
                                 .width = n.size.width,
                                 .height = n.size.height,
                                 .pair_lane = played_lane(gpu::Lane::Pair, c.one_lane),
                                 .fusion_lane = motion_lane});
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

void log_judgement(const VerdictPlan& plan, const ChainJudgement& result) {
  const auto log = log_channel("app");
  for (std::size_t i = 0; i < plan.networks.size(); ++i) {
    const NetworkJudgement& n = result.networks[i];
    const std::string measure = n.measure ? ", " + verdict_measure_text(*n.measure) : std::string();
    const std::string shot = n.shot.empty() ? std::string() : std::format(" (worst: {})", n.shot);
    const std::string reason = n.reason.empty() ? std::string() : std::format(": {}", n.reason);
    const bool bad = n.outcome == NetworkOutcome::Refused || n.outcome == NetworkOutcome::DidNotRun;
    log->log(bad ? spdlog::level::warn : spdlog::level::info, "kernel verdict: {}{}{}{}: {}{}",
             plan.networks[i].network.label, n.cached ? " (kept)" : "", measure, shot,
             outcome_text(n.outcome), reason);
  }
  if (!result.not_kept.empty()) log->warn("kernel verdict: not kept ({})", result.not_kept);
}

// The report's "Kernel verdict" fact: what the maintainer reads first when a CUDA picture is reported.
void note_verdict_fact(const VerdictPlan& plan, const ChainJudgement& result) {
  note_report_fact("Kernel verdict", verdict_fact(plan, result));
}

}  // namespace

// --- Without the player ---

WarpPlay played_warp(const ChainEngines& c, const PlaySettings& settings) {
  return {.warp = settings.cubic_warp && c.rife_motion ? kernels::RifeWarp::CatmullRom
                                                       : kernels::RifeWarp::Bilinear,
          .doubled = c.engine != nullptr};
}

WarpPlay cuda_side(const WarpPlay& reference, const RingSlotDesc* slot) {
  WarpPlay play = reference;
  play.slot = slot;
  return play;
}

IngestProbe played_ingest(const ChainEngines& c, const PlaySettings& settings, int width, int height,
                          const ColorInfo& color, std::optional<PixelFormat> planar) {
  // TemporalIngest::ingest_plain: the reduction of the live settings, the default chroma filter, the
  // debanding before SPAN when the grade asks for it (LiveSettings::deband_source).
  return {.width = width,
          .height = height,
          .color = color,
          .out_width = c.work.width,
          .out_height = c.work.height,
          .spec = {.reduce = reduction_of(settings.downscale)},
          .deband = settings.deband && c.engine != nullptr,
          .planar = planar};
}

VerdictPlan plan_verdict(const KernelVerdictKey& base, const ChainEngines& c, const WarpPlay& play,
                         const std::optional<IngestProbe>& ingest) {
  VerdictPlan plan;
  if (c.engine && c.model) plan.networks.push_back({.network = span_network(base, c, *c.model)});
  for (const NativeNetwork& n : c.native_networks) {
    const std::string label = std::format("{} {} {}x{}", network_label(n.role), core::to_utf8(n.model.stem()),
                                          n.size.width, n.size.height);
    KernelVerdictKey key = base;
    key.network = network_name(n);
    // The warp's filter is judged with the motion: switching cubic_warp replays the verdict.
    if (n.motion && play.warp == kernels::RifeWarp::CatmullRom) key.network += "-cubic";
    // Judged without the frames of SPAN: turning SPAN on judges them.
    if (n.motion && !play.doubled) key.network += "-x1";
    // RIFE's image output read through Catmull-Rom is another split; GMFSS's fusion is another model.
    if (n.role == NativeRole::RifeImage && n.output == onnx::RifeFusedOutput::ImageCubic)
      key.network += "-cubic";
    if (n.role == NativeRole::Gmfss) key.network += " fusion " + verdict_file_stamp(n.fusion);
    key.model = n.model;
    key.width = n.size.width;
    key.height = n.size.height;
    plan.networks.push_back({.network = {.key = std::move(key), .label = label}, .native = n});
  }
  if (ingest && ingest->out_width > 0 && ingest->out_width <= ingest->width && ingest->out_height > 0 &&
      ingest->out_height <= ingest->height) {
    KernelVerdictKey key = base;
    const kernels::ref::ColorSpec color = kernel_color(ingest->color);
    const gpu::Reduction& reduce = ingest->spec.reduce;
    // Everything that picks the ingestion's kernels and coefficients: the source's size and colour, the
    // reduction and its filter, the debanding.
    key.network = std::format("ingest-{}x{}-m{}r{}s{}-k{}b{:.3f}c{:.3f}-d{}", ingest->width, ingest->height,
                              static_cast<int>(color.matrix), static_cast<int>(color.range),
                              static_cast<int>(color.siting), static_cast<int>(reduce.kind), reduce.b,
                              reduce.c, ingest->deband ? 1 : 0);
    // Only where a planar format is judged: the verdicts of the other sources keep their key.
    if (ingest->planar) key.network += std::format("-f{}", static_cast<int>(*ingest->planar));
    key.width = ingest->out_width;
    key.height = ingest->out_height;
    plan.networks.push_back(
        {.network = {.key = std::move(key),
                     .label = std::format("Ingestion {}x{} to {}x{}", ingest->width, ingest->height,
                                          ingest->out_width, ingest->out_height)},
         .ingest = ingest});
  }
  return plan;
}

std::string verdict_fact(const VerdictPlan& plan, const ChainJudgement& result) {
  std::string text;
  for (std::size_t i = 0; i < plan.networks.size() && i < result.networks.size(); ++i) {
    if (!text.empty()) text += "; ";
    const NetworkJudgement& n = result.networks[i];
    text += std::format("{} {}", plan.networks[i].network.label, outcome_text(n.outcome));
    if (n.outcome == NetworkOutcome::Refused && !n.reason.empty()) text += std::format(" ({})", n.reason);
  }
  return text.empty() ? std::string("nothing in native CUDA") : text;
}

bool moves_to_vulkan(const ChainJudgement& judged) {
  return judged.check == KernelCheck::Refused;
}

std::optional<StageFailure> refused_stage(const VerdictPlan& plan, const ChainJudgement& judged) {
  if (judged.crashed || !judged.refused_index || *judged.refused_index >= plan.networks.size())
    return std::nullopt;
  const JudgedNetwork& network = plan.networks[*judged.refused_index];
  if (network.ingest) return std::nullopt;
  const Refusal refusal{
      .code = RefusalCode::FeatureUnavailable,
      .detail = std::format("kernel verdict: {} refused, no Vulkan to take over", network.network.label)};
  if (!network.native) return StageFailure{.refusal = refusal, .stage = ChainStage::Upscale};  // SPAN
  if (network.native->role == NativeRole::TemporalFix)
    return StageFailure{.refusal = refusal, .stage = ChainStage::Upscale, .temporal_fix = true};
  return StageFailure{.refusal = refusal, .stage = ChainStage::Motion};
}

AfterVulkanMove after_vulkan_move(const PlaySettings& settings, bool playback) {
  return playback && settings.preset != Preset::Custom ? AfterVulkanMove::Rederive
                                                       : AfterVulkanMove::SameRound;
}

StageFailure moved_to_vulkan_failure() {
  return {.refusal = Refusal{.code = RefusalCode::FeatureUnavailable,
                             .detail = "kernel verdict: the chain moves to Vulkan",
                             .key = std::string(kVerdictMovedKey)}};
}

bool restarts_on_vulkan(const StageFailure& failure) {
  return failure.refusal.key == kVerdictMovedKey;
}

// --- With the player ---

bool span_refusal_kept(Player& p, const gpu::BackendInit& init, const ChainEngines& c) {
  if (c.backend_name != "cuda" || !c.engine || !c.model) return false;
  const std::optional<KernelVerdictRecord> kept = cached_verdict(
      p.paths.engines / kVerdictFile, span_network(chain_key(p, init.trials, c), c, *c.model).key);
  if (!kept || kept->state != VerdictState::Refused) return false;
  log_channel("app")->warn("kernel verdict: SPAN {}x{} refused on this card ({:.1f} dB, verdict kept)",
                           c.work.width, c.work.height, kept->psnr_db);
  return true;
}

namespace {

// The Vulkan reference's work for the networks of indices.
std::vector<ReferenceJob> reference_jobs(std::span<const JudgedNetwork> judged,
                                         std::span<const std::size_t> indices, const ChainEngines& c,
                                         const WarpPlay& play) {
  std::vector<ReferenceJob> jobs;
  for (const std::size_t i : indices) {
    ReferenceJob job{.native = judged[i].native,
                     .ingest = judged[i].ingest,
                     .work = c.work,
                     .factor = c.factor,
                     .play = play};
    if (!job.native && !job.ingest && c.model) job.span_model = c.model->path;
    jobs.push_back(std::move(job));
  }
  return jobs;
}

// The verification slot of a pass that writes the ring in playback, on the screen like the playback ring:
// SPAN's at its output size, a motion network's at its frames' size (its intermediate frames). Without it (no
// exported memory), the ring write is not judged, the tensor output is. Nothing for the other passes.
const RingSlotDesc* verification_slot(Player& p, const JudgedNetwork& j, const ChainEngines& c,
                                      std::vector<std::vector<RingSlotDesc>>& rings) {
  const std::optional<NativeNetwork>& native = j.native;
  const bool warps = native && native->motion &&
                     (native->role == NativeRole::RifeMotion || native->role == NativeRole::Drba);
  const bool span = !native && !j.ingest;
  if (!span && !warps) return nullptr;
  const WorkSize size = native ? native->size : WorkSize{c.work.width * c.factor, c.work.height * c.factor};
  auto ring = p.screen.create_ring(size.width, size.height, 1, true);
  if (!ring || ring->empty()) {
    log_channel("app")->info("kernel verdict: no verification ring ({}), {} judged without it",
                             ring ? "empty" : ring.error().detail, j.network.label);
    return nullptr;
  }
  rings.push_back(std::move(*ring));
  return &rings.back().front();
}

// The CUDA pass of one judged network, on the chain's engines.
std::expected<VerdictShots, Refusal> cuda_pass(const ChainEngines& c, const JudgedNetwork& j,
                                               const WarpPlay& play) {
  if (j.ingest) return ingest_verdict_pass(*c.backend, *j.ingest);
  if (j.native) return native_pass(c, *j.native, play);
  return span_playback_pass(*c.backend, *c.engine, c.work.width, c.work.height, c.factor, play.slot);
}

}  // namespace

ChainVerdict check_chain_kernels(Player& p, const gpu::BackendInit& init, const ChainEngines& c,
                                 const PlaySettings& settings) {
  if (c.backend_name != "cuda") return {};
  const bool enabled = p.options.kernel_check && settings.kernel_check;
  if (!enabled) {
    log_channel("app")->info("kernel verdict: skipped (\"Check the kernels\" is off)");
    note_report_fact("Kernel verdict", "skipped (kernel check off)");
    p.add_notice(i18n::ui_tr("The CUDA kernels are not checked: \"Check the kernels\" is off"));
    return {};
  }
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
    return {.judgement = {.check = KernelCheck::Refused,
                          .crashed = true,
                          .refused = "a CUDA crash in playback (kept)"}};
  }
  const WarpPlay play = played_warp(c, settings);
  const VerdictPlan judged =
      plan_verdict(chain_key(p, init.trials, c), c, play,
                   played_ingest(c, settings, p.video.decoded_width(), p.video.decoded_height(),
                                 media::track_color(p.video).value_or(ColorInfo{}),
                                 media::software_planar_format(p.video)));
  std::vector<VerdictNetwork> networks;
  networks.reserve(judged.networks.size());
  for (const JudgedNetwork& j : judged.networks) networks.push_back(j.network);
  std::vector<std::vector<RingSlotDesc>> rings;  // the verification slots, alive during their pass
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
        // The reference has no autotuner: the option would only build its networks again at each verdict.
        reference_init.trials = (reference_init.trials & ~gpu::kTrialVkAutotune) | gpu::kReferenceKernels;
        std::vector<ReferenceJob> jobs = reference_jobs(judged.networks, indices, c, play);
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
        const RingSlotDesc* slot = verification_slot(p, judged.networks[i], c, rings);
        // The window pumped meanwhile; the chain's engines are borrowed until the pass returns.
        return run_pumped_borrowing<VerdictShots>(
            "verdict-cuda",
            [&c, network = judged.networks[i], play, slot]() -> std::expected<VerdictShots, Refusal> {
              return cuda_pass(c, network, cuda_side(play, slot));
            });
      },
      // Tenths of a second for the shots of a network at 4K: off the window's thread.
      .measure = [](const VerdictShots& reference,
                    const VerdictShots& shots) -> std::expected<std::optional<ShotsMeasure>, Refusal> {
        return run_pumped_borrowing<std::optional<ShotsMeasure>>(
            "verdict-measure", [&reference, &shots]() -> std::expected<std::optional<ShotsMeasure>, Refusal> {
              return measure_shots(reference, shots);
            });
      }};
  ChainJudgement result = judge_networks(p.paths.engines / kVerdictFile, networks, enabled, runs);
  log_judgement(judged, result);
  note_verdict_fact(judged, result);
  // Nothing was checked: said, so that a CUDA picture is not believed checked. A missing reference once (it
  // is kept a day); a full video memory and the check turned off at each opening, since nothing is kept.
  if (result.check != KernelCheck::Refused) {
    const auto any = [&](NetworkOutcome outcome) {
      return std::ranges::any_of(result.networks,
                                 [&](const NetworkJudgement& n) { return n.outcome == outcome; });
    };
    i18n::Translated said;
    if (result.new_no_reference)
      said = i18n::ui_tr("The CUDA kernels could not be checked against Vulkan on this card (see log)");
    else if (any(NetworkOutcome::MemoryFull))
      said = i18n::ui_tr("The CUDA kernels could not be checked: video memory full (see log)");
    else if (!enabled && any(NetworkOutcome::NotJudged))
      said = i18n::ui_tr("The CUDA kernels are not checked: \"Check the kernels\" is off");
    p.add_notice(said);
  }
  return {.judgement = result, .stage = refused_stage(judged, result)};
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
  p.add_notice(said);
  note_report_fact("Kernel verdict", std::format("refused: {}; the chain moved to {}", refused.refused,
                                                 core::to_utf8(p.library->path().filename())));
  note_engine_facts(core::to_utf8(p.library->path().filename()), p.library->passed_over());
  log_channel("app")->warn("kernel verdict: {} refused, the chain moves to {}", refused.refused,
                           core::to_utf8(p.library->path().filename()));
  return {};
}

namespace {

// A device loss kept under key (keep_cuda_loss, keep_preparation_loss); what: "the chain 1920x1080" for the
// log. True when the relaunch must play under Vulkan.
bool keep_loss(const Player& p, bool cuda, const KernelVerdictKey& key, const Refusal& lost, bool near_sleep,
               const std::string& what) {
  const std::filesystem::path file = p.paths.engines / kVerdictFile;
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
          "our CUDA kernels crashed, the screen's device answers ({}): crash kept for {} days, {} plays "
          "under Vulkan until then (or \"Retry\")",
          lost.detail, kVerdictCrashDays, what);
      note_report_fact("Kernel verdict", std::format("CUDA crash in playback: {}", lost.detail));
      return true;
    case LossVerdict::LostTwice:
      log->error(
          "device lost again with the same CUDA chain ({}): kept for {} days, {} plays under Vulkan until "
          "then (or \"Retry\")",
          lost.detail, kVerdictLostTwiceDays, what);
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

}  // namespace

bool keep_cuda_loss(const Player& p, const ChainEngines& c, const Refusal& lost, bool near_sleep) {
  const bool cuda = c.backend_name == "cuda" && c.backend;
  return keep_loss(p, cuda, cuda ? crash_key(p, c) : KernelVerdictKey{}, lost, near_sleep,
                   std::format("the chain {}x{}", c.work.width, c.work.height));
}

KernelVerdictKey preparation_crash_key(const Player& p, const ChainEngines& c) {
  KernelVerdictKey key = chain_key(p, 0, c);
  key.network = "crash-preparing";
  if (c.model) key.model = c.model->path;
  key.width = c.work.width;
  key.height = c.work.height;
  return key;
}

bool keep_preparation_loss(const Player& p, const KernelVerdictKey& key, Refusal& lost) {
  if (lost.code != RefusalCode::DeviceLost) return false;
  // After a sleep the chain reopens (after_gap): this preparation may be the first to meet what the driver
  // dropped.
  if (!keep_loss(p, true, key, lost, loss_near_sleep(p.woke_us, suspend_aware_now_us()),
                 std::format("the chain {}x{} (lost while loading)", key.width, key.height)))
    return false;
  lost.key = std::string(kCudaCrashKey);
  return true;
}

bool preparation_crash_kept(const Player& p, const KernelVerdictKey& key) {
  const auto kept = cached_verdict(p.paths.engines / kVerdictFile, key);
  if (!kept || (kept->state != VerdictState::Crashed && kept->state != VerdictState::LostTwice)) return false;
  log_channel("app")->warn(
      "kernel verdict: the device was lost loading this CUDA chain on this card (kept, or "
      "\"Retry\")");
  note_report_fact("Kernel verdict", "refused: a device loss while loading the CUDA chain (kept)");
  return true;
}

void forget_kept_refusals(const Player& p) {
  const auto log = log_channel("app");
  if (auto forgotten = forget_refusals(p.paths.engines / kVerdictFile); !forgotten)
    log->warn("retry: kept CUDA refusals not forgotten ({})", forgotten.error().detail);
  else
    log->info("retry: kept CUDA refusals, crashes and losses forgotten");
}

}  // namespace kirari::app::play
