// Temporal stabilization in the chain (temporal_fix.h, upscale_temporal.cpp): the model of the chosen
// strength, fixed to the work size and its input split into seven frames, built then loaded, under CUDA or
// Vulkan. A refusal leaves playback without it, the reason in the log, remembered for the session.
//
// The fused version goes first (kernels/spec/tfix_fused.h, docs/temporalfix.md): the model split into five
// small engines linked by our glue kernels (CUDA, the window as one CUDA graph; GLSL under Vulkan), the six
// supports in one batch. If it does not apply (unknown model structure, size, build refused), the reason goes
// to the log (remembered for the session); under Vulkan, the graph with the encoder's cache takes its place
// (rank 5 brought down to rank 4, lower/pass_rank.cpp), under CUDA playback goes on without it. A preparation
// stopped by the user does not start this graph.
#include <cstdint>
#include <format>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "app/play/engines/derived_model.h"
#include "app/play/engines/temporal_fix_model.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain_setup.h"
#include "app/play/settings/paths.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "kernels/spec/tfix_fused.h"
#include "onnx/tfix_split.h"

namespace kirari::app::play {
namespace {

// First build announced as long as no past one gives it: 79 s for the full-size graph in 1080p on an RTX 4070
// Ti (level 3, without tiling).
constexpr double kTemporalFixFirstBuildS = 80.0;
// The encoder alone: four convolutions and a Resize, built in a few seconds.
constexpr double kTemporalFixEncoderFirstBuildS = 10.0;
// The fused window: four small fixed-shape engines (blocks and head, batches of six).
constexpr double kTemporalFixFusedFirstBuildS = 40.0;

// --- Fused version ---

enum class FusedLoad : std::uint8_t { Loaded, Declined, Stopped, Closed };

// The two fused engines, the encoder then the window. Declined: the reason in the log (remembered for the
// session under key when it is an engine refusal), the graph with the encoder's cache follows; Stopped: the
// preparation stopped ("Cancel and watch", dropped video, changed setting, lost device), in stopped, and
// nothing else is built; Closed: the window was closed during a build.
FusedLoad load_fused(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                     const std::filesystem::path& onnx, bool half, InnerFallbacks& inner,
                     const std::string& key, std::optional<Refusal>& stopped) {
  const auto log = log_channel("app");
  const int net_height = half ? c.work.height / 2 : c.work.height;
  const int net_width = half ? c.work.width / 2 : c.work.width;
  if (!kernels::tfix_size_valid(net_height, net_width)) {
    log->info("temporal stabilization: network {}x{} outside the fused kernels, encoder cache graph",
              net_width, net_height);
    return FusedLoad::Declined;
  }
  if (inner.refused(ChainStage::Upscale, key, StagePart::TemporalFix) != nullptr) {
    log->info("fused temporal stabilization refused earlier in the session: encoder cache graph");
    return FusedLoad::Declined;
  }
  const gpu::Shape shape{.dims = {1, kernels::kTfixImage, c.work.height, c.work.width}};
  const auto build =
      [&](onnx::TfixRole role,
          double first_build_s) -> std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> {
    auto manifest =
        onnx::derive_tfix_fused(onnx, paths::derived_models(p.paths), role, net_height, net_width, half);
    if (!manifest) return std::unexpected(std::move(manifest.error()));
    // One set of pieces per role, size and half size: only the last sizes served stay.
    purge_sized_derivatives(paths::derived_models(p.paths), onnx::tfix_fused_family(onnx, role, half),
                            *manifest);
    return prepare_engine(p, init, *c.backend, *manifest, shape,
                          EngineLabel{.name = i18n::tr("Temporal stabilization"),
                                      .model = core::to_utf8(onnx.stem()),
                                      .role = gpu::EngineRole::TemporalFix,
                                      .width = c.work.width,
                                      .height = c.work.height,
                                      .first_build_s = first_build_s},
                          gpu::Lane::Upscale);
  };
  const auto declined = [&](Refusal refusal) {
    // A stopped preparation is not an engine refusal: the graph is not built in its place.
    if (!engine_may_retry(refusal)) {
      stopped = std::move(refusal);
      return FusedLoad::Stopped;
    }
    log->warn("fused temporal stabilization refused ({}): encoder cache graph", refusal.detail);
    inner.failed(ChainStage::Upscale, key, refusal, StagePart::TemporalFix);
    return FusedLoad::Declined;
  };
  auto encoder = build(onnx::TfixRole::Encoder, kTemporalFixEncoderFirstBuildS);
  if (!encoder) return declined(std::move(encoder.error()));
  if (!*encoder) return FusedLoad::Closed;
  auto window = build(onnx::TfixRole::Window, kTemporalFixFusedFirstBuildS);
  if (!window) return declined(std::move(window.error()));
  if (!*window) return FusedLoad::Closed;
  const std::size_t frames = 2 * static_cast<std::size_t>(kTemporalFixFrames);
  if ((**encoder)->input_names().size() != 1 || (**window)->input_names().size() != frames) {
    return declined(
        Refusal{RefusalCode::ModelMismatch,
                std::format("{} and {} inputs instead of 1 and {}", (**encoder)->input_names().size(),
                            (**window)->input_names().size(), frames)});
  }
  c.temporal_fix = std::move(**window);
  c.temporal_encoder = std::move(**encoder);
  c.temporal_features = kernels::tfix_packed_planes(net_height, net_width, half);
  if (c.backend_name == "cuda")
    c.native_networks.push_back(
        {.role = NativeRole::TemporalFix, .model = onnx, .size = c.work, .half = half});
  return FusedLoad::Loaded;
}

// --- Graph with the encoder's cache ---

// The graph with the encoder's cache, built then loaded; refused says a refusal and returns playback without
// the stabilization.
using TemporalLoad = std::expected<bool, StageFailure>;

TemporalLoad load_graph(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                        const std::filesystem::path& found, TemporalFix fix, bool half,
                        const std::function<TemporalLoad(const Refusal&)>& refused) {
  const auto log = log_channel("app");
  auto graph = temporal_fix_graph(found, half, paths::derived_models(p.paths));
  if (!graph) return refused(graph.error());
  // The shape of a frame.
  const gpu::Shape shape{.dims = {1, 3, c.work.height, c.work.width}};
  const auto build = [&](const std::filesystem::path& onnx, double first_build_s) {
    return prepare_engine(p, init, *c.backend, onnx, shape,
                          EngineLabel{.name = i18n::tr("Temporal stabilization"),
                                      .model = core::to_utf8(found.stem()),
                                      .role = gpu::EngineRole::TemporalFix,
                                      .width = c.work.width,
                                      .height = c.work.height,
                                      .first_build_s = first_build_s},
                          gpu::Lane::Upscale);
  };
  auto engine = build(*graph, kTemporalFixFirstBuildS);
  if (!engine) return refused(engine.error());
  if (!*engine) return false;  // window closed during the build
  const int inputs = 2 * kTemporalFixFrames;
  if ((**engine)->input_names().size() != static_cast<std::size_t>(inputs)) {
    return refused(Refusal{RefusalCode::ModelMismatch,
                           std::format("{} inputs instead of {}", (**engine)->input_names().size(), inputs)});
  }
  auto encoder_graph = temporal_fix_encoder(found, half, paths::derived_models(p.paths));
  if (!encoder_graph) return refused(encoder_graph.error());
  auto encoder = build(*encoder_graph, kTemporalFixEncoderFirstBuildS);
  if (!encoder) return refused(encoder.error());
  if (!*encoder) return false;
  if ((**encoder)->input_names().size() != 1) {
    return refused(Refusal{RefusalCode::ModelMismatch, std::format("encoder with {} inputs instead of one",
                                                                   (**encoder)->input_names().size())});
  }
  c.temporal_fix = std::move(**engine);
  c.temporal_encoder = std::move(**encoder);
  c.temporal_features = onnx::feature_channels(temporal_fix_cache(half));
  log->info("temporal stabilization {}: {} at {}x{}{}", name(fix), core::to_utf8(found.filename()),
            c.work.width, c.work.height, half ? ", half-size network" : "");
  return true;
}

}  // namespace

// --- Loading the stage ---

std::vector<std::filesystem::path> temporal_fix_dirs(const PlayerPaths& paths) {
  return {paths.models / kTemporalFixDir};
}

std::expected<bool, StageFailure> load_temporal_fix(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                                    const PlaySettings& settings, InnerFallbacks& inner,
                                                    const std::string& library) {
  const TemporalFix fix = settings.temporal_fix;
  if (fix == TemporalFix::Off) return true;
  const auto log = log_channel("app");
  const bool on_cuda = c.backend_name == "cuda";
  if (!on_cuda && c.backend_name != "vulkan") {
    log->info(
        "temporal stabilization: engine {} does not run it (CUDA or Vulkan), playing without "
        "it",
        c.backend_name);
    p.add_notice(i18n::ui_tr("Temporal stabilization unavailable: playing without it"));
    return true;
  }
  const std::vector<std::filesystem::path> dirs = temporal_fix_dirs(p.paths);
  const std::optional<std::filesystem::path> found = find_temporal_fix(fix, dirs);
  if (!found) {
    log->warn("temporal stabilization: {} not found in the models ({}), playing without it",
              level_of(fix).model, kTemporalFixDir);
    p.add_notice(i18n::ui_tr("Temporal stabilization: model not found, playing without it"));
    return true;
  }
  const std::string key = inner_key(settings.temporal_fix_full ? "temporal-fix-full" : "temporal-fix",
                                    library, *found, c.work.width, c.work.height);
  if (inner.refused(ChainStage::Upscale, key, StagePart::TemporalFix) != nullptr) {
    log->info("temporal stabilization refused earlier in the session: playing without it");
    return true;
  }
  const auto refused = [&](const Refusal& refusal) -> TemporalLoad {
    if (!engine_may_retry(refusal))
      return std::unexpected(
          StageFailure{.refusal = refusal, .stage = ChainStage::Upscale, .temporal_fix = true});
    log->warn("temporal stabilization refused ({}): playing without it", refusal.detail);
    inner.failed(ChainStage::Upscale, key, refusal, StagePart::TemporalFix);
    return true;
  };
  const bool half = !settings.temporal_fix_full;
  if (!temporal_fix_fits(c.work.width, c.work.height, half)) {
    log->info("temporal stabilization: odd work size {}x{}{}, playing without it", c.work.width,
              c.work.height, half ? " at half size" : "");
    p.add_notice(i18n::ui_tr("Temporal stabilization unavailable at this work size: playing without it"));
    return true;
  }
  // The fused version has its own key: its remembered refusal lets the cached graph try.
  const std::string fused_key =
      inner_key(settings.temporal_fix_full ? "temporal-fix-fused-full" : "temporal-fix-fused", library,
                *found, c.work.width, c.work.height);
  std::optional<Refusal> stopped;
  switch (load_fused(p, init, c, *found, half, inner, fused_key, stopped)) {
    case FusedLoad::Loaded:
      log->info("fused temporal stabilization {}: {} at {}x{}{}", name(fix), core::to_utf8(found->filename()),
                c.work.width, c.work.height, half ? ", half-size network" : "");
      return true;
    case FusedLoad::Stopped:
      return refused(*stopped);
    case FusedLoad::Closed:
      return false;
    case FusedLoad::Declined:
      break;
  }
  // Native CUDA: no graph as a fallback, playback goes on without stabilization.
  if (on_cuda) {
    log->warn(
        "fused temporal stabilization refused, without a fallback graph in native CUDA: playing without "
        "it");
    return true;  // said on screen by its note (stage_notice)
  }
  return load_graph(p, init, c, *found, fix, half, refused);
}

}  // namespace kirari::app::play
