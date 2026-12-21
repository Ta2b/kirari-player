// RIFE in the chain. Under CUDA, the fused one from our kernels, in motion (flow and mask) except with
// --rife-image, with its half-size pass; a refusal stops the stage. Under Vulkan, the fused one in motion
// (the warp then reads the graded sources once each, source_grade.h) except with --rife-image; otherwise
// image RIFE, the fused one, then the whole network.
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "app/play/engines/motion_model.h"
#include "app/play/live/chain_setup.h"
#include "app/play/settings/paths.h"
#include "chain/plan/fused_choice.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

std::unexpected<StageFailure> stage_refused(Refusal refusal, std::optional<ChainStage> stage) {
  return std::unexpected(StageFailure{.refusal = std::move(refusal), .stage = stage});
}

// --- CUDA, RIFE image ---

// Nothing (window closed during the build): "stop"; a refusal: log and whole RIFE; a cancellation ("Cancel
// and watch"): interpolation goes without any other build.
enum class Fused : std::uint8_t { Loaded, Declined, Closed, Stopped };

// A RIFE load: what the fused one and image RIFE share.
struct RifeLoad {
  Player& p;
  const gpu::BackendInit& init;
  ChainEngines& c;
  const PlaySettings& settings;
  InnerFallbacks& inner;
  const std::string& library;
  std::filesystem::path models_dir;
  std::filesystem::path rife_model;  // the chain's RIFE: only called when c.rife_model has one
  bool fused_wanted = false;
  std::optional<Refusal> stopped;

  // Fused RIFE (kernels/spec/rife_fused.h) in place of the whole engine, at geometry g: the image, or in
  // motion the flow and mask of the final warp.
  Fused try_fused(const kernels::RifeGeometry& g, std::unique_ptr<gpu::Engine>& into, bool motion = false);
  // A whole RIFE engine of `model` at geometry g.
  std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> engine(
      const std::filesystem::path& model, const kernels::RifeGeometry& g);
  // Image RIFE, fused otherwise whole.
  std::expected<bool, StageFailure> image();
  // Vulkan: fused RIFE in motion; true without loading it (refusal, fused one set aside): image RIFE follows.
  std::expected<bool, StageFailure> vulkan_motion();
  std::expected<bool, StageFailure> cuda_direct();
  std::expected<bool, StageFailure> selected(bool use_rife);
};

Fused RifeLoad::try_fused(const kernels::RifeGeometry& g, std::unique_ptr<gpu::Engine>& into, bool motion) {
  if (!fused_wanted) return Fused::Declined;
  const auto log = log_channel("app");
  const onnx::RifeFusedOutput output = rife_fused_output(motion, settings.cubic_warp);
  const std::string key = inner_key(std::format("rife-fused {}", onnx::output_name(output)), library,
                                    rife_model, g.padded_width, g.padded_height);
  if (const Refusal* before = inner.refused(ChainStage::Motion, key)) {
    c.rife_fused_refused = before->code;  // the panel still says why the whole one runs
    return Fused::Declined;
  }
  auto fused = prepare_rife_fused(p, init, *c.backend, rife_model, models_dir, g, output);
  if (!fused && !engine_may_retry(fused.error())) {
    stopped = std::move(fused.error());
    return Fused::Stopped;
  }
  if (!fused) {
    log->warn("fused RIFE unavailable ({}): {}", fused.error().detail, motion ? "RIFE frame" : "whole RIFE");
    c.rife_fused_refused = fused.error().code;
    inner.failed(ChainStage::Motion, key, fused.error());
    return Fused::Declined;
  }
  if (!*fused) return Fused::Closed;
  into = std::move(**fused);
  c.rife_fused = true;
  log->info("fused RIFE: six engines and glue kernels, {}", motion ? "motion" : "frame");
  return Fused::Loaded;
}

std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> RifeLoad::engine(
    const std::filesystem::path& model, const kernels::RifeGeometry& g) {
  return prepare_engine(p, init, *c.backend, model,
                        gpu::Shape{.dims = {1, c.rife_planes, g.padded_height, g.padded_width}},
                        EngineLabel{.name = "RIFE",
                                    .model = core::to_utf8(model.stem()),
                                    .width = g.padded_width,
                                    .height = g.padded_height},
                        gpu::Lane::Interpolate);
}

std::expected<bool, StageFailure> RifeLoad::image() {
  const Fused tried = try_fused(c.image_geometry, c.rife);
  if (tried == Fused::Closed) return false;
  if (tried == Fused::Stopped) return stage_refused(std::move(*stopped), ChainStage::Motion);
  if (c.rife) return true;
  auto loaded = engine(rife_model, c.image_geometry);
  if (!loaded) return stage_refused(std::move(loaded.error()), ChainStage::Motion);
  if (!*loaded) return false;
  c.rife = std::move(**loaded);
  return true;
}

std::expected<bool, StageFailure> RifeLoad::vulkan_motion() {
  if (p.options.rife_image || !fused_wanted) return true;
  const Fused tried = try_fused(c.geometry, c.rife_motion, true);
  if (tried == Fused::Closed) return false;
  if (tried == Fused::Stopped) return stage_refused(std::move(*stopped), ChainStage::Motion);
  if (c.rife_motion) {
    log_channel("app")->info("RIFE motion: estimated at {}x{}, warp at {}x{}", c.rife_size.width,
                             c.rife_size.height, c.work.width, c.work.height);
  }
  return true;
}

std::expected<bool, StageFailure> RifeLoad::cuda_direct() {
  const bool motion = !p.options.rife_image;
  const auto output = rife_fused_output(motion, settings.cubic_warp);
  const auto& g = motion ? c.geometry : c.image_geometry;
  auto loaded = prepare_rife_fused(p, init, *c.backend, rife_model, models_dir, g, output);
  if (!loaded) return stage_refused(std::move(loaded.error()), ChainStage::Motion);
  if (!*loaded) return false;
  (motion ? c.rife_motion : c.rife) = std::move(**loaded);
  c.rife_fused = true;
  c.rife_cuda_direct = true;
  c.native_networks.push_back({.role = motion ? NativeRole::RifeMotion : NativeRole::RifeImage,
                               .model = rife_model,
                               .size = motion ? c.rife_size : c.work,
                               .geometry = g,
                               .motion = motion,
                               .output = output});
  return load_half_rife(p, init, c, settings, inner, library, models_dir);
}

std::expected<bool, StageFailure> RifeLoad::selected(bool use_rife) {
  if (!use_rife) return true;
  if (c.backend->capabilities().name == "cuda") return cuda_direct();
  // Vulkan: the fused one when fused_choice.h wants it and the model splits, in motion first. With image
  // RIFE, the network returns finished frames that the screen graded every one of (165 per second at 165 Hz);
  // in motion, the warp reads the graded sources once each (source_grade.h). The motion variant is replayed
  // against the whole network's image by rife_fused_chain_test. Any refusal keeps image RIFE, fused then
  // whole.
  const auto log = log_channel("app");
  const std::string fused_declined =
      rife_fused_declined(settings, c.backend->capabilities().rife_fused, c.rife_planes);
  fused_wanted = fused_declined.empty();
  if (settings.rife_fused && !fused_wanted) log->info("fused RIFE not used: {}", fused_declined);
  auto motion = vulkan_motion();
  if (!motion || !*motion) return motion;
  if (c.rife_motion) return true;
  if (!p.options.rife_image) log->info("RIFE Vulkan: frame, without the motion fused RIFE");
  return image();
}

}  // namespace

std::expected<bool, StageFailure> load_rife(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                            const PlaySettings& settings, InnerFallbacks& inner,
                                            const std::string& library) {
  const bool use_rife =
      settings.rife_factor >= 2 && c.rife_model && !c.use_drba() && c.gmfss_use != GmfssUse::Only;
  c.geometry = kernels::rife_geometry(c.rife_size.width, c.rife_size.height);
  c.image_geometry = kernels::rife_geometry(c.work.width, c.work.height);
  if (use_rife) {
    auto planes = rife_input_planes(*c.rife_model);
    if (!planes) return stage_refused(std::move(planes.error()), ChainStage::Motion);
    c.rife_planes = *planes;
  }
  RifeLoad load{.p = p,
                .init = init,
                .c = c,
                .settings = settings,
                .inner = inner,
                .library = library,
                .models_dir = paths::derived_models(p.paths),
                .rife_model = c.rife_model.value_or(std::filesystem::path())};
  return load.selected(use_rife);
}

}  // namespace kirari::app::play
