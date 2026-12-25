// GMFSS Fortuna Union in the chain (upscale_gmfss.cpp): its two graphs found next to RIFE, fixed to
// playback's padded planes, built then loaded at the work size, on an engine that runs them
// (BackendCaps::gmfss). CUDA has kernels for both graphs; Vulkan has some for the pair, cut in pieces, and
// goes back to the whole pair if they are refused. A refusal leaves RIFE alone, the reason in the log,
// remembered for the session.
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "app/play/engines/gmfss_model.h"
#include "app/play/engines/motion_model.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain_setup.h"
#include "app/play/settings/paths.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"
#include "onnx/gmfss_fused.h"
#include "onnx/gmfss_pair_pieces.h"
#include "onnx/gmfss_pair_split.h"

namespace kirari::app::play {
namespace {

// A graph replaced by the manifest that the engine's kernels read, derived from it for the fusion's size.
using Derivation = std::expected<std::filesystem::path, Refusal> (*)(const std::filesystem::path& model,
                                                                     int height, int width);
std::expected<std::filesystem::path, Refusal> manifest_of(const std::filesystem::path& model,
                                                          Derivation derive, const kernels::RifeGeometry& g) {
  return derive_pumped([model, derive, height = g.padded_height / 2, width = g.padded_width / 2] {
    return derive(model, height, width);
  });
}

// The engines of GMFSS on a chain's backend; nothing in an engine: window closed during its build.
struct GmfssLoad {
  using Loaded = std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal>;

  Player& p;
  const gpu::BackendInit& init;
  const ChainEngines& c;
  const kernels::RifeGeometry& g;
  const GmfssModels& graphs;
  InnerFallbacks& inner;
  std::string pieces_key;  // of the pair in pieces refused under Vulkan
  bool on_cuda;

  Loaded pair() const;
  Loaded fusion() const;

 private:
  Loaded engine(const std::filesystem::path& model, const gpu::Shape& shape, std::string name,
                gpu::Lane lane) const {
    return prepare_engine(p, init, *c.backend, model, shape,
                          EngineLabel{.name = std::move(name),
                                      .model = core::to_utf8(model.stem()),
                                      .role = gpu::EngineRole::Interpolation,
                                      .width = static_cast<int>(shape.dims[3]),
                                      .height = static_cast<int>(shape.dims[2]),
                                      .first_build_s = on_cuda ? 1.0 : kDefaultBuildSeconds},
                          played_lane(lane, c.one_lane));
  }
  Loaded pair_engine(const std::filesystem::path& model) const {
    return engine(model, gpu::Shape{.dims = {1, kernels::kGmfssFramePlanes, g.padded_height, g.padded_width}},
                  i18n::tr("GMFSS (pair)"), gpu::Lane::Pair);
  }
};

// Under CUDA, GMFlow estimates the motion at the fusion's size, which the verdict judges against Vulkan.
GmfssLoad::Loaded GmfssLoad::pair() const {
  if (!on_cuda && inner.refused(ChainStage::Motion, pieces_key) != nullptr) return pair_engine(graphs.pair);
  const auto manifest =
      manifest_of(graphs.pair, on_cuda ? onnx::derive_gmfss_pair : onnx::derive_gmfss_pieces, g);
  Loaded loaded = manifest ? pair_engine(*manifest) : std::unexpected(manifest.error());
  if (loaded || on_cuda || !engine_may_retry(loaded.error())) return loaded;
  log_channel("app")->warn("GMFSS pair in pieces refused ({}): the whole graph", loaded.error().detail);
  inner.failed(ChainStage::Motion, pieces_key, loaded.error());
  return pair_engine(graphs.pair);
}

GmfssLoad::Loaded GmfssLoad::fusion() const {
  std::filesystem::path model = graphs.fusion;
  if (on_cuda) {
    auto manifest = manifest_of(model, onnx::derive_gmfss_fused, g);
    if (!manifest) return std::unexpected(std::move(manifest.error()));
    model = std::move(*manifest);
  }
  return engine(model, gpu::Shape{.dims = {1, 3, g.padded_height / 2, g.padded_width / 2}},
                i18n::tr("GMFSS (fusion)"), gpu::Lane::Interpolate);
}

void configure_gmfss(ChainEngines& c, WorkSize size) {
  const auto log = log_channel("app");
  c.gmfss_use = GmfssUse::Only;
  log->info("GMFSS union: every instant at {}x{}", size.width, size.height);
}

}  // namespace

GmfssUse gmfss_wanted(const PlaySettings& settings) {
  if (settings.rife_factor < 2) return GmfssUse::Off;
  return settings.motion_engine == MotionEngine::Gmfss ? GmfssUse::Only : GmfssUse::Off;
}

std::expected<FixedGmfss, Refusal> fixed_gmfss(const GmfssModels& models, WorkSize size,
                                               const kernels::RifeGeometry& g,
                                               const std::filesystem::path& dir) {
  auto graphs = static_gmfss(models, g.padded_width, g.padded_height, dir);
  if (!graphs) return std::unexpected(std::move(graphs.error()));
  NativeNetwork judged{
      .role = NativeRole::Gmfss, .model = models.pair, .fusion = models.fusion, .size = size, .geometry = g};
  return FixedGmfss{.graphs = std::move(*graphs), .judged = std::move(judged)};
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<bool, StageFailure> load_gmfss(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                             const PlaySettings& settings, InnerFallbacks& inner,
                                             const std::string& library) {
  const GmfssUse use = gmfss_wanted(settings);
  if (use == GmfssUse::Off) return true;
  const auto log = log_channel("app");
  const char* const without = "RIFE instead";
  const gpu::BackendCaps caps = c.backend->capabilities();
  if (!caps.gmfss) {
    log->warn("GMFSS union: engine {} does not run it, {}", c.backend_name, without);
    p.add_notice(i18n::ui_tr("GMFSS unavailable: RIFE plays instead"));
    return true;
  }
  const bool on_cuda = caps.name == "cuda";
  // An old export can remain in a personal folder ahead of the package's new models.
  std::string dropped;
  const auto usable = find_usable_gmfss(c.model_places, dropped);
  if (!usable) {
    log->warn("GMFSS union refused ({}): {}", usable.error().detail, without);
    p.add_notice(i18n::ui_tr("GMFSS: model not found, RIFE plays instead"));
    return true;
  }
  if (!dropped.empty())
    log->warn("GMFSS union: {}; {} instead", dropped, core::to_utf8(usable->pair.filename()));
  const GmfssModels& chosen = *usable;
  const WorkSize size = c.work;
  const kernels::RifeGeometry g = kernels::rife_geometry(size.width, size.height, kernels::kGmfssAlign);
  const auto key_of = [&](std::string_view what) {
    return inner_key(what, library, chosen.pair, g.padded_width, g.padded_height);
  };
  const std::string key = key_of(on_cuda ? "gmfss-cuda" : "gmfss");
  if (inner.refused(ChainStage::Motion, key, StagePart::Gmfss) != nullptr) {
    log->info("GMFSS union refused earlier in the session: {}", without);
    return true;
  }
  const auto refused = [&](const Refusal& refusal) -> std::expected<bool, StageFailure> {
    c.one_lane = true;  // RIFE, in its place, plays on a single lane
    if (!engine_may_retry(refusal))
      return std::unexpected(StageFailure{.refusal = refusal, .stage = ChainStage::Motion});
    log->warn("GMFSS union refused ({}): {}", refusal.detail, without);
    inner.failed(ChainStage::Motion, key, refusal, StagePart::Gmfss);
    return true;
  };
  auto fixed = fixed_gmfss(chosen, size, g, paths::derived_models(p.paths));
  if (!fixed) return refused(fixed.error());
  // --gmfss-lanes: GMFSS alone on the parallel lanes, settled before its engines load (played_lane).
  c.one_lane = !p.options.gmfss_lanes;
  const GmfssLoad load{.p = p,
                       .init = init,
                       .c = c,
                       .g = g,
                       .graphs = fixed->graphs,
                       .inner = inner,
                       .pieces_key = key_of("gmfss-pieces"),
                       .on_cuda = on_cuda};
  auto pair = load.pair();
  if (!pair) return refused(pair.error());
  if (!*pair) return false;
  auto fusion = load.fusion();
  if (!fusion) return refused(fusion.error());
  if (!*fusion) return false;
  c.gmfss_pair = std::move(**pair);
  c.gmfss_fusion = std::move(**fusion);
  if (on_cuda) c.native_networks.push_back(std::move(fixed->judged));
  configure_gmfss(c, size);
  return true;
}

std::expected<bool, StageFailure> load_motion(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                              const PlaySettings& settings, InnerFallbacks& inner,
                                              const std::string& library) {
  const GmfssUse use = gmfss_wanted(settings);
  if (use == GmfssUse::Only) {
    auto gmfss = load_gmfss(p, init, c, settings, inner, library);
    if (!gmfss || !*gmfss) return gmfss;
  }
  auto rife = load_rife(p, init, c, settings, inner, library);
  if (!rife || !*rife) return rife;
  return true;
}

}  // namespace kirari::app::play
