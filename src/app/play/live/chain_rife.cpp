// RIFE dans la chaîne. Sous CUDA, le fusionné de nos noyaux, en mouvement (flot et masque) sauf --rife-image,
// avec ses passes à l'essai (paires calmes, demi-taille) ; un refus arrête l'étage. Sous Vulkan, RIFE image :
// le fusionné, sinon le réseau entier.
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

// --- RIFE des paires calmes (essai) ---

// P6.17, essai (--rife-calm-model) : le fusionné en mouvement d'un RIFE plus léger, à la forme de
// rife_motion, pour la passe du milieu des paires calmes. Facultatif : un modèle aux autres plans ou à un
// autre remplissage, une construction refusée le laissent de côté, la raison au journal (essai : un refus
// n'arrête pas la lecture). C08-12 : un refus de construction est retenu pour la séance (inner_key), la
// réouverture suivante ne la refait pas. Faux : la fenêtre fermée pendant la construction.
std::expected<bool, StageFailure> load_calm_rife(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                                 InnerFallbacks& inner, const std::string& library,
                                                 const std::filesystem::path& models_dir) {
  if (!c.rife_motion || !p.options.rife_calm_model) return true;
  const auto log = log_channel("app");
  const std::filesystem::path& calm = *p.options.rife_calm_model;
  auto planes = rife_input_planes(calm);
  if (!planes || *planes != c.rife_planes || rife_padding_multiple(calm) != c.rife_align) {
    log->warn("RIFE des paires calmes ignoré : {} n'a pas les plans ni le remplissage du RIFE principal",
              core::to_utf8(calm.filename()));
    return true;
  }
  const kernels::RifeGeometry& g = c.geometry;
  const std::string key = inner_key("rife-calm-cuda", library, calm, g.padded_width, g.padded_height);
  if (inner.refused(ChainStage::Motion, key) != nullptr) return true;
  auto loaded = prepare_rife_fused(p, init, *c.backend, calm, models_dir, g, onnx::RifeFusedOutput::Motion);
  if (!loaded) {
    if (!engine_may_retry(loaded.error()))
      return stage_refused(std::move(loaded.error()), ChainStage::Motion);
    log->warn("RIFE des paires calmes ignoré : {}", loaded.error().detail);
    inner.failed(ChainStage::Motion, key, loaded.error());
    return true;
  }
  if (!*loaded) return false;
  c.rife_motion_calm = std::move(**loaded);
  log->info("RIFE des paires calmes : {}", core::to_utf8(calm.stem()));
  return true;
}

// --- CUDA, RIFE image ---

// Rien (fenêtre fermée pendant la construction) : « arrêt » ; un refus : journal et RIFE entier ; une
// annulation (« Annuler et regarder ») : l'interpolation part sans autre construction (A08-01, A31-15).
enum class Fused : std::uint8_t { Loaded, Declined, Closed, Stopped };

// Un chargement de RIFE : ce que partagent le fusionné et RIFE image.
struct RifeLoad {
  Player& p;
  const gpu::BackendInit& init;
  ChainEngines& c;
  const PlaySettings& settings;
  InnerFallbacks& inner;
  const std::string& library;
  std::filesystem::path models_dir;
  std::filesystem::path rife_model;  // le RIFE de la chaîne : appelé seulement quand c.rife_model en a un
  bool fused_wanted = false;
  std::optional<Refusal> stopped;

  // RIFE image fusionné (kernels/spec/rife_fused.h) à la place du moteur entier, à la géométrie g.
  Fused try_fused(const kernels::RifeGeometry& g, std::unique_ptr<gpu::Engine>& into);
  // Un moteur RIFE entier de `model` à la géométrie g.
  std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> engine(
      const std::filesystem::path& model, const kernels::RifeGeometry& g);
  // RIFE image, fusionné sinon entier.
  std::expected<bool, StageFailure> image();
  std::expected<bool, StageFailure> cuda_direct();
  std::expected<bool, StageFailure> selected(bool use_rife);
};

Fused RifeLoad::try_fused(const kernels::RifeGeometry& g, std::unique_ptr<gpu::Engine>& into) {
  if (!fused_wanted) return Fused::Declined;
  const auto log = log_channel("app");
  const onnx::RifeFusedOutput output = rife_fused_output(false, settings.cubic_warp);
  const std::string key = inner_key(std::format("rife-fused {}", onnx::output_name(output)), library,
                                    rife_model, g.padded_width, g.padded_height);
  if (const Refusal* before = inner.refused(ChainStage::Motion, key)) {
    c.rife_fused_refused = before->code;  // le panneau dit encore pourquoi l'entier tourne
    return Fused::Declined;
  }
  auto fused = prepare_rife_fused(p, init, *c.backend, rife_model, models_dir, g, output);
  if (!fused && !engine_may_retry(fused.error())) {
    stopped = std::move(fused.error());
    return Fused::Stopped;
  }
  if (!fused) {
    log->warn("RIFE fusionné indisponible ({}) : RIFE entier", fused.error().detail);
    c.rife_fused_refused = fused.error().code;
    inner.failed(ChainStage::Motion, key, fused.error());
    return Fused::Declined;
  }
  if (!*fused) return Fused::Closed;
  into = std::move(**fused);
  c.rife_fused = true;
  log->info("RIFE fusionné : six moteurs et noyaux de colle, image");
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
  auto calm = load_calm_rife(p, init, c, inner, library, models_dir);
  if (!calm || !*calm) return calm;
  return load_half_rife(p, init, c, settings, inner, library, models_dir);
}

std::expected<bool, StageFailure> RifeLoad::selected(bool use_rife) {
  if (!use_rife) return true;
  if (c.backend->capabilities().name == "cuda") return cuda_direct();
  // Vulkan : RIFE image, la voie mouvement n'y est pas qualifiée. Le fusionné quand fused_choice.h le veut
  // et que le modèle se coupe ; tout échec garde le RIFE entier.
  const auto log = log_channel("app");
  const std::string fused_declined =
      rife_fused_declined(settings, c.backend->capabilities().rife_fused, c.rife_planes);
  fused_wanted = fused_declined.empty();
  if (settings.rife_fused && !fused_wanted) log->info("RIFE fusionné non utilisé : {}", fused_declined);
  if (!p.options.rife_image) log->info("RIFE Vulkan : image du réseau entier (voie mouvement non qualifiée)");
  return image();
}

}  // namespace

std::expected<bool, StageFailure> load_rife(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                            const PlaySettings& settings, InnerFallbacks& inner,
                                            const std::string& library) {
  const bool use_rife =
      settings.rife_factor >= 2 && c.rife_model && !c.use_drba() && c.gmfss_use != GmfssUse::Only;
  c.rife_align = use_rife ? rife_padding_multiple(*c.rife_model) : kernels::kRifeAlign;
  c.geometry = kernels::rife_geometry(c.rife_size.width, c.rife_size.height, c.rife_align);
  c.image_geometry = kernels::rife_geometry(c.work.width, c.work.height, c.rife_align);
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
