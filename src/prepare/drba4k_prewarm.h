// Recette compacte DistilDRBA entière, limitée au graphe et à la cible qualifiés.
#pragma once

#include <utility>

#include "prepare/builder.h"

namespace kirari::prepare {

inline bool drba4k_prefers_classic(const gpu::ModelSpec& model, const TrtexecConfig& config,
                                   const gpu::ShapeSet& shapes) {
#if defined(__linux__)
  constexpr bool qualified_os = true;
#else
  constexpr bool qualified_os = false;
#endif
  const auto& runtime = config.runtime;
  const auto& device = config.device;
  const gpu::Shape exact{{1, 7, 2176, 3840}};
  return qualified_os && runtime.major == 11 && runtime.minor == 3 && runtime.patch == 0 &&
         runtime.headers_build == 99 && config.prebuilt_runtime_build == 99 &&
         device.name == "NVIDIA GeForce RTX 4070 Ti" && device.sm_major == 8 && device.sm_minor == 9 &&
         model.precision == gpu::TensorType::F16 && model.tuned && !config.hwc8_io && !config.hwc8_output &&
         model.sha256 == "33943bec3fbaf2624673a7311e2ec52a300f2d5dd6e24c2a8ca0e0cee9764648" &&
         shapes.min == exact && shapes.opt == exact && shapes.max == exact;
}

// Le compact certifié déjà présent avant le changement de constructeur peut rester utile, sous sa vraie
// clé locale et à condition de réussir de nouveau toute sa garde. Aucun import ni constructeur ici.
inline std::expected<gpu::Artifact, Refusal> read_historical_compact(TrtexecConfig config,
                                                                     const gpu::ModelSpec& model,
                                                                     const gpu::ShapeSet& shapes,
                                                                     gpu::Progress& progress,
                                                                     const EngineCheck& compact_check) {
  config.raw_vendor = false;
  config.raw_runtime_dir.clear();
  config.trtexec.clear();
  config.trtexec_sha256.clear();
  config.prebuilt_builder_sha256.clear();
  config.prebuilt_plans.reset();
  config.classic_prewarm = config.prewarm_cache = config.cache_only = true;
  auto existing = TrtexecBuilder(std::move(config)).build(model, shapes, progress);
  if (!existing) return existing;
  if (!existing->reused || !compact_check)
    return refuse(RefusalCode::FieldMissing, "recette classique historique non qualifiée");
  // produce_once vérifie le reçu et les octets du compact, mais n'appelle pas de garde sur une reprise.
  if (auto checked = compact_check(existing->path); !checked)
    return std::unexpected(std::move(checked.error()));
  return existing;
}

inline std::expected<gpu::Artifact, Refusal> build_preferred_classic(
    const TrtexecConfig& config, const gpu::ModelSpec& model, const gpu::ShapeSet& shapes,
    gpu::Progress& progress, const EngineCheck& legacy_check, const EngineCheck& compact_check) {
  if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "recette classique annulée");
  auto classic = config;
  classic.classic_prewarm = classic.prewarm_cache = classic.cache_only = true;
  auto compact = TrtexecBuilder(classic, {}, compact_check).build(model, shapes, progress);
  if (!compact && compact.error().code != RefusalCode::DeviceLost && progress.stop.stop_requested())
    return refuse(RefusalCode::Cancelled, "recette classique annulée");
  if (compact || (compact.error().code != RefusalCode::FieldMissing &&
                  compact.error().code != RefusalCode::ModelMismatch))
    return compact;
  // Seulement si le compact brut manque : un plan brut signé refusé ne peut pas être contourné ainsi.
  if (config.raw_vendor && compact.error().code == RefusalCode::FieldMissing && compact_check) {
    auto historical = read_historical_compact(classic, model, shapes, progress, compact_check);
    if (!historical && historical.error().code != RefusalCode::DeviceLost && progress.stop.stop_requested())
      return refuse(RefusalCode::Cancelled, "recette classique annulée");
    if (historical || (historical.error().code != RefusalCode::FieldMissing &&
                       historical.error().code != RefusalCode::ModelMismatch))
      return historical;
  }
  // Conserver la compatibilité locale et signée, sans reconstruire un plan historique volumineux.
  auto legacy = config;
  legacy.cache_only = true;
  auto existing = TrtexecBuilder(legacy, {}, legacy_check).build(model, shapes, progress);
  if (existing || existing.error().code != RefusalCode::FieldMissing) return existing;
  // Une garde a refusé un plan compact signé : pas de nouvelle construction en guise de contournement.
  if (compact.error().code != RefusalCode::FieldMissing) return compact;
  if (config.cache_only) return existing;
  if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "recette classique annulée");
  classic.cache_only = false;
  return TrtexecBuilder(classic, compact_check, compact_check).build(model, shapes, progress);
}

}  // namespace kirari::prepare
