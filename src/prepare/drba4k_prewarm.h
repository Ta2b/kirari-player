// Recette compacte DistilDRBA entière, limitée au graphe et à la cible qualifiés.
#pragma once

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
