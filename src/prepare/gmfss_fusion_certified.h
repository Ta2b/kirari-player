#pragma once

#include <system_error>

#include "prepare/certified_115_identity.h"
#include "prepare/gmfss_fused.h"

namespace kirari::prepare {

inline bool gmfss_fusion_requires_certified(const gpu::ModelSpec& model, const TrtexecConfig& config,
                                            const gpu::ShapeSet& shapes) {
#if defined(__linux__) && defined(__x86_64__)
  constexpr bool qualified_os = true;
#else
  constexpr bool qualified_os = false;
#endif
  const gpu::Shape exact{{1, 3, 576, 960}};
  const auto& runtime = config.runtime;
  // Le périmètre de qualité ne dépend pas de la provenance : celle-ci doit être vérifiée ensuite,
  // sans repli générique quand les octets de la pile 11.5 sont inconnus.
  return qualified_os && runtime.major == 11 && runtime.minor == 5 &&
         config.device.name == "NVIDIA GeForce RTX 4070 Ti" && config.device.sm_major == 8 &&
         config.device.sm_minor == 9 && model.sha256 == kGmfssFusion1080T2Sha &&
         model.precision == gpu::TensorType::F16 && !model.tuned && !config.hwc8_io && !config.hwc8_output &&
         shapes.min == exact && shapes.opt == exact && shapes.max == exact;
}

inline TrtexecConfig gmfss_certified_config(TrtexecConfig config) {
  // Le cache froid stock n'est pas certifié : seul un plan signé ou déjà validé sous cette clé est admis.
  config.cache_only = config.prewarm_cache = true;
  config.certified_recipe = CertifiedRecipe::GmfssFusion115;
  return config;
}

inline std::expected<void, Refusal> gmfss_certified_plan_size(const std::filesystem::path& path) {
  std::error_code error;
  const auto size = std::filesystem::file_size(path, error);
  if (error || size == 0 || size > (std::uintmax_t{64} << 20U))
    return refuse(RefusalCode::ModelMismatch, "GMFSS 11.5 : taille du plan certifié inattendue");
  return {};
}

}  // namespace kirari::prepare
