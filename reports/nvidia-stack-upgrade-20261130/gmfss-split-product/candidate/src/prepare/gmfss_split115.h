#pragma once

#include "prepare/gmfss_fusion_certified.h"

namespace kirari::prepare {
inline constexpr std::string_view kGmfssIfnet115Sha =
    "229ac9375c7228ea6bee9cb75412e0a6619ab2a6889745b91ec5ef8ef95b739b";
inline constexpr std::uint64_t kGmfssIfnet115Bytes = 10737330;
inline constexpr std::uint64_t kGmfssIfnet115PlanLimit = std::uint64_t{192} << 20U;
inline constexpr std::string_view kGmfssIfnet115Output = "/ifnet/Add_16_output_0";
inline constexpr std::string_view kGmfssSplit115Settings =
    "--stronglyTyped --skipInference --builderOptimizationLevel=3 --tilingOptimizationLevel=0 "
    "--noCompilationCache --noTF32 --inputIOFormats=chw,chw,chw --outputIOFormats=chw";

inline bool gmfss_split115_model(const gpu::ModelSpec& model, const TrtexecConfig& config,
                                 const gpu::ShapeSet& shapes) {
  auto fusion = model;
  if (model.sha256 != kGmfssIfnet115Sha) return false;
  fusion.sha256 = kGmfssFusion1080T2Sha;
  return certified_115_raw_identity(config) && gmfss_fusion_requires_certified(fusion, config, shapes);
}

inline TrtexecConfig gmfss_split115_config(TrtexecConfig config) {
  // Première ouverture autonome, sans plan externe et sans historique de tactiques.
  config.prewarm_cache = config.classic_prewarm = false;
  config.prebuilt_plans.reset();
  config.certified_recipe = CertifiedRecipe::GmfssSplit115;
  config.timeout = std::chrono::minutes(4);
  return config;
}

inline std::expected<void, Refusal> gmfss_split115_plan_size(const std::filesystem::path& path) {
  std::error_code error;
  const auto size = std::filesystem::file_size(path, error);
  if (error || size == 0 || size > kGmfssIfnet115PlanLimit)
    return refuse(RefusalCode::ModelMismatch, "GMFSS séparé 11.5 : taille du plan hors budget");
  return {};
}
}  // namespace kirari::prepare
