// Recettes RIFE dont la sérialisation froide a gonflé avec TensorRT 11.3 sur la cible qualifiée.
#pragma once

#include "prepare/builder.h"

namespace kirari::prepare {

inline constexpr bool rife_encoder_needs_prewarm(const gpu::ModelSpec& model, const TrtexecConfig& config) {
#if defined(__linux__)
  constexpr bool qualified_os = true;
#else
  constexpr bool qualified_os = false;
#endif
  const auto& runtime = config.runtime;
  const auto& device = config.device;
  if (!qualified_os || runtime.major != 11 || runtime.minor != 3 || runtime.patch != 0 ||
      runtime.headers_build != 99 || config.prebuilt_runtime_build != 99 ||
      device.name != "NVIDIA GeForce RTX 4070 Ti" || device.sm_major != 8 || device.sm_minor != 9 ||
      model.precision != gpu::TensorType::F16 || config.hwc8_io)
    return false;
  // Encodeur Lite 640×384 (NCHW), ou corps 1920×1088 (RGB planaire → HWC8).
  // Les empreintes exactes couvrent aussi les formes dérivées ; les autres graphes gardent leur recette.
  return (model.sha256 == "259e83faeffe18555ddbb522e3efe68a4d95410bce5da3e699332a5b421ac774" && model.tuned &&
          !config.hwc8_output) ||
         (model.sha256 == "bf6af8a55c7d53b70c9ef9eeea2c088bd1218516afdaf2965bde257f491c4f09" &&
          !model.tuned && config.hwc8_output);
}

}  // namespace kirari::prepare
