// Les arguments de trtexec que le constructeur dans le processus (gpu/nvidia/trt/build_in_process.h) sait
// suivre : exactement ceux que trtexec_arguments et engine_settings écrivent (prepare/trtexec_command.h).
// En-tête sans TensorRT : les tests sur hôte le lisent.
#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::prepare {

// Les formes d'une entrée nommée du profil, NCHW.
struct NamedShape {
  std::string name;
  std::vector<std::int64_t> dims;
  bool operator==(const NamedShape&) const = default;
};

struct TrtBuildArgs {
  std::string onnx;                 // --onnx
  std::string engine;               // --saveEngine ; vide : rien d'écrit (préchauffage)
  std::string layer_info;           // --exportLayerInfo ; vide : aucun rapport
  std::string timing_cache;         // --timingCacheFile
  int device = -1;                  // --device ; négatif : l'appareil courant
  int optimization_level = -1;      // --builderOptimizationLevel ; négatif : celui de TensorRT
  int tiling_level = -1;            // --tilingOptimizationLevel ; négatif : celui de TensorRT
  bool strongly_typed = false;      // --stronglyTyped
  bool detailed = false;            // --profilingVerbosity=detailed
  std::int64_t workspace_mib = -1;  // --memPoolSize=workspace:NM ; négatif : celui de TensorRT
  // --minShapes, --optShapes, --maxShapes ; une forme absente prend l'optimale (comme trtexec).
  std::vector<NamedShape> min, opt, max;
  bool operator==(const TrtBuildArgs&) const = default;
};

// « input:1x3x1080x1920,input_1:1x7x1080x1920 ».
std::expected<std::vector<NamedShape>, Refusal> parse_shape_list(std::string_view text);

// Les arguments, sans argv[0] ; --skipInference n'a rien à faire ici. Refus FieldOutOfRange : un argument
// que ce constructeur ne suit pas, ou une valeur illisible (trtexec reste alors la seule voie).
std::expected<TrtBuildArgs, Refusal> parse_trt_build_args(std::span<const std::string> args);

}  // namespace kirari::prepare
