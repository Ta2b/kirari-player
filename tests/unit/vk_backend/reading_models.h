// Les réseaux de la lecture à leur taille de lecture (1080p) pour les tests cachés qui les construisent comme
// le lecteur : l'audit du code machine (net_isa_audit_test.cpp) et le relevé des tables
// (table_capture_test.cpp). SPAN, ArtCNN, DistilDRBA v2 lite, RIFE 4.25 et 4.22 lite, TemporalFix s2 en
// demi-taille et en pleine taille ; un modèle absent du poste est sauté.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "gpu/backend.h"
#include "kernels/spec/tfix_fused.h"
#include "net_rig.h"
#include "onnx/drba_split.h"
#include "onnx/rife_split.h"
#include "onnx/tfix_split.h"

namespace kirari::gpu::vk::test {

struct ReadingModel {
  std::string label;
  std::filesystem::path onnx;  // modèle ou manifeste
  Shape shape;
  bool strict;  // morceaux en porte stricte (RIFE, DistilDRBA, TemporalFix)
};

// Les manifestes des réseaux fusionnés sont dérivés dans derived.
inline std::vector<ReadingModel> reading_models(const std::filesystem::path& derived) {
  namespace fs = std::filesystem;
  const fs::path rife = KIRARI_RIFE_MODEL_DIR;
  const fs::path root = rife.parent_path();
  std::vector<ReadingModel> out;
  for (const char* span : {"2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
                           "2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"}) {
    const fs::path p = root / "onnx" / span;
    if (fs::is_regular_file(p))
      out.push_back({std::string(span).substr(17, 23), p, Shape{.dims = {1, 3, 1080, 1920}}, false});
  }
  for (const char* artcnn : {"2x_ArtCNN_C4F16_rgb_fp16.onnx", "2x_ArtCNN_C4F32_rgb_fp16.onnx"}) {
    if (const fs::path p = fs::path(KIRARI_ARTCNN_MODEL_DIR) / artcnn; fs::is_regular_file(p))
      out.push_back({std::string(artcnn).substr(3, 12), p, Shape{.dims = {1, 3, 1080, 1920}}, false});
  }
  if (const fs::path p = rife / "distil_drba_v2_lite.onnx"; fs::is_regular_file(p)) {
    out.push_back({"distil_drba_v2_lite", require_value(onnx::derive_drba_fused(p, derived, 1088, 1920)),
                   Shape{.dims = {1, 7, 1088, 1920}}, true});
  }
  for (const char* name : {"rife_v4.25", "rife_v4.22_lite"}) {
    if (const fs::path p = rife / (std::string(name) + ".onnx"); fs::is_regular_file(p)) {
      out.push_back(
          {name, require_value(onnx::derive_rife_fused(p, derived, 1088, 1920, onnx::RifeFusedOutput::Image)),
           Shape{.dims = {1, 11, 1088, 1920}}, true});
    }
  }
  // TemporalFix en demi-taille (le défaut du lecteur, réseau en 960 × 540) et en pleine taille.
  if (const fs::path p = fs::path(KIRARI_TFIX_MODEL_DIR) / "temporalfix_s2_v1_op18_fp16.onnx";
      fs::is_regular_file(p)) {
    for (const bool half : {true, false}) {
      for (const onnx::TfixRole role : {onnx::TfixRole::Encoder, onnx::TfixRole::Window}) {
        const int scale = half ? 2 : 1;
        out.push_back(
            {std::string(role == onnx::TfixRole::Encoder ? "tfix_s2_encodeur" : "tfix_s2_fenetre") +
                 (half ? "_demi" : ""),
             require_value(onnx::derive_tfix_fused(p, derived, role, 1080 / scale, 1920 / scale, half)),
             Shape{.dims = {1, kernels::kTfixImage, 1080, 1920}}, true});
      }
    }
  }
  return out;
}

}  // namespace kirari::gpu::vk::test
