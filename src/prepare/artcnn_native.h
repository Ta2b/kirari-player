// ArtCNN (P6.7) enveloppé en RGB par tools/upscale/wrap_luma_rgb.py, lu pour les noyaux natifs du backend
// TensorRT (nets/artcnn) : la luma Y' de l'entrée (Conv 1 × 1 de R'G'B'), le réseau d'Artoriuz (une Conv
// 3 × 3 vers C canaux, quatre Conv 3 × 3 suivies d'un Relu, une Conv dont la sortie reçoit celle de la
// première, une Conv vers 4 canaux, DepthToSpace DCR ×2, Clip), la couleur R'G'B' − Y' agrandie en
// bilinéaire demi-pixel puis ajoutée à la luma agrandie, bornée à [0, 1]. Tout autre graphe est refusé : il
// reste à TensorRT.
#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "prepare/rife_native.h"

namespace kirari::prepare {

// Le fichier que le lecteur passe au backend à la place de l'ONNX pour ArtCNN natif (span_int8.h,
// native_variant) : une copie de l'ONNX, à cette extension.
inline constexpr std::string_view kArtcnnNativeExtension = ".artcnn";

struct ArtcnnNative {
  static constexpr int kLayers = 7;
  int channels = 0;             // C : 32 pour C4F32, 16 pour C4F16
  std::array<float, 3> luma{};  // poids de R', G', B' dans Y'
  // Sept Conv 3 × 3 de pas 1, bord 1 : 1 → C ; quatre C → C suivies d'un Relu (slope nulle) ; C → C, à
  // laquelle s'ajoute la sortie de la première ; C → 4 (les quatre phases du DepthToSpace DCR).
  std::vector<RifeNativeLayer> layers;
  float low = 0.F, high = 1.F;  // Clip de la luma agrandie
  std::string input, output;    // noms ONNX de l'entrée et de la sortie
};

// Refus : ModelUnreadable (ONNX illisible), FieldMissing (autre graphe, avec le nœud qui l'arrête).
std::expected<ArtcnnNative, Refusal> artcnn_native(std::span<const std::byte> onnx);

// Le même calcul en f32 sur le processeur, référence de l'essai au chargement : rgb en trois plans
// height × width, rend trois plans 2·height × 2·width (avant l'arrondi FP16 de la sortie).
std::vector<float> artcnn_forward(const ArtcnnNative& net, std::span<const float> rgb, int height, int width);

}  // namespace kirari::prepare
