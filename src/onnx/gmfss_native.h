// Le GridNet de la fusion de GMFSS Fortuna Union lu pour les noyaux natifs du backend CUDA
// (--gmfss-native, docs/moteurs.md) : les poids des convolutions et les pentes des PReLU, pris dans l'ONNX
// qu'exporte tools/gmfss/export_gmfss.py (initialiseurs « gmfss.fusionnet.<module>.<i> »). La structure (qui
// lit quoi, quelles sommes) est celle du graphe exporté, tenue ici en table et relue dans le graphe au
// chargement : chaque convolution par son nœud et ses attributs, le PReLU décomposé qui la précède, le
// tenseur qu'elle lit et la somme qu'elle écrit, le PixelShuffle de la queue. Un autre graphe est refusé.
#pragma once

#include <cstddef>
#include <expected>
#include <span>

#include "core/types.h"
#include "onnx/gmfss_grid.h"

namespace kirari::onnx {

// Le réseau : les entrées x0 à x3, puis 21 blocs de deux convolutions et la queue (trois convolutions).
// Refus : ModelUnreadable (ONNX illisible), FieldMissing (un poids, un nœud ou un lien manque, ou n'a pas la
// forme attendue, avec son nom).
std::expected<GmfssGrid, Refusal> gmfss_grid(std::span<const std::byte> fusion);

// Le réseau se tient-il ? Chaque convolution lit un tenseur déjà écrit, de ses canaux (rembourrés à 16), à la
// taille que son pas demande ; le résiduel a la taille et les canaux de la sortie. Refus FieldMissing.
std::expected<void, Refusal> gmfss_grid_check(const GmfssGrid& grid);

}  // namespace kirari::onnx
