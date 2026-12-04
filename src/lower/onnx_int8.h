// Q/DQ INT8 d'ONNX (modèles quantifiés par Model Optimizer, tools/span/quantize_span.py) : chaque paire
// QuantizeLinear → DequantizeLinear à zéro INT8 nul et même échelle scalaire devient un seul nœud
// FakeQuantInt8(x, échelle), qui arrondit x / échelle à la grille puis remultiplie ; par canal, sur des poids
// constants, un initialiseur arrondi ; un DequantizeLinear INT8 seul de poids entiers, l'initialiseur
// q × échelle. Aucun tenseur INT8 n'entre dans l'IR : les noyaux INT8 relisent le motif à la fusion avec la
// Conv qui consomme la paire. Un modèle FP8 est refusé dès la lecture (FLOAT8E4M3FN, onnx_tensor.cpp).
#pragma once

#include <cstddef>

#include "lower/onnx_model.h"

namespace kirari::lower::onnx {

// Remplace en place les paires fusionnables ; renvoie leur nombre. Les Q/DQ restants (échelles
// différentes, par axe, zéro absent ou d'un autre type) gardent leur nom d'opérateur, que l'import refuse
// (OperatorUnknown). Les zéros INT8 devenus inutiles quittent les initialiseurs.
std::size_t fuse_int8_quant_pairs(Graph& graph);

}  // namespace kirari::lower::onnx
