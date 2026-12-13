// La première Conv d'un réseau coupée sur les canaux de son entrée (passe propre au moteur Vulkan) :
// Conv(x, W) = Conv(x[0, c), W[:, 0, c)) + Conv(x[c, C), W[:, c, C)). Les blocs de DistilDRBA fusionné
// (nets/drba/fused_engine.h) lisent sur leurs c premiers canaux des images et encodages qui ne changent
// pas d'un instant à l'autre de la même paire : la partie fixe ne se calcule qu'une fois par paire, la
// suite la reprend en résiduel (même modèle, deux artefacts).
#pragma once

#include <expected>

#include "core/types.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// Graphe à une entrée, formes connues, lue par une seule Conv sans groupes. fixed : le graphe devient
// cette Conv sur les canaux [0, channels), sans biais, et sa sortie celle du graphe. Sinon l'entrée ne
// garde que les canaux [channels, C) et une seconde entrée, « fixe » (la sortie de la partie fixe),
// s'ajoute à la sortie de la Conv avant son activation (fuse_residuals la fond). Refus : GraphInvalid
// (structure attendue absente), ShapeInvalid (channels hors de ]0, C[). padded : l'entrée de la suite
// arrondie au multiple de 16 canaux, de poids nuls, que l'appelant écrit à zéro (les variantes rapides
// sommant par tranches de 16 canaux la prennent alors).
std::expected<void, Refusal> split_head(lower::Graph& graph, int channels, bool fixed, bool padded = false);

}  // namespace kirari::gpu::vk::net
