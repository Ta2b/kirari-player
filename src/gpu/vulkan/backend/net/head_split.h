// La première Conv d'un réseau coupée sur les canaux de son entrée (passe propre au moteur Vulkan) :
// Conv(x, W) = Conv(x[0, c), W[:, 0, c)) + Conv(x[c, C), W[:, c, C)). Les blocs de DistilDRBA fusionné
// (nets/drba/fused_engine.h) lisent sur leurs c premiers canaux des images et encodages qui ne changent
// pas d'un instant à l'autre de la même paire : la partie fixe ne se calcule qu'une fois par paire, la
// suite la reprend en résiduel (même modèle, deux artefacts).
#pragma once

#include <expected>
#include <vector>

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

// La tête d'un bloc de RIFE fusionné : sa première Conv (3 × 3, pas 2, marge 1, sans groupes, biais), suivie
// d'une LeakyRelu, que la colle calcule elle-même (rife_fused_glue_conv.comp). Poids [sortie][entrée][3][3].
struct ConvHead {
  int out_channels = 0;
  int in_channels = 0;
  std::vector<float> weights;
  std::vector<float> bias;
  float alpha = 0.0F;
};

// Graphe à une entrée de forme connue, lue par la seule tête. Refus : GraphInvalid.
std::expected<ConvHead, Refusal> read_head(const lower::Graph& graph);

// La sortie du graphe réduite à ses channels premiers canaux : la ConvTranspose qui l'écrit, sans groupes, ne
// calcule plus les autres (poids et biais coupés). Le dernier bloc de RIFE et de DistilDRBA fusionnés, dont
// la fin ne lit que le flot et le masque (20 canaux sur 52). Refus : GraphInvalid, ShapeInvalid (channels
// hors de ]0, C[).
std::expected<void, Refusal> keep_output_channels(lower::Graph& graph, int channels);

// La tête retirée : l'entrée du graphe devient la sortie de sa LeakyRelu (même forme). Refus : ceux de
// read_head.
std::expected<void, Refusal> drop_head(lower::Graph& graph);

// La queue du dernier bloc de RIFE fusionné : la ConvTranspose 4 × 4 de pas 2, marge 1, sans groupes, qui
// écrit la sortie du graphe, réduite à ses out_channels premières sorties (le flot et le masque que lit la
// fin), et que la fin calcule elle-même (rife_fused_finish_conv.comp). Poids [entrée][sortie][4][4].
struct ConvTail {
  int in_channels = 0;
  int out_channels = 0;
  std::vector<float> weights;
  std::vector<float> bias;
};

// Refus : GraphInvalid (structure attendue absente), ShapeInvalid (channels hors de ]0, C]).
std::expected<ConvTail, Refusal> read_tail(const lower::Graph& graph, int channels);

// La queue retirée : la sortie du graphe devient l'entrée de la ConvTranspose (même forme). Refus : ceux de
// read_tail.
std::expected<void, Refusal> drop_tail(lower::Graph& graph);

// La sortie d'un bloc de RIFE fusionné rangée comme la colle la lit, sans réarrangement à part : la
// ConvTranspose de read_tail, de 4 m canaux (m ≤ group), écrit le canal 4 c + p (phase p du DepthToSpace CRD
// que lit la colle) au canal p · group + c, de poids et biais nuls au-delà de m, puis un SpaceToDepth de bloc
// 2 range ses quatre phases spatiales sur les canaux : sortie [1, 16 group, H / 2, W / 2], canal
// (2 (y & 1) + (x & 1)) · 4 group + p · group + c. Réécrite en Conv par phase (transposes_as_convs), elle
// écrit cette sortie directement (cancel_space_pairs). Refus : ceux de read_tail, ShapeInvalid (4 m > 4
// group).
std::expected<void, Refusal> output_by_phase(lower::Graph& graph, int group);

}  // namespace kirari::gpu::vk::net
