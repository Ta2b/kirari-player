// Poids des réseaux rangés pour les noyaux (blobs du programme), une fois, à l'abaissement.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lower/ir.h"

namespace kirari::gpu::vk::net {

enum class BlobType : std::uint8_t { F32, F16 };

// Poids d'une Conv directe : ONNX [cout][cin / groupes][kh][kw] vers
// [groupes × blocs][kh][kw][cin / groupes][lanes], un bloc portant lanes canaux de sortie d'un
// même groupe, complété de zéros (net_conv.comp).
std::vector<std::byte> conv_weights(const lower::Tensor& w, std::uint32_t groups, std::uint32_t lanes,
                                    BlobType type);

// Le rangement de conv_weights en float16, chaque paire de canaux d'entrée (ci pair, ci + 1) entrelacée : le
// demi de la sortie l du canal ci + c à la place 2l + c de leurs 2 × lanes demis ; cin / groupes complété à
// un nombre pair par un canal nul (net_conv.glsl, KIRARI_CONV_DOT2).
std::vector<std::byte> conv_weights_pairs(const lower::Tensor& w, std::uint32_t groups, std::uint32_t lanes);

// Même rangement depuis les poids ONNX d'une ConvTranspose [cin][cout / groupes][kh][kw].
std::vector<std::byte> conv_transpose_weights(const lower::Tensor& w, std::uint32_t groups,
                                              std::uint32_t lanes);

// Poids d'une Conv par matrices coopératives : la matrice B du produit implicite, K × Np en
// float16, ligne k = (ky × kw + kx) × cinp + ci (cinp : cin arrondi à 16, rangs de bourrage
// nuls), colonne = canal de sortie (Np : cout arrondi à 16, colonnes nulles). Groupe unique.
std::vector<std::byte> matrix_weights(const lower::Tensor& w, std::uint32_t cin_padded,
                                      std::uint32_t cout_padded);

// La même matrice B rangée par tuiles de 16 × 16 contiguës, dans l'ordre où le noyau les lit : la tuile
// (k / 16, j) à partir du demi (k / 16 × Np / 16 + j) × 256, ses 16 lignes de 16 canaux de sortie à la suite
// (modules net_conv_coopmat_tb_*, KIRARI_COOPMAT_TILED_B). Mêmes valeurs que matrix_weights, autre ordre.
std::vector<std::byte> matrix_weights_tiled(const lower::Tensor& w, std::uint32_t cin_padded,
                                            std::uint32_t cout_padded);

// Les mêmes tuiles, dans le même ordre, chacune rangée en colonnes : l'élément (r, c) de la tuile au demi
// c × 16 + r (net_conv_coopmat.glsl et net_conv_cn_wino_f16.comp avec B_COLS, essai --vk-weights-columns).
// Sur RDNA 3 et 4, chaque voie d'un WMMA lit une colonne de B : ses demis sont alors contigus. Mêmes valeurs,
// autre ordre.
std::vector<std::byte> matrix_weights_columns(const lower::Tensor& w, std::uint32_t cin_padded,
                                              std::uint32_t cout_padded);

// Poids d'une Conv INT8 (matrices coopératives, dot4) : la même matrice B en octets INT8
// (lower::recover_int8_weights), K × Np octets, rangs et colonnes de bourrage nuls.
std::vector<std::byte> matrix_weights_bytes(const lower::Dims& dims, const std::vector<std::uint8_t>& bytes,
                                            std::uint32_t cin_padded, std::uint32_t cout_padded);

// Poids d'une Conv 3 × 3 par Winograd F(2×2, 3×3) : U = G g Gᵀ de chaque paire (cout, cin),
// 4 × 4 valeurs, rangées [bloc][cin][position][lanes] (en float ou en float16), un bloc portant
// lanes canaux de sortie complété de zéros (net_conv_wino.glsl). Groupe unique.
std::vector<std::byte> winograd_weights(const lower::Tensor& w, std::uint32_t lanes, BlobType type);

// Les mêmes U en float16, chaque paire de canaux d'entrée (ci pair, ci + 1) entrelacée comme
// conv_weights_pairs : [bloc][paire][position][lanes][2], cin complété à un nombre pair par un canal nul
// (net_conv_wino.glsl, KIRARI_CONV_DOT2).
std::vector<std::byte> winograd_weights_pairs(const lower::Tensor& w, std::uint32_t lanes);

// Un vecteur par canal de sortie en float (biais, pente PRelu), complété de zéros jusqu'à
// count ; absent (nullptr) : des zéros.
std::vector<std::byte> channel_floats(const lower::Tensor* values, std::uint32_t count);

// Biais puis échelles des noyaux INT8, 2 × count floats : les biais complétés de zéros, puis
// in_scale × échelle de chaque canal de sortie (net_conv_coopmat_int8.glsl, bias.v[count + canal]).
std::vector<std::byte> int8_bias_and_scales(const lower::Tensor* bias,
                                            const std::vector<float>& channel_scale, float in_scale,
                                            std::uint32_t count);

// Une constante lue comme tenseur par un noyau : ses valeurs dans son type, en ordre ligne.
std::vector<std::byte> constant_blob(const lower::Tensor& constant);

}  // namespace kirari::gpu::vk::net
