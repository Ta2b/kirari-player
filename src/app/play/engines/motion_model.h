// Ce que le lecteur lit d'un modèle RIFE avant de le préparer : ses plans d'entrée et son multiple de
// remplissage, et la hauteur sous laquelle le mouvement à demi-taille ne sert pas.
#pragma once

#include <expected>
#include <filesystem>

#include "core/types.h"

namespace kirari::app::play {

// La hauteur à partir de laquelle un mouvement estimé à demi-taille sert (échelle par paire de RIFE) : en
// dessous, il serait estimé sous 360p, où le flot se perd (aberrations sur les textes, constatées).
inline constexpr int kHalfMotionMinHeight = 720;

// Les plans d'entrée du modèle RIFE : 11 (exports v1 de vs-mlrt) ou 7 (v2, grille dans le graphe).
// Refus : ModelUnreadable, InputMismatch pour un autre nombre de plans.
std::expected<int, Refusal> rife_input_planes(const std::filesystem::path& rife_onnx);

// Le multiple de remplissage du modèle (kernels/spec/rife.h) : 128 pour 4.25 lite, v1 ou v2, que
// vsmlrt.py reconnaît comme ici à sa version ; 64 sinon.
int rife_padding_multiple(const std::filesystem::path& rife_onnx);

}  // namespace kirari::app::play
