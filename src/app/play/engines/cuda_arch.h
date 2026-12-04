// L'architecture CUDA d'une carte d'après son nom, et ce qu'on en présume à l'accueil (cuda_arch.cpp).
#pragma once

#include <string>
#include <string_view>

namespace kirari::app::play {

// L'architecture déduite du nom de la carte (« NVIDIA GeForce RTX 4050 Laptop GPU » : sm89) ; vide si
// inconnue.
std::string cuda_arch_from_name(std::string_view gpu_name);

// Présomption de l'accueil, sans moteur chargé, lue dans la table des générations (nvidia_generations.h) :
// le SPAN natif (cran Qualité, FP16 natif).
bool span_native_presumed(std::string_view gpu_name);

}  // namespace kirari::app::play
