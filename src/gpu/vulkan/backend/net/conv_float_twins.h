// Les jumeaux en sommes float des réglages que candidates() ne propose qu'en fp16 empaqueté sur une carte
// qui calcule en fp16 : plusieurs pixels par invocation, taille de sous-groupe exigée, découpe de K (direct),
// taille de sous-groupe exigée (winograd). Même module que le noyau d'origine, seule la précision des sommes
// change (net_conv.glsl, net_conv_wino.glsl). Sous la porte stricte (TunerOptions::strict), qui écarte tout
// `_f16p`, ces réglages disparaissaient avec le fp16 : sur une RDNA 2 sans matrices coopératives, il ne
// restait que le direct à un pixel et Winograd. Sur essai (Target::float_twins, --vk-float-twins), parce
// qu'ils changent les noyaux que l'autotuner retient. Interne à l'abaissement (net/lower_conv.cpp).
#pragma once

#include <vector>

#include "gpu/vulkan/backend/net/program.h"

namespace kirari::gpu::vk::net::detail {

// Derrière les candidats de out, le jumeau en sommes float de chaque direct_f16p à plus de deux réglages et
// de chaque winograd_f16p à sous-groupe exigé, s'il n'y est pas déjà ; rien sans Target::float_twins.
void add_float_twins(const Target& target, std::vector<KernelChoice>& out);

}  // namespace kirari::gpu::vk::net::detail
