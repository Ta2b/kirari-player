// Un petit modèle ONNX synthétique pour les tests et le fuzz, à l'interface de RIFE v2 : entrée
// « input » 1 × 7 × height × width (image a en RGB, image b, instant t), sortie « output »
// 1 × 3 × height × width, en fp16, height et width libres et nommés. Son graphe fait le fondu
// a + (b − a) × t ; il porte les métadonnées de producteur données par le test.
#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

namespace kirari::prepare {

std::vector<std::byte> blend_model(std::string_view producer_name, std::string_view producer_version);

}  // namespace kirari::prepare
