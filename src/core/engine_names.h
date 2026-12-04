// Les noms stables des moteurs, écrits dans settings.toml, les bancs gardés et la ligne de commande.
#pragma once

#include <optional>
#include <string_view>

#include "core/engines.h"

namespace kirari::core {

std::string_view engine_name(EngineId engine);  // « vulkan », « cuda »
// « tensorrt », l'ancien nom du module CUDA (ADR 0018), se relit en EngineId::Cuda.
std::optional<EngineId> parse_engine(std::string_view name);
// Un moteur retiré (« migraphx », « openvino », « directml », « rtx_video_sdk »…) : son nom est reconnu
// dans un ancien fichier et écarté sans bruit (engines.h).
bool retired_engine(std::string_view name);

}  // namespace kirari::core
