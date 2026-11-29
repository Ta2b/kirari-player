#pragma once

#include <expected>
#include <stop_token>

#include "core/types.h"

namespace kirari::gpu::cuda {

class TrtEngine;

// Une recette 4K compacte est publiée uniquement si les tactiques et les deux mires qualifiées sont
// celles du témoin indépendant. Les anciens moteurs entiers n'utilisent pas cette garde.
std::expected<void, Refusal> check_drba4k_compact(TrtEngine& engine, const std::stop_token& stop);

}  // namespace kirari::gpu::cuda
