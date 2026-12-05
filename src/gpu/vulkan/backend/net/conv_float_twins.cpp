#include "gpu/vulkan/backend/net/conv_float_twins.h"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>

namespace kirari::gpu::vk::net::detail {

namespace {

// La variante float d'un candidat fp16 empaqueté dont le réglage n'existe qu'en fp16 ; vide sinon. Les
// réglages à deux valeurs (quads, groupe) ont déjà leur jumeau dans candidates().
std::string_view float_twin(const KernelChoice& c) {
  if (c.variant == "direct_f16p" && c.tuning.size() > 2) return "direct";
  if (c.variant == "winograd_f16p" && c.tuning.size() == 4) return "winograd";
  return {};
}

}  // namespace

void add_float_twins(const Target& target, std::vector<KernelChoice>& out) {
  if (!target.float_twins) return;
  const std::size_t count = out.size();
  for (std::size_t i = 0; i < count; ++i) {
    const std::string_view twin = float_twin(out[i]);
    if (twin.empty()) continue;
    KernelChoice c{.variant = std::string(twin), .tuning = out[i].tuning};
    if (!std::ranges::contains(out, c)) out.push_back(std::move(c));
  }
}

}  // namespace kirari::gpu::vk::net::detail
