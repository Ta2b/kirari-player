// The float-sum twins of the packed fp16 settings; the contract is in conv_float_twins.h.
#include "gpu/vulkan/backend/net/conv_float_twins.h"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>

namespace kirari::gpu::vk::net::detail {

namespace {

// The float variant of a packed fp16 candidate whose setting only exists in fp16; empty otherwise. The
// two-valued settings (quads, group) already have their twin in candidates().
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
