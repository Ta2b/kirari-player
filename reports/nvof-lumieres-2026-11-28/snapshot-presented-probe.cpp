#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>

#ifndef LEGACY
#include "app/play/snapshot_presented.h"
#endif

// Référence CPU de 2-area.hook, avec l'encodage history+1 du vrai shader.
struct History {
  float stored = 0;
  float render(float v) {
    if (stored > .5F && std::abs(stored - 1 - v) <= .12F)
      v = std::lerp(stored - 1, v, 1 - std::pow(.7F, 2.F));
    stored = v + 1;
    return v;
  }
};

int main() {
  History ref, observed;
  ref.render(.35F); ref.render(.44F);
  const auto c = ref.render(.41F);
  observed.render(.35F);
  [[maybe_unused]] const auto b = observed.render(.44F);
#ifdef LEGACY
  // save_snapshot() historique rappelle compose() malgré video_only.
  observed.render(.44F); observed.render(.44F);
#else
  using namespace kirari::app::play;
  assert(presented_route(true, true, true, true) == PresentedRoute::Refuse);
  assert(presented_route(true, false, true, false) == PresentedRoute::Existing);
  assert(presented_route(true, false, false, true) == PresentedRoute::Refuse);
  assert(presented_route(false, true, true, true) == PresentedRoute::Clean);
  assert(presented_route(false, false, false, false) == PresentedRoute::Refuse);
  assert(presented_route(false, false, true, true) == PresentedRoute::Existing);
  for (int i = 0; i < 2; ++i) {
    // Une observation du code rendu n'appelle pas History::render.
    assert(b == .3959F || std::abs(b - .3959F) < 1.e-6F);
  }
  pl_fmt_t fmt{};
  fmt.type = PL_FMT_UNORM; fmt.num_components = 4; fmt.texel_size = 4;
  for (int i = 0; i < 4; ++i) {
    fmt.sample_order[i] = i; fmt.host_bits[i] = i == 3 ? 2 : 10;
    fmt.component_depth[i] = fmt.host_bits[i];
  }
  pl_plane p{}; p.components = 4;
  for (int i = 0; i < 4; ++i) p.component_mapping[i] = i;
  auto layout = presented_layout(fmt, p);
  assert(layout && layout->bits == 10 && layout->bytes == 4);
  const std::uint32_t raw = 1023U | (512U << 10) | (0U << 20) | (3U << 30);
  const std::array<std::uint8_t, 4> bytes{static_cast<std::uint8_t>(raw), static_cast<std::uint8_t>(raw >> 8),
    static_cast<std::uint8_t>(raw >> 16), static_cast<std::uint8_t>(raw >> 24)};
  const auto raster = presented_raster(bytes, *layout, true);
  assert((raster == std::vector<std::uint8_t>{255,255,128,32,0,0}));
  for (int i = 0; i < 4; ++i) fmt.host_bits[i] = fmt.component_depth[i] = 8;
  fmt.sample_order[0] = 2; fmt.sample_order[2] = 0;
  layout = presented_layout(fmt, p);
  assert(layout && (presented_raster(std::array<std::uint8_t,4>{2,4,8,255}, *layout, false) == std::vector<std::uint8_t>{8,4,2}));
  p.component_mapping[0] = PL_CHANNEL_NONE;
  assert(!presented_layout(fmt, p));
#endif
  const auto actual = observed.render(.41F);
  std::cout << "same PTS observer: C=" << actual << " reference=" << c << '\n';
  return actual == c ? 0 : 1;
}
