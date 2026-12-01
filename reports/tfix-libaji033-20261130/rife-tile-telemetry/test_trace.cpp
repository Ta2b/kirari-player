#include <array>
#include <limits>

#include "trace.h"

int main() {
  namespace tr = kirari::gpu::cuda::rife_tile_trace;
  const std::array<std::string, 1> pieces{std::string(64, 'a')};
  const tr::Shape shape{0, 2, 0, 1, 32, 32, 32, 32, 16, 48, 8, 24, 32, 32, 1, 1, 0};
  const tr::Config plain{32, 32, 1, 1, 0, 0, 0, 0};
  const tr::Config resident{32, 32, 1, 1, 0, 0, 0, 1};
  const tr::Config rejected{16, 32, 1, 1, 0, 0, 0, 0};
  const tr::Config unavailable{16, 16, 1, 1, 0, 0, 0, 0};
  {
    tr::Trial off(false, "ignored", 60, 13000, 110500, 63, 1920, 1088, pieces);
    tr::Layer muted(shape);
    muted.scored(plain, .5F, false, true);
    muted.picked(plain, true);
    off.finish(true);
  }
  tr::Trial trial(true, "carte\t|clé\n", 60, 13000, 110500, 63, 1920, 1088, pieces);
  {
    tr::Layer layer(shape);
    layer.scored(plain, .5F, false, true);
    layer.scored(rejected, .0625F, true, false);
    layer.scored(unavailable, std::numeric_limits<float>::infinity(), false, true);
    layer.scored(resident, .25F, false, true);
    layer.picked(resident, true);
  }
  {
    tr::Layer layer(shape);
    layer.timing_error(plain);
  }
  trial.finish(false);
}
