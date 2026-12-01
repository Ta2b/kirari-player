#include "window_p99.h"

#include <array>
#include <cassert>
#include <cmath>

using kirari::tfix_research::sorted_window_p99_ms;

static_assert(sorted_window_p99_ms({}) == 0.0);
static_assert(sorted_window_p99_ms(std::array{2.25F}) == 2.25);
static_assert(sorted_window_p99_ms(std::array{3.0F, 3.0F}) == 3.0);

int main() {
  // Des millisecondes, pas de facteur 1000 ; rang 0,99 entre deux mesures.
  assert(std::abs(sorted_window_p99_ms(std::array{1.0F, 3.0F}) - 2.98) < 1e-12);
  assert(std::abs(sorted_window_p99_ms(std::array{1.0F, 2.0F, 5.0F}) - 4.94) < 1e-12);
  std::array<float, 101> values{};
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i + 1);
  assert(std::abs(sorted_window_p99_ms(std::span(values).first(100)) - 99.01) < 1e-12);
  assert(sorted_window_p99_ms(values) == 100.0);
}
