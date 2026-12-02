// Médiane des mesures du moteur Vulkan, sans appareil.
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/tune/measure.h"

using kirari::gpu::vk::net::median;

TEST_CASE("Mesure Vulkan : médiane", "[vk_backend][measure]") {
  CHECK(median(std::vector<double>{}) == 0.0);
  CHECK(median(std::vector<double>{3.0}) == 3.0);
  CHECK(median(std::vector<double>{4.0, 1.0, 3.0}) == 3.0);
  CHECK(median(std::vector<double>{4.0, 1.0, 3.0, 2.0}) == Catch::Approx(2.5));
  // Un lancement retardé par l'hôte ne déplace pas la médiane.
  std::vector<double> runs(20, 10.0);
  runs[3] = 80.0;
  CHECK(median(runs) == 10.0);
}
