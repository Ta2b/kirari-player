// Median of the Vulkan engine's measurements, without a device.
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/tune/measure.h"

using kirari::gpu::vk::net::median;

TEST_CASE("Vulkan measurement: median", "[vk_backend][measure][no_device]") {
  CHECK(median(std::vector<double>{}) == 0.0);
  CHECK(median(std::vector<double>{3.0}) == 3.0);
  CHECK(median(std::vector<double>{4.0, 1.0, 3.0}) == 3.0);
  CHECK(median(std::vector<double>{4.0, 1.0, 3.0, 2.0}) == Catch::Approx(2.5));
  // A launch delayed by the host does not move the median.
  std::vector<double> runs(20, 10.0);
  runs[3] = 80.0;
  CHECK(median(runs) == 10.0);
}
