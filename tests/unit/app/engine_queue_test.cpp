// engine_queue.h: the engines' queue, and whether libplacebo must count the compute family among its pools
// so that its images (ring, grade before the warp) are shared with the engines.
#include "app/play/screen/engine_queue.h"

#include <array>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;

namespace {

constexpr VkQueueFlags kGraphics = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
constexpr VkQueueFlags kCompute = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
constexpr VkQueueFlags kTransfer = VK_QUEUE_TRANSFER_BIT;

VkQueueFamilyProperties family(VkQueueFlags flags, std::uint32_t queues) {
  return VkQueueFamilyProperties{.queueFlags = flags, .queueCount = queues};
}

}  // namespace

TEST_CASE("engine queue: engines on a compute family outside libplacebo's pools need the compute pool",
          "[app][screen][queues]") {
  // RADV, AMD under Windows: graphics family of one queue, compute of four, transfer of two.
  const std::array families{family(kGraphics, 1), family(kCompute, 4), family(kTransfer, 2)};
  const EngineQueueChoice engines = choose_engine_queue(families, 0, 2);
  CHECK(engines.family == 1);
  CHECK(engines.index == 1);
  CHECK_FALSE(engines.shared);
  CHECK(engines.family_queues == 4);
  CHECK(needs_compute_pool(engines, families, 0));
}

TEST_CASE("engine queue: a compute family of one queue is shared, and still needs the pool",
          "[app][screen][queues]") {
  const std::array families{family(kGraphics, 1), family(kCompute, 1)};
  const EngineQueueChoice engines = choose_engine_queue(families, 0, 1);
  CHECK(engines.family == 1);
  CHECK(engines.index == 0);
  CHECK(engines.shared);
  CHECK(needs_compute_pool(engines, families, 0));
}

TEST_CASE("engine queue: on NVIDIA the engines stay in the graphics family", "[app][screen][queues]") {
  // RTX: graphics 16 queues, transfer 2, compute 8.
  const std::array families{family(kGraphics, 16), family(kTransfer, 2), family(kCompute, 8)};
  CHECK(compute_family(families, 0) == 2);
  const EngineQueueChoice engines = choose_engine_queue(families, 0, 1);
  CHECK(engines.family == 0);
  CHECK(engines.index == 1);
  CHECK_FALSE(engines.shared);
  CHECK_FALSE(needs_compute_pool(engines, families, 0));
}

TEST_CASE("engine queue: a single general family keeps everything on it", "[app][screen][queues]") {
  // lavapipe: one family.
  const std::array families{family(kGraphics, 1)};
  const EngineQueueChoice engines = choose_engine_queue(families, 0, 0);
  CHECK(engines.family == 0);
  CHECK(engines.shared);
  CHECK_FALSE(needs_compute_pool(engines, families, 0));
}
