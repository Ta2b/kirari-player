// The host wait for a timeline semaphore that another API signals (semaphore_wait.h), on a simulated driver.
#include "app/play/screen/semaphore_wait.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

std::atomic<std::uint64_t> g_value;
std::atomic<VkResult> g_read;

VKAPI_ATTR VkResult VKAPI_CALL counter(VkDevice, VkSemaphore, std::uint64_t* value) {
  *value = g_value;
  return g_read;
}
VkResult wait_for(std::uint64_t value, std::uint64_t timeout_ns) {
  return wait_by_counter(counter, VK_NULL_HANDLE, VK_NULL_HANDLE, value, timeout_ns);
}

}  // namespace

TEST_CASE("semaphore wait: another API's signal is read from the counter", "[app][session]") {
  constexpr std::uint64_t kLong = 5'000'000'000;
  g_value = 1;
  g_read = VK_SUCCESS;
  CHECK(wait_for(1, 0) == VK_SUCCESS);  // reached before the wait
  CHECK(wait_for(3, 0) == VK_TIMEOUT);
  CHECK(wait_for(3, 1'000'000) == VK_TIMEOUT);

  std::thread writer([] {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    g_value = 5;  // a later value is enough
  });
  CHECK(wait_for(3, kLong) == VK_SUCCESS);
  writer.join();

  g_read = VK_ERROR_DEVICE_LOST;
  CHECK(wait_for(7, kLong) == VK_ERROR_DEVICE_LOST);
}

}  // namespace kirari::app::play
