// hold SECONDS: holds the profiling lock of VK_KHR_performance_query on the first Radeon, which RADV turns into the
// peak clocks of the card (AMDGPU_CTX_STABLE_PSTATE_PEAK); the kernel gives them back when the process ends.
#include <vulkan/vulkan.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { std::fprintf(stderr, "%s: %d\n", #x, r_); std::exit(1); } } while (0)
int main(int argc, char** argv) {
  const int seconds = argc > 1 ? std::atoi(argv[1]) : 10;
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
  VkInstance inst; CHECK(vkCreateInstance(&ici, nullptr, &inst));
  unsigned n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr); std::vector<VkPhysicalDevice> all(n); vkEnumeratePhysicalDevices(inst, &n, all.data());
  VkPhysicalDevice pd{}; VkPhysicalDeviceProperties p; for (auto d : all) { vkGetPhysicalDeviceProperties(d, &p); if (p.vendorID == 0x1002 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = d; break; } }
  if (!pd) { std::puts("no discrete Radeon"); return 1; }
  VkPhysicalDevicePerformanceQueryFeaturesKHR fq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_FEATURES_KHR};
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &fq}; vkGetPhysicalDeviceFeatures2(pd, &f2);
  if (!fq.performanceCounterQueryPools) { std::puts("no performance query"); return 1; }
  VkPhysicalDevicePerformanceQueryFeaturesKHR on{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_FEATURES_KHR}; on.performanceCounterQueryPools = 1;
  float prio = 1; VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; q.queueCount = 1; q.pQueuePriorities = &prio;
  const char* ext = VK_KHR_PERFORMANCE_QUERY_EXTENSION_NAME;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &on; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &q; dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = &ext;
  VkDevice dev; CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
  auto acquire = (PFN_vkAcquireProfilingLockKHR)vkGetDeviceProcAddr(dev, "vkAcquireProfilingLockKHR");
  auto release = (PFN_vkReleaseProfilingLockKHR)vkGetDeviceProcAddr(dev, "vkReleaseProfilingLockKHR");
  VkAcquireProfilingLockInfoKHR li{VK_STRUCTURE_TYPE_ACQUIRE_PROFILING_LOCK_INFO_KHR}; li.timeout = 1000000000ull; CHECK(acquire(dev, &li));
  std::printf("held on %s\n", p.deviceName); std::fflush(stdout); std::this_thread::sleep_for(std::chrono::seconds(seconds)); release(dev);
  vkDestroyDevice(dev, nullptr); vkDestroyInstance(inst, nullptr); std::puts("released"); return 0;
}
