#include "core/engines.h"

#include <algorithm>
#include <array>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::core;

namespace {

const EngineOffer* find(const std::vector<EngineOffer>& offers, EngineId id) {
  auto it = std::ranges::find(offers, id, &EngineOffer::id);
  return it == offers.end() ? nullptr : &*it;
}

bool has(const EngineOffer& offer, Badge badge) {
  return std::ranges::contains(offer.badges, badge);
}

}  // namespace

TEST_CASE("Engines: RTX 4070 Ti under Windows", "[engines]") {
  SystemInfo system{
      .os = Os::Windows,
      .gpus = {GpuInfo{.vendor = GpuVendor::Nvidia, .name = "RTX 4070 Ti", .tensor_cores = true}}};
  auto offers = recommend_engines(system);

  const EngineOffer* vulkan = find(offers, EngineId::Vulkan);
  REQUIRE(vulkan);
  CHECK(vulkan->delivery == Delivery::Bundled);
  CHECK(vulkan->preselected);
  CHECK(has(*vulkan, Badge::Compatibility));

  const EngineOffer* trt = find(offers, EngineId::Cuda);
  REQUIRE(trt);
  CHECK(trt->preselected);
  CHECK(has(*trt, Badge::Recommended));
  CHECK(has(*trt, Badge::NvidiaOnly));

  CHECK(offers.size() == 2);
}

TEST_CASE("Engines: AMD and Intel go through Vulkan, the only one offered", "[engines]") {
  const std::array systems{
      SystemInfo{.os = Os::Linux, .gpus = {GpuInfo{.vendor = GpuVendor::Amd, .name = "RX 7900 XTX"}}},
      SystemInfo{.os = Os::Windows,
                 .gpus = {GpuInfo{.vendor = GpuVendor::Amd, .name = "AMD Radeon(TM) 860M Graphics"}}},
      SystemInfo{.os = Os::Windows, .gpus = {GpuInfo{.vendor = GpuVendor::Amd, .name = "RX 580"}}},
      SystemInfo{.os = Os::Linux, .gpus = {GpuInfo{.vendor = GpuVendor::Intel, .name = "Arc A770"}}}};
  for (const SystemInfo& system : systems) {
    const auto offers = recommend_engines(system);
    CHECK(offers.size() == 1);  // no Engines checkbox or screen outside RTX
    CHECK(has(*find(offers, EngineId::Vulkan), Badge::Recommended));
  }
}

TEST_CASE("Engines: Mac, Vulkan alone recommended", "[engines]") {
  SystemInfo system{.os = Os::MacOs, .gpus = {GpuInfo{.vendor = GpuVendor::Apple, .name = "M3"}}};
  auto offers = recommend_engines(system);
  CHECK(offers.size() == 1);
  CHECK_FALSE(find(offers, EngineId::Cuda));
  CHECK(has(*find(offers, EngineId::Vulkan), Badge::Recommended));
}

TEST_CASE("Engines: without a recognized GPU, Vulkan alone is recommended", "[engines]") {
  auto offers = recommend_engines(SystemInfo{.os = Os::Linux});
  CHECK(has(*find(offers, EngineId::Vulkan), Badge::Recommended));
  CHECK(std::ranges::none_of(offers,
                             [](const EngineOffer& o) { return o.id != EngineId::Vulkan && o.preselected; }));
}

// The rule "CUDA only on an RTX card" has its negative NVIDIA case.
TEST_CASE("Engines: an NVIDIA without tensor cores (GTX) has neither TensorRT nor an Engines box",
          "[engines]") {
  const std::array systems{
      SystemInfo{
          .os = Os::Windows,
          .gpus = {GpuInfo{.vendor = GpuVendor::Nvidia, .name = "GTX 1660 SUPER", .tensor_cores = false}}},
      SystemInfo{.os = Os::Linux,
                 .gpus = {GpuInfo{.vendor = GpuVendor::Nvidia, .name = "GTX 1080", .tensor_cores = false}}}};
  for (const SystemInfo& system : systems) {
    const auto offers = recommend_engines(system);
    CHECK_FALSE(find(offers, EngineId::Cuda));
    CHECK(offers.size() == 1);
    CHECK(has(*find(offers, EngineId::Vulkan), Badge::Recommended));
  }
}
