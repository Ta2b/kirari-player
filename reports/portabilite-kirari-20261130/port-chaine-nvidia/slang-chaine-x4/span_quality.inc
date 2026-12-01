#include <iostream>

#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/vulkan/backend/net_build.h"

namespace kirari::gpu::vk::test {
TEST_CASE("SPAN Slang, image 1080p entière", "[.span_slang_quality]") {
  const fs::path out = KIRARI_SLANG_QUALITY_PATH;
  const fs::path plan = KIRARI_SLANG_QUALITY_ARTIFACT;
  const auto data = require_value(net::deserialize(require_value(net::read_file(plan))));
  auto backend = require_value(VulkanBackend::create(
      BackendInit{.cache_dir = out / "cache",
                  .log = [](BackendLogLevel, std::string_view message) { std::cout << message << '\n'; }},
      BackendOptions{.autotune = false, .strict_precision = true}));
  REQUIRE(net::verify_artifact(data, backend->profile()));
  auto engine = require_value(backend->load(Artifact{.cache_key = "diag-slang-span-quality", .path = plan}));
  auto input = rgb_tensor(*backend, 1920, 1080, TensorType::F16);
  auto output = rgb_tensor(*backend, 3840, 2160, TensorType::F16);
  auto frame = stage_file(out / "input.f16", 1U * 3U * 1080U * 1920U * 2U);
  stage_upload(*backend, input->tensor(), frame);
  REQUIRE(static_cast<bool>(stage_readback(*backend, input->tensor()) == frame));
  const std::array ins{input->tensor()};
  std::array outs{output->tensor()};
  REQUIRE(backend->enqueue(*engine, ins, outs));
  const auto pixels = stage_readback(*backend, output->tensor());
  REQUIRE(static_cast<bool>(read_tensor(*backend, output->tensor(), pixels.size()) == pixels));
  REQUIRE(static_cast<bool>(stage_readback(*backend, input->tensor()) == frame));
  stage_save(out / "span-fixed.f16", pixels);
}
}  // namespace kirari::gpu::vk::test
