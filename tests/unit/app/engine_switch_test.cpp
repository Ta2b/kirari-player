#include "app/play/engines/engine_switch.h"

#include <array>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/engines/backend_library.h"
#include "app/play/player/player_notices.h"
#include "core/settings.h"

using namespace kirari;
using namespace kirari::app::play;

namespace {

constexpr std::size_t usage(core::Usage u) {
  return static_cast<std::size_t>(u);
}

}  // namespace

TEST_CASE("A library's engine is read from its name", "[app][engine_switch]") {
  CHECK(engine_of_library("base/kirari_backend_cuda.so") == core::EngineId::Cuda);
  CHECK(engine_of_library("C:/kirari/kirari_backend_vulkan.dll") == core::EngineId::Vulkan);
  // MIGraphX and OpenVINO, retired: an old library belongs to no engine.
  CHECK_FALSE(engine_of_library("build/libkirari_backend_migraphx.so").has_value());
  CHECK_FALSE(engine_of_library("base/kirari_backend_openvino.dll").has_value());
  // The retired engines (core::retired_engine): their old libraries belong to no engine.
  for (const auto* retired : {"coreml", "metal", "tensorrt", "zml", "hip", "slang", "triton", "directml",
                              "rtx_video_sdk", "maxine_vfx"}) {
    const std::string path = std::string("base/kirari_backend_") + retired + ".so";
    CHECK_FALSE(engine_of_library(path));
  }
  CHECK_FALSE(engine_of_library("base/libvulkan.so.1").has_value());
}

TEST_CASE("CUDA that does not open leaves the chain to Vulkan like a refused verdict",
          "[app][engine_switch]") {
  const std::filesystem::path cuda = "base/kirari_backend_cuda.so";
  const std::filesystem::path vulkan = "base/kirari_backend_vulkan.so";
  CHECK(leaves_cuda(cuda, vulkan));
  CHECK_FALSE(leaves_cuda(vulkan, cuda));
  CHECK_FALSE(leaves_cuda(cuda, "data/backends/kirari_backend_cuda.so"));  // another copy: the same tier
}

TEST_CASE("The tab offers the present engines, Vulkan first, without duplicates", "[app][engine_switch]") {
  const std::array<std::filesystem::path, 4> candidates{
      "data/backends/tensorrt/10/kirari_backend_cuda.so", "base/kirari_backend_cuda.so",
      "base/kirari_backend_openvino.so", "base/kirari_backend_vulkan.so"};
  const std::vector<core::EngineId> expected{core::EngineId::Vulkan, core::EngineId::Cuda};
  CHECK(switchable_engines(candidates) == expected);
}

TEST_CASE("Changing engine chooses it, installs it and prefers it for SPAN and RIFE",
          "[app][engine_switch]") {
  core::Settings settings;
  settings.first_run_done = true;
  const core::Settings on_cuda = using_engine(settings, core::EngineId::Cuda);
  CHECK(on_cuda.preferred[usage(core::Usage::Upscale)] == core::EngineId::Cuda);
  CHECK(on_cuda.preferred[usage(core::Usage::Interpolate)] == core::EngineId::Cuda);
  CHECK(core::validate_settings(on_cuda).has_value());

  // Going back to Vulkan does not remove CUDA: it stays offered in the tab.
  const core::Settings back = using_engine(on_cuda, core::EngineId::Vulkan);
  CHECK(back.preferred[usage(core::Usage::Upscale)] == core::EngineId::Vulkan);
  CHECK(back.chosen_engines.size() == 2);
  CHECK(core::validate_settings(back).has_value());
}

TEST_CASE("CUDA is offered where a card can play it", "[app][engine_switch]") {
  using Engines = std::vector<core::EngineId>;
  const Engines both{core::EngineId::Vulkan, core::EngineId::Cuda};
  const Engines vulkan{core::EngineId::Vulkan};
  const std::vector<std::string> radeon{"AMD Radeon RX 9070 XT (RADV NAVI48)"};
  const std::vector<std::string> hybrid{"Intel(R) UHD Graphics", "NVIDIA GeForce RTX 4070 Laptop GPU"};
  const std::vector<std::string> nouveau{"NVIDIA GeForce RTX 3060 (NVK GA106)"};
  const std::vector<std::string> gtx{"NVIDIA GeForce GTX 1660"};
  const std::vector<std::string> tesla{"Tesla T4"};
  CHECK(offered_engines(both, false, radeon) == vulkan);
  CHECK(offered_engines(both, false, gtx) == vulkan);
  CHECK(offered_engines(both, false, nouveau) == vulkan);  // Mesa's driver has no CUDA
  CHECK(offered_engines(both, true, tesla) == both);
  // The RTX is there but does not render: the box offers CUDA, and its refusal names the card to choose.
  CHECK(offered_engines(both, false, hybrid) == both);
  CHECK(offered_engines(vulkan, true, hybrid) == vulkan);  // the module is not installed
}

TEST_CASE("A refused engine is not kept, unless the user can lift the refusal", "[app][engine_switch]") {
  constexpr core::EngineId kCuda = core::EngineId::Cuda;
  constexpr core::EngineId kVulkan = core::EngineId::Vulkan;
  CHECK(keeps_engine_choice(kCuda, kCuda, std::nullopt, false));
  CHECK_FALSE(keeps_engine_choice(kCuda, kVulkan, RefusalCode::DeviceUnavailable, false));
  CHECK_FALSE(keeps_engine_choice(kCuda, std::nullopt, std::nullopt, false));   // no engine opened
  CHECK(keeps_engine_choice(kCuda, kVulkan, RefusalCode::SdkRejected, false));  // once the driver is updated
  CHECK(keeps_engine_choice(kCuda, kVulkan, RefusalCode::DeviceUnavailable, true));  // once the RTX renders
}

TEST_CASE("An engine that no card here can play is not announced as missing", "[app][engine_switch]") {
  const std::vector<std::string> radeon{"AMD Radeon RX 9070 XT (RADV NAVI48)"};
  const auto said = [&](std::optional<core::EngineId> in_use, bool tensor_cores) {
    return fallback_notice(RefusalCode::DeviceUnavailable, core::EngineId::Cuda, in_use, tensor_cores,
                           radeon);
  };
  CHECK_FALSE(said(core::EngineId::Vulkan, true).empty());
  CHECK(said(core::EngineId::Vulkan, false).empty());
  CHECK(said(core::EngineId::Cuda, true).empty());  // the chosen engine opened
}

TEST_CASE("The preferred engine's library is tried first", "[app][engine_switch]") {
  const std::vector<std::filesystem::path> candidates{
      "base/kirari_backend_cuda.so", "base/kirari_backend_migraphx.so", "base/kirari_backend_vulkan.so"};
  core::Settings settings = using_engine(core::Settings{}, core::EngineId::Vulkan);
  const auto vulkan = preferred_first(candidates, settings);
  REQUIRE(vulkan.size() == 3);
  CHECK(vulkan[0].filename() == "kirari_backend_vulkan.so");
  CHECK(vulkan[1].filename() == "kirari_backend_cuda.so");
  CHECK(vulkan[2].filename() == "kirari_backend_migraphx.so");

  settings = using_engine(settings, core::EngineId::Cuda);
  CHECK(preferred_first(candidates, settings) == candidates);
}

TEST_CASE("BackendLibrary: creating without a library is refused", "[app][engines]") {
  const auto created = BackendLibrary::create({}, {});
  REQUIRE_FALSE(created);
  CHECK(created.error().code == RefusalCode::LibraryUnavailable);
}
