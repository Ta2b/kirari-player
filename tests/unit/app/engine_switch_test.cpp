#include "app/play/engines/engine_switch.h"

#include <array>
#include <filesystem>
#include <span>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/engines/backend_library.h"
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
  // MIGraphX and OpenVINO, retired: an old library belongs to no engine, and is recognised as retired.
  CHECK_FALSE(engine_of_library("build/libkirari_backend_migraphx.so").has_value());
  CHECK(retired_library("build/libkirari_backend_migraphx.so"));
  CHECK(retired_library("base/kirari_backend_openvino.dll"));
  CHECK_FALSE(retired_library("base/kirari_backend_cuda.so"));
  CHECK_FALSE(retired_library("base/openvino.dll"));
  // One list with core::retired_engine: DirectML and the RTX SDKs were missing from the libraries.
  for (const auto* retired : {"coreml", "metal", "tensorrt", "zml", "hip", "slang", "triton", "directml",
                              "rtx_video_sdk", "maxine_vfx"}) {
    const std::string path = std::string("base/kirari_backend_") + retired + ".so";
    CHECK_FALSE(engine_of_library(path));
    CHECK(retired_library(path));
  }
  CHECK_FALSE(engine_of_library("base/libvulkan.so.1").has_value());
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

TEST_CASE("BackendLibrary: a kept library is returned without reloading until the choice", "[app][engines]") {
  const std::filesystem::path path(KIRARI_BACKEND_VULKAN);
  if (path.empty() || !std::filesystem::is_regular_file(path)) SKIP("Vulkan backend not built");
  auto first = BackendLibrary::open(std::span(&path, 1));
  REQUIRE(first);
  const BackendLibrary* kept = first->get();
  BackendLibrary::keep_open(std::move(*first));
  auto again = BackendLibrary::open(std::span(&path, 1));
  REQUIRE(again);
  CHECK(again->get() == kept);
  again->reset();
  CHECK_FALSE(BackendLibrary::choose({}, {}));  // the choice releases the kept libraries
}

TEST_CASE("BackendLibrary: creating without a library is refused", "[app][engines]") {
  const auto created = BackendLibrary::create({}, {});
  REQUIRE_FALSE(created);
  CHECK(created.error().code == RefusalCode::LibraryUnavailable);
}
