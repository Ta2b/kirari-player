#include <filesystem>
#include <stop_token>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/shared_models/span_slang.h"

TEST_CASE("SPAN Slang reconnaît son artefact et laisse le repli choisir les profils non couverts",
          "[vk_backend][span_slang]") {
  using namespace kirari;
  using namespace kirari::gpu;
  using namespace kirari::gpu::vk;
  const Shape shape{{1, 3, 1080, 1920}};
  const ShapeSet fixed{.min = shape, .opt = shape, .max = shape};
  const ModelSpec balanced{.id = "SPAN Balanced",
                           .sha256 = "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c",
                           .precision = TensorType::F16};
  const auto absent = std::filesystem::temp_directory_path() /
                      "kirari-span-slang-contract-4486935b-2d13-4beb-9af0-6892a530cabc";
  Progress progress{};

  SECTION("paquet absent") {
    const auto artifact = build_span_slang(balanced, fixed, progress, absent, absent / "artifacts");
    REQUIRE_FALSE(artifact);
    CHECK(artifact.error().code == RefusalCode::FormatUnsupported);
    CHECK_FALSE(std::filesystem::exists(absent / "artifacts"));
  }
  SECTION("profil dynamique") {
    auto dynamic = fixed;
    dynamic.min.dims[2] = 720;
    const auto artifact = build_span_slang(balanced, dynamic, progress, absent, absent / "artifacts");
    REQUIRE_FALSE(artifact);
    CHECK(artifact.error().code == RefusalCode::FormatUnsupported);
    CHECK(artifact.error().detail == "Profil SPAN Balanced Slang indisponible");
  }
  SECTION("construction annulée") {
    std::stop_source stop;
    REQUIRE(stop.request_stop());
    progress.stop = stop.get_token();
    const auto artifact = build_span_slang(balanced, fixed, progress, absent, absent / "artifacts");
    REQUIRE_FALSE(artifact);
    CHECK(artifact.error().code == RefusalCode::Cancelled);
  }
  CHECK(span_slang_artifact_key("vk-shared:span-slang:1:"));
  CHECK_FALSE(span_slang_artifact_key("rife-fused-vk:540x960:motion"));
}
