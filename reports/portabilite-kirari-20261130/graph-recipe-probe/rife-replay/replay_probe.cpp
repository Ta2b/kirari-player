#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "core/utf8_path.h"
#include "gpu/vulkan/backend/rife_fused_engine.h"
#include "kernels/spec/rife.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;
constexpr int kHeight = 1088;
constexpr int kWidth = 1920;
constexpr std::size_t kPlane = static_cast<std::size_t>(kHeight) * kWidth;
constexpr std::size_t kPlaneBytes = 2U * kPlane;
constexpr int kPlanes = kernels::kFusedInputPlanes;

std::vector<std::byte> file_bytes(const fs::path& path, std::size_t size) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  REQUIRE(input);
  REQUIRE(input.tellg() == static_cast<std::streamoff>(size));
  input.seekg(0);
  std::vector<std::byte> bytes(size);
  REQUIRE(input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size)));
  return bytes;
}

void replay_case(std::string_view fixture) {
  const fs::path Stage(KIRARI_REPLAY_DATA);
  const fs::path candidate_cache = Stage / "425-1080/cache/vulkan";
  const fs::path source_fixture = Stage / "425-1080" / fixture;
  const std::string prefix = "rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-";
  const auto manifest = Stage / "models" / (prefix + "motion.rifefused");
  const std::array keys{
      "encode.fp32-8c12bfa64e139bdb", "bloc0.fp32-e45c1e91845ccb6b", "bloc1.fp32-ba63c81efdf9b068",
      "bloc2.fp32-127d80e724877a1e", "bloc3-73467dfc97c82f63", "bloc4-8e7c5ad244bde5d5",
  };
  TempDir temp("kirari-rife-replay-private");
  const auto cache = temp.path() / "cache/vulkan";
  REQUIRE(fs::create_directories(cache));
  RifeFusedKey key{.height = kHeight, .width = kWidth, .motion = true,
                   .plan = {.blocks = 5, .reduce = {8, 8, 4, 2, 1}}};
  for (const char* piece : keys) {
    const auto name = prefix + piece + ".ajpvk";
    fs::copy_file(candidate_cache / name, cache / name);
    key.artifacts.push_back(core::to_utf8(cache / name));
  }
  auto backend = make_backend(cache.parent_path(), {.strict_precision = true, .rife_fused_for_tests = true});
  REQUIRE(backend->capabilities().rife_fused);
  auto loaded = backend->load({.cache_key = rife_fused_artifact_key(key), .path = manifest});
  if (!loaded) FAIL(loaded.error().detail);
  auto* engine = dynamic_cast<RifeFusedEngine*>(loaded->get());
  REQUIRE(engine);

  auto input = rgb_tensor(*backend, kWidth, kHeight, TensorType::F16, kPlanes);
  auto flow = rgb_tensor(*backend, kWidth, kHeight, TensorType::F16, 4);
  auto mask = rgb_tensor(*backend, kWidth, kHeight, TensorType::F16, 1);
  const std::array inputs{input->tensor()};
  std::array outputs{flow->tensor(), mask->tensor()};
  const auto read_outputs = [&] {
    return std::array{read_tensor(*backend, flow->tensor(), 4 * kPlaneBytes),
                      read_tensor(*backend, mask->tensor(), kPlaneBytes)};
  };
  const auto dispatch = [&](std::uint32_t expected) {
    REQUIRE(backend->enqueue(*engine, inputs, outputs));
    const auto* recording = engine->diagnostic_replay();
    REQUIRE(recording != nullptr);
    CHECK(recording->dispatches() == expected);
    CHECK(recording->barriers() > 0);
    CHECK_FALSE(recording->unknown_access());
    return recording;
  };

  auto original = file_bytes(source_fixture / "input.f16", kPlanes * kPlaneBytes);
  write_tensor(*backend, input->tensor(), original);
  const auto* both = dispatch(126);
  CHECK(both->submitted() == 1);
  const std::array standard{file_bytes(source_fixture / "flow.f16", 4 * kPlaneBytes),
                            file_bytes(source_fixture / "mask.f16", kPlaneBytes)};
  CHECK(static_cast<bool>(read_outputs() == standard));
  CHECK(engine->encodes() == 2);

  auto poisoned = standard;
  for (auto& plane : poisoned) {
    for (auto& value : plane) value ^= std::byte{0xff};
  }
  write_tensor(*backend, flow->tensor(), poisoned[0]);
  write_tensor(*backend, mask->tensor(), poisoned[1]);
  CHECK(dispatch(126) == both);
  CHECK(both->submitted() == 2);
  CHECK(static_cast<bool>(read_outputs() == standard));

  constexpr std::array new_time{std::byte{0x00}, std::byte{0x34}};  // 0,25 en binaire16.
  auto modified = original;
  for (std::size_t i = 0; i < kPlane; ++i) {
    const auto offset = (kernels::kRifeChannelTime * kPlane + i) * 2;
    std::memcpy(modified.data() + offset, new_time.data(), new_time.size());
  }
  write_tensor(*backend, input->tensor(), modified);
  engine->next_times_only();
  CHECK(dispatch(117)->submitted() == 1);
  CHECK(engine->encodes() == 4);
  const auto reused_time = read_outputs();
  CHECK(dispatch(126) == both);
  const auto full_time = read_outputs();
  CHECK(static_cast<bool>(reused_time == full_time));

  REQUIRE(engine->next_warm());
  engine->next_times_only();
  CHECK(dispatch(61)->submitted() == 1);
  CHECK(engine->encodes() == 6);
  CHECK(static_cast<bool>(read_outputs() == full_time));

  const auto next = file_bytes(Stage / "425-1080/nia1080/input.f16", kPlanes * kPlaneBytes);
  std::copy_n(original.data() + 3 * kPlaneBytes, 3 * kPlaneBytes, modified.data());
  std::copy_n(next.data(), 3 * kPlaneBytes, modified.data() + 3 * kPlaneBytes);
  write_tensor(*backend, input->tensor(), modified);
  engine->next_pair_follows();
  CHECK(dispatch(122)->submitted() == 1);
  CHECK(engine->encodes() == 7);
  const auto reused_second = read_outputs();
  CHECK(dispatch(126) == both);
  CHECK(engine->encodes() == 9);
  CHECK(static_cast<bool>(read_outputs() == reused_second));
}

}  // namespace

TEST_CASE("RIFE 4.25 motion B2 : composition, variantes et relecture", "[.rife-replay-private]") {
  replay_case("stress1080");
  replay_case("nia1080");
}
}  // namespace kirari::gpu::vk::test
