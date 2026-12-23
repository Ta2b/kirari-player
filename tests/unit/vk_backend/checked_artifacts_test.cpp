// The module's store of checked artifacts (net/checked_artifacts.h): returned for the same path and the same
// device, once, bounded in bytes and in time. Without a GPU.
#include "gpu/vulkan/backend/net/checked_artifacts.h"

#include <chrono>
#include <filesystem>
#include <string>

#include <catch2/catch_test_macros.hpp>

using kirari::gpu::vk::net::ArtifactData;
using kirari::gpu::vk::net::CheckedArtifacts;
using namespace std::chrono_literals;

namespace {

ArtifactData named(std::string id) {
  ArtifactData data;
  data.model_id = std::move(id);
  return data;
}

}  // namespace

TEST_CASE("Checked artifacts: given once, at the same path and for the same device",
          "[vk_backend][artifact][no_device]") {
  CheckedArtifacts store({.bytes = 100, .age = 10min});
  const CheckedArtifacts::Clock::time_point t0{};
  store.keep("a.ajpvk", "10de:2782", named("a"), 10, t0);
  store.keep("b.ajpvk", "10de:2782", named("b"), 10, t0);
  CHECK(store.size() == 2);
  CHECK_FALSE(store.take("a.ajpvk", "1002:743f", t0));  // another device
  CHECK_FALSE(store.take("c.ajpvk", "10de:2782", t0));
  const auto b = store.take("b.ajpvk", "10de:2782", t0);
  REQUIRE(b);
  CHECK(b->model_id == "b");
  CHECK_FALSE(store.take("b.ajpvk", "10de:2782", t0));  // consumed
  CHECK(store.bytes() == 10);

  // The same path kept again replaces the old one.
  store.keep("a.ajpvk", "10de:2782", named("a2"), 20, t0);
  CHECK(store.size() == 1);
  CHECK(store.bytes() == 20);
  CHECK(store.take("a.ajpvk", "10de:2782", t0)->model_id == "a2");
  CHECK(store.bytes() == 0);
}

TEST_CASE("Checked artifacts: bounded in bytes and in time", "[vk_backend][artifact][no_device]") {
  CheckedArtifacts store({.bytes = 100, .age = 10min});
  const CheckedArtifacts::Clock::time_point t0{};
  store.keep("a.ajpvk", "k", named("a"), 40, t0);
  store.keep("b.ajpvk", "k", named("b"), 40, t0 + 1min);
  store.keep("c.ajpvk", "k", named("c"), 40, t0 + 2min);  // 120 bytes: the oldest goes
  CHECK_FALSE(store.take("a.ajpvk", "k", t0 + 2min));
  CHECK(store.bytes() == 80);
  store.keep("d.ajpvk", "k", named("d"), 101, t0 + 2min);  // larger than the store: not kept
  CHECK(store.size() == 2);
  // Past its age, a build never loaded gives its memory back.
  CHECK_FALSE(store.take("b.ajpvk", "k", t0 + 12min));
  CHECK(store.take("c.ajpvk", "k", t0 + 12min));
  CHECK(store.bytes() == 0);
}
