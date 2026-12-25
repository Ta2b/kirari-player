// The kernels on trial, on disk while a build tries them (tune/trial_guard.h): what a build that never ended
// leaves, counted at the next openings; the kernel set aside after two in a row, on this card, under this
// driver and these kernels only; nothing left by a build that ends. The autotuner writes a kernel down before
// it runs, and lets out those that are barred or that cannot be written.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "conv_layer.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/trial_guard.h"
#include "lower/graph.h"
#include "net_rig.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;
namespace fs = std::filesystem;

namespace {

DeviceProfile card(std::string_view name = "1002:7480:AMD open-source driver:",
                   std::string_view driver = "26.3") {
  DeviceProfile profile;
  profile.stable_key = name;
  profile.driver_build = driver;
  return profile;
}

std::string content(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}

// A build that tries these kernels and that a crash stops.
void crash(const fs::path& file, const DeviceProfile& profile,
           std::initializer_list<std::string_view> tried) {
  net::TrialGuard guard(file, profile);
  for (const std::string_view variant : tried) CHECK(guard.enter(variant));
}

}  // namespace

TEST_CASE("Kernels on trial: set aside after two builds in a row that never ended",
          "[vk_backend][trial_guard][no_device]") {
  const kirari::test::ScratchDir dir("trials");
  const fs::path file = dir.path() / "vulkan" / "unfinished.tsv";
  net::TrialGuard first(file, card());
  CHECK(first.barred().empty());
  CHECK_FALSE(fs::exists(file));  // nothing written before a trial
  crash(file, card(), {"resident", "lane_wino", "resident"});
  CHECK(fs::exists(file));
  // One can be a player stopped by hand: both are tried again, and only one stops the next build.
  const net::TrialGuard second(file, card());
  CHECK(second.barred().empty());
  {
    net::TrialGuard ended(file, card());
    REQUIRE(ended.enter("lane_wino"));
    ended.end();
  }
  crash(file, card(), {"resident"});
  const net::TrialGuard third(file, card());
  CHECK(third.barred() == std::vector<std::string>{"resident"});
  CHECK(third.barred("resident"));
  CHECK_FALSE(third.barred("resident_f16p"));
  CHECK_FALSE(third.barred("lane_wino"));
}

TEST_CASE("Kernels on trial: a build that ends leaves nothing", "[vk_backend][trial_guard][no_device]") {
  const kirari::test::ScratchDir dir("trials");
  const fs::path file = dir.path() / "unfinished.tsv";
  crash(file, card(), {"matrix_wino"});
  net::TrialGuard guard(file, card());
  REQUIRE(guard.enter("matrix_wino"));
  REQUIRE(guard.enter("coopmat_m8"));
  CHECK(content(file).find("coopmat_m8") != std::string::npos);
  guard.end();
  CHECK_FALSE(fs::exists(file));
  // Without a trial, an end does not touch the file.
  crash(file, card(), {"matrix_wino"});
  const std::string before = content(file);
  net::TrialGuard idle(file, card());
  idle.end();
  CHECK(content(file) == before);
}

TEST_CASE("Kernels on trial: another card, another driver, other kernels",
          "[vk_backend][trial_guard][no_device]") {
  const kirari::test::ScratchDir dir("trials");
  const fs::path file = dir.path() / "unfinished.tsv";
  const DeviceProfile other = card("8086:e20b:Intel open-source Mesa driver:");
  for (int build = 0; build < 2; ++build) {
    crash(file, card(), {"resident"});
    crash(file, other, {"coopmat_m8"});
  }
  CHECK(net::TrialGuard(file, card()).barred() == std::vector<std::string>{"resident"});
  CHECK(net::TrialGuard(file, other).barred() == std::vector<std::string>{"coopmat_m8"});
  // The driver changed: tried again, and its old line leaves with the first write; the other card keeps its.
  const DeviceProfile updated = card(card().stable_key, "26.4");
  net::TrialGuard again(file, updated);
  CHECK(again.barred().empty());
  REQUIRE(again.enter("resident"));
  again.end();
  CHECK(net::TrialGuard(file, card()).barred().empty());
  CHECK(net::TrialGuard(file, other).barred("coopmat_m8"));
  // Kernels of another version, a damaged line and a short one: as if they were not there.
  std::ofstream(file, std::ios::binary)
      << card().stable_key << "\t26.3\t" << net::kLoweringVersion - 1 << "\tresident\t2\n"
      << card().stable_key << "\t26.3\t" << net::kLoweringVersion << "\tlane_wino\tmany\n"
      << card().stable_key << "\t26.3\n";
  CHECK(net::TrialGuard(file, card()).barred().empty());
}

TEST_CASE("Kernels on trial: not tried when the trial cannot be written",
          "[vk_backend][trial_guard][no_device]") {
  const kirari::test::ScratchDir dir("trials");
  std::ofstream(dir.path() / "taken") << "a file, not a folder";
  net::TrialGuard guard(dir.path() / "taken" / "unfinished.tsv", card());
  CHECK_FALSE(guard.enter("resident"));
  // Without a file, nothing is kept and everything runs.
  net::TrialGuard none({}, card());
  CHECK(none.enter("resident"));
  none.end();
  CHECK(none.barred().empty());
}

// A device that refuses these kernels (a CPU driver, whose subgroups are too small) enters them all the same:
// they are written down before the driver sees them.
TEST_CASE("Duel: a kernel is written down before it runs, a barred one does not run",
          "[vk_backend][autotune][duel][trial_guard]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  DeviceProfile profile = profile_device(*rig.context);
  drop_matrices(profile);
  if (!profile.target.f16_math || profile.target.subgroup_max >= 32)
    SKIP(rig.context->caps().device_name << " has no float16 compute, or runs the kernels");
  profile.target.subgroup_max = 64;
  profile.target.resident = profile.target.lane_wino = true;
  const kirari::lower::Graph graph = conv_layer({.cin = 64, .cout = 64, .h = 128, .w = 256});
  const std::size_t node = tested_node(graph);
  auto options = require_value(net::candidates(graph, node, profile.target));
  // The Winograd of a whole group needs no subgroup: this device runs it.
  std::erase_if(options, [](const net::KernelChoice& c) { return c.variant.starts_with("held_wino"); });
  const auto rejected = [&](net::TrialGuard& guard) {
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, {.guard = &guard}, {});
    const net::KernelChoice chosen = require_value(tuner.choose(graph, node, options, "test"));
    CHECK_FALSE(chosen.variant.starts_with("resident"));
    CHECK_FALSE(chosen.variant.starts_with("lane_wino"));
    return tuner.rejected();
  };
  const kirari::test::ScratchDir dir("trials");
  const fs::path file = dir.path() / "unfinished.tsv";
  net::TrialGuard guard(file, profile);
  CHECK(rejected(guard) == 2);
  const std::string tried = content(file);
  CHECK(std::ranges::count(tried, '\n') == 2);
  CHECK(tried.find("\tresident") != std::string::npos);
  CHECK(tried.find("\tlane_wino") != std::string::npos);
  guard.end();
  CHECK_FALSE(fs::exists(file));
  // Two builds stopped on one of them, then on both.
  const std::size_t from = tried.find("\tresident") + 1;
  const std::string resident = tried.substr(from, tried.find('\t', from) - from);
  for (int build = 0; build < 2; ++build) crash(file, profile, {resident});
  net::TrialGuard one(file, profile);
  CHECK(rejected(one) == 1);
  one.end();
  CHECK(net::TrialGuard(file, profile).barred() == std::vector<std::string>{resident});
  std::ofstream(dir.path() / "taken") << "a file, not a folder";
  net::TrialGuard unwritable(dir.path() / "taken" / "unfinished.tsv", profile);
  CHECK(rejected(unwritable) == 0);
}
