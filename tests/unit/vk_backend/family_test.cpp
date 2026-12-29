// GPU families by PCI identifiers, allow list of the matrix units, and their selection by the lowering: the
// coopmat variant is only offered where it is allowed (never on lavapipe, the CI), and comes first where it
// is (RTX).
#include "gpu/vulkan/backend/device/family.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <set>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../../support/scratch_dir.h"
#include "../lower/onnx_builder.h"
#include "core/gpu_device.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "kernels/ref/half.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;

TEST_CASE("Families: known PCI identifiers", "[vk_backend][family][no_device]") {
  CHECK(detect_family(pci::kNvidia, 0x2782, false) == GpuFamily::NvidiaAda);        // RTX 4070 Ti
  CHECK(detect_family(pci::kNvidia, 0x2684, false) == GpuFamily::NvidiaAda);        // RTX 4090
  CHECK(detect_family(pci::kNvidia, 0x2206, false) == GpuFamily::NvidiaAmpere);     // RTX 3080
  CHECK(detect_family(pci::kNvidia, 0x1E87, false) == GpuFamily::NvidiaTuring);     // RTX 2080
  CHECK(detect_family(pci::kNvidia, 0x2184, false) == GpuFamily::NvidiaTuring);     // GTX 1660
  CHECK(detect_family(pci::kNvidia, 0x1B80, false) == GpuFamily::NvidiaPascal);     // GTX 1080
  CHECK(detect_family(pci::kNvidia, 0x1C82, false) == GpuFamily::NvidiaPascal);     // GTX 1050 Ti
  CHECK(detect_family(pci::kNvidia, 0x1DB4, false) == GpuFamily::Unknown);          // Tesla V100 (Volta)
  CHECK(detect_family(pci::kNvidia, 0x2B85, false) == GpuFamily::NvidiaBlackwell);  // RTX 5090
  CHECK(detect_family(pci::kAmd, 0x744C, false) == GpuFamily::AmdRdna3);            // RX 7900 XTX
  CHECK(detect_family(pci::kAmd, 0x7550, false) == GpuFamily::AmdRdna4);            // RX 9070
  CHECK(detect_family(pci::kAmd, 0x73BF, false) == GpuFamily::AmdBeforeRdna3);      // RX 6800
  CHECK(detect_family(pci::kIntel, 0x56A0, false) == GpuFamily::IntelAlchemist);    // Arc A770
  CHECK(detect_family(pci::kIntel, 0x7D55, false) == GpuFamily::IntelXeLpg);  // Arc of the Core Ultra 7 155H
  CHECK(detect_family(pci::kIntel, 0xA780, false) == GpuFamily::IntelXeLp);   // UHD 770
  CHECK(detect_family(pci::kIntel, 0xE20B, false) == GpuFamily::IntelXe2);    // Arc B580
  // AMD outside the ranges: the chip RADV names; another driver stays before RDNA3.
  CHECK(detect_family(pci::kAmd, 0x7600, false, "AMD Radeon RX 9060 (RADV NAVI44)") == GpuFamily::AmdRdna4);
  CHECK(detect_family(pci::kAmd, 0x1999, false, "AMD Radeon 890M (RADV GFX1150)") == GpuFamily::AmdRdna3);
  CHECK(detect_family(pci::kAmd, 0x73BF, false, "AMD Radeon RX 6800 (RADV NAVI21)") ==
        GpuFamily::AmdBeforeRdna3);
  CHECK(detect_family(pci::kAmd, 0x1999, false, "AMD Radeon 890M") == GpuFamily::AmdBeforeRdna3);
  CHECK(detect_family(pci::kAmd, 0x1114, false, "AMD Radeon 860M") == GpuFamily::AmdRdna3);   // Krackan
  CHECK(detect_family(pci::kAmd, 0x1586, false, "AMD Radeon 8060S") == GpuFamily::AmdRdna3);  // Strix Halo
  // Hawk Point, by its identifier, and the name RADV gives it and Phoenix.
  CHECK(detect_family(pci::kAmd, 0x1900, false, "AMD Radeon 780M Graphics") == GpuFamily::AmdRdna3);
  CHECK(detect_family(pci::kAmd, 0x1901, false, "AMD Radeon 740M Graphics") == GpuFamily::AmdRdna3);
  CHECK(detect_family(pci::kAmd, 0x1999, false, "AMD Radeon 780M Graphics (RADV PHOENIX)") ==
        GpuFamily::AmdRdna3);
  CHECK(detect_family(pci::kAmd, 0x1999, false, "AMD Radeon 740M Graphics (RADV PHOENIX2)") ==
        GpuFamily::AmdRdna3);
  CHECK(detect_family(pci::kNvidia, 0x2782, true) == GpuFamily::Software);
  CHECK(detect_family(pci::kApple, 0x1B0002, false) == GpuFamily::Apple);  // M4 Pro
  CHECK(detect_family(0x10005, 0, false) == GpuFamily::Unknown);
}

TEST_CASE("Families: an AMD outside the ranges is placed by its tiles", "[vk_backend][family][no_device]") {
  // AMD's Windows driver, identifier unknown to the tables: FP8 tiles only exist from RDNA 4 on.
  const GpuFamily unlisted = detect_family(pci::kAmd, 0x7600, false, "AMD Radeon RX 9050");
  REQUIRE(unlisted == GpuFamily::AmdBeforeRdna3);
  CHECK(family_from_tiles(unlisted, "AMD Radeon RX 9050", true, true) == GpuFamily::AmdRdna4);
  // The single float16 tile: unknown family, units offered to the autotuner instead of being set aside.
  const GpuFamily apu = family_from_tiles(unlisted, "AMD Radeon 890M", true, false);
  CHECK(apu == GpuFamily::Unknown);
  CHECK(matrix_units_unlisted(apu, DriverKind::AmdProprietary));
  // Without a tile, or a chip of before RDNA 3 that RADV names, or an already known family: nothing changes.
  CHECK(family_from_tiles(unlisted, "AMD Radeon RX 6800", false, false) == GpuFamily::AmdBeforeRdna3);
  CHECK(family_from_tiles(GpuFamily::AmdBeforeRdna3, "AMD Radeon RX 6800 (RADV NAVI21)", true, false) ==
        GpuFamily::AmdBeforeRdna3);
  // The other chips before RDNA 3 as RADV names them: it advertises tiles there without a matrix unit.
  for (const char* const chip : {"RAPHAEL_MENDOCINO", "REMBRANDT", "VANGOGH", "GFX1013", "NAVI10", "VEGA20",
                                 "RAVEN2", "RENOIR", "POLARIS10", "MI200", "GFX940", "HAWAII"}) {
    INFO(chip);
    const std::string named = std::format("AMD Radeon (RADV {})", chip);
    CHECK(detect_family(pci::kAmd, 0x1999, false, named) == GpuFamily::AmdBeforeRdna3);
    CHECK(family_from_tiles(GpuFamily::AmdBeforeRdna3, named, true, false) == GpuFamily::AmdBeforeRdna3);
  }
  // A name RADV did not have yet when this list was written: a newer chip, judged on its tiles.
  CHECK(family_from_tiles(GpuFamily::AmdBeforeRdna3, "AMD Radeon (RADV MEDUSA)", true, false) ==
        GpuFamily::Unknown);
  CHECK(family_from_tiles(GpuFamily::AmdRdna3, "AMD Radeon RX 7900 XTX", true, false) == GpuFamily::AmdRdna3);
  CHECK(family_from_tiles(GpuFamily::NvidiaBlackwell, "NVIDIA GeForce RTX 5090", true, true) ==
        GpuFamily::NvidiaBlackwell);
  CHECK(family_from_tiles(GpuFamily::IntelXeLp, "Intel(R) UHD Graphics 770", true, false) ==
        GpuFamily::IntelXeLp);
}

TEST_CASE("Families: allow list of the matrix units", "[vk_backend][family][no_device]") {
  CHECK(driver_kind("NVIDIA") == DriverKind::NvidiaProprietary);
  CHECK(driver_kind("radv") == DriverKind::Radv);
  CHECK(driver_kind("KosmicKrisp") == DriverKind::KosmicKrisp);
  CHECK(driver_kind("llvmpipe") == DriverKind::Other);
  CHECK(matrix_units_allowed(GpuFamily::NvidiaAda, DriverKind::NvidiaProprietary));
  CHECK(matrix_units_allowed(GpuFamily::NvidiaTuring, DriverKind::NvidiaProprietary));
  CHECK_FALSE(matrix_units_allowed(GpuFamily::NvidiaPascal, DriverKind::NvidiaProprietary));
  CHECK_FALSE(matrix_units_allowed(GpuFamily::NvidiaAda, DriverKind::Other));  // nouveau/NVK: to be qualified
  CHECK(matrix_units_allowed(GpuFamily::AmdRdna3, DriverKind::Radv));
  CHECK(matrix_units_allowed(GpuFamily::AmdRdna4, DriverKind::AmdProprietary));
  CHECK_FALSE(matrix_units_allowed(GpuFamily::AmdBeforeRdna3, DriverKind::AmdProprietary));
  CHECK_FALSE(matrix_units_allowed(GpuFamily::AmdRdna4, DriverKind::Other));
  CHECK_FALSE(matrix_units_allowed(GpuFamily::Software, DriverKind::Other));
  // Intel with XMX allowed (the advertised tiles decide), without XMX excluded with its reason.
  CHECK(matrix_units_allowed(GpuFamily::IntelXe2, DriverKind::IntelMesa));
  CHECK(matrix_units_excluded(GpuFamily::IntelXeLp, DriverKind::IntelWindows).has_value());
  // Unknown family: offered without being the default, checked by the autotuner.
  CHECK(matrix_units_unlisted(GpuFamily::Unknown, DriverKind::NvidiaProprietary));
  CHECK(matrix_units_unlisted(GpuFamily::Unknown, DriverKind::Other));
  CHECK_FALSE(matrix_units_unlisted(GpuFamily::AmdBeforeRdna3, DriverKind::AmdProprietary));
  CHECK_FALSE(matrix_units_unlisted(GpuFamily::Software, DriverKind::Other));
  // Shipped tables: a real family each, one entry per signature, a first rank, readable settings (empty for
  // the direct kernel).
  for (const net::PresetTable& table : net::preset_tables()) {
    INFO(name(table.family));
    CHECK(table.family != GpuFamily::Unknown);
    CHECK(table.family != GpuFamily::Software);
    CHECK_FALSE(table.entries.empty());
    std::set<std::uint64_t> seen;
    for (const net::PresetEntry& e : table.entries) {
      INFO(std::format("{:016x} {} {}", e.signature, e.ranked[0].variant, e.ranked[0].tuning));
      CHECK(seen.insert(e.signature).second);
      CHECK_FALSE(e.ranked[0].variant.empty());
      for (const net::PresetChoice& rank : e.ranked) {
        CHECK(rank.tuning.find_first_not_of("0123456789,") == std::string_view::npos);
        CHECK(rank.relative > 0.0);
      }
    }
  }
}

// cN_wino goes first only where an ABBA measured it (Ada, RTX 4070 Ti): Winograd is not bit-identical, a
// path of the reference card does not serve another family without its measurement.
TEST_CASE("Families: cN_wino first only where measured", "[vk_backend][family][no_device]") {
  CHECK(cn_wino_first_suited(GpuFamily::NvidiaAda));
  for (const GpuFamily family : {GpuFamily::NvidiaTuring, GpuFamily::NvidiaAmpere, GpuFamily::NvidiaBlackwell,
                                 GpuFamily::AmdRdna3, GpuFamily::AmdRdna4, GpuFamily::IntelXe2}) {
    INFO(name(family));
    CHECK_FALSE(cn_wino_first_suited(family));
    DeviceProfile profile{.family = family};
    profile.target.matrix_units = true;
    take_lowering_recipes(profile);
    CHECK_FALSE(profile.target.wino_cn);
    CHECK(profile.target.tile_weights);
  }
  DeviceProfile ada{.family = GpuFamily::NvidiaAda};
  ada.target.matrix_units = true;
  take_lowering_recipes(ada);
  CHECK(ada.target.wino_cn);
}

TEST_CASE("Families: matrix variant chosen or set aside by device", "[vk_backend][family]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const DeviceProfile profile = profile_device(*rig.context);
  INFO(rig.context->caps().device_name << ": family " << name(profile.family));
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 16, 12, 12}, kirari::lower::onnx::kFloat16);
  m.initializer(kirari::lower::test::tensor_f16("w", {16, 16, 3, 3}, std::vector<float>(16 * 16 * 9, 0.01F)));
  m.node("Relu", {"x"}, {"r"});
  m.node("Conv", {"r", "w"}, {"c"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
  m.node("Relu", {"c"}, {"y"}).output("y", kirari::lower::onnx::kFloat16);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const auto conv = std::ranges::find(graph.nodes, kirari::lower::OpKind::Conv, &kirari::lower::Node::op) -
                    graph.nodes.begin();
  const auto options = require_value(net::candidates(graph, static_cast<std::size_t>(conv), profile.target));
  const bool any_matrix =
      std::ranges::any_of(options, [](const net::KernelChoice& c) { return c.variant == "coopmat"; });
  if (profile.family == GpuFamily::Software) CHECK_FALSE(profile.target.matrix_units);
  CHECK(any_matrix == profile.target.matrix_units);
  if (profile.target.matrix_first) CHECK(options.front().variant == "coopmat");
  // Offered without being first (unknown family), then first (known family).
  net::Target target = profile.target;
  target.matrix_units = true;
  if (target.subgroup_size == 0) target.subgroup_size = 32;
  target.matrix_first = false;
  const auto behind = require_value(net::candidates(graph, static_cast<std::size_t>(conv), target));
  REQUIRE(std::ranges::any_of(behind, [](const net::KernelChoice& c) { return c.variant == "coopmat"; }));
  CHECK(behind.front().variant != "coopmat");
  // Behind the direct kernel; the variants that only the autotuner picks (tiled Winograd…) can follow.
  const auto first_matrix = std::ranges::find_if(
      behind, [](const net::KernelChoice& c) { return c.variant.starts_with("coopmat"); });
  CHECK(std::ranges::any_of(behind.begin(), first_matrix,
                            [](const net::KernelChoice& c) { return c.variant == "direct"; }));
  target.matrix_first = true;
  const auto ahead = require_value(net::candidates(graph, static_cast<std::size_t>(conv), target));
  CHECK(ahead.front().variant == "coopmat");
  CHECK(ahead.size() == behind.size());
  if (profile.family == GpuFamily::NvidiaAda && profile.driver == DriverKind::NvidiaProprietary) {
    CHECK(profile.matrix_hardware);
    CHECK(profile.target.matrix_units);
  }
}

TEST_CASE("Autotuner: measurement, per-device cache and read-back", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const DeviceProfile profile = profile_device(*rig.context);
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, 8, 16, 16});
  m.weight("w", {16, 8, 3, 3}, std::vector<float>(16 * 8 * 9, 0.02F));
  m.node("Conv", {"x", "w"}, {"y"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})}).output("y");
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const auto options = require_value(net::candidates(graph, 0, profile.target));
  REQUIRE(options.size() > 1);
  const std::filesystem::path file =
      kirari::test::scratch_root() /
      std::format("kirari-autotune-{}.tsv", std::chrono::steady_clock::now().time_since_epoch().count());
  // The full autotuner: the default (TuneMode::Tables) measures nothing.
  const net::TunerOptions quick{.warmup = 1, .passes = 3, .repeats = 2, .mode = net::TuneMode::Full};
  net::KernelChoice best;
  {
    net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, file, quick);
    const net::Measured one = require_value(tuner.measure(graph, 0, options.front()));
    CHECK(one.median_us > 0.0);
    best = require_value(tuner.choose(graph, 0, options, "test"));
    CHECK(tuner.measured() == 1);
    CHECK(tuner.decisions().size() == 1);  // the decided choice is logged
    CHECK(std::ranges::find(options, best) != options.end());
    (void)require_value(tuner.choose(graph, 0, options, "test"));
    CHECK(tuner.cached() == 1);
    require_ok(tuner.save());
  }
  net::Autotuner reread(*rig.context, *rig.memory, *rig.pipelines, profile, file, quick);
  CHECK(require_value(reread.choose(graph, 0, options, "test")) == best);
  CHECK(reread.measured() == 0);
  // Another resolution or another model is measured separately.
  (void)require_value(reread.choose(graph, 0, options, "other"));
  CHECK(reread.measured() == 1);
  // Another version of the same driver: nothing measured again, the choice's output checked again once. A
  // reduced precision choice, however, is measured again: its time gain does not carry over from one driver
  // to another.
  DeviceProfile updated = profile;
  updated.driver_build += "+1";
  updated.key = updated.stable_key + ":" + updated.driver_build;
  net::KernelChoice kept = best;
  {
    net::Autotuner after(*rig.context, *rig.memory, *rig.pipelines, updated, file, quick);
    kept = require_value(after.choose(graph, 0, options, "test"));
    if (net::low_precision(best)) {
      CHECK(after.measured() == 1);
      CHECK(after.reverified() == 0);
    } else {
      CHECK(kept == best);
      CHECK(after.measured() == 0);
      CHECK(after.reverified() == 1);
      CHECK(after.cached() == 1);
    }
    require_ok(after.save());
  }
  net::Autotuner settled(*rig.context, *rig.memory, *rig.pipelines, updated, file, quick);
  CHECK(require_value(settled.choose(graph, 0, options, "test")) == kept);
  CHECK(settled.reverified() == 0);
  CHECK(settled.cached() == 1);
  // Another driver (or another card) is measured separately.
  DeviceProfile other = profile;
  other.stable_key += "-other";
  net::Autotuner elsewhere(*rig.context, *rig.memory, *rig.pipelines, other, file, quick);
  (void)require_value(elsewhere.choose(graph, 0, options, "test"));
  CHECK(elsewhere.measured() == 1);
  std::filesystem::remove(file);

  // The probe: everything is measured in full under a huge factor, only the fastest under 1.
  net::Autotuner wide(
      *rig.context, *rig.memory, *rig.pipelines, profile, {},
      {.warmup = 1, .passes = 2, .repeats = 1, .keep_within = 1e9, .mode = net::TuneMode::Full});
  (void)require_value(wide.choose(graph, 0, options, "test"));
  CHECK(wide.pruned() == 0);
  net::Autotuner narrow(
      *rig.context, *rig.memory, *rig.pipelines, profile, {},
      {.warmup = 1, .passes = 2, .repeats = 1, .keep_within = 1.0, .mode = net::TuneMode::Full});
  CHECK(std::ranges::find(options, require_value(narrow.choose(graph, 0, options, "test"))) != options.end());
  CHECK(narrow.pruned() >= 1);
  CHECK(narrow.pruned() + narrow.rejected() < options.size());
}

TEST_CASE("Autotuner: pseudo-random and periodic input pattern", "[vk_backend][autotune][no_device]") {
  for (const auto& [type, period] : {std::pair{kirari::lower::DataType::F16, net::kPatternPeriodF16},
                                     std::pair{kirari::lower::DataType::F32, net::kPatternPeriodF32}}) {
    std::set<float> distinct;
    double mean = 0.0;
    for (std::uint64_t i = 0; i < period; ++i) {
      const float v = net::tuning_input(type, i);
      REQUIRE(v >= -1.0F);
      REQUIRE(v <= 1.0F);
      CHECK(net::tuning_input(type, i + period) == v);
      distinct.insert(v);
      mean += v;
    }
    mean /= period;
    CHECK(std::abs(mean) < 0.02);
    CHECK(distinct.size() > period / 4);
    // A neighbour, a row of 1920, a plane of 1920 × 1080 do not land on the same value.
    std::size_t same = 0;
    for (std::uint64_t i = 0; i < 4096; ++i) {
      const float v = net::tuning_input(type, i);
      same += static_cast<std::size_t>(v == net::tuning_input(type, i + 1)) +
              static_cast<std::size_t>(v == net::tuning_input(type, i + 1920)) +
              static_cast<std::size_t>(v == net::tuning_input(type, i + (1920 * 1080)));
    }
    CHECK(same < 64);
  }
  const float h = net::tuning_input(kirari::lower::DataType::F16, 7);
  CHECK(kernels::ref::half_to_float(kernels::ref::float_to_half(h)) == h);
  CHECK(net::tuning_input(kirari::lower::DataType::I64, 3) == 0.0F);
}

// Each candidate of a 3 × 3 Conv on the tuning_input inputs, against the same computation on the host: the
// pattern covers each element, period after period (the inputs exceed the type's period), and a kernel that
// got its neighbour wrong would be visible there.
TEST_CASE("Autotuner: each candidate against the host, pseudo-random inputs", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const bool f16 = GENERATE(false, true);
  if (f16) require_f16(rig);
  const DeviceProfile profile = profile_device(*rig.context);
  constexpr std::int64_t kIn = 3;
  constexpr std::int64_t kOut = 4;
  constexpr std::int64_t kH = 72;
  constexpr std::int64_t kW = 88;  // 3 × 72 × 88 = 19,008: beyond the two periods
  std::vector<float> weights(kOut * kIn * 9);
  for (std::size_t k = 0; k < weights.size(); ++k)
    weights[k] = static_cast<float>(static_cast<int>((k * 7) % 11) - 5) * 0.0625F;
  kirari::lower::test::ModelBuilder m;
  m.input("x", {1, kIn, kH, kW}, f16 ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat);
  if (f16) {
    m.initializer(kirari::lower::test::tensor_f16("w", {kOut, kIn, 3, 3}, weights));
  } else {
    m.weight("w", {kOut, kIn, 3, 3}, weights);
  }
  m.node("Conv", {"x", "w"}, {"y"}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})})
      .output("y", f16 ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  REQUIRE(graph.nodes.size() == 1);
  const kirari::lower::DataType type = f16 ? kirari::lower::DataType::F16 : kirari::lower::DataType::F32;
  std::vector<float> expected(static_cast<std::size_t>(kOut * kH * kW), 0.0F);
  float peak = 0.0F;
  for (std::int64_t o = 0; o < kOut; ++o) {
    for (std::int64_t y = 0; y < kH; ++y) {
      for (std::int64_t x = 0; x < kW; ++x) {
        double sum = 0.0;
        for (std::int64_t c = 0; c < kIn; ++c) {
          for (std::int64_t dy = -1; dy <= 1; ++dy) {
            for (std::int64_t dx = -1; dx <= 1; ++dx) {
              if (y + dy < 0 || y + dy >= kH || x + dx < 0 || x + dx >= kW) continue;
              const auto index = static_cast<std::uint64_t>((((c * kH) + y + dy) * kW) + x + dx);
              sum += static_cast<double>(
                         weights[static_cast<std::size_t>((((o * kIn) + c) * 9) + ((dy + 1) * 3) + dx + 1)]) *
                     net::tuning_input(type, index);
            }
          }
        }
        expected[static_cast<std::size_t>((((o * kH) + y) * kW) + x)] = static_cast<float>(sum);
        peak = std::max(peak, std::abs(static_cast<float>(sum)));
      }
    }
  }
  // An output that varies from one pixel to the next: a constant pattern would make it almost uniform.
  CHECK(std::set<float>(expected.begin(), expected.end()).size() > expected.size() / 2);
  const auto options = require_value(net::candidates(graph, 0, profile.target));
  REQUIRE_FALSE(options.empty());
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.warmup = 0, .passes = 1, .repeats = 1});
  const float tolerance = f16 ? 4e-3F : 1e-5F;
  for (const net::KernelChoice& choice : options) {
    INFO(choice.variant);
    const net::Measured measured = require_value(tuner.measure(graph, 0, choice));
    const std::vector<float> got = measured_output(graph, 0, measured);
    REQUIRE(got.size() == expected.size());
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
      const float slack = (tolerance * peak) + (tolerance * std::abs(expected[i]));
      wrong += static_cast<std::size_t>(!(std::abs(got[i] - expected[i]) <= slack));
    }
    CHECK(wrong == 0);
    CHECK(measured.median_us > 0.0);
  }
}

// Equal timestamps (small node, coarse clock) do not incriminate the clock; reversed, they do.
TEST_CASE("Autotuner: equal timestamps lengthen the pass, reversed ones blame the clock",
          "[vk_backend][autotune][no_device]") {
  using vk::net::check_stamps;
  using vk::net::StampCheck;
  CHECK(check_stamps(std::vector<std::uint64_t>{10, 20, 35}) == StampCheck::Ok);
  CHECK(check_stamps(std::vector<std::uint64_t>{10, 10, 35}) == StampCheck::Flat);
  CHECK(check_stamps(std::vector<std::uint64_t>{10, 20, 20}) == StampCheck::Flat);
  CHECK(check_stamps(std::vector<std::uint64_t>{10, 30, 20}) == StampCheck::Backwards);
  CHECK(check_stamps(std::vector<std::uint64_t>{10, 10, 5}) == StampCheck::Backwards);
  CHECK(check_stamps(std::vector<std::uint64_t>{}) == StampCheck::Ok);
  // A 36-bit counter that wraps between two stamps is not reversed; a real step back still is.
  constexpr std::uint64_t top = (std::uint64_t{1} << 36U) - 1;
  CHECK(check_stamps(std::vector<std::uint64_t>{top - 5, 3, 40}, 36) == StampCheck::Ok);
  CHECK(check_stamps(std::vector<std::uint64_t>{top - 5, 3, 40}) == StampCheck::Backwards);
  CHECK(check_stamps(std::vector<std::uint64_t>{40, 30}, 36) == StampCheck::Backwards);
  // The dispatches per pass quadruple up to the ceiling, never beyond.
  CHECK(vk::net::longer_repeats(3) == 12);
  CHECK(vk::net::longer_repeats(12) == 48);
  CHECK(vk::net::longer_repeats(48) == 192);
  CHECK(vk::net::longer_repeats(192) == vk::net::kMaxStampRepeats);
  CHECK(vk::net::longer_repeats(0) == 4);
}
