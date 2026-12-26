// GMFSS Fortuna Union in play.toml, the old names and the migration of the blends.
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/engines/gmfss_model.h"
#include "app/play/live/chain_setup.h"
#include "app/play/player/model_lookup.h"
#include "app/play/player/player.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/menu/chain_choices.h"
#include "chain/plan/chain_shape.h"
#include "chain/plan/interp_retired.h"
#include "chain/plan/model_choice.h"
#include "chain/plan/source_fit.h"
#include "onnx/onnx_build.h"

namespace kirari::app::play {

TEST_CASE("play.toml: GMFSS union, and the half flow retired", "[app][settings][gmfss]") {
  const auto gmfss = parse_settings("[interpolation]\nengine = \"gmfss_union\"\n");
  REQUIRE(gmfss);
  CHECK(gmfss->motion_engine == MotionEngine::Gmfss);
  CHECK(interp_level(MotionEngine::Gmfss, "") == InterpLevel::GmfssUnion);
  // The half flow (gmfss_half_flow), removed: an old file reads back, the key is not rewritten.
  const auto half = parse_settings("[interpolation]\nengine = \"gmfss_union\"\ngmfss_half_flow = true\n");
  REQUIRE(half);
  CHECK(half->motion_engine == MotionEngine::Gmfss);
  CHECK(format_settings(*half).find("gmfss_half_flow") == std::string::npos);
  const auto old = parse_settings(
      "[interpolation]\nengine = \"gmfss_union\"\ngmfss_motion = 200\ngmfss_light = true\ngmfss_compose = "
      "true\ngmfss_key_floor = 99\n");
  REQUIRE(old);
  CHECK(old->motion_engine == MotionEngine::Gmfss);
  const auto settings = format_settings(*old);
  for (const std::string_view key : {"gmfss_motion", "gmfss_light", "gmfss_compose", "gmfss_key_floor"})
    CHECK(settings.find(key) == std::string::npos);
}

TEST_CASE("play.toml: the GMFSS version, Fortuna Union in a file from before it", "[app][settings][gmfss]") {
  const auto old = parse_settings("version = 2\n[interpolation]\nengine = \"gmfss_union\"\nfactor = 2\n");
  REQUIRE(old);
  CHECK(old->gmfss_version == GmfssVersion::FortunaUnion);
  PlaySettings chosen = *old;
  chosen.gmfss_version = GmfssVersion::AnimeRun;
  const std::string text = format_settings(chosen);
  CHECK(text.contains("gmfss_version = 'animerun'"));
  const auto again = parse_settings(text);
  REQUIRE(again);
  CHECK(again->gmfss_version == GmfssVersion::AnimeRun);
  // Another version of GMFSS reloads the video; under RIFE, the choice waits without reloading anything.
  CHECK(change_between(*old, chosen, true, nullptr).cost == ChangeCost::Reopen);
  PlaySettings rife = *old;
  rife.motion_engine = MotionEngine::Rife;
  PlaySettings rife_chosen = rife;
  rife_chosen.gmfss_version = GmfssVersion::AnimeRun;
  CHECK(change_between(rife, rife_chosen, true, nullptr).cost == ChangeCost::Live);
}

TEST_CASE("play.toml v2 naming GMFSS: read back as is, whatever the engine", "[app][settings][gmfss]") {
  // A file written under TensorRT (native CUDA always) read back on a card without NVIDIA: GMFSS stays
  // requested, the opened engine decides (chain_gmfss.cpp ignores native CUDA outside TensorRT).
  const auto old = parse_settings(
      "version = 2\n[video]\nnative_cuda = true\n[interpolation]\nengine = \"gmfss_union\"\nfactor = "
      "2\n");
  REQUIRE(old);
  CHECK(old->motion_engine == MotionEngine::Gmfss);
  CHECK(gmfss_wanted(*old) == GmfssUse::Only);
  const auto again = parse_settings(format_settings(*old));
  REQUIRE(again);
  CHECK(again->motion_engine == MotionEngine::Gmfss);
}

TEST_CASE("play.toml from before the CUDA-only module: native_cuda and always_native_cuda read back, ignored",
          "[app][settings]") {
  // The "Always use native CUDA" box is removed: under CUDA, the weights always go into our kernels.
  std::vector<std::string> dropped;
  const auto old = parse_settings_lenient(
      "version = 2\n[video]\nalways_native_cuda = false\nnative_cuda = false\ndeband = false\n", &dropped);
  REQUIRE(old);
  CHECK_FALSE(old->deband);
  const auto again = format_settings(*old);
  CHECK_FALSE(again.contains("native_cuda"));
}

TEST_CASE("GMFSS: the pair and the fusion found together", "[app][gmfss]") {
  const auto dir = kirari::test::scratch_root() / "kirari-gmfss-pair";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const auto touch = [&](std::string_view name) { std::ofstream(dir / name) << "onnx"; };
  touch(kGmfssFusionFile);
  CHECK_FALSE(gmfss_models_at(dir));  // the fusion alone
  touch("gmfss_fortuna_union_s05_pair.onnx");
  CHECK_FALSE(gmfss_models_at(dir));  // the old half-flow pair is no longer read
  touch(kGmfssPairFile);
  const auto found = gmfss_models_at(dir);
  REQUIRE(found);
  CHECK(found->pair == dir / kGmfssPairFile);
  CHECK(found->fusion == dir / kGmfssFusionFile);
  std::filesystem::remove_all(dir);
}

// PC trial: the two graphs were only found once linked into RIFE's folder and RIFE named by --rife-model.
// They are also looked for in --gmfss-dir and in the "gmfss" neighbour of each RIFE folder.
namespace {

// The first folder of the search order with both graphs, as find_usable_gmfss walks it.
std::optional<GmfssModels> first_gmfss(std::span<const std::filesystem::path> dirs) {
  for (const std::filesystem::path& place : gmfss_places(dirs))
    if (auto found = gmfss_models_at(place)) return found;
  return std::nullopt;
}

}  // namespace

TEST_CASE("GMFSS: searched in --gmfss-dir, then next to RIFE and in the neighbouring gmfss folder",
          "[app][gmfss]") {
  const auto home = kirari::test::scratch_root() / "kirari-gmfss-places";
  std::filesystem::remove_all(home);
  const auto touch_both = [](const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    std::ofstream(dir / kGmfssPairFile) << "onnx";
    std::ofstream(dir / kGmfssFusionFile) << "onnx";
  };
  const PlayerPaths paths{.home = home, .heavy = home / "data", .models = home / "build"};
  const std::vector<std::filesystem::path> dirs = motion_model_dirs(paths, std::nullopt);
  // Neighbours without duplicates: "rife/" and "rife" give the same one; data/rife and data/models/rife too.
  const std::vector<std::filesystem::path> trailing{home / "data/models/rife/", home / "data/models/rife"};
  CHECK(gmfss_places(trailing) == std::vector<std::filesystem::path>{home / "data/models/rife/",
                                                                     home / "data/models/gmfss",
                                                                     home / "data/models/rife"});
  CHECK_FALSE(first_gmfss(dirs));
  touch_both(home / "kirari/models/gmfss");  // export_gmfss.py --out ~/kirari/models/gmfss
  auto found = first_gmfss(dirs);
  REQUIRE(found);
  CHECK(found->pair == home / "kirari/models/gmfss" / kGmfssPairFile);
  touch_both(home / "data/models/gmfss");  // the data folder goes before ~/kirari
  found = first_gmfss(dirs);
  REQUIRE(found);
  CHECK(found->fusion == home / "data/models/gmfss" / kGmfssFusionFile);
  // --gmfss-dir goes before everything, even an arbitrary folder (~/ajp-work/gmfss-out).
  touch_both(home / "ajp-work/gmfss-out");
  const std::optional<std::filesystem::path> given = home / "ajp-work/gmfss-out";
  found = first_gmfss(motion_model_dirs(paths, std::nullopt, given));
  REQUIRE(found);
  CHECK(found->pair == home / "ajp-work/gmfss-out" / kGmfssPairFile);
  std::filesystem::remove_all(home);
}

// A graph without nodes, whose outputs have these names.
void write_graph(const std::filesystem::path& file, std::initializer_list<std::string_view> outputs) {
  onnx::onnx_build::Message graph;
  for (const std::string_view name : outputs) {
    const std::array<std::int64_t, 4> dims{1, 3, 32, 32};
    graph.message(12, onnx::onnx_build::value_info(name, 10, dims));
  }
  onnx::onnx_build::Message model;
  model.varint(1, 8).message(7, graph);
  std::ofstream(file, std::ios::binary)
      .write(reinterpret_cast<const char*>(model.data().data()),
             static_cast<std::streamsize>(model.data().size()));
}

// PC trial: a pair from an export older than format 2 (source{k}_1 with 67 channels, without feature0_1) made
// GMFSS refuse when the engine loaded, after its build. It now gives way to the next folder's pair; without a
// format 2 pair, GMFSS is set aside before any build.
TEST_CASE("GMFSS: a pair from before format 2 is discarded before the build", "[app][gmfss]") {
  const auto dir = kirari::test::scratch_root() / "kirari-gmfss-format";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const auto graph_with = [&](const std::filesystem::path& file,
                              std::initializer_list<std::string_view> outputs) {
    write_graph(dir / file, outputs);
  };
  graph_with(kGmfssPairFile, {"half0", "half1", "feature0_1", "feature1_1", "source0_2", "motion0_1"});
  graph_with(kGmfssFusionFile, {"out"});
  const std::vector<std::filesystem::path> dirs{dir};
  GmfssMenuProbe menu;
  const std::vector fortuna{GmfssVersion::FortunaUnion};
  CHECK(menu.read(dirs) == fortuna);
  CHECK(gmfss_versions(dirs) == fortuna);
  std::string dropped;
  auto usable = find_usable_gmfss(dirs, GmfssVersion::FortunaUnion, dropped);
  REQUIRE(usable);
  CHECK(usable->pair == dir / kGmfssPairFile);
  CHECK(dropped.empty());
  // An outdated pair: GMFSS set aside, the refusal says what to do.
  graph_with(kGmfssPairFile, {"source0_1", "source1_1", "source0_2", "motion0_1"});
  const auto stale = gmfss_pair_current(dir / kGmfssPairFile);
  REQUIRE_FALSE(stale);
  CHECK(stale.error().code == RefusalCode::GraphInvalid);
  CHECK(stale.error().detail.find("feature0_1") != std::string::npos);
  usable = find_usable_gmfss(dirs, GmfssVersion::FortunaUnion, dropped);
  REQUIRE_FALSE(usable);
  CHECK(usable.error().detail.find("export_gmfss.py") != std::string::npos);
  CHECK(gmfss_versions(dirs).empty());
  CHECK(menu.read(dirs).empty());
  // The package's pair, in format 2, takes the place of the outdated pair from a personal folder.
  const auto bundled = dir / "package" / "models" / "rife";
  std::filesystem::create_directories(bundled);
  graph_with(bundled / kGmfssPairFile, {"half0", "half1", "feature0_1", "feature1_1"});
  graph_with(bundled / kGmfssFusionFile, {"out"});
  const std::vector ordered{dir, bundled};
  usable = find_usable_gmfss(ordered, GmfssVersion::FortunaUnion, dropped);
  REQUIRE(usable);
  CHECK(usable->pair == bundled / kGmfssPairFile);
  CHECK(usable->fusion == bundled / kGmfssFusionFile);
  CHECK(dropped.find(kGmfssPairFile) != std::string::npos);
  CHECK(menu.read(ordered) == fortuna);
  CHECK(gmfss_versions(ordered) == fortuna);
  // AnimeRun missing: Fortuna Union plays, and the reason names the missing file.
  auto any = find_any_gmfss(ordered, GmfssVersion::AnimeRun, dropped);
  REQUIRE(any);
  CHECK(any->version == GmfssVersion::FortunaUnion);
  CHECK(dropped.find(kGmfssAnimeRunPairFile) != std::string::npos);
  // Its two graphs added while the menu lives: offered, and chosen without touching the other version.
  graph_with(kGmfssAnimeRunPairFile, {"half0", "half1", "feature0_1", "feature1_1"});
  graph_with(kGmfssAnimeRunFusionFile, {"out"});
  CHECK(menu.read(ordered) == std::vector{GmfssVersion::FortunaUnion, GmfssVersion::AnimeRun});
  any = find_any_gmfss(ordered, GmfssVersion::AnimeRun, dropped);
  REQUIRE(any);
  CHECK(any->version == GmfssVersion::AnimeRun);
  CHECK(any->pair == dir / kGmfssAnimeRunPairFile);
  CHECK(any->fusion == dir / kGmfssAnimeRunFusionFile);
  CHECK(dropped.empty());
  std::filesystem::remove_all(dir);
}

TEST_CASE("GMFSS: NeuFlow's version is offered where it plays, never in place of another", "[app][gmfss]") {
  const auto dir = kirari::test::scratch_root() / "kirari-gmfss-neuflow";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  write_graph(dir / kGmfssNeuflowPairFile, {"half0", "half1", "feature0_1", "feature1_1"});
  write_graph(dir / kGmfssNeuflowFusionFile, {"out"});
  const std::vector places{dir};
  std::string dropped;
  CHECK(find_any_gmfss(places, GmfssVersion::NeuFlow, dropped));
  CHECK_FALSE(find_any_gmfss(places, GmfssVersion::FortunaUnion, dropped));
  write_graph(dir / kGmfssPairFile, {"half0", "half1", "feature0_1", "feature1_1"});
  write_graph(dir / kGmfssFusionFile, {"out"});
  GmfssMenuProbe menu;
  CHECK(offered_gmfss(menu, places, {.any = true, .neuflow = true}) ==
        std::vector{GmfssVersion::FortunaUnion, GmfssVersion::NeuFlow});
  CHECK(offered_gmfss(menu, places, {.any = true}) == std::vector{GmfssVersion::FortunaUnion});
  CHECK(offered_gmfss(menu, places, {}).empty());
  CHECK(neuflow_fits(1920, 1080));
  CHECK_FALSE(neuflow_fits(2560, 1440));
  std::filesystem::remove_all(dir);
}

}  // namespace kirari::app::play

TEST_CASE("GMFSS: always alone or disabled", "[app][gmfss]") {
  using namespace kirari::app::play;
  PlaySettings s;
  s.motion_engine = MotionEngine::Gmfss;
  s.rife_factor = 2;
  CHECK(gmfss_wanted(s) == GmfssUse::Only);
  const auto back = parse_settings(format_settings(s));
  REQUIRE(back);
  CHECK(gmfss_wanted(*back) == GmfssUse::Only);
  s.rife_factor = 0;
  CHECK(gmfss_wanted(s) == GmfssUse::Off);
  s.rife_factor = 2;
  s.motion_engine = MotionEngine::Rife;
  CHECK(gmfss_wanted(s) == GmfssUse::Off);
}
