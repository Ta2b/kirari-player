// GMFSS Fortuna Union dans play.toml, les anciens noms et la migration des mélanges.
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/engines/gmfss_model.h"
#include "app/play/live/chain_setup.h"
#include "app/play/player/model_lookup.h"
#include "app/play/player/player.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/chain_labels.h"
#include "chain/plan/chain_shape.h"
#include "chain/plan/gmfss_engine.h"
#include "chain/plan/interp_retired.h"
#include "chain/plan/model_choice.h"
#include "prepare/onnx_build.h"

namespace kirari::app::play {

TEST_CASE("play.toml : GMFSS union, et le demi-flot retiré", "[app][settings][gmfss]") {
  const auto gmfss = parse_settings("[interpolation]\nengine = \"gmfss_union\"\n");
  REQUIRE(gmfss);
  CHECK(gmfss->motion_engine == MotionEngine::Gmfss);
  CHECK(interp_level(MotionEngine::Gmfss, "") == InterpLevel::GmfssUnion);
  // Le demi-flot (gmfss_half_flow), retiré : un ancien fichier se relit, la clé ne se réécrit pas.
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

TEST_CASE("GMFSS : le moteur Vulkan hors d'une NVIDIA avec TensorRT", "[app][gmfss]") {
  for (const GpuVendor vendor : {GpuVendor::Amd, GpuVendor::Intel, GpuVendor::Other}) {
    const GmfssTarget target{.vendor = vendor, .tensorrt_present = true, .tensorrt_chosen = true};
    CHECK(gmfss_engine(target) == core::EngineId::Vulkan);
    CHECK(gmfss_runs_on(gmfss_engine(target)));
  }
  // Une NVIDIA sans le module, ou qui ne l'a pas choisi : Vulkan aussi.
  CHECK(gmfss_engine({.vendor = GpuVendor::Nvidia, .tensorrt_present = false, .tensorrt_chosen = true}) ==
        core::EngineId::Vulkan);
  CHECK(gmfss_engine({.vendor = GpuVendor::Nvidia, .tensorrt_present = true, .tensorrt_chosen = false}) ==
        core::EngineId::Vulkan);
  CHECK(gmfss_engine({.vendor = GpuVendor::Nvidia, .tensorrt_present = true, .tensorrt_chosen = true}) ==
        core::EngineId::Cuda);
  CHECK(gmfss_runs_on(core::EngineId::Cuda));
}

TEST_CASE("play.toml v2 qui nomme GMFSS : relu tel quel, quel que soit le moteur", "[app][settings][gmfss]") {
  // Un fichier écrit sous TensorRT (CUDA natif toujours) relu sur une carte sans NVIDIA : GMFSS reste
  // demandé, le moteur ouvert décide (chain_gmfss.cpp ignore CUDA natif hors de TensorRT).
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

TEST_CASE("play.toml d'avant le module CUDA seul : native_cuda et always_native_cuda se relisent, ignorés",
          "[app][settings]") {
  // La case « Toujours utiliser CUDA natif » est retirée : sous CUDA, les poids vont toujours dans nos
  // noyaux.
  std::vector<std::string> dropped;
  const auto old = parse_settings_lenient(
      "version = 2\n[video]\nalways_native_cuda = false\nnative_cuda = false\ndeband = false\n", &dropped);
  REQUIRE(old);
  CHECK_FALSE(old->deband);
  const auto again = format_settings(*old);
  CHECK_FALSE(again.contains("native_cuda"));
}

TEST_CASE("GMFSS : la paire et la fusion trouvées ensemble", "[app][gmfss]") {
  const auto dir = std::filesystem::temp_directory_path() / "kirari-gmfss-pair";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const auto touch = [&](std::string_view name) { std::ofstream(dir / name) << "onnx"; };
  const std::vector<std::filesystem::path> dirs{dir};
  touch(kGmfssFusionFile);
  CHECK_FALSE(find_gmfss(dirs));  // la fusion seule
  touch("gmfss_fortuna_union_s05_pair.onnx");
  CHECK_FALSE(find_gmfss(dirs));  // l'ancienne paire au demi-flot n'est plus lue
  touch(kGmfssPairFile);
  const auto found = find_gmfss(dirs);
  REQUIRE(found);
  CHECK(found->pair == dir / kGmfssPairFile);
  CHECK(found->fusion == dir / kGmfssFusionFile);
  std::filesystem::remove_all(dir);
}

// Essai du PC du 19 novembre : les deux graphes n'étaient trouvés qu'une fois liés dans le dossier de RIFE et
// RIFE nommé par --rife-model. Ils se cherchent aussi dans --gmfss-dir et dans le voisin « gmfss » de chaque
// dossier de RIFE.
TEST_CASE("GMFSS : cherché dans --gmfss-dir, puis à côté de RIFE et dans le dossier gmfss voisin",
          "[app][gmfss]") {
  const auto home = std::filesystem::temp_directory_path() / "kirari-gmfss-places";
  std::filesystem::remove_all(home);
  const auto touch_both = [](const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    std::ofstream(dir / kGmfssPairFile) << "onnx";
    std::ofstream(dir / kGmfssFusionFile) << "onnx";
  };
  const PlayerPaths paths{.home = home, .heavy = home / "data", .models = home / "build"};
  const std::vector<std::filesystem::path> dirs = motion_model_dirs(paths, std::nullopt);
  // Voisins sans doublon : « rife/ » et « rife » donnent le même ; data/rife et data/models/rife aussi.
  const std::vector<std::filesystem::path> trailing{home / "data/models/rife/", home / "data/models/rife"};
  CHECK(gmfss_places(trailing) == std::vector<std::filesystem::path>{home / "data/models/rife/",
                                                                     home / "data/models/gmfss",
                                                                     home / "data/models/rife"});
  CHECK_FALSE(find_gmfss(dirs));
  touch_both(home / "kirari/models/gmfss");  // export_gmfss.py --out ~/kirari/models/gmfss
  auto found = find_gmfss(dirs);
  REQUIRE(found);
  CHECK(found->pair == home / "kirari/models/gmfss" / kGmfssPairFile);
  touch_both(home / "data/models/gmfss");  // le dossier des données passe devant ~/kirari
  found = find_gmfss(dirs);
  REQUIRE(found);
  CHECK(found->fusion == home / "data/models/gmfss" / kGmfssFusionFile);
  // --gmfss-dir passe devant tout, même un dossier quelconque (~/ajp-work/gmfss-out).
  touch_both(home / "ajp-work/gmfss-out");
  const std::optional<std::filesystem::path> given = home / "ajp-work/gmfss-out";
  found = find_gmfss(motion_model_dirs(paths, std::nullopt, given));
  REQUIRE(found);
  CHECK(found->pair == home / "ajp-work/gmfss-out" / kGmfssPairFile);
  std::filesystem::remove_all(home);
}

// Essai du PC : une paire d'un export d'avant le format 2 (source{k}_1 de 67 canaux, sans feature0_1) faisait
// refuser GMFSS au chargement du moteur, après sa construction. Elle cède maintenant la place à la paire du
// dossier suivant ; sans paire au format 2, GMFSS est écarté avant toute construction.
TEST_CASE("GMFSS : une paire d'avant le format 2 est écartée avant la construction", "[app][gmfss]") {
  const auto dir = std::filesystem::temp_directory_path() / "kirari-gmfss-format";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const auto graph_with = [&](const std::filesystem::path& file,
                              std::initializer_list<std::string_view> outputs) {
    prepare::onnx_build::Message graph;
    for (const std::string_view name : outputs) {
      const std::array<std::int64_t, 4> dims{1, 3, 32, 32};
      graph.message(12, prepare::onnx_build::value_info(name, 10, dims));
    }
    prepare::onnx_build::Message model;
    model.varint(1, 8).message(7, graph);
    std::ofstream(dir / file, std::ios::binary)
        .write(reinterpret_cast<const char*>(model.data().data()),
               static_cast<std::streamsize>(model.data().size()));
  };
  graph_with(kGmfssPairFile, {"half0", "half1", "feature0_1", "feature1_1", "source0_2", "motion0_1"});
  graph_with(kGmfssFusionFile, {"out"});
  const std::vector<std::filesystem::path> dirs{dir};
  GmfssMenuProbe menu;
  CHECK(menu.read(dirs).available);
  CHECK(gmfss_availability(dirs).available);
  std::string dropped;
  auto usable = find_usable_gmfss(dirs, dropped);
  REQUIRE(usable);
  CHECK(usable->pair == dir / kGmfssPairFile);
  CHECK(dropped.empty());
  // Une paire périmée : GMFSS écarté, le refus dit quoi faire.
  graph_with(kGmfssPairFile, {"source0_1", "source1_1", "source0_2", "motion0_1"});
  const auto stale = gmfss_pair_current(dir / kGmfssPairFile);
  REQUIRE_FALSE(stale);
  CHECK(stale.error().code == RefusalCode::GraphInvalid);
  CHECK(stale.error().detail.find("feature0_1") != std::string::npos);
  usable = find_usable_gmfss(dirs, dropped);
  REQUIRE_FALSE(usable);
  CHECK(usable.error().detail.find("export_gmfss.py") != std::string::npos);
  CHECK_FALSE(gmfss_availability(dirs).available);
  CHECK_FALSE(menu.read(dirs).available);
  // La paire du paquet, au format 2, prend la place de la paire périmée d'un dossier personnel.
  const auto bundled = dir / "package" / "models" / "rife";
  std::filesystem::create_directories(bundled);
  graph_with(bundled / kGmfssPairFile, {"half0", "half1", "feature0_1", "feature1_1"});
  graph_with(bundled / kGmfssFusionFile, {"out"});
  const std::vector ordered{dir, bundled};
  usable = find_usable_gmfss(ordered, dropped);
  REQUIRE(usable);
  CHECK(usable->pair == bundled / kGmfssPairFile);
  CHECK(usable->fusion == bundled / kGmfssFusionFile);
  CHECK(dropped.find(kGmfssPairFile) != std::string::npos);
  CHECK(menu.read(ordered).available);
  CHECK(gmfss_availability(ordered).available);
  std::filesystem::remove_all(dir);
}

}  // namespace kirari::app::play

namespace kirari::app::play {

TEST_CASE("GMFSS : la cadence Auto plafonnée à ×2 de la source", "[app][gmfss]") {
  ChainEngines c;
  CHECK(gmfss_auto_cap(c, 0, 23.976) == 0);  // RIFE : l'écran
  c.gmfss_use = GmfssUse::Only;
  CHECK(gmfss_auto_cap(c, 0, 23.976) == 48);
  CHECK(gmfss_auto_cap(c, 30, 23.976) == 30);  // un plafond choisi plus bas reste
  CHECK(gmfss_auto_cap(c, 165, 24.0) == 48);
  CHECK(gmfss_auto_cap(c, 90, 0.0) == 90);
  c.gmfss_use = GmfssUse::Off;
  CHECK(gmfss_auto_cap(c, 0, 24.0) == 0);
}

}  // namespace kirari::app::play

TEST_CASE("GMFSS : l'Auto tourne avec tous les moteurs sauf Apple", "[app][gmfss]") {
  CHECK(kirari::app::play::free_refusal(kirari::app::play::MotionEngine::Rife).empty());
  CHECK(kirari::app::play::free_refusal(kirari::app::play::MotionEngine::Gmfss).empty());
  CHECK_FALSE(kirari::app::play::free_refusal(kirari::app::play::MotionEngine::Apple).empty());
}

TEST_CASE("GMFSS : toujours seul ou désactivé", "[app][gmfss]") {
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
