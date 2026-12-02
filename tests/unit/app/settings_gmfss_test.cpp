// GMFSS Fortuna Union dans play.toml, le demi-flot, les anciens noms et la migration des mélanges.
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
#include "chain/plan/interp_retired.h"
#include "chain/plan/model_choice.h"
#include "prepare/onnx_build.h"

namespace kirari::app::play {

TEST_CASE("GMFSS demi-flot attend Appliquer sans disparaître lors d'un changement de volume",
          "[app][gmfss]") {
  const PlaySettings seen;
  PlaySettings draft = seen;
  draft.gmfss_half_flow = false;
  PlaySettings running = seen;
  running.volume = 0.5F;
  const PlaySettings followed = follow_running(draft, seen, running, true);
  CHECK_FALSE(followed.gmfss_half_flow);
  CHECK(followed.volume == running.volume);
}

TEST_CASE("GMFSS : le demi-flot rouvre la chaîne", "[app][gmfss]") {
  PlaySettings running;
  running.rife_factor = 3;
  running.motion_engine = MotionEngine::Gmfss;
  PlaySettings draft = running;
  draft.gmfss_half_flow = !running.gmfss_half_flow;
  CHECK(change_between(running, draft, true).cost == ChangeCost::Reopen);
  CHECK(change_between(draft, running, true).cost == ChangeCost::Reopen);
}

TEST_CASE("play.toml : GMFSS union et ses anciens noms", "[app][settings][gmfss]") {
  const auto old_gmfss = parse_settings("[interpolation]\nengine = \"gmfss\"\n");
  REQUIRE(old_gmfss);
  CHECK(old_gmfss->motion_engine == MotionEngine::Rife);
  const auto old_union = parse_settings("[interpolation]\nengine = \"gmfss_union\"\n");
  REQUIRE(old_union);
  CHECK(old_union->motion_engine == MotionEngine::Gmfss);
  const auto without = parse_settings("[interpolation]\nengine = \"rife\"\n");
  REQUIRE(without);
  CHECK(without->gmfss_half_flow);
  CHECK(interp_level(MotionEngine::Gmfss, "") == InterpLevel::GmfssUnion);
  PlaySettings half;
  half.motion_engine = MotionEngine::Gmfss;
  half.gmfss_half_flow = false;
  const auto half_back = parse_settings(format_settings(half));
  REQUIRE(half_back);
  CHECK(half_back->motion_engine == MotionEngine::Gmfss);
  CHECK_FALSE(half_back->gmfss_half_flow);
  const auto old = parse_settings(
      "[interpolation]\nengine = \"gmfss_union\"\ngmfss_motion = 200\ngmfss_light = true\ngmfss_compose = "
      "true\ngmfss_key_floor = 99\n");
  REQUIRE(old);
  CHECK(old->motion_engine == MotionEngine::Gmfss);
  const auto settings = format_settings(*old);
  for (const std::string_view key : {"gmfss_motion", "gmfss_light", "gmfss_compose", "gmfss_key_floor"})
    CHECK(settings.find(key) == std::string::npos);
}

TEST_CASE("GMFSS : la paire au demi-flot trouvée à côté des deux graphes, choisie si demandée",
          "[app][gmfss]") {
  const auto dir = std::filesystem::temp_directory_path() / "kirari-gmfss-half";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const auto touch = [&](std::string_view name) { std::ofstream(dir / name) << "onnx"; };
  touch(kGmfssPairFile);
  touch(kGmfssFusionFile);
  const std::vector<std::filesystem::path> dirs{dir};
  auto found = find_gmfss(dirs);
  REQUIRE(found);
  CHECK(found->half_pair.empty());
  CHECK(gmfss_chosen(*found, true).pair == dir / kGmfssPairFile);  // sans le graphe : le flot entier
  touch(kGmfssHalfPairFile);
  found = find_gmfss(dirs);
  REQUIRE(found);
  CHECK(found->half_pair == dir / kGmfssHalfPairFile);
  CHECK(gmfss_chosen(*found, true).pair == dir / kGmfssHalfPairFile);
  CHECK(gmfss_chosen(*found, false).pair == dir / kGmfssPairFile);
  CHECK(gmfss_chosen(*found, true).fusion == dir / kGmfssFusionFile);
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

// Essai du PC : une paire au flot entier d'un export d'avant le format 2 (source{k}_1 de 67 canaux, sans
// feature0_1) faisait refuser GMFSS au chargement du moteur, après sa construction. Une paire périmée cède
// maintenant la place à l'autre paire du dossier, dans un sens comme dans l'autre ; sans paire au format 2,
// GMFSS est écarté avant toute construction.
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
  graph_with(kGmfssHalfPairFile, {"source0_1", "source1_1", "source0_2", "motion0_1"});  // format 1
  graph_with(kGmfssFusionFile, {"out"});
  const std::vector<std::filesystem::path> dirs{dir};
  const auto found = find_gmfss(dirs);
  REQUIRE(found);
  CHECK(gmfss_pair_current(found->pair));
  GmfssMenuProbe menu;
  CHECK(menu.read(dirs).available);
  CHECK_FALSE(menu.read(dirs).half_flow);
  CHECK(gmfss_availability(dirs).available);
  CHECK_FALSE(gmfss_availability(dirs).half_flow);
  const auto stale = gmfss_pair_current(found->half_pair);
  REQUIRE_FALSE(stale);
  CHECK(stale.error().code == RefusalCode::GraphInvalid);
  CHECK(stale.error().detail.find("feature0_1") != std::string::npos);
  std::string dropped;
  auto usable = gmfss_usable(*found, true, dropped);
  REQUIRE(usable);
  CHECK(usable->pair == found->pair);  // le demi-flot périmé : le flot entier
  CHECK(usable->pair != usable->half_pair);
  CHECK(dropped.find(kGmfssHalfPairFile) != std::string::npos);
  usable = gmfss_usable(*found, false, dropped);
  REQUIRE(usable);
  CHECK(dropped.empty());
  // Le cas du PC : la paire au flot entier périmée, celle au demi-flot au format 2, prise même sans half.
  graph_with(kGmfssPairFile, {"source0_1", "source1_1", "source0_2", "motion0_1"});
  graph_with(kGmfssHalfPairFile, {"half0", "half1", "feature0_1", "feature1_1", "source0_2", "motion0_1"});
  usable = gmfss_usable(*found, false, dropped);
  REQUIRE(usable);
  CHECK(usable->pair == found->half_pair);
  CHECK(usable->pair == usable->half_pair);  // le budget doit suivre le modèle qui tourne
  CHECK(menu.read(dirs).available);
  CHECK(menu.read(dirs).half_flow);
  CHECK(dropped.find(kGmfssPairFile) != std::string::npos);
  usable = gmfss_usable(*found, true, dropped);
  REQUIRE(usable);
  CHECK(usable->pair == found->half_pair);
  CHECK(dropped.empty());
  // Sans paire au format 2 dans le dossier : GMFSS écarté, le refus dit quoi faire.
  GmfssModels alone = *found;
  alone.half_pair.clear();
  usable = gmfss_usable(alone, true, dropped);
  REQUIRE_FALSE(usable);
  CHECK(usable.error().detail.find("export_gmfss.py") != std::string::npos);
  graph_with(kGmfssHalfPairFile, {"source0_1", "source1_1"});
  usable = gmfss_usable(*found, true, dropped);
  REQUIRE_FALSE(usable);
  CHECK(usable.error().detail.find(kGmfssHalfPairFile) != std::string::npos);
  CHECK(dropped.empty());
  const auto bundled = dir / "package" / "models" / "rife";
  std::filesystem::create_directories(bundled);
  graph_with(bundled / kGmfssPairFile, {"half0", "half1", "feature0_1", "feature1_1"});
  graph_with(bundled / kGmfssFusionFile, {"out"});
  const std::vector ordered{dir, bundled};
  usable = find_usable_gmfss(ordered, true, dropped);
  REQUIRE(usable);
  CHECK(usable->pair == bundled / kGmfssPairFile);
  CHECK(usable->fusion == bundled / kGmfssFusionFile);
  CHECK(dropped.find(kGmfssHalfPairFile) != std::string::npos);
  CHECK_FALSE(gmfss_availability(dirs).available);
  CHECK_FALSE(menu.read(dirs).available);
  CHECK(menu.read(ordered).available);
  CHECK(gmfss_availability(ordered).available);
  CHECK_FALSE(gmfss_availability(ordered).half_flow);
  graph_with(bundled / kGmfssHalfPairFile, {"half0", "half1", "feature0_1", "feature1_1"});
  std::filesystem::remove(bundled / kGmfssPairFile);
  CHECK(gmfss_availability(ordered).half_flow);
  const auto half_only = find_usable_gmfss(ordered, false, dropped);
  REQUIRE(half_only);
  CHECK(half_only->pair == bundled / kGmfssHalfPairFile);
  std::filesystem::remove_all(dir);
}

}  // namespace kirari::app::play

namespace kirari::app::play {

TEST_CASE("GMFSS : la cadence Auto plafonnée à ×2 de la source (×2,5 au demi-flot)", "[app][gmfss]") {
  ChainEngines c;
  CHECK(gmfss_auto_cap(c, 0, 23.976) == 0);  // RIFE : l'écran
  c.gmfss_use = GmfssUse::Only;
  c.played.gmfss_half_flow = true;  // demandé, mais le flot entier a été chargé
  CHECK(gmfss_auto_cap(c, 0, 23.976) == 48);
  CHECK(gmfss_auto_cap(c, 30, 23.976) == 30);  // un plafond choisi plus bas reste
  c.gmfss_half_loaded = true;
  c.played.gmfss_half_flow = false;  // demandé entier, repli sur le demi-flot
  CHECK(gmfss_auto_cap(c, 0, 23.976) == 60);
  CHECK(gmfss_auto_cap(c, 165, 24.0) == 60);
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
