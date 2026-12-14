#include "chain/plan/model_choice.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/engines/derived_model.h"
#include "app/play/engines/drba_model.h"
#include "app/play/player/model_lookup.h"
#include "app/play/player/player.h"
#include "onnx/rife_split.h"
#include "onnx/tfix_split.h"

namespace kirari::app::play {
namespace {

// Un dossier personnel jetable avec le dossier RIFE de l'installation d'AnimeJaNai ; un nom par
// test, ctest les lançant en parallèle.
struct FakeHome {
  std::filesystem::path home;
  std::filesystem::path rife;
  explicit FakeHome(std::string_view test)
      : home(kirari::test::scratch_root() / std::format("kirari-model-choice-{}", test)),
        rife(home / ".local/share/AnimeJaNai-HDR-linux/animejanai/rife") {
    std::filesystem::remove_all(home);
    std::filesystem::create_directories(rife);
    for (const char* name : {"rife_v4.18.onnx", "rife_v4.26_heavy.onnx", "rife_v4.22_lite.onnx", "notes.txt"})
      std::ofstream(rife / name) << "x";
  }
  FakeHome(const FakeHome&) = delete;
  FakeHome& operator=(const FakeHome&) = delete;
  ~FakeHome() { std::filesystem::remove_all(home); }
};

TEST_CASE("Modèle RIFE : le défaut, le choix du menu, la liste du dossier", "[app][model_choice]") {
  const FakeHome fake("rife");
  std::ofstream(fake.rife / "rife_v4.26.onnx") << "x";
  PlaySettings settings;
  auto plain = choose_rife_model(PlayOptions{}, fake.home, settings);
  REQUIRE(plain);
  // 4.26, retiré, reste un fichier du dossier comme un autre : le défaut est 4.22 lite.
  CHECK(plain->path == fake.rife / "rife_v4.22_lite.onnx");
  CHECK(plain->default_name == "rife_v4.22_lite.onnx");
  CHECK(plain->available == std::vector<std::string>{"rife_v4.18.onnx", "rife_v4.22_lite.onnx",
                                                     "rife_v4.26.onnx", "rife_v4.26_heavy.onnx"});
  settings.rife_model = "rife_v4.22_lite.onnx";
  CHECK(choose_rife_model(PlayOptions{}, fake.home, settings)->path == fake.rife / "rife_v4.22_lite.onnx");
  settings.rife_model =
      "rife_v4.26_heavy.onnx";  // présent mais hors du catalogue réduit (v0.5.1) : le défaut
  CHECK(choose_rife_model(PlayOptions{}, fake.home, settings)->path == fake.rife / "rife_v4.22_lite.onnx");
  settings.rife_model = "rife_v4.18.onnx";  // hors catalogue, bien que présent : le défaut
  CHECK(choose_rife_model(PlayOptions{}, fake.home, settings)->path == fake.rife / "rife_v4.22_lite.onnx");
  settings.rife_model = "rife_v4.25.onnx";  // au catalogue mais absent : le défaut
  CHECK(choose_rife_model(PlayOptions{}, fake.home, settings)->path == fake.rife / "rife_v4.22_lite.onnx");
  settings.rife_model = "rife_v9.onnx";  // absent : le défaut
  CHECK(choose_rife_model(PlayOptions{}, fake.home, settings)->path == fake.rife / "rife_v4.22_lite.onnx");
}

TEST_CASE("Modèle RIFE : la liste relue ignore un dossier de même nom", "[app][model_choice]") {
  const FakeHome fake("rife-added");
  const auto file = fake.rife / "rife_v4.25.onnx";
  PlaySettings s;
  s.rife_model = "rife_v4.25.onnx";
  std::filesystem::create_directory(file);
  auto current = choose_rife_model(PlayOptions{}, fake.home, s);
  REQUIRE(current);
  CHECK_FALSE(std::ranges::contains(current->available, s.rife_model));
  CHECK(current->path == fake.rife / "rife_v4.22_lite.onnx");
  std::filesystem::remove(file);
  std::ofstream(file) << "modèle";
  current = choose_rife_model(PlayOptions{}, fake.home, s);
  REQUIRE(current);
  CHECK(std::ranges::contains(current->available, s.rife_model));
  CHECK(current->path == file);
}

TEST_CASE("Modèle RIFE introuvable : refus qui cite les chemins essayés", "[app][model_choice]") {
  const auto home = kirari::test::scratch_root() / "kirari-model-choice-empty";
  std::filesystem::remove_all(home);
  const auto refused = choose_rife_model(PlayOptions{}, home, PlaySettings{});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::ModelUnreadable);
  CHECK(refused.error().detail.find("rife_v4.25.onnx") != std::string::npos);
  CHECK(refused.error().detail.find("rife_v4.26.onnx") == std::string::npos);
}

TEST_CASE("RIFE retiré : choix public de repli, recherche explicite seulement", "[app][model_choice]") {
  const FakeHome fake("rife-retired");
  const auto retired = fake.rife / "rife_v4.26.onnx";
  std::ofstream(retired) << "recherche";
  PlaySettings settings;
  settings.rife_model = "rife_v4.26.onnx";
  REQUIRE(choose_rife_model(PlayOptions{}, fake.home, settings));
  CHECK(choose_rife_model(PlayOptions{}, fake.home, settings)->path == fake.rife / "rife_v4.22_lite.onnx");
  std::filesystem::remove(fake.rife / "rife_v4.22_lite.onnx");
  CHECK_FALSE(choose_rife_model(PlayOptions{}, fake.home, settings));
  PlayOptions research;
  research.rife_model = retired;
  research.given.emplace_back("--rife-model");
  REQUIRE(choose_rife_model(research, fake.home, settings));
  CHECK(choose_rife_model(research, fake.home, settings)->path == retired);
}

TEST_CASE("Modèle RIFE par défaut : 4.25 sur une RTX, 4.22 lite ailleurs, sinon le suivant présent",
          "[app][model_choice]") {
  const FakeHome fake("preference");
  const GpuFacts rtx{.vendor = GpuVendor::Nvidia, .vram_bytes = 12ULL << 30U, .tensor_cores = true};
  const GpuFacts amd{.vendor = GpuVendor::Amd, .vram_bytes = 16ULL << 30U};
  // Le dossier n'a pas 4.25 : la RTX prend la 4.22 lite, la suivante présente.
  CHECK(choose_rife_model(PlayOptions{}, fake.home, PlaySettings{}, rife_preference(rtx))->default_name ==
        "rife_v4.22_lite.onnx");
  CHECK(choose_rife_model(PlayOptions{}, fake.home, PlaySettings{}, rife_preference(amd))->default_name ==
        "rife_v4.22_lite.onnx");
  std::ofstream(fake.rife / "rife_v4.25.onnx") << "x";
  CHECK(choose_rife_model(PlayOptions{}, fake.home, PlaySettings{}, rife_preference(rtx))->default_name ==
        "rife_v4.25.onnx");
  std::ofstream(fake.rife / "rife_v4.26.onnx") << "x";  // retiré du menu : 4.25 reste le défaut
  CHECK(choose_rife_model(PlayOptions{}, fake.home, PlaySettings{}, rife_preference(rtx))->default_name ==
        "rife_v4.25.onnx");
  CHECK(choose_rife_model(PlayOptions{}, fake.home, PlaySettings{}, rife_preference(amd))->default_name ==
        "rife_v4.22_lite.onnx");
  // Sans 4.22 lite, les autres cartes prennent 4.25, le suivant du menu, avant 4.25 lite retirée.
  std::filesystem::remove(fake.rife / "rife_v4.22_lite.onnx");
  std::ofstream(fake.rife / "rife_v4.25_lite.onnx") << "x";
  CHECK(choose_rife_model(PlayOptions{}, fake.home, PlaySettings{}, rife_preference(amd))->default_name ==
        "rife_v4.25.onnx");
}

TEST_CASE("Modèle dérivé : nommé par l'empreinte de la source, fait une seule fois", "[app][model_choice]") {
  const FakeHome fake("derived");
  int calls = 0;
  const auto twice = [&](std::span<const std::byte> model) -> std::expected<std::vector<std::byte>, Refusal> {
    ++calls;
    std::vector<std::byte> out(model.begin(), model.end());
    out.insert(out.end(), model.begin(), model.end());
    return out;
  };
  const std::filesystem::path source = fake.rife / "rife_v4.18.onnx";
  // Un dérivé d'une version d'avant (sans version de transformation) : refait, puis retiré (A36-04).
  std::filesystem::create_directories(fake.home / "modeles");
  std::ofstream(fake.home / "modeles" / "rife_v4.18-essai-0123456789abcdef.onnx") << "ancien";
  // Celui d'un suffixe plus long (« essai-half ») reste : la variante demi-taille de TemporalFix.
  std::ofstream(fake.home / "modeles" / "rife_v4.18-essai-half-t2-0123456789abcdef.onnx") << "autre";
  const auto made = derived_model(source, "essai", fake.home / "modeles", twice);
  REQUIRE(made);
  CHECK(made->filename().string().starts_with(std::format("rife_v4.18-essai-t{}-", kDerivedModelVersion)));
  CHECK_FALSE(std::filesystem::exists(fake.home / "modeles" / "rife_v4.18-essai-0123456789abcdef.onnx"));
  CHECK(std::filesystem::exists(fake.home / "modeles" / "rife_v4.18-essai-half-t2-0123456789abcdef.onnx"));
  CHECK(std::filesystem::file_size(*made) == 2);
  CHECK(*derived_model(source, "essai", fake.home / "modeles", twice) == *made);
  CHECK(calls == 1);
  const auto refused = derived_model(source, "refus", fake.home / "modeles", [](std::span<const std::byte>) {
    return std::expected<std::vector<std::byte>, Refusal>(
        std::unexpected(Refusal{RefusalCode::FieldMissing, "graphe inconnu"}));
  });
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FieldMissing);
}

TEST_CASE("Dérivés à la taille fixée : source remplacée retirée, les dernières tailles gardées (A09-11)",
          "[app][model_choice]") {
  const FakeHome fake("sized");
  const std::filesystem::path dir = fake.home / "modeles";
  std::filesystem::create_directories(dir);
  const std::string now = "0123456789abcdef";
  const std::string old = "fedcba9876543210";
  const auto file = [&](const std::string& name, int age_hours) {
    std::ofstream(dir / name) << "x";
    std::filesystem::last_write_time(
        dir / name, std::filesystem::file_time_type::clock::now() - std::chrono::hours(age_hours));
    return dir / name;
  };
  // Cinq tailles de la source présente, de la plus ancienne (1) à la plus récente (5).
  for (int i = 1; i <= 5; ++i) file(std::format("drba-{}x{}-t2-{}.onnx", 100 * i, 64 * i, now), 60 - 10 * i);
  file(std::format("drba-800x448-t2-{}.onnx", old), 1);                // source remplacée
  file(std::format("drba-mouvement-t2-{}.onnx", now), 500);            // pas une taille : hors de la purge
  file(std::format("drba-fusion1-448x800-{}-encode.onnx", old), 500);  // autre famille
  file(std::format("autre-100x64-t2-{}.onnx", old), 500);              // autre modèle
  // La plus ancienne vient de servir : elle reste, et c'est la deuxième qui sort.
  const std::filesystem::path used = dir / std::format("drba-100x64-t2-{}.onnx", now);
  CHECK(purge_sized_derivatives(dir, "drba-", used, 4) == 2);
  CHECK(std::filesystem::exists(used));
  CHECK_FALSE(std::filesystem::exists(dir / std::format("drba-200x128-t2-{}.onnx", now)));
  CHECK_FALSE(std::filesystem::exists(dir / std::format("drba-800x448-t2-{}.onnx", old)));
  for (int i = 3; i <= 5; ++i)
    CHECK(std::filesystem::exists(dir / std::format("drba-{}x{}-t2-{}.onnx", 100 * i, 64 * i, now)));
  CHECK(std::filesystem::exists(dir / std::format("drba-mouvement-t2-{}.onnx", now)));
  CHECK(std::filesystem::exists(dir / std::format("drba-fusion1-448x800-{}-encode.onnx", old)));
  CHECK(std::filesystem::exists(dir / std::format("autre-100x64-t2-{}.onnx", old)));

  // Les morceaux d'une taille du fusionné partent ensemble ; le manifeste servi garde les siens.
  for (const char* size : {"64x100", "128x200"}) {
    file(std::format("drba-fusion1-{}-{}-encode.onnx", size, now), 5);
    file(std::format("drba-fusion1-{}-{}-bloc0.onnx", size, now), 5);
    file(std::format("drba-fusion1-{}-{}.drbafused", size, now), 5);
  }
  CHECK(purge_sized_derivatives(dir, "drba-fusion1-",
                                dir / std::format("drba-fusion1-64x100-{}.drbafused", now), 1) == 4);
  CHECK(std::filesystem::exists(dir / std::format("drba-fusion1-64x100-{}-bloc0.onnx", now)));
  CHECK_FALSE(std::filesystem::exists(dir / std::format("drba-fusion1-128x200-{}.drbafused", now)));
  CHECK_FALSE(std::filesystem::exists(dir / std::format("drba-fusion1-448x800-{}-encode.onnx", old)));
}

// RIFE et TemporalFix fusionnés (A09-11 étendu) : le manifeste de RIFE finit par sa sortie, son empreinte se
// donne ; les familles de TemporalFix séparent rôle et demi-taille.
TEST_CASE("Dérivés fusionnés de RIFE et TemporalFix : les dernières tailles gardées, par famille",
          "[app][model_choice]") {
  const FakeHome fake("sized-fused");
  const std::filesystem::path dir = fake.home / "modeles";
  std::filesystem::create_directories(dir);
  const std::string now = "0123456789abcdef";
  const auto file = [&](const std::string& name, int age_hours) {
    std::ofstream(dir / name) << "x";
    std::filesystem::last_write_time(
        dir / name, std::filesystem::file_time_type::clock::now() - std::chrono::hours(age_hours));
  };
  const std::string rife = onnx::rife_fused_family("rife_v4.25.onnx");
  CHECK(rife == "rife_v4.25-fusion3-");
  for (const char* size : {"1088x1920", "736x1280", "2176x3840"}) {
    file(std::format("{}{}-{}-image.rifefused", rife, size, now), 10);
    file(std::format("{}{}-{}-motion.rifefused", rife, size, now), 10);
    file(std::format("{}{}-{}-bloc0.onnx", rife, size, now), 10);
  }
  const std::filesystem::path used = dir / std::format("{}1088x1920-{}-image.rifefused", rife, now);
  CHECK(purge_sized_derivatives(dir, rife, used, 2, now) == 3);  // la plus ancienne des deux autres
  CHECK(std::filesystem::exists(dir / std::format("{}1088x1920-{}-bloc0.onnx", rife, now)));
  // Sans l'empreinte donnée, celle de la fin du nom (« image ») n'est pas une empreinte : rien ne part.
  CHECK(purge_sized_derivatives(dir, rife, used, 1) == 0);

  const std::string window = onnx::tfix_fused_family("tfix.onnx", onnx::TfixRole::Window, false);
  const std::string window_half = onnx::tfix_fused_family("tfix.onnx", onnx::TfixRole::Window, true);
  CHECK(window_half.starts_with(window));
  file(std::format("{}544x960-{}.tfixfused", window_half, now), 10);
  file(std::format("{}1088x1920-{}.tfixfused", window, now), 20);
  file(std::format("{}736x1280-{}.tfixfused", window, now), 30);
  // La pleine taille garde une taille : la demi-taille, autre famille, n'est pas comptée ni retirée.
  CHECK(purge_sized_derivatives(dir, window, dir / std::format("{}1088x1920-{}.tfixfused", window, now), 1) ==
        1);
  CHECK(std::filesystem::exists(dir / std::format("{}544x960-{}.tfixfused", window_half, now)));
}

TEST_CASE("DistilDRBA : demi-flot préféré en 4K, l'un sert de repli à l'autre", "[app][model_choice]") {
  const FakeHome fake("drba");
  const std::array dirs{fake.rife};
  CHECK_FALSE(find_distil_drba(dirs));
  std::ofstream(fake.rife / kDistilDrbaFile) << "x";
  CHECK(find_distil_drba(dirs, true)->align == 64);  // pas de demi-flot : le graphe entier
  CHECK(find_distil_drba(dirs, true)->fallback);     // et l'appelant le sait (A09-21)
  CHECK_FALSE(find_distil_drba(dirs, false)->fallback);
  std::ofstream(fake.rife / kDistilDrbaHalfFile) << "x";
  CHECK(find_distil_drba(dirs, true)->path == fake.rife / kDistilDrbaHalfFile);
  CHECK(find_distil_drba(dirs, true)->align == 128);
  CHECK_FALSE(find_distil_drba(dirs, true)->fallback);
  CHECK(find_distil_drba(dirs, false)->path == fake.rife / kDistilDrbaFile);
  // Dans l'autre sens : il ne reste que le demi-flot, une lecture à 720p le prend et le dit.
  std::filesystem::remove(fake.rife / kDistilDrbaFile);
  CHECK(find_distil_drba(dirs, false)->path == fake.rife / kDistilDrbaHalfFile);
  CHECK(find_distil_drba(dirs, false)->fallback);
  CHECK_FALSE(drba_half_flow(1080));
  CHECK_FALSE(drba_half_flow(1440));  // A09-24 : plus de demi-flot à 1440 lignes
  CHECK(drba_half_flow(2160));
}

// Essai du PC du 19 novembre : le lecteur de l'arbre de construction (sans models/ à côté de lui) trouvait
// RIFE chez AnimeJaNai et jamais DistilDRBA, rangé hors du paquet (« introuvable (…/rife ×3) »).
TEST_CASE("DistilDRBA : cherché aussi hors du paquet, dossier des données puis ~/kirari/models/rife",
          "[app][model_choice]") {
  const FakeHome fake("drba-places");
  const PlayerPaths paths{.home = fake.home, .heavy = fake.home / "data", .models = fake.home / "build"};
  const std::vector<std::filesystem::path> dirs = motion_model_dirs(paths, std::nullopt);
  const std::vector<std::filesystem::path> expected{fake.home / "build/rife",
                                                    fake.rife,
                                                    fake.home / ".local/share/AnimeJaNai/animejanai/rife",
                                                    fake.home / "data/models/rife",
                                                    fake.home / "data/rife",
                                                    fake.home / "kirari/models/rife"};
  CHECK(dirs == expected);
  CHECK_FALSE(find_distil_drba(dirs));
  std::filesystem::create_directories(fake.home / "kirari/models/rife");
  std::ofstream(fake.home / "kirari/models/rife" / kDistilDrbaFile) << "x";
  CHECK(find_distil_drba(dirs)->path == fake.home / "kirari/models/rife" / kDistilDrbaFile);
  // Le dossier du RIFE choisi passe devant, une seule fois.
  const ModelChoice rife{.path = fake.rife / "rife_v4.22_lite.onnx"};
  CHECK(motion_model_dirs(paths, rife).front() == fake.rife);
  CHECK(motion_model_dirs(paths, rife).size() == expected.size());
}

}  // namespace
TEST_CASE(
    "Modèle SPAN : le menu n'a que le catalogue (HD V3.1, ArtCNN), un modèle hérité retombe sur le défaut",
    "[app][model_choice]") {
  const FakeHome fake("span");
  const std::filesystem::path onnx = fake.home / ".local/share/AnimeJaNai-HDR-linux/animejanai/onnx";
  std::filesystem::create_directories(onnx);
  for (const std::string_view name : kSpanCatalogue) std::ofstream(onnx / std::string(name)) << "x";
  const std::string legacy = "2x_AnimeJaNai_SD_V1beta34_Compact_1x3xHxW_dyn-HW_strong_fp16_op21_dynamo.onnx";
  std::ofstream(onnx / legacy) << "x";
  PlaySettings settings;
  const auto plain = choose_model(PlayOptions{}, fake.home, settings);
  REQUIRE(plain);
  CHECK(plain->available.size() == kSpanCatalogue.size());
  CHECK(model_label(std::string(kLightSpanModel)) == "ArtCNN C4F32");
  CHECK(model_label(std::string(kLightestSpanModel)) == "ArtCNN C4F16");
  CHECK(std::ranges::contains(plain->available, std::string(kLightestSpanModel)));
  settings.model = std::string(kLightestSpanModel);  // choisi au menu : relu de play.toml
  CHECK(choose_model(PlayOptions{}, fake.home, settings)->path.filename().string() == kLightestSpanModel);
  settings.model.clear();
  CHECK(std::ranges::find(plain->available, legacy) == plain->available.end());
  settings.model = legacy;  // un ancien play.toml : le défaut, sans refus
  const auto fallback = choose_model(PlayOptions{}, fake.home, settings);
  REQUIRE(fallback);
  CHECK(fallback->path.filename().string() == fallback->default_name);
  CHECK(fallback->default_name != legacy);
  settings.model = std::string(kSpanCatalogue[0]);
  CHECK(choose_model(PlayOptions{}, fake.home, settings)->path.filename().string() == kSpanCatalogue[0]);
}

}  // namespace kirari::app::play
