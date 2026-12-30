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

// A throwaway home folder with the RIFE folder of the AnimeJaNai installation; one name per test, since ctest
// runs them in parallel.
struct FakeHome {
  std::filesystem::path home;
  std::filesystem::path rife;
  explicit FakeHome(std::string_view test)
      : home(kirari::test::scratch_root() / std::format("kirari-model-choice-{}", test)),
        rife(home / "kirari/models/rife") {
    std::filesystem::remove_all(home);
    std::filesystem::create_directories(rife);
    for (const char* name : {"rife_v4.18.onnx", "rife_v4.26_heavy.onnx", "rife_v4.22_lite.onnx", "notes.txt"})
      std::ofstream(rife / name) << "x";
  }
  FakeHome(const FakeHome&) = delete;
  FakeHome& operator=(const FakeHome&) = delete;
  ~FakeHome() { std::filesystem::remove_all(home); }
};

TEST_CASE("RIFE model: the default, the menu's choice, the folder's list", "[app][model_choice]") {
  const FakeHome fake("rife");
  std::ofstream(fake.rife / "rife_v4.26.onnx") << "x";
  PlaySettings settings;
  auto plain = choose_rife_model(PlayOptions{}, fake.home, settings);
  REQUIRE(plain);
  // 4.26, removed, stays a file of the folder like any other: the default is 4.22 lite.
  CHECK(plain->path == fake.rife / "rife_v4.22_lite.onnx");
  CHECK(plain->default_name == "rife_v4.22_lite.onnx");
  // The menu only offers the catalogue, like SPAN's: a model outside it would be replaced by the default.
  CHECK(plain->available == std::vector<std::string>{"rife_v4.22_lite.onnx"});
  settings.rife_model = "rife_v4.22_lite.onnx";
  CHECK(choose_rife_model(PlayOptions{}, fake.home, settings)->path == fake.rife / "rife_v4.22_lite.onnx");
  settings.rife_model =
      "rife_v4.26_heavy.onnx";  // present but outside the reduced catalogue (v0.5.1): the default
  CHECK(choose_rife_model(PlayOptions{}, fake.home, settings)->path == fake.rife / "rife_v4.22_lite.onnx");
  settings.rife_model = "rife_v4.18.onnx";  // outside the catalogue, although present: the default
  CHECK(choose_rife_model(PlayOptions{}, fake.home, settings)->path == fake.rife / "rife_v4.22_lite.onnx");
  settings.rife_model = "rife_v4.25.onnx";  // in the catalogue but missing: the default
  CHECK(choose_rife_model(PlayOptions{}, fake.home, settings)->path == fake.rife / "rife_v4.22_lite.onnx");
  settings.rife_model = "rife_v9.onnx";  // missing: the default
  CHECK(choose_rife_model(PlayOptions{}, fake.home, settings)->path == fake.rife / "rife_v4.22_lite.onnx");
}

TEST_CASE("RIFE model: the list read back ignores a folder of the same name", "[app][model_choice]") {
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
  std::ofstream(file) << "model";
  current = choose_rife_model(PlayOptions{}, fake.home, s);
  REQUIRE(current);
  CHECK(std::ranges::contains(current->available, s.rife_model));
  CHECK(current->path == file);
}

TEST_CASE("RIFE model not found: refusal that quotes the tried paths", "[app][model_choice]") {
  const auto home = kirari::test::scratch_root() / "kirari-model-choice-empty";
  std::filesystem::remove_all(home);
  const auto refused = choose_rife_model(PlayOptions{}, home, PlaySettings{});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::ModelUnreadable);
  CHECK(refused.error().detail.find("rife_v4.25.onnx") != std::string::npos);
  CHECK(refused.error().detail.find("rife_v4.26.onnx") == std::string::npos);
}

TEST_CASE("Retired RIFE: public fallback choice, explicit search only", "[app][model_choice]") {
  const FakeHome fake("rife-retired");
  const auto retired = fake.rife / "rife_v4.26.onnx";
  std::ofstream(retired) << "search";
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

TEST_CASE("Default RIFE model: 4.25 on an RTX, 4.22 lite elsewhere, otherwise the next present one",
          "[app][model_choice]") {
  const FakeHome fake("preference");
  const GpuFacts rtx{.vendor = GpuVendor::Nvidia, .vram_bytes = 12ULL << 30U, .tensor_cores = true};
  const GpuFacts amd{.vendor = GpuVendor::Amd, .vram_bytes = 16ULL << 30U};
  // The folder lacks 4.25: the RTX takes 4.22 lite, the next one present.
  CHECK(choose_rife_model(PlayOptions{}, fake.home, PlaySettings{}, rife_preference(rtx))->default_name ==
        "rife_v4.22_lite.onnx");
  CHECK(choose_rife_model(PlayOptions{}, fake.home, PlaySettings{}, rife_preference(amd))->default_name ==
        "rife_v4.22_lite.onnx");
  std::ofstream(fake.rife / "rife_v4.25.onnx") << "x";
  CHECK(choose_rife_model(PlayOptions{}, fake.home, PlaySettings{}, rife_preference(rtx))->default_name ==
        "rife_v4.25.onnx");
  std::ofstream(fake.rife / "rife_v4.26.onnx") << "x";  // removed from the menu: 4.25 stays the default
  CHECK(choose_rife_model(PlayOptions{}, fake.home, PlaySettings{}, rife_preference(rtx))->default_name ==
        "rife_v4.25.onnx");
  CHECK(choose_rife_model(PlayOptions{}, fake.home, PlaySettings{}, rife_preference(amd))->default_name ==
        "rife_v4.22_lite.onnx");
  // Without 4.22 lite, the other cards take 4.25, the next in the menu, before the removed 4.25 lite.
  std::filesystem::remove(fake.rife / "rife_v4.22_lite.onnx");
  std::ofstream(fake.rife / "rife_v4.25_lite.onnx") << "x";
  CHECK(choose_rife_model(PlayOptions{}, fake.home, PlaySettings{}, rife_preference(amd))->default_name ==
        "rife_v4.25.onnx");
}

TEST_CASE("Default RIFE model: the matrix-unit rule, Intel XMX included (F09-07)", "[app][model_choice]") {
  const GpuFacts arc{.vendor = GpuVendor::Intel, .vram_bytes = 12ULL << 30U, .xmx = true};
  const GpuFacts xe_lpg{.vendor = GpuVendor::Intel, .vram_bytes = 0};
  const GpuFacts rdna3{.vendor = GpuVendor::Amd, .vram_bytes = 24ULL << 30U, .wmma = true};
  CHECK(rife_preference(arc).front() == kRife425File);
  CHECK(rife_preference(rdna3).front() == kRife425File);
  CHECK(rife_preference(xe_lpg).front() == kRife422LiteFile);
}

TEST_CASE("Derived model: named by the source's fingerprint, made only once", "[app][model_choice]") {
  const FakeHome fake("derived");
  int calls = 0;
  const auto twice = [&](std::span<const std::byte> model) -> std::expected<std::vector<std::byte>, Refusal> {
    ++calls;
    std::vector<std::byte> out(model.begin(), model.end());
    out.insert(out.end(), model.begin(), model.end());
    return out;
  };
  const std::filesystem::path source = fake.rife / "rife_v4.18.onnx";
  // A derivative from an earlier version (without a transformation version): redone, then removed.
  std::filesystem::create_directories(fake.home / "modeles");
  std::ofstream(fake.home / "modeles" / "rife_v4.18-trial-0123456789abcdef.onnx") << "old";
  // One with a longer suffix ("trial-half") stays: TemporalFix's half-size variant.
  std::ofstream(fake.home / "modeles" / "rife_v4.18-trial-half-t2-0123456789abcdef.onnx") << "other";
  const auto made = derived_model(source, "trial", fake.home / "modeles", twice);
  REQUIRE(made);
  CHECK(made->filename().string().starts_with(std::format("rife_v4.18-trial-t{}-", kDerivedModelVersion)));
  CHECK_FALSE(std::filesystem::exists(fake.home / "modeles" / "rife_v4.18-trial-0123456789abcdef.onnx"));
  CHECK(std::filesystem::exists(fake.home / "modeles" / "rife_v4.18-trial-half-t2-0123456789abcdef.onnx"));
  CHECK(std::filesystem::file_size(*made) == 2);
  CHECK(*derived_model(source, "trial", fake.home / "modeles", twice) == *made);
  CHECK(calls == 1);
  const auto refused =
      derived_model(source, "refusal", fake.home / "modeles", [](std::span<const std::byte>) {
        return std::expected<std::vector<std::byte>, Refusal>(
            std::unexpected(Refusal{RefusalCode::FieldMissing, "unknown graph"}));
      });
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FieldMissing);
}

TEST_CASE("Derived model: one that no longer has its bytes is made again", "[app][model_choice]") {
  const FakeHome fake("derived-damaged");
  const std::filesystem::path dir = fake.home / "modeles";
  int calls = 0;
  const auto derive = [&](std::span<const std::byte>) -> std::expected<std::vector<std::byte>, Refusal> {
    ++calls;
    return std::vector<std::byte>(1000, std::byte{7});
  };
  const std::filesystem::path source = fake.rife / "rife_v4.18.onnx";
  const auto made = derived_model(source, "trial", dir, derive);
  REQUIRE(made);
  // Copied halfway, then damaged at the same size.
  std::filesystem::resize_file(*made, 400);
  CHECK(derived_model(source, "trial", dir, derive) == *made);
  CHECK(calls == 2);
  CHECK(std::filesystem::file_size(*made) == 1000);
  std::ofstream(*made, std::ios::binary) << std::string(1000, 'x');
  std::filesystem::last_write_time(*made,
                                   std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));
  CHECK(derived_model(source, "trial", dir, derive) == *made);
  CHECK(calls == 3);
  // Written by an earlier version, without its fingerprint: made again once. The file that already has these
  // bytes is not written again: a full disk would refuse it, and the stage with it.
  for (const auto& entry : std::filesystem::directory_iterator(dir))
    if (entry.path() != *made) std::filesystem::remove(entry.path());
  const auto old = std::filesystem::file_time_type::clock::now() - std::chrono::hours(2);
  std::filesystem::last_write_time(*made, old);
  const auto kept = std::filesystem::last_write_time(*made);
  CHECK(derived_model(source, "trial", dir, derive) == *made);
  CHECK((std::filesystem::last_write_time(*made) == kept));
  CHECK(derived_model(source, "trial", dir, derive) == *made);
  CHECK(calls == 4);
  // Nothing of a replaced source stays, its fingerprint included.
  std::ofstream(source, std::ios::binary) << "another model";
  const auto replaced = derived_model(source, "trial", dir, derive);
  REQUIRE(replaced);
  for (const auto& entry : std::filesystem::directory_iterator(dir))
    CHECK(entry.path().filename().string().starts_with(replaced->filename().string()));
}

TEST_CASE("Derivatives at the fixed size: replaced source removed, the latest sizes kept (A09-11)",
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
  // Five sizes of the present source, from the oldest (1) to the most recent (5).
  for (int i = 1; i <= 5; ++i) file(std::format("drba-{}x{}-t2-{}.onnx", 100 * i, 64 * i, now), 60 - 10 * i);
  file(std::format("drba-800x448-t2-{}.onnx", old), 1);                // source replaced
  file(std::format("drba-motion-t2-{}.onnx", now), 500);               // not a size: outside the purge
  file(std::format("drba-fusion1-448x800-{}-encode.onnx", old), 500);  // another family
  file(std::format("other-100x64-t2-{}.onnx", old), 500);              // another model
  // The oldest has just been used: it stays, and the second one goes.
  const std::filesystem::path used = dir / std::format("drba-100x64-t2-{}.onnx", now);
  CHECK(purge_sized_derivatives(dir, "drba-", used, 4) == 2);
  CHECK(std::filesystem::exists(used));
  CHECK_FALSE(std::filesystem::exists(dir / std::format("drba-200x128-t2-{}.onnx", now)));
  CHECK_FALSE(std::filesystem::exists(dir / std::format("drba-800x448-t2-{}.onnx", old)));
  for (int i = 3; i <= 5; ++i)
    CHECK(std::filesystem::exists(dir / std::format("drba-{}x{}-t2-{}.onnx", 100 * i, 64 * i, now)));
  CHECK(std::filesystem::exists(dir / std::format("drba-motion-t2-{}.onnx", now)));
  CHECK(std::filesystem::exists(dir / std::format("drba-fusion1-448x800-{}-encode.onnx", old)));
  CHECK(std::filesystem::exists(dir / std::format("other-100x64-t2-{}.onnx", old)));

  // The pieces of one size of the fused model go together; the served manifest keeps its own.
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

// RIFE and TemporalFix fused: RIFE's manifest ends with its output, its fingerprint is given; TemporalFix's
// families separate role and half size.
TEST_CASE("Fused derivatives of RIFE and TemporalFix: the latest sizes kept, per family",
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
  CHECK(purge_sized_derivatives(dir, rife, used, 2, now) == 3);  // the oldest of the other two
  CHECK(std::filesystem::exists(dir / std::format("{}1088x1920-{}-bloc0.onnx", rife, now)));
  // Without the given fingerprint, the one at the end of the name ("image") is not a fingerprint: nothing
  // goes.
  CHECK(purge_sized_derivatives(dir, rife, used, 1) == 0);

  // The pieces of an earlier cut go, whatever their size; those of a later one, or of another model, stay.
  file(std::format("rife_v4.25-fusion2-1088x1920-{}-bloc0.onnx", now), 1);
  file(std::format("rife_v4.25-fusion2-736x1280-{}-motion.rifefused", now), 1);
  file(std::format("rife_v4.25-fusion4-1088x1920-{}-bloc0.onnx", now), 1);
  file(std::format("rife_v4.22_lite-fusion2-1088x1920-{}-bloc0.onnx", now), 1);
  CHECK(purge_sized_derivatives(dir, rife, used, 2, now) == 2);
  CHECK(std::filesystem::exists(dir / std::format("rife_v4.25-fusion4-1088x1920-{}-bloc0.onnx", now)));
  CHECK(std::filesystem::exists(dir / std::format("rife_v4.22_lite-fusion2-1088x1920-{}-bloc0.onnx", now)));

  const std::string window = onnx::tfix_fused_family("tfix.onnx", onnx::TfixRole::Window, false);
  const std::string window_half = onnx::tfix_fused_family("tfix.onnx", onnx::TfixRole::Window, true);
  CHECK(window_half.starts_with(window));
  file(std::format("{}544x960-{}.tfixfused", window_half, now), 10);
  file(std::format("{}1088x1920-{}.tfixfused", window, now), 20);
  file(std::format("{}736x1280-{}.tfixfused", window, now), 30);
  // Full size keeps one size: the half size, another family, is neither counted nor removed.
  CHECK(purge_sized_derivatives(dir, window, dir / std::format("{}1088x1920-{}.tfixfused", window, now), 1) ==
        1);
  CHECK(std::filesystem::exists(dir / std::format("{}544x960-{}.tfixfused", window_half, now)));
}

TEST_CASE("DistilDRBA: the whole flow at every size, a half-flow graph left over is not read",
          "[app][model_choice]") {
  const FakeHome fake("drba");
  const std::array dirs{fake.rife};
  CHECK_FALSE(find_distil_drba(dirs));
  // The retired flow at scale 0.5 (docs/interpolation.md): alone, it serves nothing.
  std::ofstream(fake.rife / "distil_drba_v2_lite_s05.onnx") << "x";
  CHECK_FALSE(find_distil_drba(dirs));
  std::ofstream(fake.rife / kDistilDrbaFile) << "x";
  REQUIRE(find_distil_drba(dirs));
  CHECK(find_distil_drba(dirs)->path == fake.rife / kDistilDrbaFile);
}

// PC trial: the build tree's player (without models/ next to it) found RIFE in AnimeJaNai's folder and never
// DistilDRBA, stored outside the package ("introuvable (…/rife ×3)").
TEST_CASE("DistilDRBA: also searched outside the package, data folder then ~/kirari/models/rife",
          "[app][model_choice]") {
  const FakeHome fake("drba-places");
  const PlayerPaths paths{.home = fake.home, .heavy = fake.home / "data", .models = fake.home / "build"};
  const std::vector<std::filesystem::path> dirs = motion_model_dirs(paths, std::nullopt);
  const std::vector<std::filesystem::path> expected{fake.home / "build/rife", fake.home / "data/models/rife",
                                                    fake.home / "data/rife", fake.rife};
  CHECK(dirs == expected);
  CHECK_FALSE(find_distil_drba(dirs));
  std::filesystem::create_directories(fake.home / "kirari/models/rife");
  std::ofstream(fake.home / "kirari/models/rife" / kDistilDrbaFile) << "x";
  CHECK(find_distil_drba(dirs)->path == fake.home / "kirari/models/rife" / kDistilDrbaFile);
  // The chosen RIFE's folder goes first, only once.
  const ModelChoice rife{.path = fake.rife / "rife_v4.22_lite.onnx"};
  CHECK(motion_model_dirs(paths, rife).front() == fake.rife);
  CHECK(motion_model_dirs(paths, rife).size() == expected.size());
}

}  // namespace
TEST_CASE(
    "SPAN model: the menu only has the catalog (HD V3.1, ArtCNN), an inherited model falls back to the "
    "default",
    "[app][model_choice]") {
  const FakeHome fake("span");
  const std::filesystem::path onnx = fake.home / "kirari/models/onnx";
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
  settings.model = std::string(kLightestSpanModel);  // chosen in the menu: read back from play.toml
  CHECK(choose_model(PlayOptions{}, fake.home, settings)->path.filename().string() == kLightestSpanModel);
  settings.model.clear();
  CHECK(std::ranges::find(plain->available, legacy) == plain->available.end());
  settings.model = legacy;  // an old play.toml: the default, without a refusal
  const auto fallback = choose_model(PlayOptions{}, fake.home, settings);
  REQUIRE(fallback);
  CHECK(fallback->path.filename().string() == fallback->default_name);
  CHECK(fallback->default_name != legacy);
  settings.model = std::string(kSpanCatalogue[0]);
  CHECK(choose_model(PlayOptions{}, fake.home, settings)->path.filename().string() == kSpanCatalogue[0]);
}

}  // namespace kirari::app::play
