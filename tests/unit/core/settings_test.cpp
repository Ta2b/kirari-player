#include "core/settings.h"

#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

using kirari::RefusalCode;
using namespace kirari::core;
namespace fs = std::filesystem;

namespace {

fs::path scratch(const std::string& name) {
  const fs::path dir = kirari::test::scratch_root() / "kirari-test-tmp" / name;
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

std::string read(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

void write(const fs::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary);
  out << text;
}

Settings full() {
  Settings settings;
  settings.first_run_done = true;
  settings.chosen_engines = {EngineId::Vulkan, EngineId::Cuda};
  settings.installed_engines = {EngineId::Vulkan, EngineId::Cuda};
  settings.preferred = {EngineId::Cuda, EngineId::Vulkan};
  settings.resume_position = false;
  return settings;
}

// The file read despite the wrong value: the dropped keys, a single one here.
std::vector<std::string> skipped_of(const std::string& text) {
  std::vector<std::string> skipped;
  auto settings = parse_settings("version = 1\nfirst_run_step = 3\n" + text, &skipped);
  REQUIRE(settings);
  CHECK(settings->first_run_step == 3);  // the rest of the file holds
  return skipped;
}

RefusalCode invalid(const Settings& settings) {
  auto valid = validate_settings(settings);
  REQUIRE_FALSE(valid);
  return valid.error().code;
}

}  // namespace

TEST_CASE("Settings: without settings.toml, the first launch defaults", "[settings]") {
  const fs::path dir = scratch("settings-defaults");
  auto settings = load_settings(dir / "settings.toml");
  REQUIRE(settings);
  CHECK(*settings == Settings{});
  CHECK_FALSE(settings->first_run_done);
  CHECK(settings->installed_engines == std::vector{EngineId::Vulkan});
  CHECK(settings->preferred[static_cast<std::size_t>(Usage::Upscale)] == EngineId::Vulkan);
  CHECK(validate_settings(Settings{}));
}

// Cut to 0 bytes by a power cut, or emptied by hand: nothing to set aside.
TEST_CASE("Settings: a blank settings.toml reads as absent, and is written again", "[settings]") {
  const fs::path dir = scratch("settings-blank");
  const fs::path path = dir / "settings.toml";
  for (const std::string_view blank : {"", " \r\n\t\n"}) {
    write(path, std::string(blank));
    const auto settings = load_settings(path);
    REQUIRE(settings);
    CHECK(*settings == Settings{});
    REQUIRE(save_settings(path, full()));
    CHECK(load_settings(path) == full());
  }
}

TEST_CASE("Settings: the RTX HDR SDKs of an old settings.toml are forgotten", "[settings]") {
  auto settings = parse_settings(
      "version = 1\n[engines]\nchosen = [\"vulkan\", \"tensorrt\", \"maxine_vfx\"]\n"
      "installed = [\"vulkan\", \"tensorrt\", \"rtx_video_sdk\", \"maxine_vfx\"]\n"
      "preferred = { upscale = \"tensorrt\", interpolate = \"tensorrt\", truehdr = \"maxine_vfx\" }\n");
  REQUIRE(settings);
  CHECK(settings->chosen_engines == std::vector{EngineId::Vulkan, EngineId::Cuda});
  CHECK(settings->installed_engines == std::vector{EngineId::Vulkan, EngineId::Cuda});
  auto text = format_settings(*settings, "version = 1\n[engines.preferred]\ntruehdr = \"maxine_vfx\"\n");
  REQUIRE(text);
  CHECK(text->find("truehdr") == std::string::npos);
}

TEST_CASE("Settings: MIGraphX, OpenVINO and DirectML of an old settings.toml are forgotten quietly",
          "[settings]") {
  std::vector<std::string> skipped;
  auto settings = parse_settings(
      "version = 1\n[engines]\nchosen = [\"vulkan\", \"openvino\", \"migraphx\"]\n"
      "installed = [\"vulkan\", \"tensorrt\", \"openvino\", \"directml\"]\n"
      "preferred = { upscale = \"openvino\", interpolate = \"tensorrt\" }\n",
      &skipped);
  REQUIRE(settings);
  CHECK(settings->chosen_engines == std::vector{EngineId::Vulkan});
  CHECK(settings->installed_engines == std::vector{EngineId::Vulkan, EngineId::Cuda});
  CHECK_FALSE(settings->preferred[static_cast<std::size_t>(Usage::Upscale)].has_value());
  CHECK(settings->preferred[static_cast<std::size_t>(Usage::Interpolate)] == EngineId::Cuda);
  CHECK(skipped.empty());
}

TEST_CASE("Settings: writing then reading back returns the same values", "[settings]") {
  auto text = format_settings(full());
  REQUIRE(text);
  auto settings = parse_settings(*text);
  REQUIRE(settings);
  CHECK(*settings == full());

  Settings none = full();
  none.preferred = {};
  auto none_text = format_settings(none);
  REQUIRE(none_text);
  auto reread = parse_settings(*none_text);
  REQUIRE(reread);
  CHECK(*reread == none);
}

TEST_CASE("Settings: the old engines migrate to the Vulkan and CUDA pair", "[settings]") {
  const std::string old =
      "version = 1\n[engines]\nchosen = [\"hip\", \"cuda\", \"tensorrt\", \"zml\"]\n"
      "installed = [\"coreml\", \"cuda\", \"hip\", \"slang\", \"triton\"]\n"
      "preferred = { upscale = \"cuda\", interpolate = \"hip\" }\n";
  std::vector<std::string> skipped;
  const auto settings = parse_settings(old, &skipped);
  REQUIRE(settings);
  CHECK(skipped.empty());
  CHECK(settings->chosen_engines == std::vector{EngineId::Vulkan, EngineId::Cuda});
  CHECK(settings->installed_engines == std::vector{EngineId::Vulkan, EngineId::Cuda});
  CHECK(settings->preferred[static_cast<std::size_t>(Usage::Upscale)] == EngineId::Cuda);
  CHECK_FALSE(settings->preferred[static_cast<std::size_t>(Usage::Interpolate)]);
  const auto text = format_settings(*settings, old);
  REQUIRE(text);
  CHECK(text->find("\"tensorrt\"") == std::string::npos);
  CHECK(text->find("\"hip\"") == std::string::npos);
  CHECK(text->find("\"coreml\"") == std::string::npos);
  CHECK(text->find("\"zml\"") == std::string::npos);
  const auto reread = parse_settings(*text);
  REQUIRE(reread);
  CHECK(*reread == *settings);
}

TEST_CASE("Settings: Metal is preserved as an active engine alongside Vulkan", "[settings]") {
  const std::string with_metal =
      "version = 1\n[engines]\nchosen = [\"vulkan\", \"metal\"]\n"
      "installed = [\"vulkan\", \"metal\"]\n"
      "preferred = { upscale = \"metal\" }\n";
  std::vector<std::string> skipped;
  const auto settings = parse_settings(with_metal, &skipped);
  REQUIRE(settings);
  CHECK(skipped.empty());
  CHECK(settings->chosen_engines == std::vector{EngineId::Vulkan, EngineId::Metal});
  CHECK(settings->installed_engines == std::vector{EngineId::Vulkan, EngineId::Metal});
  CHECK(settings->preferred[static_cast<std::size_t>(Usage::Upscale)] == EngineId::Metal);
}

TEST_CASE("Settings: a wrong value is set aside alone, the file holds (P2.21)", "[settings]") {
  for (const char* text :
       {"first_run_done = \"yes\"", "[engines]\nchosen = [\"unknown\"]", "[engines]\ninstalled = \"vulkan\"",
        "[engines]\npreferred = { upscale = \"tensorrt\" }", "playback = 3"}) {
    INFO(text);
    CHECK(skipped_of(text).size() == 1);
  }
  // Vulkan, shipped with the player, comes back by itself in a list that forgets it.
  auto without_vulkan = parse_settings("version = 1\n[engines]\nchosen = [\"tensorrt\"]\n");
  REQUIRE(without_vulkan);
  CHECK(without_vulkan->chosen_engines == std::vector{EngineId::Vulkan, EngineId::Cuda});

  auto missing = parse_settings("first_run_done = true\n");
  REQUIRE_FALSE(missing);
  CHECK(missing.error().code == RefusalCode::FieldMissing);
  auto older = parse_settings("version = 0\n");
  REQUIRE_FALSE(older);
  CHECK(older.error().code == RefusalCode::FormatVersion);
  auto broken = parse_settings("version = \n");
  REQUIRE_FALSE(broken);
  CHECK(broken.error().code == RefusalCode::ProfileUnreadable);

  Settings settings = full();
  settings.installed_engines.push_back(EngineId::Vulkan);
  CHECK(invalid(settings) == RefusalCode::FieldOutOfRange);
  settings = full();
  settings.installed_engines = {EngineId::Vulkan};
  settings.preferred[static_cast<std::size_t>(Usage::Upscale)] = EngineId::Cuda;
  CHECK(invalid(settings) == RefusalCode::FieldOutOfRange);
}

TEST_CASE("Settings: the write is atomic and keeps the unknown keys", "[settings]") {
  const fs::path dir = scratch("settings-save");
  const fs::path path = dir / "settings.toml";
  write(path, "version = 1\nfuture_option = 42\n[ui]\ntheme = \"sombre\"\n[playback]\nspeed = 1.25\n");

  REQUIRE(save_settings(path, full()));
  const std::string text = read(path);
  CHECK(text.find("future_option = 42") != std::string::npos);
  CHECK(text.find("theme = \"sombre\"") != std::string::npos);
  CHECK(text.find("speed = 1.25") != std::string::npos);
  auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(*reread == full());

  // Nothing but settings.toml in the directory: the temporary file was renamed.
  CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == 1);
}

TEST_CASE("Settings: a refusal leaves the file in place", "[settings]") {
  const fs::path dir = scratch("settings-refused");
  const fs::path path = dir / "settings.toml";
  write(path, "version = 1\nfirst_run_done = true\n");

  Settings wrong = full();
  wrong.installed_engines.push_back(EngineId::Vulkan);  // a duplicate
  auto refused = save_settings(path, wrong);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FieldOutOfRange);
  CHECK(read(path) == "version = 1\nfirst_run_done = true\n");

  // Read but not understood: ProfileUnreadable, which the player sets aside (player.cpp, set_aside); a file
  // that cannot be read (FileUnreadable, below) stays in place.
  write(path, "version = [\n");
  auto load = load_settings(path);
  REQUIRE_FALSE(load);
  CHECK(load.error().code == RefusalCode::ProfileUnreadable);

  // A directory instead of the file: refused, never read as an empty file nor replaced by the defaults.
  const fs::path folder = dir / "folder.toml";
  fs::create_directories(folder);
  auto from_folder = load_settings(folder);
  REQUIRE_FALSE(from_folder);
  CHECK(from_folder.error().code == RefusalCode::FileUnreadable);
  CHECK_FALSE(save_settings(folder, full()));
  CHECK(fs::is_directory(folder));
}

TEST_CASE("Settings: the data folder is created at the first write", "[settings]") {
  const fs::path dir = scratch("settings-mkdir");
  const fs::path path = dir / "sub" / "folder" / "settings.toml";
  REQUIRE(save_settings(path, Settings{}));
  auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(*reread == Settings{});
}

TEST_CASE("Settings: wizard and sign-up make the round trip", "[settings]") {
  Settings settings;
  settings.first_run_done = true;
  settings.first_run_step = 5;
  settings.open_with_registered = true;
  const auto text = format_settings(settings);
  REQUIRE(text);
  const auto read = parse_settings(*text);
  REQUIRE(read);
  CHECK(*read == settings);
}

TEST_CASE("Settings: a more recent version is read, without being downgraded (A22-07)", "[settings]") {
  std::vector<std::string> skipped;
  auto newer =
      parse_settings("version = 7\nfirst_run_done = true\n[engines]\nchosen = [\"tensorrt\"]\n", &skipped);
  REQUIRE(newer);
  CHECK(newer->first_run_done);
  CHECK(newer->chosen_engines == std::vector{EngineId::Vulkan, EngineId::Cuda});
  REQUIRE(skipped.size() == 1);
  CHECK(skipped[0].find("version = 7") != std::string::npos);

  // Rewritten by this player: the version and the unknown keys remain.
  auto text = format_settings(*newer, "version = 7\nfuture_option = 42\n");
  REQUIRE(text);
  CHECK(text->find("version = 7") != std::string::npos);
  CHECK(text->find("future_option = 42") != std::string::npos);
  auto fresh = format_settings(*newer, "");
  REQUIRE(fresh);
  CHECK(fresh->find("version = 1") != std::string::npos);
}

TEST_CASE("Settings: an old settings.toml with languages and delay reads back (A22-08)", "[settings]") {
  const std::string old =
      "version = 1\nfirst_run_done = true\n[languages]\naudio = [\"ja\", \"en\"]\nsubtitles = [\"fr\"]\n"
      "[playback]\nresume_position = false\naudio_delay_ms = -120\n";
  std::vector<std::string> skipped;
  auto settings = parse_settings(old, &skipped);
  REQUIRE(settings);
  CHECK(settings->first_run_done);
  CHECK_FALSE(settings->resume_position);
  CHECK(skipped.empty());
  // The rewrite keeps the keys this player no longer knows.
  auto text = format_settings(*settings, old);
  REQUIRE(text);
  CHECK(text->find("audio_delay_ms = -120") != std::string::npos);
  CHECK(text->find("subtitles") != std::string::npos);
}

TEST_CASE("Settings: an engine from a more recent version stays on rewrite (B22-07)", "[settings]") {
  const std::string newer =
      "version = 2\n[engines]\nchosen = [\"vulkan\", \"future\"]\ninstalled = [\"vulkan\", \"future\"]\n"
      "[engines.preferred]\nupscale = \"future\"\ninterpolate = \"vulkan\"\n";
  std::vector<std::string> skipped;
  auto settings = parse_settings(newer, &skipped);
  REQUIRE(settings);
  CHECK_FALSE(skipped.empty());  // the unknown engine is dropped on reading
  CHECK_FALSE(settings->preferred[0]);
  auto text = format_settings(*settings, newer);
  REQUIRE(text);
  CHECK(text->find("future") != std::string::npos);
  // The unknown preference remains; the known one is rewritten as before.
  CHECK(text->find("upscale = \"future\"") != std::string::npos);
  CHECK(text->find("interpolate = \"vulkan\"") != std::string::npos);
  // "future" stays in both lists and in the preference: three times.
  std::size_t kept = 0;
  for (auto at = text->find("future"); at != std::string::npos; at = text->find("future", at + 1)) ++kept;
  CHECK(kept == 3);
  // A preference that the user removes (known engine) is erased.
  Settings cleared = *settings;
  cleared.preferred[1].reset();
  auto without = format_settings(cleared, *text);
  REQUIRE(without);
  CHECK(without->find("interpolate") == std::string::npos);
  CHECK(without->find("future") != std::string::npos);
}

TEST_CASE("Settings: a file made invalid during the session is kept aside, the write holds (F57-08)",
          "[settings]") {
  const fs::path dir = scratch("settings-invalid-write");
  const fs::path path = dir / "settings.toml";
  write(path, "version = [\n");
  // Before: every write was refused until the next launch, and the engine chosen was forgotten.
  REQUIRE(save_settings(path, full()));
  CHECK(read(fs::path(path).concat(".invalid")) == "version = [\n");
  const auto back = load_settings(path);
  REQUIRE(back);
  CHECK(*back == full());
}
