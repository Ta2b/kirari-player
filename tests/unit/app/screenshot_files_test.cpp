// Screenshots: the series folder, the instant in the name, the characters and names Windows refuses, long
// names, two screenshots of the same instant, and the PNG written.
#include "app/play/export/screenshot_files.h"

#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/utf8_path.h"
#include "media/png_writer.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Screenshot: a name safe everywhere, the instant readable", "[app][screenshot]") {
  CHECK(file_name_safe(R"(Re:Zero? "Kara" <1/2>)") == "Re_Zero_ _Kara_ _1_2_");
  CHECK(file_name_safe(" . ") == "Kirari");
  CHECK(screenshot_clock(723'250'000) == "12-03.250");
  CHECK(screenshot_clock(3'723'250'000) == "1-02-03.250");
}

// D41-09: a long Japanese name stays under NAME_MAX with the instant and "(2)"; the names Windows opens as
// devices get a prefix.
TEST_CASE("Screenshot: long names bounded, Windows device names avoided", "[app][screenshot]") {
  std::string japanese;
  while (japanese.size() < 300) japanese += "\xe8\x91\xac";  // 葬, three bytes
  const std::string safe = file_name_safe(japanese);
  CHECK(safe.size() <= kNameStemBytes);
  CHECK(safe.size() % 3 == 0);  // cut between two characters
  CHECK(file_name_safe("CON") == "_CON");
  CHECK(file_name_safe("aux.mkv") == "_aux.mkv");
  CHECK(file_name_safe("Nul") == "_Nul");
  CHECK(file_name_safe("COM3") == "_COM3");
  CHECK(file_name_safe("COM0") == "COM0");
  CHECK(file_name_safe("Console") == "Console");
  const std::filesystem::path long_video = core::path_from_utf8("/anime/" + japanese + ".mkv");
  const std::filesystem::path file = screenshot_path("/pictures", long_video, 3'723'250'000);
  CHECK(core::to_utf8(file.filename()).size() + 4 <= 255);  // room left for " (2)"
}

TEST_CASE("Screenshot: the whole path stays within what the system opens", "[app][screenshot]") {
  constexpr std::size_t kWindows = 259;
  const std::filesystem::path pictures = "C:/Users/Jean/OneDrive/Images/Kirari";
  const auto shot = [&](const std::string& title, const std::string& extra = "") {
    return screenshot_path(pictures,
                           core::path_from_utf8("/anime/[Group] " + title + " - 07" + extra + ".mkv"),
                           723'250'000, kWindows);
  };
  // A path that fits keeps its whole folder and name.
  const std::string usual(60, 't');
  CHECK(shot(usual).parent_path().filename() == usual);
  CHECK(shot(usual).filename() == "[Group] " + usual + " - 07 12-03.250.png");
  // A longer title: the folder gives way first, the name still says the episode.
  const std::string title(100, 't');
  const std::filesystem::path file = shot(title);
  CHECK(file.native().size() + 6 <= kWindows);  // room left for " (999)"
  CHECK(file.filename() == "[Group] " + title + " - 07 12-03.250.png");
  CHECK(title.starts_with(file.parent_path().filename().string()));
  CHECK(shot(title, "v2").parent_path() == file.parent_path());  // one folder per series
  // Both too long: the name is cut too, its instant stays.
  const std::filesystem::path deep = screenshot_path(
      pictures / std::string(60, 'd'), core::path_from_utf8("/anime/" + std::string(200, 't') + " - 07.mkv"),
      723'250'000, kWindows);
  CHECK(deep.native().size() + 6 <= kWindows);
  CHECK(deep.filename().string().ends_with("t 12-03.250.png"));
  // Without that limit, nothing changes.
  CHECK(screenshot_path("/pictures", core::path_from_utf8("/anime/" + title + " - 07.mkv"), 0,
                        std::numeric_limits<std::size_t>::max())
            .parent_path()
            .filename() == title);
}

TEST_CASE("Screenshot: a name already taken is not handed out again", "[app][screenshot]") {
  const std::filesystem::path first =
      screenshot_path("/pictures", "/anime/Frieren/Frieren - 01.mkv", 1'000'000);
  const auto taken = [&](const std::filesystem::path& path) { return path == first; };
  const std::filesystem::path second = free_screenshot_path(first, taken);
  CHECK(second != first);
  CHECK(second.filename() == "Frieren - 01 00-01.000 (2).png");
}

// A thousand screenshots of the same instant: the next one has no name left instead of replacing "(999)".
TEST_CASE("Screenshot: past the last free name, none is handed out", "[app][screenshot]") {
  const std::filesystem::path wanted =
      screenshot_path("/pictures", "/anime/Frieren/Frieren - 01.mkv", 1'000'000);
  const auto all_taken = [](const std::filesystem::path&) { return true; };
  CHECK(free_screenshot_path(wanted, all_taken).empty());
  const auto last_free = [](const std::filesystem::path& path) {
    return path.filename() != "Frieren - 01 00-01.000 (999).png";
  };
  CHECK(free_screenshot_path(wanted, last_free).filename() == "Frieren - 01 00-01.000 (999).png");
}

TEST_CASE("Screenshot: filed by series, without overwriting a screenshot of the same instant",
          "[app][screenshot]") {
  const std::filesystem::path pictures = kirari::test::scratch_root() / "kirari-screenshot-test";
  const std::filesystem::path folder = pictures / "Kirari";  // the default screenshots folder
  std::filesystem::remove_all(pictures);
  const std::filesystem::path video = "/anime/Frieren/[SubsPlease] Sousou no Frieren - 01 (1080p).mkv";
  const std::filesystem::path first = screenshot_path(folder, video, 723'250'000);
  CHECK(first == pictures / "Kirari" / "Sousou no Frieren" /
                     "[SubsPlease] Sousou no Frieren - 01 (1080p) 12-03.250.png");
  CHECK(free_screenshot_path(first) == first);
  const std::vector<std::uint8_t> pixels(4 * 3 * 2, 200);
  REQUIRE(media::write_png(first, 3, 2, pixels));
  {
    // The stream closes before remove_all: Windows refuses to delete an open file.
    std::ifstream written(first, std::ios::binary);
    std::string signature(8, '\0');
    written.read(signature.data(), 8);
    CHECK(signature == "\x89PNG\r\n\x1a\n");
    // The screenshot is in sRGB: the file says so (sRGB chunk), otherwise a colour-managed viewer guesses.
    const std::string rest{std::istreambuf_iterator<char>(written), std::istreambuf_iterator<char>()};
    CHECK(rest.contains("sRGB"));
  }
  CHECK(free_screenshot_path(first).filename() ==
        "[SubsPlease] Sousou no Frieren - 01 (1080p) 12-03.250 (2).png");
  CHECK(screenshot_path(folder, "/videos/notes.mkv", 0).parent_path() == pictures / "Kirari" / "videos");
  CHECK_FALSE(media::write_png(first, 3, 3, pixels));
  std::filesystem::remove_all(pictures);
}

}  // namespace
}  // namespace kirari::app::play
