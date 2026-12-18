// Screenshots: the series folder, the instant in the name, the characters Windows refuses, and the PNG
// written.
#include "app/play/export/screenshot_files.h"

#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "media/png_writer.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Screenshot: a name safe everywhere, the instant readable", "[app][screenshot]") {
  CHECK(file_name_safe(R"(Re:Zero? "Kara" <1/2>)") == "Re_Zero_ _Kara_ _1_2_");
  CHECK(file_name_safe(" . ") == "Kirari");
  CHECK(screenshot_clock(723'250'000) == "12-03.250");
  CHECK(screenshot_clock(3'723'250'000) == "1-02-03.250");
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
  CHECK(screenshot_path(folder, video, 723'250'000).filename() ==
        "[SubsPlease] Sousou no Frieren - 01 (1080p) 12-03.250 (2).png");
  CHECK(screenshot_path(folder, "/videos/notes.mkv", 0).parent_path() == pictures / "Kirari" / "videos");
  CHECK_FALSE(media::write_png(first, 3, 3, pixels));
  std::filesystem::remove_all(pictures);
}

}  // namespace
}  // namespace kirari::app::play
