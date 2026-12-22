#include "media/ffmpeg_log.h"

#include <chrono>

#include <catch2/catch_test_macros.hpp>

#include "core/error_folder.h"

using kirari::media::journal_line;

TEST_CASE("FFmpeg's log: image subtitles, never decoded, are not an error", "[media][log]") {
  CHECK_FALSE(journal_line("[matroska,webm @ 0x55d0c8a3f2c0] Codec (pgssub) not on whitelist 'h264,hevc'\n"));
  CHECK_FALSE(journal_line("[pgssub @ 0x55d0c8a3f2c0] Codec (pgssub) not on whitelist 'h264,hevc'\n"));
  CHECK_FALSE(journal_line("[dvdsub @ 0x55d0c8a3f2c0] Codec (dvdsub) not on whitelist 'h264,hevc'\n"));
  // Another codec the player does not open says why a track has no picture or no sound.
  CHECK(journal_line("[rv40 @ 0x55d0c8a3f2c0] Codec (rv40) not on whitelist 'h264,hevc'\n"));
}

TEST_CASE("FFmpeg's log: a line repeated by several decoding threads is one line", "[media][log]") {
  CHECK(journal_line("[hevc @ 0x7f8c6c011c80] Could not find ref with POC 12\r\n") ==
        "[hevc] Could not find ref with POC 12");
  // Windows writes the address without 0x; two contexts, the parent first.
  CHECK(journal_line("[mov,mp4 @ 000001C6011C80AF] [h264 @ 000001C6011C8AAF] error\n") ==
        "[mov,mp4] [h264] error");
  CHECK(journal_line("track @ 12] of a list\n") == "track @ 12] of a list");
  CHECK_FALSE(journal_line("\n"));

  kirari::ErrorFolder folder;
  const auto now = std::chrono::steady_clock::now();
  CHECK(folder.push(*journal_line("[hevc @ 0x7f8c6c011c80] damaged NAL\n"), now).size() == 1);
  CHECK(folder.push(*journal_line("[hevc @ 0x7f8c6c0e2a40] damaged NAL\n"), now).empty());
}
