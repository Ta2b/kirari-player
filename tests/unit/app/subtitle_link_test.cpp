// Subtitles given by a web address (app/play/session/subtitle_link.h) and their arrival during playback
// (app/play/player/subtitle_add.h), without a network.
#include "app/play/session/subtitle_link.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/player/subtitle_add.h"
#include "app/play/ui/visible_error.h"
#include "core/utf8_path.h"
#include "subs/subtitle_track.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

constexpr std::string_view kSrt = "1\r\n00:00:01,000 --> 00:00:02,000\r\nHello\r\n";

// A server that answers this body.
LinkFetch serves(std::string_view body) {
  return [body](std::string_view, const std::filesystem::path& file,
                const std::stop_token&) -> std::expected<void, Refusal> {
    std::ofstream(file, std::ios::binary) << body;
    return {};
  };
}

std::string name_of(const std::expected<std::filesystem::path, Refusal>& file) {
  return file ? core::to_utf8(file->filename()) : "refused: " + file.error().key;
}

std::optional<SubtitleAdd::File> answer_of(SubtitleAdd& add) {
  const auto until = std::chrono::steady_clock::now() + 10s;
  while (std::chrono::steady_clock::now() < until) {
    if (auto file = add.take()) return file;
    std::this_thread::sleep_for(1ms);
  }
  return std::nullopt;
}

}  // namespace

TEST_CASE("A pasted text gives an https address, or nothing", "[app][subtitle_link]") {
  CHECK(subtitle_link("  https://a.org/e1.srt\n") == "https://a.org/e1.srt");
  CHECK(subtitle_link("HTTPS://a.org/e1.srt") == "https://a.org/e1.srt");
  CHECK(subtitle_link("https://a.org/é 1.srt") == "https://a.org/%C3%A9%201.srt");
  CHECK(subtitle_link("https://a.org/%C3%A9.srt?x=[1]") == "https://a.org/%C3%A9.srt?x=[1]");
  for (const std::string_view refused : {"", "https://", "http://a.org/e1.srt", "file:///etc/passwd",
                                         "-o /tmp/x", "e1.srt", "https://a.org/e1.srt\nhttps://a.org/e2.srt"})
    CHECK_FALSE(subtitle_link(refused));
}

TEST_CASE("The name of a linked file is decoded and stays in its folder", "[app][subtitle_link]") {
  CHECK(linked_file_name("https://a.org/x/Show%20-%2001.fr.ass?key=a/b#c") == "Show - 01.fr.ass");
  CHECK(linked_file_name("https://a.org/%E7%AC%AC1%E8%A9%B1.srt") == "第1話.srt");
  CHECK(linked_file_name("https://a.org/..%2F..%2Fplay.toml") == "_.._play.toml");
  CHECK(linked_file_name("https://a.org/%2e%2e") == "subtitles");
  CHECK(linked_file_name("https://a.org/%FF.srt") == "subtitles");  // not UTF-8
  CHECK(linked_file_name("https://a.org/100%.srt") == "100%.srt");
  CHECK(linked_file_name("https://a.org/") == "subtitles");
  CHECK(linked_file_name("https://a.org") == "subtitles");
}

TEST_CASE("What a server sends says its format", "[app][subtitle_link]") {
  CHECK(script_format(kSrt) == ".srt");
  CHECK(script_format("\xEF\xBB\xBFWEBVTT\n\n00:01.000 --> 00:02.000\nHi") == ".vtt");
  CHECK(script_format("; a comment\n[Script Info]\nTitle: x") == ".ass");
  CHECK(script_format(std::string_view("\xFF\xFE[\0S\0c\0r\0i\0p\0t\0 \0I\0n\0f\0o\0]\0", 28)) == ".ass");
  CHECK(script_format("<!DOCTYPE html><!-- 00:01 --> 00:02 -->").empty());
  CHECK(script_format("PK\x03\x04").empty());
  CHECK(script_format("").empty());
}

TEST_CASE("Linked subtitles keep their name and take the extension of their content",
          "[app][subtitle_link]") {
  const test::ScratchDir dir("subtitle-link");
  const std::stop_token stop;
  const auto file = download_subtitles("https://a.org/Show%2001.fr.srt", dir.path(), serves(kSrt), stop);
  CHECK(name_of(file) == "Show 01.fr.srt");
  CHECK(std::filesystem::file_size(*file) == kSrt.size());
  CHECK(name_of(download_subtitles("https://a.org/download?id=7", dir.path(), serves(kSrt), stop)) ==
        "download.srt");
  CHECK(name_of(download_subtitles("https://a.org/a.srt", dir.path(), serves("[Script Info]\n"), stop)) ==
        "a.ass");
  // Two addresses with the same name are two files; the same one again takes its place.
  const auto other = download_subtitles("https://b.org/Show%2001.fr.srt", dir.path(), serves(kSrt), stop);
  REQUIRE(other);
  CHECK(*other != *file);
  CHECK(download_subtitles("https://b.org/Show%2001.fr.srt", dir.path(), serves(kSrt), stop) == *other);
  // A long name is cut between two characters, its extension kept.
  std::string kanji = "https://a.org/";
  for (int i = 0; i < 100; ++i) kanji += "%E8%A9%B1";
  const auto cut = download_subtitles(kanji + ".srt", dir.path(), serves(kSrt), stop);
  REQUIRE(cut);
  CHECK(core::to_utf8(cut->filename()).size() == 124);
}

TEST_CASE("A link that gives no subtitles says why and leaves no file", "[app][subtitle_link]") {
  const test::ScratchDir dir("subtitle-link");
  const std::stop_token stop;
  CHECK(name_of(download_subtitles("https://a.org/a.srt", dir.path(), serves("<html>"), stop)) ==
        "refused: " + std::string(kLinkNotSubtitlesKey));
  const LinkFetch missing = [](std::string_view, const std::filesystem::path&, const std::stop_token&) {
    return std::expected<void, Refusal>(refuse(RefusalCode::TrackUnavailable, "404"));
  };
  CHECK(name_of(download_subtitles("https://a.org/a.srt", dir.path(), missing, stop)) ==
        "refused: " + std::string(kLinkUnreachableKey));
  for (const auto& entry : std::filesystem::recursive_directory_iterator(dir.path()))
    CHECK(entry.is_directory());
}

TEST_CASE("Subtitles downloaded weeks ago are removed", "[app][subtitle_link]") {
  const test::ScratchDir dir("subtitle-link");
  const std::stop_token stop;
  const auto old = download_subtitles("https://a.org/old.srt", dir.path(), serves(kSrt), stop);
  const auto recent = download_subtitles("https://a.org/recent.srt", dir.path(), serves(kSrt), stop);
  REQUIRE(old);
  REQUIRE(recent);
  std::filesystem::last_write_time(old->parent_path(),
                                   std::filesystem::file_time_type::clock::now() - std::chrono::days(30));
  REQUIRE(download_subtitles("https://a.org/new.srt", dir.path(), serves(kSrt), stop));
  CHECK_FALSE(std::filesystem::exists(*old));
  CHECK(std::filesystem::exists(*recent));
}

TEST_CASE("The last link asked is the one that counts, and its answer is given once",
          "[app][subtitle_link]") {
  SubtitleAdd add([](const std::string& url, const std::filesystem::path& dir,
                     const std::stop_token& stop) -> SubtitleAdd::File {
    while (url == "slow" && !stop.stop_requested()) std::this_thread::sleep_for(1ms);
    return dir / url;
  });
  CHECK_FALSE(add.take());
  add.ask_link("slow", "d");
  CHECK_FALSE(add.take());
  add.ask_link("second.srt", "d");
  const auto file = answer_of(add);
  REQUIRE(file);
  REQUIRE(*file);
  CHECK(**file == std::filesystem::path("d") / "second.srt");
  CHECK_FALSE(add.take());
  add.ask_link("slow", "d");  // the video closes meanwhile: the download stops with it
}

}  // namespace kirari::app::play
