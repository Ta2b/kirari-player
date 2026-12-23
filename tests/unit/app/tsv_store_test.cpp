// The session's tab-separated files (tsv_store.h): lines, fields, numbers, paths, reading a missing or
// unreadable file, the bound on entries; and a memory passed through a Windows editor.
#include "app/play/session/tsv_store.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/session/list_accounts.h"
#include "app/play/session/resume.h"
#include "app/play/session/series_folders.h"
#include "app/play/session/theme_cache.h"
#include "app/play/ui/build_history.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

using namespace kirari::app::play;
using kirari::core::to_utf8;

namespace {

struct Dir {
  std::filesystem::path path;
  explicit Dir(const char* name) : path(kirari::test::scratch_root() / name) {
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }
  Dir(const Dir&) = delete;
  Dir& operator=(const Dir&) = delete;
  ~Dir() { std::filesystem::remove_all(path); }
};

}  // namespace

TEST_CASE("Tab-separated files: lines without their ending, fields, free text and numbers", "[app][tsv]") {
  using V = std::vector<std::string_view>;
  CHECK(tsv::lines("a\nb\r\n\nc") == V{"a", "b", "", "c"});
  CHECK(tsv::lines("a\n") == V{"a"});
  CHECK(tsv::lines("").empty());

  CHECK(tsv::fields("1\t2\t/x y") == V{"1", "2", "/x y"});
  CHECK(tsv::fields("alone") == V{"alone"});
  CHECK(tsv::fields("\t") == V{"", ""});

  CHECK(tsv::one_line("Kusuriya\tno\nHitorigoto\r") == "Kusuriya no Hitorigoto ");

  std::int64_t value = 0;
  CHECK(tsv::number("-42", value));
  CHECK(value == -42);
  CHECK_FALSE(tsv::number("42x", value));
  CHECK_FALSE(tsv::number(" 42", value));
  CHECK_FALSE(tsv::number("", value));
  int small = 0;
  CHECK_FALSE(tsv::number("99999999999", small));
}

TEST_CASE("Tab-separated files: a path fits in a field, absolute and without . or ..", "[app][tsv]") {
  const Dir dir("kirari-tsv-path");
  const auto field = tsv::path_field(dir.path / "a" / ".." / "." / "b.mkv");
  REQUIRE(field);
  CHECK(*field == to_utf8(std::filesystem::weakly_canonical(dir.path / "b.mkv")));
#ifndef _WIN32
  CHECK_FALSE(tsv::path_field(dir.path / "a\tname.mkv"));
  CHECK_FALSE(tsv::path_field(dir.path / "a\nname.mkv"));
#endif
}

TEST_CASE("Tab-separated files: missing means empty; unreadable means refused", "[app][tsv]") {
  const Dir dir("kirari-tsv-read");
  const std::filesystem::path store = dir.path / "store.tsv";
  for (const auto why : {tsv::ReadFor::Lookup, tsv::ReadFor::Rewrite}) {
    const auto absent = tsv::read_text(store, why);
    REQUIRE(absent);
    CHECK(absent->empty());
  }

  // A folder in place of the file: unreadable, whether searched or rewritten.
  std::filesystem::create_directories(store);
  CHECK_FALSE(tsv::read_text(store, tsv::ReadFor::Lookup));
  CHECK_FALSE(tsv::read_text(store, tsv::ReadFor::Rewrite));
  std::filesystem::remove(store);

  std::ofstream(store, std::ios::binary) << "1\tone\n\nnot\ta\tnumber\n2\ttwo\r\n3\n";
  const auto parse = [](std::string_view line) -> std::optional<std::pair<int, std::string>> {
    const auto fields = tsv::fields(line);
    int n = 0;
    if (fields.size() != 2 || !tsv::number(fields[0], n)) return std::nullopt;
    return std::pair{n, std::string(fields[1])};
  };
  const auto entries = tsv::read_entries(store, tsv::ReadFor::Lookup, parse);
  REQUIRE(entries);
  REQUIRE(entries->size() == 2);
  CHECK((*entries)[0] == std::pair{1, std::string("one")});
  CHECK((*entries)[1] == std::pair{2, std::string("two")});
}

TEST_CASE("Tab-separated files: the most recent entries are kept", "[app][tsv]") {
  std::vector<int> entries{1, 2, 3, 4, 5};
  tsv::keep_last(entries, 3);
  CHECK(entries == std::vector<int>{3, 4, 5});
  tsv::keep_last(entries, 10);
  CHECK(entries == std::vector<int>{3, 4, 5});
}

// A memory passed through an editor that writes "\r\n": each path ended with "\r" and no longer designated
// its video.
TEST_CASE("Tab-separated files: a memory with Windows line endings reads back", "[app][tsv]") {
  const Dir dir("kirari-tsv-crlf");
  const std::filesystem::path video = dir.path / "Épisode 01.mkv";
  std::ofstream(video) << std::string(16, 'x');
  const std::string path = *tsv::path_field(video);

  const std::filesystem::path resume = dir.path / "resume.tsv";
  std::ofstream(resume, std::ios::binary) << "420000000\t16\t1440000000\t" << path << "\r\n";
  CHECK(resume_position(resume, video) == 420'000'000);

  const std::filesystem::path themes = dir.path / "themes.tsv";
  std::ofstream(themes, std::ios::binary) << "16\t0\t90000000\t-1\t-1\t" << path << "\r\n";
  const auto found = cached_themes(themes, video);
  REQUIRE(found);
  REQUIRE(found->opening);
  CHECK(found->opening->end_us == 90'000'000);

  const std::filesystem::path folders = dir.path / "folders.tsv";
  std::ofstream(folders, std::ios::binary)
      << "1\t154587\t52991\t28\tSousou no Frieren\t" << *tsv::path_field(dir.path) << "\r\n";
  const auto series = folder_series(folders, dir.path, {.title = "Sousou no Frieren", .episode = 2});
  REQUIRE(series);
  CHECK(series->anilist_id == 154587);
  CHECK(series->title == "Sousou no Frieren");
}

// A later version appends fields: going back to this one keeps the line (D57-01).
TEST_CASE("Tab-separated files: a line with a field of a later version reads back", "[app][tsv]") {
  const Dir dir("kirari-tsv-future");
  const std::filesystem::path video = dir.path / "Episode 02.mkv";
  std::ofstream(video) << std::string(16, 'x');
  const std::string path = *tsv::path_field(video);

  const std::filesystem::path resume = dir.path / "resume.tsv";
  std::ofstream(resume, std::ios::binary) << "420000000\t16\t1440000000\t" << path << "\tlater\n";
  CHECK(resume_position(resume, video) == 420'000'000);

  const std::filesystem::path themes = dir.path / "themes.tsv";
  std::ofstream(themes, std::ios::binary) << "16\t0\t90000000\t-1\t-1\t" << path << "\tlater\n";
  const auto found = cached_themes(themes, video);
  REQUIRE(found);
  REQUIRE(found->opening);

  const std::filesystem::path folders = dir.path / "folders.tsv";
  std::ofstream(folders, std::ios::binary)
      << "1\t154587\t52991\t28\tSousou no Frieren\t" << *tsv::path_field(dir.path) << "\tlater\n";
  const auto series = folder_series(folders, dir.path, {.title = "Sousou no Frieren", .episode = 2});
  REQUIRE(series);
  CHECK(series->anilist_id == 154587);
}

// Going back to an earlier version, then forward again: what the later one wrote about the other videos,
// folders and accounts is still there.
TEST_CASE("Tab-separated files: rewriting keeps the fields of a later version", "[app][tsv]") {
  const Dir dir("kirari-tsv-rewrite");
  const std::filesystem::path video = dir.path / "Episode 03.mkv";
  std::ofstream(video) << std::string(16, 'x');
  const auto text = [](const std::filesystem::path& file) {
    return kirari::core::read_text_file(file).value();
  };

  const std::filesystem::path resume = dir.path / "resume.tsv";
  const std::string other_video = "420000000\t99\t1440000000\t/videos/Other 07.mkv\tlater\t\tlast\n";
  std::ofstream(resume, std::ios::binary) << other_video;
  REQUIRE(remember_position(resume, *video_identity(video), 600'000'000, 1'440'000'000));
  CHECK(text(resume) == other_video + "600000000\t16\t1440000000\t" + *tsv::path_field(video) + "\n");

  const std::filesystem::path themes = dir.path / "themes.tsv";
  const std::string other_themes = "99\t0\t90000000\t-1\t-1\t/videos/Other 07.mkv\tlater\n";
  std::ofstream(themes, std::ios::binary) << other_themes;
  REQUIRE(remember_themes(themes, video, {}, true));
  CHECK(text(themes).starts_with(other_themes));

  const std::filesystem::path folders = dir.path / "folders.tsv";
  const std::string other_folder =
      "1\t154587\t52991\t28\tFrieren\t/videos/Frieren\tFrieren\t1\t12\t2023\tlater\n";
  // Written before the last fields: they are filled in, nothing is added after them.
  const std::string old_folder = "0\t1\t-1\t12\tOld\t/videos/Old\n";
  std::ofstream(folders, std::ios::binary) << other_folder << old_folder;
  REQUIRE(remember_folder_series(folders, dir.path, {.anilist_id = 5, .episodes = 13, .title = "New"}));
  CHECK(text(folders).starts_with(other_folder + "0\t1\t-1\t12\tOld\t/videos/Old\t\t0\t-1\t0\n"));

  const std::filesystem::path accounts = dir.path / "accounts.tsv";
  std::ofstream(accounts, std::ios::binary) << "anilist\tabc\t\t10\tMe\tlater\n"
                                            << "kitsu\tdef\tghi\t20\tMe\n"
                                            << "myanimelist\tjkl\tmno\t30\tMe\n";
  const auto left = update_list_accounts(accounts, [](ListAccounts& all) { all.mal.reset(); });
  REQUIRE(left);
  CHECK(text(accounts) == "anilist\tabc\t\t10\tMe\tlater\nkitsu\tdef\tghi\t20\tMe\n");
  CHECK(read_list_accounts(accounts) == *left);

  const std::filesystem::path builds = dir.path / "build-times.tsv";
  const std::string other_build = "rife.onnx\t1920\t1080\tvulkan\t90.0\tlater\t\tlast\n";
  std::ofstream(builds, std::ios::binary) << other_build;
  record_build(dir.path, {.model = "span.onnx", .width = 1280, .height = 720, .backend = "vulkan"}, 60.0);
  CHECK(text(builds).ends_with(other_build + "span.onnx\t1280\t720\tvulkan\t60.0\n"));
}

TEST_CASE("Tab-separated files: the fields after the known ones", "[app][tsv]") {
  CHECK(tsv::later_fields("a\tb\tc\td", 2) == "\tc\td");
  CHECK(tsv::later_fields("a\tb\t", 2) == "\t");
  CHECK(tsv::later_fields("a\tb", 2).empty());
  CHECK(tsv::later_fields("a", 2).empty());
}
