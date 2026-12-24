// The questions to web services without a network (web_query.h): what goes on curl's command line, which the
// system's curl.exe reads back in the ANSI code page under Windows, and the private configuration files.
#include "app/play/system/web_query.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/engines/engine_tools.h"
#include "app/play/session/anilist.h"
#include "app/play/system/json_scan.h"
#include "app/play/system/private_file.h"
#include "app/play/system/updater.h"

using namespace kirari::app::play;

namespace {

bool ascii_only(const std::vector<std::string>& args) {
  return std::ranges::all_of(args, [](const std::string& arg) {
    return std::ranges::all_of(arg, [](char c) { return static_cast<unsigned char>(c) < 0x80; });
  });
}

std::filesystem::path scratch_dir(std::string_view name) {
  const auto dir =
      kirari::test::scratch_root() /
      std::format("kirari-{}-{}", name, std::chrono::steady_clock::now().time_since_epoch().count());
  std::filesystem::create_directories(dir);
  return dir;
}

}  // namespace

TEST_CASE("curl: only ASCII on the command line", "[app][web_query]") {
  // U+FF02 becomes '"' and U+00A5 '\' through Windows' best-fit mapping (cp1252, cp932).
  const std::string title = "Show\uFF02 x \u00A5 \u9032\u6483";
  const std::string body = anilist_candidates_request(title);
  const auto args = query_https_args("https://graphql.anilist.co", body, 10);
  REQUIRE(args);
  CHECK(ascii_only(*args));
  CHECK(body.find(R"("s":"Show\uff02 x \u00a5 \u9032\u6483")") != std::string::npos);
  CHECK(std::ranges::find(*args, std::string("--data-raw")) != args->end());
  // Anything else is refused before curl runs.
  CHECK_FALSE(query_https_args("https://graphql.anilist.co", R"({"s":")" + title + "\"}", 10));
  CHECK_FALSE(query_https_args("https://a.animethemes.moe/x\" -o y", std::nullopt, 10));
  CHECK_FALSE(query_https_args("https://api.aniskip.com/\xE9", std::nullopt, 10));
}

TEST_CASE("curl: a private question does not follow redirects", "[app][web_query]") {
  const std::vector<std::string> args =
      private_query_args("https://api.myanimelist.net/v2/users/@me", "c", 15);
  CHECK(std::ranges::find(args, std::string("-sS")) != args.end());
  CHECK(std::ranges::find(args, std::string("-fsSL")) == args.end());
  CHECK(std::ranges::find(args, std::string("-sSL")) == args.end());
  const auto config = std::ranges::find(args, std::string("-K"));
  REQUIRE(config != args.end());
  REQUIRE(config + 1 != args.end());
  CHECK(*(config + 1) == "c");
}

// The settings folder of an account whose name is outside the ANSI code page.
TEST_CASE("curl: the configuration of a private question is read from its folder", "[app][web_query]") {
  if (!system_tool("curl")) SKIP("curl not found");
  const auto dir = scratch_dir("config") / std::filesystem::path(u8"\u65E5\u672C");
  std::filesystem::create_directories(dir);
  // Nobody listens on this port: curl went as far as the connection, past the reading of its configuration
  // (which it leaves with the code 26).
  const auto got = query_https_private({.url = "https://127.0.0.1:1/", .bearer = "secret"}, dir, 5, {});
  REQUIRE_FALSE(got);
  CHECK(got.error().detail == curl_failure(7, 0).detail);
  CHECK(std::filesystem::is_empty(dir));
  std::filesystem::remove_all(dir.parent_path());
}

TEST_CASE("JSON: a request is printable ASCII, its title read back exactly", "[app][web_query]") {
  for (const std::string title :
       {"\u846C\u9001\u306E\u30D5\u30EA\u30FC\u30EC\u30F3", "Caf\u00E9 \U0001F3AC", "a\"b\\c\n\x7F"}) {
    const std::string quoted = json_quoted(title);
    CHECK(std::ranges::all_of(quoted, [](char c) { return c >= 0x20 && c <= 0x7E; }));
    CHECK(json_text(std::format(R"({{"s":{}}})", quoted), "s") == title);
  }
  CHECK(json_quoted("\U0001F3AC") == R"("\ud83c\udfac")");
  CHECK(json_quoted("a\xFF"
                    "b") == R"("a\ufffdb")");  // not UTF-8
}

TEST_CASE("Private files: a scratch file is the user's alone, and a stale one goes", "[app][web_query]") {
  const auto dir = scratch_dir("scratch");
  const auto file = dir / ".curl-0123.conf";
  REQUIRE(write_private_scratch(file, "header = \"x\"\n"));
#ifndef _WIN32
  const auto perms = std::filesystem::status(file).permissions();
  CHECK((perms & std::filesystem::perms::all) ==
        (std::filesystem::perms::owner_read | std::filesystem::perms::owner_write));
#endif
  CHECK_FALSE(write_private_scratch(file, "again"));  // never over an existing file
  const auto stale = dir / ".curl-old.conf";
  std::ofstream(stale) << "token";
  std::filesystem::last_write_time(stale,
                                   std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));
  const auto other = dir / "settings.toml";
  std::ofstream(other) << "x";
  std::filesystem::last_write_time(other,
                                   std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));
  forget_stale_scratch(dir, ".curl-", ".conf", std::chrono::minutes(10));
  CHECK_FALSE(std::filesystem::exists(stale));
  CHECK(std::filesystem::exists(file));   // a question in progress
  CHECK(std::filesystem::exists(other));  // not a scratch file
  std::filesystem::remove_all(dir);
}
