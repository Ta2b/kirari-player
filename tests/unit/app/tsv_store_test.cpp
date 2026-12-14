// Les fichiers à tabulations de la session (tsv_store.h) : lignes, champs, nombres, chemins, lecture d'un
// fichier absent ou illisible, borne des entrées ; et une mémoire repassée par un éditeur Windows.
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
#include "app/play/session/resume.h"
#include "app/play/session/series_folders.h"
#include "app/play/session/theme_cache.h"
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

TEST_CASE("Fichiers à tabulations : lignes sans leur fin, champs, texte libre et nombres", "[app][tsv]") {
  using V = std::vector<std::string_view>;
  CHECK(tsv::lines("a\nb\r\n\nc") == V{"a", "b", "", "c"});
  CHECK(tsv::lines("a\n") == V{"a"});
  CHECK(tsv::lines("").empty());

  CHECK(tsv::fields("1\t2\t/x y") == V{"1", "2", "/x y"});
  CHECK(tsv::fields("seul") == V{"seul"});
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

TEST_CASE("Fichiers à tabulations : un chemin tient sur un champ, absolu et sans . ni ..", "[app][tsv]") {
  const Dir dir("kirari-tsv-path");
  const auto field = tsv::path_field(dir.path / "a" / ".." / "." / "b.mkv");
  REQUIRE(field);
  CHECK(*field == to_utf8(std::filesystem::weakly_canonical(dir.path / "b.mkv")));
#ifndef _WIN32
  CHECK_FALSE(tsv::path_field(dir.path / "un\tnom.mkv"));
  CHECK_FALSE(tsv::path_field(dir.path / "un\nnom.mkv"));
#endif
}

TEST_CASE("Fichiers à tabulations : absent, c'est vide ; illisible, c'est refusé", "[app][tsv]") {
  const Dir dir("kirari-tsv-read");
  const std::filesystem::path store = dir.path / "store.tsv";
  for (const auto why : {tsv::ReadFor::Lookup, tsv::ReadFor::Rewrite}) {
    const auto absent = tsv::read_text(store, why);
    REQUIRE(absent);
    CHECK(absent->empty());
  }

  // Un dossier à la place du fichier : illisible, qu'on cherche ou qu'on réécrive.
  std::filesystem::create_directories(store);
  CHECK_FALSE(tsv::read_text(store, tsv::ReadFor::Lookup));
  CHECK_FALSE(tsv::read_text(store, tsv::ReadFor::Rewrite));
  std::filesystem::remove(store);

  std::ofstream(store, std::ios::binary) << "1\tun\n\npas\tun\tnombre\n2\tdeux\r\n3\n";
  const auto parse = [](std::string_view line) -> std::optional<std::pair<int, std::string>> {
    const auto fields = tsv::fields(line);
    int n = 0;
    if (fields.size() != 2 || !tsv::number(fields[0], n)) return std::nullopt;
    return std::pair{n, std::string(fields[1])};
  };
  const auto entries = tsv::read_entries(store, tsv::ReadFor::Lookup, parse);
  REQUIRE(entries);
  REQUIRE(entries->size() == 2);
  CHECK((*entries)[0] == std::pair{1, std::string("un")});
  CHECK((*entries)[1] == std::pair{2, std::string("deux")});
}

TEST_CASE("Fichiers à tabulations : les entrées les plus récentes sont gardées", "[app][tsv]") {
  std::vector<int> entries{1, 2, 3, 4, 5};
  tsv::keep_last(entries, 3);
  CHECK(entries == std::vector<int>{3, 4, 5});
  tsv::keep_last(entries, 10);
  CHECK(entries == std::vector<int>{3, 4, 5});
}

// Une mémoire repassée par un éditeur qui écrit « \r\n » : chaque chemin finissait par « \r » et ne
// désignait plus sa vidéo.
TEST_CASE("Fichiers à tabulations : une mémoire aux fins de ligne Windows se relit", "[app][tsv]") {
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
  const auto series = folder_series(folders, dir.path);
  REQUIRE(series);
  CHECK(series->anilist_id == 154587);
  CHECK(series->title == "Sousou no Frieren");
}
