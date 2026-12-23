// The guards of the derived files: a piece altered at constant size, a remembered fingerprint, the weights
// that two initializer names share, the piece names a manifest accepts.
#include "onnx/derived_files.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "core/sha256.h"
#include "onnx/gmfss_fused.h"
#include "onnx/onnx_scan.h"
#include "support.h"

namespace kirari::onnx {
namespace {

namespace fs = std::filesystem;

void overwrite_keeping_date(const fs::path& file, const std::string& bytes) {
  const auto date = fs::last_write_time(file);
  test::write_file(file, bytes);
  fs::last_write_time(file, date);
}

// The fingerprint was remembered by size and date, then the file read again: a piece restored over another at
// the same size and date passed with the old fingerprint.
TEST_CASE("read_gmfss_piece checks the bytes it reads", "[onnx][derived]") {
  const test::TempDir dir;
  const fs::path file = dir.path() / "piece.onnx";
  test::write_file(file, "original bytes");
  const std::string digest = core::sha256_hex("original bytes");
  REQUIRE(read_gmfss_piece(dir.path(), "piece.onnx", digest).has_value());
  overwrite_keeping_date(file, "replaced bytes");
  CHECK(test::refusal(read_gmfss_piece(dir.path(), "piece.onnx", digest)) == RefusalCode::ModelUnreadable);
}

TEST_CASE("sha256_file_known hashes again after a new date", "[onnx][derived]") {
  const test::TempDir dir;
  const fs::path file = dir.path() / "model.onnx";
  test::write_file(file, "first content");
  REQUIRE(*core::sha256_file_known(file) == core::sha256_hex("first content"));
  test::write_file(file, "other content");
  fs::last_write_time(file, fs::last_write_time(file) + std::chrono::seconds(5));
  CHECK(*core::sha256_file_known(file) == core::sha256_hex("other content"));
}

TEST_CASE("file_matches refuses a piece altered at constant size", "[onnx][derived]") {
  const test::TempDir dir;
  const fs::path file = dir.path() / "piece.onnx";
  test::write_file(file, "piece bytes");
  CHECK(file_matches(file, 11, core::sha256_hex("piece bytes")));
  // sha256_file_known recognizes a file by size and date: the date is moved explicitly, as a rewrite does.
  // Two writes a few milliseconds apart can keep the same date on NTFS, where the date is the coarse
  // system time.
  const auto date = fs::last_write_time(file);
  test::write_file(file, "piece BYTES");
  fs::last_write_time(file, date + std::chrono::seconds(5));
  CHECK_FALSE(file_matches(file, 11, core::sha256_hex("piece bytes")));
}

TEST_CASE("initializer_digests: two names with the same weights share a fingerprint", "[onnx][derived]") {
  const std::string model = test::onnx({.initializers = {"a", "b"}});
  const auto digests = initializer_digests(test::as_bytes(model), {"a", "b", "absent"});
  REQUIRE(digests);
  REQUIRE(digests->size() == 2);
  CHECK(digests->at("a") == digests->at("b"));
  CHECK_FALSE(digests->contains("absent"));
}

TEST_CASE("is_piece_file_name: a bare name that every system reads the same", "[onnx][derived]") {
  CHECK(is_piece_file_name("rife_4.25-fusion3-128x256-0123456789abcdef-block0.onnx"));
  CHECK_FALSE(is_piece_file_name(""));
  CHECK_FALSE(is_piece_file_name("."));
  CHECK_FALSE(is_piece_file_name("folder/piece.onnx"));
  CHECK_FALSE(is_piece_file_name("rife:4.25-block0.onnx"));
  CHECK_FALSE(is_piece_file_name("/etc/passwd"));
  CHECK_FALSE(is_piece_file_name("../neighbour.onnx"));
  CHECK_FALSE(is_piece_file_name(".."));
  CHECK_FALSE(is_piece_file_name("folder\\piece.onnx"));
  CHECK_FALSE(is_piece_file_name("\xff.onnx"));  // not UTF-8: refused, never an exception
  // Names Windows reads differently or refuses: refused everywhere, the same manifest must be refused on all
  // systems.
  for (const char* hostile :
       {"CON",      "con",        "CON.onnx",    "NUL.bin",         "aux.txt",     "COM1",   "lpt9.dat",
        "CON .bin", "CONIN$",     "conout$.bin", "COM\xC2\xB9.bin", "lpt\xC2\xB3", "piece.", "a.bin.",
        "a.bin ",   "piece?.bin", "a|b.bin",     "a<b>.bin",        "tab\t.bin",   "a*.bin", "a\"b.bin"}) {
    CAPTURE(hostile);
    CHECK_FALSE(is_piece_file_name(hostile));
  }
  CHECK(is_piece_file_name("console.bin"));  // neither CON nor COM<digit>: the whole name counts
  CHECK(is_piece_file_name("com10.bin"));
  CHECK(is_piece_file_name("com0.bin"));
  CHECK(
      is_piece_file_name("com\xC2\xB9"
                         "0.bin"));  // COM¹0 is not a device
}

TEST_CASE("piece_stem: the characters Windows refuses become \"_\"", "[onnx][derived]") {
  CHECK(piece_stem("models/rife_v4.25.onnx") == "rife_v4.25");
  CHECK(piece_stem("models/rife:4.25.onnx") == "rife_4.25");
  CHECK(piece_stem("models/a<b>c|d?e*f.onnx") == "a_b_c_d_e_f");
}

}  // namespace
}  // namespace kirari::onnx
