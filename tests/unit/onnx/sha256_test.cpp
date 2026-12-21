// The SHA-256 of the models and the derived pieces (FIPS 180-4): known values, the padding at the block edges
// (55, 56, 63, 64, 65 bytes), updates by chunks, a repeated hex(); and the bounds of read_onnx_bytes.
#include "onnx/sha256.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "onnx/model_source.h"
#include "support.h"

namespace kirari::onnx {
namespace {

std::string pattern(std::size_t length) {
  std::string bytes(length, '\0');
  for (std::size_t i = 0; i < length; ++i) bytes[i] = static_cast<char>((i * 7 + 3) & 0xffU);
  return bytes;
}

}  // namespace

TEST_CASE("Sha256: FIPS 180-4 values", "[onnx][sha256]") {
  CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  Sha256 million;
  const std::string thousand(1000, 'a');
  for (int k = 0; k < 1000; ++k) million.update(thousand);
  CHECK(million.hex() == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST_CASE("Sha256: block edges, whole and by chunks", "[onnx][sha256]") {
  // Values of Python's hashlib on pattern(length).
  const std::vector<std::pair<std::size_t, std::string>> known{
      {55, "e7313d333c272e639f790978283f9eb392e843d0f29b7016828bb1daa4aac70b"},
      {56, "4324d65f3c103567f5589c710bc08f8523f929a9272e3af36fc968e52abc6c27"},
      {63, "81c80242132f230c3bd41b3e63bbcff16107339549214a99614ff26664625055"},
      {64, "39e3d7b6b5d075d37d053ad89b24b41bef4f3c29760c84447cab3f3be1882241"},
      {65, "aacca6ff74fdbb296d165a45cecfa04e5127bc008770fbbdd48006f2d2fae95e"},
      {119, "9ce7368e4daf32341631b492e80359dc9f594b48453cd0dd5bf0b19279cc177e"},
      {120, "7836b787757e95e58b3ca5aec90b1b004e8deba1e50e9675af9cabf1a13a04b5"},
      {128, "d2742f1f4ac6bb7ca2b239ee18402ba8b3f9f8e652d2a72973c2b9ba11c08cf6"},
  };
  for (const auto& [length, digest] : known) {
    INFO(length << " bytes");
    const std::string bytes = pattern(length);
    CHECK(sha256_hex(bytes) == digest);
    for (const std::size_t chunk : {1U, 3U, 17U, 63U, 64U}) {
      Sha256 sha;
      for (std::size_t at = 0; at < bytes.size(); at += chunk)
        sha.update(std::string_view(bytes).substr(at, chunk));
      CHECK(sha.hex() == digest);
      CHECK(sha.hex() == digest);  // hex() leaves the state usable
    }
  }
}

TEST_CASE("Sha256: hex() in the middle, then more bytes", "[onnx][sha256]") {
  Sha256 sha;
  sha.update("ab");
  CHECK(sha.hex() == sha256_hex("ab"));
  sha.update("c");
  CHECK(sha.hex() == sha256_hex("abc"));
}

TEST_CASE("read_onnx_bytes: an empty file, a folder and a missing file are refused", "[onnx][sha256]") {
  const test::TempDir dir("onnx-bytes");
  const auto empty = dir.path() / "empty.onnx";
  test::write_file(empty, "");
  const auto refused = [](const std::filesystem::path& file) {
    const auto bytes = read_onnx_bytes(file);
    return !bytes && bytes.error().code == RefusalCode::ModelUnreadable;
  };
  CHECK(refused(empty));
  CHECK(refused(dir.path()));
  CHECK(refused(dir.path() / "missing.onnx"));
  const auto one = dir.path() / "one.onnx";
  test::write_file(one, "x");
  const auto bytes = read_onnx_bytes(one);
  REQUIRE(bytes);
  CHECK(bytes->size() == 1);
}

}  // namespace kirari::onnx
