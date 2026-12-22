// The bounds of read_onnx_bytes: the bytes of a model file, refused when it is empty, a folder or missing.
#include "onnx/model_source.h"

#include <filesystem>

#include <catch2/catch_test_macros.hpp>

#include "support.h"

namespace kirari::onnx {

TEST_CASE("read_onnx_bytes: an empty file, a folder and a missing file are refused", "[onnx]") {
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
