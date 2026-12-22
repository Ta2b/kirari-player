#include "kernels/glsl.h"

#include <bit>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/charconv.h"
#include "kernels/spec.h"

using namespace kirari::kernels;

namespace {

const GlslConstant& find(const std::vector<GlslConstant>& constants, std::string_view name) {
  for (const GlslConstant& c : constants) {
    if (c.name == name) return c;
  }
  FAIL("constant missing: " << name);
  return constants.front();
}

// Relu as a GLSL compiler would do it: directly in float, or in double then in float.
void check_reads_back(float value) {
  const auto literal = glsl_literal(value);
  REQUIRE(literal);
  const std::string& text = *literal;
  CHECK(text.find_first_of(".e") != std::string::npos);
  float direct = 0.0F;
  const auto [end, error] = kirari::core::from_chars(text.data(), text.data() + text.size(), direct);
  REQUIRE(error == std::errc{});
  REQUIRE(end == text.data() + text.size());
  CHECK(std::bit_cast<std::uint32_t>(direct) == std::bit_cast<std::uint32_t>(value));
  const auto via_double = static_cast<float>(std::strtod(text.c_str(), nullptr));
  CHECK(std::bit_cast<std::uint32_t>(via_double) == std::bit_cast<std::uint32_t>(value));
}

}  // namespace

TEST_CASE("GLSL: float literals read back to the bit", "[glsl]") {
  CHECK(glsl_literal(1.0F) == "1.0");
  CHECK(glsl_literal(65535.0F) == "65535.0");
  CHECK(glsl_literal(0.25F) == "0.25");
  CHECK(glsl_literal(-0.5F) == "-0.5");
  for (const float v :
       {0.2126F, 0.1593017578125F, 1e-4F, 1.0F / 255.0F, 1.0F / 65472.0F, 0.17883277F, 3e-7F}) {
    check_reads_back(v);
  }
}

TEST_CASE("GLSL: each constant reads back identically", "[glsl]") {
  const std::vector<GlslConstant> constants = glsl_constants();
  REQUIRE(constants.size() > 50);
  std::set<std::string> names;
  for (const GlslConstant& c : constants) {
    CAPTURE(c.name);
    CHECK(names.insert(c.name).second);  // unique names
    CHECK(c.name.starts_with("KIRARI_"));
    CHECK(c.name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") == std::string::npos);
    for (const float v : c.values) check_reads_back(v);
  }
}

TEST_CASE("GLSL: the numbers are those of spec.h", "[glsl]") {
  const std::vector<GlslConstant> constants = glsl_constants();
  CHECK(find(constants, "KIRARI_KR_BT709").values.at(0) == coefficients(Matrix::Bt709).kr);
  CHECK(find(constants, "KIRARI_KB_BT2020").values.at(0) == coefficients(Matrix::Bt2020Ncl).kb);
  CHECK(find(constants, "KIRARI_YUV_SCALE_P010_LIMITED").values ==
        std::vector<float>{4096, 56064, 32768, 57344});
  CHECK(find(constants, "KIRARI_QUANT_P010").values == std::vector<float>{64, 1023});
  CHECK(find(constants, "KIRARI_PQ_M1").values.at(0) == pq::kM1);
  CHECK(find(constants, "KIRARI_BLEND_LAW_B").values.at(0) == kBlendLawB);
  const GlslConstant& held = find(constants, "KIRARI_HELD_BLOCK");
  CHECK(held.type == GlslType::Int);
  CHECK(held.integer == kHeldBlock);
  CHECK(find(constants, "KIRARI_RIFE_CHANNEL_TIME").integer == kRifeChannelTime);
  // mat3 column by column: the second value is row 1 of column 0.
  const GlslConstant& m = find(constants, "KIRARI_BT709_TO_BT2020");
  REQUIRE(m.values.size() == 9);
  CHECK(m.values[1] == static_cast<float>(kBt709ToBt2020.at(1, 0)));
  CHECK(m.values[3] == static_cast<float>(kBt709ToBt2020.at(0, 1)));
}

TEST_CASE("GLSL: declarations and header", "[glsl]") {
  CHECK(glsl_declaration({.name = "KIRARI_X", .type = GlslType::Uint, .integer = 70}) ==
        "const uint KIRARI_X = 70u;");
  CHECK(glsl_declaration({.name = "KIRARI_Y", .type = GlslType::Int, .integer = -3}) ==
        "const int KIRARI_Y = -3;");
  CHECK(glsl_declaration({.name = "KIRARI_Z", .type = GlslType::Vec2, .values = {0.5F, 1.0F}}) ==
        "const vec2 KIRARI_Z = vec2(0.5, 1.0);");
  CHECK(glsl_declaration({.name = "KIRARI_W", .type = GlslType::Float, .values = {0.2126F}}) ==
        "const float KIRARI_W = 0.2126;");

  const auto generated = glsl_spec_header();
  REQUIRE(generated);
  const std::string& header = *generated;
  CHECK(header.starts_with("// Generated from kernels/spec.h"));
  CHECK(header.find("#ifndef KIRARI_KERNELS_SPEC_GLSL\n#define KIRARI_KERNELS_SPEC_GLSL\n") !=
        std::string::npos);
  CHECK(header.find(std::format("#define KIRARI_KERNELS_SPEC_VERSION {}\n", kSpecVersion)) !=
        std::string::npos);
  CHECK(header.ends_with("#endif  // KIRARI_KERNELS_SPEC_GLSL\n"));
  for (const GlslConstant& c : glsl_constants()) {
    const auto declaration = glsl_declaration(c);
    REQUIRE(declaration);
    const std::string line = *declaration + "\n";
    CAPTURE(line);
    const std::size_t at = header.find(line);
    REQUIRE(at != std::string::npos);
    CHECK(header.find(line, at + 1) == std::string::npos);
  }
  CHECK(header.find("const float KIRARI_PQ_M2 = 78.84375;") != std::string::npos);
  CHECK(header.find("const vec4 KIRARI_YUV_SCALE_NV12_FULL = vec4(0.0, 255.0, 128.0, 255.0);") !=
        std::string::npos);
}

TEST_CASE("GLSL: a malformed constant is refused, never written", "[glsl]") {
  const auto refused = [](const GlslConstant& c) {
    const auto line = glsl_declaration(c);
    REQUIRE_FALSE(line);
    CHECK(line.error().code == ErrorCode::InvalidConstant);
  };
  refused({.name = "KIRARI_X", .type = GlslType::Float});                         // no value
  refused({.name = "KIRARI_X", .type = GlslType::Vec4, .values = {1.0F, 2.0F}});  // two out of four
  refused({.name = "KIRARI_X", .type = GlslType::Int, .values = {1.0F}});  // integer carried by integer
  refused({.name = "KIRARI_X", .type = GlslType::Mat3, .values = std::vector(8, 0.0F)});  // 8 out of 9
  refused({.name = "KIRARI_X", .type = GlslType::Float, .values = {std::numeric_limits<float>::infinity()}});
  refused({.name = "KIRARI_X",
           .type = GlslType::Vec2,
           .values = {0.0F, std::numeric_limits<float>::quiet_NaN()}});
  refused({.name = "KIRARI_X", .type = GlslType::Uint, .integer = -1});
  refused({.name = "KIRARI_X", .type = GlslType::Int, .integer = std::int64_t{1} << 40});
  refused({.name = "kr", .type = GlslType::Float, .values = {0.5F}});
  refused({.name = "KIRARI_", .type = GlslType::Float, .values = {0.5F}});
  refused({.name = "KIRARI_A B", .type = GlslType::Float, .values = {0.5F}});
  CHECK(glsl_literal(std::numeric_limits<float>::infinity()).error().code == ErrorCode::InvalidConstant);
  CHECK(glsl_literal(-std::numeric_limits<float>::infinity()).error().code == ErrorCode::InvalidConstant);
  CHECK(name(ErrorCode::InvalidConstant) == "InvalidConstant");
  // The bounds of a uint and of an int pass.
  CHECK(glsl_declaration({.name = "KIRARI_U", .type = GlslType::Uint, .integer = 4294967295}) ==
        "const uint KIRARI_U = 4294967295u;");
  CHECK(glsl_declaration({.name = "KIRARI_I", .type = GlslType::Int, .integer = -2147483647}) ==
        "const int KIRARI_I = -2147483647;");
  // −2³¹ would be written "-2147483648": the minus applies to 2147483648, too large for an int.
  refused({.name = "KIRARI_I", .type = GlslType::Int, .integer = -2147483648});
}

// The generated header only carries what a shader reads: a constant that no kernel reads is a contract that
// the ports believe they must keep. The shaders of the player (src) and the test kernels count; the header's
// own compile check (spec_check.comp) does not.
TEST_CASE("GLSL: each generated constant is read by a shader", "[glsl]") {
  namespace fs = std::filesystem;
  std::string shaders;
  for (const char* folder : {"src", "tests"}) {
    for (const auto& entry : fs::recursive_directory_iterator(fs::path(KIRARI_SOURCE_ROOT) / folder)) {
      const fs::path& p = entry.path();
      const fs::path ext = p.extension();
      if (!entry.is_regular_file() || p.filename() == "spec_check.comp") continue;
      if (ext != ".comp" && ext != ".glsl" && ext != ".hook") continue;
      std::ifstream in(p, std::ios::binary);
      shaders.append(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
      shaders += '\n';
    }
  }
  REQUIRE_FALSE(shaders.empty());
  const auto read = [&shaders](const std::string& name) {
    for (std::size_t at = shaders.find(name); at != std::string::npos; at = shaders.find(name, at + 1)) {
      const std::size_t end = at + name.size();
      const auto word = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; };
      if ((at == 0 || !word(shaders[at - 1])) && (end == shaders.size() || !word(shaders[end]))) return true;
    }
    return false;
  };
  for (const GlslConstant& c : glsl_constants()) {
    CAPTURE(c.name);
    CHECK(read(c.name));
  }
}
