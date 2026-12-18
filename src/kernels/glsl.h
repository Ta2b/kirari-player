// Generator of the GLSL header of the spec.h constants: the Vulkan engine's shaders use exactly the same
// numbers as the reference and the CUDA ports. The kirari_kernels_glsl program writes it into the build
// folder. Tests: tests/unit/kernels/glsl_test.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "kernels/error.h"

namespace kirari::kernels {

enum class GlslType : std::uint8_t { Float, Int, Uint, Vec2, Vec4, Mat3 };

// Number of float values of a type: 1, 2, 4 or 9; 0 for integers, carried by integer.
constexpr std::size_t glsl_float_count(GlslType type) {
  switch (type) {
    case GlslType::Float:
      return 1;
    case GlslType::Vec2:
      return 2;
    case GlslType::Vec4:
      return 4;
    case GlslType::Mat3:
      return 9;
    case GlslType::Int:
    case GlslType::Uint:
      return 0;
  }
  return 0;
}

// A specification constant as it goes into GLSL.
struct GlslConstant {
  std::string name;  // KIRARI_<SUJET>_<NOM>
  GlslType type = GlslType::Float;
  std::vector<float> values;  // Float, Vec2, Vec4; Mat3 column by column, mat3() order
  std::int64_t integer = 0;   // Int, Uint
  std::string comment;
};

inline constexpr std::string_view kGlslHeaderName = "kirari_kernels_spec.glsl";

// All constants, in header order.
std::vector<GlslConstant> glsl_constants();

// Float literal that reads back bit for bit: the shortest decimal form that gives the same float again,
// always with a point or an exponent. Refusal: infinity or NaN, without a GLSL literal.
Result<std::string> glsl_literal(float value);

// "const <type> <name> = <value>;". Refusal (InvalidConstant): name outside KIRARI_[A-Z0-9_]+, number of
// values different from glsl_float_count, non-finite value, Uint outside [0, 2³² − 1], Int outside [−(2³¹ −
// 1), 2³¹ − 1].
Result<std::string> glsl_declaration(const GlslConstant& constant);

// The complete header, with its guard and KIRARI_KERNELS_SPEC_VERSION. Refusal: the first constant refused by
// glsl_declaration.
Result<std::string> glsl_spec_header();

}  // namespace kirari::kernels
