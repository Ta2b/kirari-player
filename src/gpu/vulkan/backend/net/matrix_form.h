// How the kernels on matrices of 16 × 16 (shaders/net_matrix.glsl) multiply on a device: each form is a
// module of its own, named after the first one. The last form is a module of the tests.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "gpu/vulkan/backend/net/program.h"

namespace kirari::gpu::vk::net {

enum class MatrixForm : std::uint8_t {
  Whole,     // products of sixteen inputs
  ByEight,   // two products of eight inputs instead (Target::matrix_by_eight)
  Emulated,  // without matrices, on any device: the parity tests of a CPU driver
};

inline MatrixForm matrix_form(const Target& target) {
  return target.matrix_by_eight ? MatrixForm::ByEight : MatrixForm::Whole;
}

inline std::string matrix_shader(std::string_view shader, MatrixForm form) {
  std::string name(shader);
  if (form == MatrixForm::ByEight) name += "_by8";
  if (form == MatrixForm::Emulated) name += "_emulated";
  return name;
}

// The subgroup size that the kernel requires; 0: none.
inline std::uint32_t matrix_form_subgroup(MatrixForm form) {
  return form == MatrixForm::Emulated ? 0 : 32;
}

}  // namespace kirari::gpu::vk::net
