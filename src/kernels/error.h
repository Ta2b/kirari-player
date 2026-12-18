// Refusals of the kernels module. No dependency outside the standard library: kernels is a leaf of the graph,
// gpu translates Error into Refusal.
#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <utility>

namespace kirari::kernels {

// A code is added at the end, with its name in name().
enum class ErrorCode : std::uint8_t {
  DimensionOutOfRange,  // width or height outside its range
  OddDimension,         // 4:2:0 image or chain image with odd dimensions
  SizeMismatch,         // planes or images that should have the same size
  SampleOutOfRange,     // sample outside its container (P010: nonzero low bits)
  FilterDirection,      // Area only serves to downscale
  ParameterOutOfRange,  // offset, instant t or luminance outside its range
  InvalidConstant,      // malformed GLSL constant: name, number of values, non-finite value
};

constexpr std::string_view name(ErrorCode code) {
  switch (code) {
    case ErrorCode::DimensionOutOfRange:
      return "DimensionOutOfRange";
    case ErrorCode::OddDimension:
      return "OddDimension";
    case ErrorCode::SizeMismatch:
      return "SizeMismatch";
    case ErrorCode::SampleOutOfRange:
      return "SampleOutOfRange";
    case ErrorCode::FilterDirection:
      return "FilterDirection";
    case ErrorCode::ParameterOutOfRange:
      return "ParameterOutOfRange";
    case ErrorCode::InvalidConstant:
      return "InvalidConstant";
  }
  return "Unknown";
}

struct Error {
  ErrorCode code = ErrorCode::DimensionOutOfRange;
  std::string detail;  // what and why, for example "width 0 outside [2, 16384]"
};

template <class T>
using Result = std::expected<T, Error>;

inline std::unexpected<Error> fail(ErrorCode code, std::string detail) {
  return std::unexpected(Error{.code = code, .detail = std::move(detail)});
}

}  // namespace kirari::kernels
