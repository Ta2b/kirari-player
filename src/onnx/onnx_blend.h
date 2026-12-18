// A small synthetic ONNX model for the tests and the fuzzer, with RIFE v2's interface: input "input" 1 × 7 ×
// height × width (image a in RGB, image b, instant t), output "output" 1 × 3 × height × width, in fp16,
// height and width free and named. Its graph does the cross-fade a + (b − a) × t; it carries the producer
// metadata given by the test.
#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

namespace kirari::onnx {

std::vector<std::byte> blend_model(std::string_view producer_name, std::string_view producer_version);

}  // namespace kirari::onnx
