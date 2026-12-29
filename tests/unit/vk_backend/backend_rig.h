// Rig of the Vulkan backend tests: a VulkanBackend on the system's device (skipped without Vulkan), uploading
// and reading its tensors, decoded frames in host memory, and ONNX models written into a temporary folder.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/frame.h"
#include "gpu/backend.h"
#include "gpu/vulkan/backend/backend.h"
#include "kernels/image.h"

namespace kirari::gpu::vk::test {

// A new temporary folder, deleted at destruction.
using TempDir = kirari::test::ScratchDir;

// Skips without Vulkan; any other refusal fails the test.
std::unique_ptr<VulkanBackend> make_backend(const std::filesystem::path& cache_dir,
                                            BackendOptions options = {}, std::uint32_t trials = 0);

// Bytes of a backend tensor, written and read through a copy waited for on the host, after the end of
// everything the backend's queue has received.
void write_tensor(VulkanBackend& backend, const Tensor& tensor, std::span<const std::byte> bytes);
std::vector<std::byte> read_tensor(VulkanBackend& backend, const Tensor& tensor, std::size_t bytes);

// Planar RGB image as a 1 × 3 × h × w tensor, float or float16 (rounded to nearest).
std::vector<std::byte> rgb_bytes(const kernels::RgbImage& image, TensorType type);
kernels::RgbImage rgb_from(std::span<const std::byte> bytes, int width, int height, TensorType type);
std::vector<std::byte> planes_bytes(std::span<const kernels::PlaneF> planes, TensorType type);
std::vector<kernels::PlaneF> planes_from(std::span<const std::byte> bytes, int width, int height, int count,
                                         TensorType type);
std::unique_ptr<TensorBuffer> rgb_tensor(VulkanBackend& backend, int width, int height, TensorType type,
                                         int planes = 3);
// What a float16 tensor keeps of an image.
kernels::RgbImage stored(const kernels::RgbImage& image, TensorType type);

// Synthetic YUV image: noise, ramps and extreme codes of the format.
kernels::YuvImage synthetic_yuv(kernels::Format format, int width, int height, std::uint32_t seed);
kernels::RgbImage synthetic_rgb(int width, int height, std::uint32_t seed, float lo = 0.0F, float hi = 1.0F);

// A decoded frame in host memory, its rows separated by pad padding bytes.
DecodedFrame host_frame(const kernels::YuvImage& image, const ColorInfo& color, std::uint32_t id,
                        int pad = 12);
PixelFormat pixel_format(kernels::Format format);

float max_abs_diff(const kernels::RgbImage& a, const kernels::RgbImage& b);

// ModelProto written to dir/name.onnx, with a ModelSpec that describes it.
ModelSpec write_model(const std::filesystem::path& dir, std::string_view name,
                      std::span<const std::byte> bytes, TensorType precision);

// The steps of an engine in the GPU profile, those whose name starts with step, against its whole, the last
// call perhaps still open. The backend has profile_dispatches. No check without timestamps on this queue.
void check_steps_timed(VulkanBackend& backend, std::string_view step, std::string_view whole);

}  // namespace kirari::gpu::vk::test
