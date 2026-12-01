#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>

#include "core/gpu_device.h"
#include "core/types.h"
#include "gpu/tensor.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk::rife_ncnn {

inline constexpr int kHeight = 1088;
inline constexpr int kWidth = 1920;
inline constexpr kernels::RifeFusedPlan kPlan{.blocks = 5, .reduce = {8, 8, 4, 2, 1}};
inline constexpr Shape kInput{.dims = {1, 11, kHeight, kWidth}};
inline constexpr Shape kFlow{.dims = {1, 4, kHeight, kWidth}};
inline constexpr Shape kMask{.dims = {1, 1, kHeight, kWidth}};

enum class Reuse { None, Times, Follows };

struct Point {
  std::uintptr_t semaphore;
  std::uint64_t value;
};

// Cette interface n'expose aucun type Vulkan pour garder SimpleVK dans l'unité NCNN.
class Device {
 public:
  virtual ~Device() = default;
  virtual std::expected<void, Refusal> submit(const Tensor& pair, const std::array<Tensor, 2>& outputs,
                                              Reuse reuse, Point ready, Point done) = 0;
  virtual void invalidate() = 0;
};

std::expected<std::unique_ptr<Device>, Refusal> open(const std::filesystem::path& package,
                                                     const GpuDevice& render);

}  // namespace kirari::gpu::vk::rife_ncnn
