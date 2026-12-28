// The zones of a work buffer, laid over one another where they are not alive together.
#pragma once

#include <algorithm>

#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/vulkan.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk {

class ZoneLayout {
 public:
  // Takes the next zone, of this size.
  class Next {
   public:
    Next(VkBuffer buffer, VkDeviceSize at) : buffer_(buffer), at_(at) {}
    BufferView operator()(VkDeviceSize bytes) {
      const BufferView zone{.buffer = buffer_, .offset = at_, .size = bytes};
      at_ = kernels::fused_align(at_ + bytes);
      return zone;
    }
    VkDeviceSize end() const { return at_; }

   private:
    VkBuffer buffer_;
    VkDeviceSize at_;
  };

  // A null buffer measures: bytes() is then the size to give it.
  explicit ZoneLayout(VkBuffer buffer) : buffer_(buffer) {}

  // The zones that each `fill`(Next&) takes, after those of the regions before; the fills of a region all
  // start at the same place, for zones that are not alive together.
  template <class... Fill>
  void region(const Fill&... fill) {
    const VkDeviceSize start = end_;
    const auto one = [&](const auto& f) {
      Next next(buffer_, start);
      f(next);
      end_ = std::max(end_, next.end());
    };
    (one(fill), ...);
  }
  VkDeviceSize bytes() const { return end_; }

 private:
  VkBuffer buffer_;
  VkDeviceSize end_ = 0;
};

}  // namespace kirari::gpu::vk
