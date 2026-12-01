#pragma once

// Pont hôte minimal pour les trois symboles dpct employés par le fichier
// SYCLomatic exact. La capture de l'événement ne change pas la soumission.
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <sycl/sycl.hpp>

namespace dpct {
bool checked_vulkan_fp16(const sycl::device& device);
using err0 = int;
struct queue_adapter {
  sycl::queue& queue;
  std::optional<sycl::event> last;
  sycl::device get_device() const { return queue.get_device(); }

  template <int D, typename F>
  sycl::event parallel_for(const sycl::nd_range<D>& range, F f) {
    last = queue.parallel_for(range, f);
    return *last;
  }
};
using queue_ptr = queue_adapter*;

inline void has_capability_or_fail(const sycl::device& device, std::initializer_list<sycl::aspect> aspects) {
  for (const auto aspect : aspects)
    if (!device.has(aspect) && !(aspect == sycl::aspect::fp16 && checked_vulkan_fp16(device)))
      throw std::runtime_error("aspect SYCL requis absent");
}
}  // namespace dpct
