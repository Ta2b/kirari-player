// Registre seulement pour l'essai TemporalFix : le Tensor ABI ne porte ni taille allouée ni propriétaire.
#pragma once

#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "gpu/tensor.h"

namespace kirari::gpu::vk {

class TfixVkOwnedViews {
 public:
  void add(std::uintptr_t handle, std::uint64_t bytes, TensorType type) {
    const std::scoped_lock lock(mutex_);
    sizes_.insert_or_assign(handle, Allocation{bytes, type});
  }
  void remove(std::uintptr_t handle) {
    const std::scoped_lock lock(mutex_);
    sizes_.erase(handle);
  }
  bool contains(std::uintptr_t handle, std::uint64_t offset, std::uint64_t bytes, TensorType type) const {
    if (handle == 0 || bytes == 0 || offset % 256 != 0) return false;
    const std::scoped_lock lock(mutex_);
    const auto i = sizes_.find(handle);
    return i != sizes_.end() && i->second.type == type && offset <= i->second.bytes &&
           bytes <= i->second.bytes - offset;
  }

 private:
  mutable std::mutex mutex_;
  struct Allocation {
    std::uint64_t bytes;
    TensorType type;
  };
  std::unordered_map<std::uintptr_t, Allocation> sizes_;
};

}  // namespace kirari::gpu::vk
