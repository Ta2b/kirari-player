#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "contract.h"
#include "core/gpu_device.h"

namespace kirari::bake::join {

struct BufferRange {
  std::uintptr_t buffer;
  std::size_t offset;
  std::size_t bytes;
};

class NativeContext {
 public:
  NativeContext();
  ~NativeContext();
  NativeContext(const NativeContext&) = delete;
  NativeContext& operator=(const NativeContext&) = delete;

  const GpuDevice& render() const;
  std::uintptr_t timeline();
  std::uint64_t counter(Point point) const;
  void signal(Point point);
  bool wait_for(Point point, std::uint64_t timeout_ns) const;
  void join(std::span<const Point> waits, std::span<const Point> signals);
  BufferRange test_output(std::size_t bytes);
  void copy(BufferRange source, BufferRange destination, std::span<const Point> waits,
            std::span<const Point> signals);
  std::span<const std::byte> mapped() const;
  bool drain();
  std::uint32_t submission_locks() const;
  void check_queue_after_ncnn(std::uint32_t submissions);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace kirari::bake::join
