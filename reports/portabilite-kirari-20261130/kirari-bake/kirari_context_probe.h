#pragma once

#include <functional>
#include <memory>

#include "core/gpu_device.h"

namespace kirari::ncnn_portable {

enum class ProbeMatrix { Disabled, Fp16M16N16K16 };

// Pont de la sonde entre les headers Vulkan de Kirari et SimpleVK de NCNN.
class KirariContextProbe {
 public:
  KirariContextProbe();
  explicit KirariContextProbe(ProbeMatrix matrix);
  ~KirariContextProbe();

  const GpuDevice& render() const;
  void* queue() const;
  void run_native(const std::function<void(void*)>& record) const;
  void prove_queue_alive() const;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace kirari::ncnn_portable
