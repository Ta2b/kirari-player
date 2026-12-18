// Native ArtCNN (nets/artcnn/net.h) seen as a gpu::Engine: the CUDA backend loads it when the player passes
// it the ".artcnn" copy of the ONNX (onnx/artcnn_native.h). "Build" reads the graph and the size, "load"
// uploads the weights and judges the card's output against the CPU computation; a difference returns a
// refusal to the player. The activations live in the lane's area (SharedActivations), like those of the other
// native networks.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "gpu/backend.h"
#include "gpu/nvidia/nets/artcnn/net.h"

namespace kirari::gpu::cuda {

class SharedActivations;

// The key of an Artifact of this engine: image_key.h, prefix kArtcnnKeyPrefix. The extension of the copy:
// onnx::kArtcnnNativeExtension.
bool is_artcnn_native(const std::filesystem::path& path);
// The whole file. Refusal FileUnreadable.
std::expected<std::vector<std::byte>, Refusal> read_artcnn(const std::filesystem::path& path);

// Below this PSNR (peak 1) against the CPU f32 computation, refusal at load time. Activations and weights in
// FP16, sums in f32: well above expected; wrong kernels on an architecture fall much lower. The same
// threshold as the native FP16 SPAN (verdict/span_fp8_check.h).
inline constexpr double kArtcnnCheckDb = 50.0;

class ArtcnnEngine final : public Engine {
 public:
  // Reads the file, checks that it is the one of the key (crc), uploads the weights, takes its area in shared
  // and judges a test frame. Refusal: unreadable file or graph, file rewritten since the build
  // (GraphInvalid), memory, CUDA error, output that differs from the CPU (VendorCallFailed).
  static std::expected<std::unique_ptr<ArtcnnEngine>, Refusal> load(
      const std::filesystem::path& path, std::uint32_t crc, int height, int width,
      const std::shared_ptr<SharedActivations>& shared);

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  Shape input_shape() const { return input_; }
  int channels() const { return channels_; }
  // The PSNR of the test at load time.
  double check_db() const { return check_db_; }

  // Launches the network on stream; arena: the area of stream's lane.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);

 private:
  ArtcnnEngine() = default;
  std::unique_ptr<ArtcnnNet> net_;
  std::vector<std::string> inputs_, outputs_;
  Shape input_, output_;
  int channels_ = 0;
  double check_db_ = 0.0;
};

}  // namespace kirari::gpu::cuda
