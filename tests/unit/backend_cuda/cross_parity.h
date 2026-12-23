// The cross parity of the networks: each interpolation and stabilization network runs end to end in the CUDA
// backend and in the Vulkan backend in reference mode (gpu::kReferenceKernels: each layer's direct kernel,
// float sums), on the same ONNX model and the same images, through the public interface the player uses
// (gpu::Backend, gpu::KernelOps), both modules loaded by dlopen. The outputs are judged like the native
// kernels' verdict (app/play/engines/kernel_verdict.h): PSNR over the whole image and worst 64 × 64 tile, at
// the stricter global threshold of the parity, and by the player's other criteria. The networks run through
// the player's verdict passes (app/play/engines/verdict_probes.h): what the parity measures here is what the
// player judges on each card.
//
// Each judgement writes a row in the KIRARI_PARITE_REPORT report (node_parity.h), with columns ordered like
// the nodes': network, PSNR (dB), threshold (dB), maximum absolute difference, pixels, PSNR of the worst tile
// (dB).
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "app/play/engines/verdict_probes.h"
#include "backend_fixture.h"
#include "gpu/backend.h"
#include "kernels/image.h"

namespace kirari::test::cross {

// Above the player's verdict (30 dB): two computations of the same network in FP16 must stay much closer than
// a wrong kernel (deduced, to be measured on the card).
inline constexpr double kMinDb = 40.0;
inline constexpr double kTileMinDb = 25.0;

// The work size of the measurements, padded to 640 × 384 (a multiple of 64 as of 128): RIFE's window has a
// border there, which the cropping removes as in playback.
inline constexpr int kWidth = 640;
inline constexpr int kHeight = 360;

// Vulkan: the Vulkan backend as the player opens it (the cross bench, cross_bench_test.cpp).
enum class Side : std::uint8_t { VulkanReference, Cuda, Vulkan };

// What is missing to measure (the NVIDIA GPU, the Vulkan module); empty: everything is there.
std::string missing_backends();

// The backend of one side, as the player opens it; trials: the trial bits (BackendInit::trials) of the CUDA
// and Vulkan sides, without effect on the reference.
std::unique_ptr<Loaded> open_side(Side side, std::uint32_t trials = 0);

// The folder of the derived models (manifests and pieces), shared by both sides.
std::filesystem::path derived_dir();

// Builds then loads model at the fixed shape shape, its activations on lane like prepare_engine.
std::unique_ptr<gpu::Engine> build_engine(gpu::Backend& backend, const std::filesystem::path& model,
                                          const gpu::Shape& shape, gpu::Lane lane);

// An F16 tensor 1 × channels × height × width.
std::unique_ptr<gpu::TensorBuffer> alloc(gpu::Backend& backend, int channels, int width, int height);

// The bytes of an RGB image uploaded into a 1 × 3 × h × w tensor, then read back after all the work queued on
// each lane (KernelOps::write_tensor, read_tensor: the same path on both backends).
void put(gpu::Backend& backend, const gpu::Tensor& tensor, const kernels::RgbImage& image);
kernels::RgbImage take(gpu::Backend& backend, const gpu::Tensor& tensor);

// Image index of a short anime scene (app::play::verdict_scene_frame, the frames of the player's verdict).
kernels::RgbImage scene_frame(int index, int width = kWidth, int height = kHeight);

// The images of a verdict pass (app/play/engines/verdict_probes.h), which must have run.
std::vector<kernels::RgbImage> images_of(std::expected<app::play::VerdictShots, Refusal> shots);

// The CUDA output against the Vulkan reference: global PSNR (peak 1.0) at least kMinDb and worst tile at
// least kTileMinDb, then the player's criteria, with its floor for the rows and columns of this network; the
// report row is written in every case.
void judge(const std::string& network, const kernels::RgbImage& reference, const kernels::RgbImage& cuda,
           double line_min_db = app::play::kKernelVerdictLineMinDb);

}  // namespace kirari::test::cross
