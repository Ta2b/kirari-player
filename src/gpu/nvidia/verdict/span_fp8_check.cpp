#include "gpu/nvidia/verdict/span_fp8_check.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <vector>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/span_fp8/forward.h"
#include "kernels/ref/half.h"

namespace kirari::gpu::cuda {
namespace {

// Frees the check's buffers whatever happens.
struct Buffers {
  void* input = nullptr;
  void* output = nullptr;
  cudaStream_t stream = nullptr;
  ~Buffers() {
    if (stream != nullptr) cudaStreamDestroy(stream);
    if (input != nullptr) cudaFree(input);
    if (output != nullptr) cudaFree(output);
  }
};

// A lost context comes up as DeviceLost (trial_cuda_refusal), as for the RIFE and TemporalFix checks: the
// caller only keeps this code to stop the loading instead of carrying on with a dead context.
std::unexpected<Refusal> failed(cudaError_t error, const char* step) {
  return std::unexpected(
      trial_cuda_refusal(error, std::format("native FP16 SPAN: trial at load ({})", step)));
}

std::size_t index(int c, int y, int x, int height, int width) {
  return (static_cast<std::size_t>(c) * static_cast<std::size_t>(height) + static_cast<std::size_t>(y)) *
             static_cast<std::size_t>(width) +
         static_cast<std::size_t>(x);
}

// The side × side crop of the check image, in FP16 for the card and in f32 for the processor (the same
// values). The exact corner of the output only reads the crop (span_fp8::exact_side): the rest of the frame
// stays zero on the card, without being filled nor sent.
void make_input(int side, std::vector<std::uint16_t>& image, std::vector<float>& crop) {
  image.resize(std::size_t{3} * static_cast<std::size_t>(side) * static_cast<std::size_t>(side));
  crop.resize(image.size());
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < side; ++y)
      for (int x = 0; x < side; ++x) {
        const std::uint16_t bits = kernels::ref::float_to_half(native_check_pattern(c, y, x));
        image[index(c, y, x, side, side)] = bits;
        crop[index(c, y, x, side, side)] = kernels::ref::half_to_float(bits);
      }
}

// The first exact × exact pixels of each plane of the output (3 × 2H × 2W, FP16), in f32.
std::expected<std::vector<float>, Refusal> read_corner(const void* output, int height, int width, int exact) {
  std::vector<std::uint16_t> bits(std::size_t{3} * static_cast<std::size_t>(exact) *
                                  static_cast<std::size_t>(exact));
  const std::size_t pitch = std::size_t{2} * static_cast<std::size_t>(width) * 2;
  const std::size_t plane = pitch * std::size_t{2} * static_cast<std::size_t>(height);
  for (int c = 0; c < 3; ++c)
    if (cudaError_t e = cudaMemcpy2D(
            bits.data() + index(c, 0, 0, exact, exact), static_cast<std::size_t>(exact) * 2,
            static_cast<const std::uint8_t*>(output) + static_cast<std::size_t>(c) * plane, pitch,
            static_cast<std::size_t>(exact) * 2, static_cast<std::size_t>(exact), cudaMemcpyDeviceToHost);
        e != cudaSuccess)
      return failed(e, "cudaMemcpy2D");
  std::vector<float> values(bits.size());
  std::ranges::transform(bits, values.begin(), kernels::ref::half_to_float);
  return values;
}

// PSNR (peak 1) of the card against the processor over the exact × exact corner; NaN if a value is not
// finite.
double corner_psnr(const std::vector<float>& gpu, const std::vector<float>& cpu, int side, int exact) {
  const int out = 2 * side;
  double sum = 0.0;
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < exact; ++y)
      for (int x = 0; x < exact; ++x) {
        const double d = double{gpu[index(c, y, x, exact, exact)]} - double{cpu[index(c, y, x, out, out)]};
        if (!std::isfinite(d)) return std::nan("");
        sum += d * d;
      }
  const double mse = sum / (3.0 * exact * exact);
  return mse <= 1e-20 ? 200.0 : 10.0 * std::log10(1.0 / mse);
}

}  // namespace

float native_check_pattern(int c, int y, int x) {
  const float fx = static_cast<float>(x), fy = static_cast<float>(y), fc = static_cast<float>(c);
  const float wave = 0.3F * std::sin(0.21F * fx + 0.13F * fy + 2.1F * fc) * std::cos(0.07F * fx - 0.17F * fy);
  const float step = ((x / 5 + y / 7 + c) % 2 == 0) ? 0.12F : -0.12F;
  const float ramp = 0.2F * static_cast<float>((x + 2 * y) % 64) / 63.0F;
  return std::clamp(0.4F + wave + step + ramp, 0.0F, 1.0F);
}

NativeReference native_reference(const span_fp8::Package& package, int height, int width) {
  NativeReference reference;
  reference.side = std::min({kNativeCheckSide, height, width}) / 2 * 2;
  reference.exact = std::min(span_fp8::exact_side(reference.side, static_cast<int>(package.blocks.size())),
                             2 * reference.side);
  if (reference.exact <= 0) return {};
  std::vector<float> crop;
  make_input(reference.side, reference.crop, crop);
  reference.output = span_fp8::forward(package, crop, reference.side, reference.side);
  return reference;
}

std::expected<std::optional<double>, Refusal> check_native(SpanFp8Net& net, const NativeReference& reference,
                                                           int height, int width) {
  const auto& [side, exact, image, cpu] = reference;
  if (exact <= 0) return std::nullopt;
  Buffers buffers;
  const std::size_t in_bytes =
      std::size_t{3} * static_cast<std::size_t>(height) * static_cast<std::size_t>(width) * 2;
  const std::size_t out_bytes = in_bytes * 4;
  if (cudaError_t e = device_malloc(&buffers.input, in_bytes); e != cudaSuccess)
    return failed(e, "cudaMalloc");
  if (cudaError_t e = device_malloc(&buffers.output, out_bytes); e != cudaSuccess)
    return failed(e, "cudaMalloc");
  if (cudaError_t e = cudaStreamCreateWithFlags(&buffers.stream, cudaStreamNonBlocking); e != cudaSuccess)
    return failed(e, "cudaStreamCreate");
  if (const auto e = cudaMemsetAsync(buffers.input, 0, in_bytes, buffers.stream); e != cudaSuccess)
    return failed(e, "cudaMemsetAsync");
  const std::size_t row = static_cast<std::size_t>(side) * 2, pitch = static_cast<std::size_t>(width) * 2;
  for (int c = 0; c < 3; ++c)
    if (const auto e =
            cudaMemcpy2DAsync(static_cast<std::uint8_t*>(buffers.input) + index(c, 0, 0, height, width) * 2,
                              pitch, image.data() + index(c, 0, 0, side, side), row, row,
                              static_cast<std::size_t>(side), cudaMemcpyHostToDevice, buffers.stream);
        e != cudaSuccess)
      return failed(e, "cudaMemcpy2DAsync");
  if (std::string why; !net.launch(buffers.stream, buffers.input, buffers.output, why))
    return refuse(RefusalCode::VendorCallFailed, "native FP16 SPAN: trial at load: " + why);
  if (cudaError_t e = cudaStreamSynchronize(buffers.stream); e != cudaSuccess) return failed(e, "run");
  auto gpu = read_corner(buffers.output, height, width, exact);
  if (!gpu) return std::unexpected(std::move(gpu.error()));
  const double psnr = corner_psnr(*gpu, cpu, side, exact);
  if (!(psnr >= kNativeCheckDb))
    return refuse(
        RefusalCode::VendorCallFailed,
        std::format("native FP16 SPAN: the card's output departs from the CPU computation ({:.1f} dB, "
                    "{:.0f} dB expected at least)",
                    psnr, kNativeCheckDb));
  return psnr;
}

}  // namespace kirari::gpu::cuda
