// kirari_span_fp8_run: runs the native FP16 SPAN of a weight package (gpu/span_fp8/package.h) or of the
// SPAN's ONNX itself on an image, with the player's own kernels, to judge the quality and measure the time;
// it serves no other purpose.
//
//   kirari_span_fp8_run PACKAGE|MODEL.onnx HEIGHT WIDTH INPUT.f32 OUTPUT.f32 [--bench N] [--reference]
//                    [--fp16] [--acc32] [--band N] [--shared-weights | --no-shared-weights]
//                    [--winograd-vertical | --winograd-unrolled | --winograd-second-direct |
//                     --winograd-direct-relu | --winograd-resident | --winograd-resident-runs |
//                     --no-winograd]
//                    [--compare]
//
// INPUT: 3×H×W float32 (NCHW, values from 0 to 1); OUTPUT: 3×2H×2W float32. --bench N: N launches timed in a
// CUDA graph, the median on standard output. --reference: the FP16 reference (nets/span/ref.h) instead of the
// kernels. Without an override, the bench takes the package's sums; --fp16 chooses f16 sums, --acc32 f32
// sums. --band N: in bands of N half-resolution rows (0: each layer over the whole image; without the option,
// SpanFp8Weights::band, the player's). --shared-weights, --no-shared-weights: the weights of each step in
// shared memory or not; without the option, the player's choice (SpanFp8Weights::shared_weights).
// --winograd-vertical: F(2,3) per pair of rows. --winograd-unrolled: the shape the player keeps
// for b8f64 at 1080p on the measurement card (unrolled, final gate and conv_cat fused, halos in L1);
// --winograd-vertical takes none of the three. --winograd-second-direct, --winograd-direct-relu: the shapes
// the player keeps for the Performance packages (b5f48) at 1080p, the second convolution of each block
// direct, then with the ReLU stores. --winograd-resident: F(4,3) × F(2,3) with the weights in registers,
// F(4,3) alone on an RTX 20, whatever the sums; --winograd-resident-runs: with f16 sums around the blocks too
// (from the RTX 30 on). --no-winograd or no option: direct convolutions. The player compares them at load
// time.
// --compare: the output is also computed by the FP16 reference (f32 sums) and the difference reported on
// standard output (PSNR, largest difference, non-finite values): a single launch judges both speed and
// accuracy.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <expected>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/nvidia/nets/span/net.h"
#include "gpu/nvidia/nets/span/ref.h"
#include "gpu/nvidia/nets/span/view.h"
#include "gpu/span_fp8/onnx_weights.h"
#include "gpu/span_fp8/package.h"

namespace {

using kirari::gpu::cuda::SpanFp8Net;
using kirari::gpu::span_fp8::size_refusal;

int fail(const std::string& what) {
  std::fprintf(stderr, "kirari_span_fp8_run: %s\n", what.c_str());
  return 2;
}

bool read_all(const char* path, std::vector<std::byte>& out) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) return false;
  out.resize(static_cast<std::size_t>(file.tellg()));
  file.seekg(0);
  file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
  return static_cast<bool>(file);
}

bool read_input(const char* path, std::size_t pixels, std::vector<__half>& input) {
  std::vector<std::byte> raw;
  if (!read_all(path, raw) || raw.size() != pixels * sizeof(float)) return false;
  input.resize(pixels);
  for (std::size_t i = 0; i < pixels; ++i) {
    float value = 0.F;
    std::memcpy(&value, raw.data() + i * sizeof(float), sizeof(float));
    input[i] = __float2half(value);
  }
  return true;
}

bool number(const char* text, int& value) {
  const std::string_view view(text);
  const auto [end, error] = std::from_chars(view.data(), view.data() + view.size(), value);
  return error == std::errc{} && end == view.data() + view.size();
}

struct Options {
  int bench = 0;
  bool reference = false;
  bool fp16 = false;
  kirari::gpu::cuda::SpanNativeSums sums = kirari::gpu::cuda::SpanNativeSums::F16;
  bool compare = false;
  int band = -1;  // --band; negative: the player's
  kirari::gpu::cuda::SpanSharedWeights shared_weights = kirari::gpu::cuda::SpanSharedWeights::Auto;
  kirari::gpu::cuda::SpanWinograd winograd = kirari::gpu::cuda::SpanWinograd::Auto;
};

// The options after the five arguments; empty if all of them parse, otherwise the first that does not.
std::string read_options(int argc, char* const* argv, Options& options) {
  for (int i = 6; i < argc; ++i) {
    const std::string_view option(argv[i]);
    if (option == "--reference") {
      options.reference = true;
    } else if (option == "--fp16") {
      options.fp16 = true;
    } else if (option == "--acc32") {
      options.sums = kirari::gpu::cuda::SpanNativeSums::F32;
    } else if (option == "--shared-weights") {
      options.shared_weights = kirari::gpu::cuda::SpanSharedWeights::On;
    } else if (option == "--no-shared-weights") {
      options.shared_weights = kirari::gpu::cuda::SpanSharedWeights::Off;
    } else if (option == "--winograd-vertical") {
      options.winograd = kirari::gpu::cuda::SpanWinograd::Vertical;
    } else if (option == "--winograd-unrolled") {
      options.winograd = kirari::gpu::cuda::SpanWinograd::VerticalUnrolled;
    } else if (option == "--winograd-second-direct") {
      options.winograd = kirari::gpu::cuda::SpanWinograd::VerticalSecondDirect;
    } else if (option == "--winograd-direct-relu") {
      options.winograd = kirari::gpu::cuda::SpanWinograd::VerticalDirectRelu;
    } else if (option == "--winograd-resident") {
      options.winograd = kirari::gpu::cuda::SpanWinograd::Resident;
    } else if (option == "--winograd-resident-runs") {
      options.winograd = kirari::gpu::cuda::SpanWinograd::ResidentRuns;
    } else if (option == "--no-winograd") {
      options.winograd = kirari::gpu::cuda::SpanWinograd::Off;
    } else if (option == "--compare") {
      options.compare = true;
    } else if ((option == "--bench" && i + 1 < argc && number(argv[i + 1], options.bench)) ||
               (option == "--band" && i + 1 < argc && number(argv[i + 1], options.band) &&
                options.band >= 0)) {
      ++i;  // the value of --bench or --band
    } else {
      return std::string(option);
    }
  }
  return {};
}

// A FP16 ".span8" package, or the SPAN's ONNX itself: there is nothing to derive to measure a model.
std::expected<kirari::gpu::span_fp8::Package, kirari::Refusal> load_package(const char* path) {
  if (std::string_view(path).ends_with(".onnx")) {
    auto package = kirari::gpu::span_fp8::package_from_onnx_file(path);
    if (package) package->fp16 = true;
    return package;
  }
  std::vector<std::byte> bytes;
  if (!read_all(path, bytes))
    return std::unexpected(kirari::Refusal{kirari::RefusalCode::FileUnreadable, "unreadable package"});
  auto package = kirari::gpu::span_fp8::parse(bytes);
  if (package && !package->fp16)
    return std::unexpected(
        kirari::Refusal{kirari::RefusalCode::FormatUnsupported, "FP8 package: only native FP16 is computed"});
  return package;
}

// The package's pointers, with the requested compute shape.
kirari::gpu::cuda::SpanFp8Weights weights_for(const kirari::gpu::span_fp8::Package& package,
                                              const Options& options) {
  kirari::gpu::cuda::SpanFp8Weights weights = kirari::gpu::cuda::span_fp8_view(package);
  if (options.fp16 || options.sums == kirari::gpu::cuda::SpanNativeSums::F32) weights.sums = options.sums;
  if (options.band >= 0) weights.band = options.band;
  weights.shared_weights = options.shared_weights;
  weights.winograd = options.winograd;
  return weights;
}

#define CU(call)                                                                                    \
  do {                                                                                              \
    const cudaError_t error_ = (call);                                                              \
    if (error_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(error_)); \
  } while (false)

// Why the device does not take these kernels; null if it does.
const char* device_refusal(const cudaDeviceProp& props) {
  return SpanFp8Net::supported_fp16_device(props.major, props.minor)
             ? nullptr
             : "device without native FP16 SPAN kernels";
}

// --compare: the output out (FP16 as float) against the FP16 reference with f32 sums, on standard output.
int compare_to_reference(const kirari::gpu::cuda::SpanFp8Weights& weights, int height, int width, void* input,
                         cudaStream_t stream, std::size_t pixels, const std::vector<float>& out) {
  kirari::gpu::cuda::SpanFp8Status status = kirari::gpu::cuda::SpanFp8Status::Ok;
  std::string why;
  const auto ref = kirari::gpu::cuda::SpanFp8Reference::create(weights, height, width, status, why);
  if (!ref) return fail(why);
  void* ref_out = nullptr;
  CU(cudaMalloc(&ref_out, pixels * 8));
  if (!ref->run(stream, input, ref_out, why)) return fail(why);
  CU(cudaStreamSynchronize(stream));
  std::vector<__half> ref_half(pixels * 4);
  CU(cudaMemcpy(ref_half.data(), ref_out, pixels * 8, cudaMemcpyDeviceToHost));
  CU(cudaFree(ref_out));
  double squared = 0.0, worst = 0.0;
  std::size_t nonfinite = 0;
  for (std::size_t i = 0; i < out.size(); ++i) {
    const double r = static_cast<double>(__half2float(ref_half[i]));
    const double d = static_cast<double>(out[i]) - r;
    if (!std::isfinite(d)) {
      ++nonfinite;
      continue;
    }
    squared += d * d;
    worst = std::max(worst, std::abs(d));
  }
  const double mse = squared / static_cast<double>(out.size());
  const double psnr = mse > 0.0 ? 10.0 * std::log10(1.0 / mse) : 999.0;
  std::printf("gap to the FP16 reference (f32 sums): %.2f dB, largest gap %.5f, non-finite %zu\n", psnr,
              worst, nonfinite);
  return 0;
}

// --bench N: N launches of the network in a CUDA graph, the median on standard output.
int bench_graph(SpanFp8Net& net, const kirari::gpu::cuda::SpanFp8Weights& weights, int bench, int height,
                int width, void* input, void* output, cudaStream_t stream) {
  std::string why;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  const bool queued = net.launch(stream, input, output, why);
  CU(cudaStreamEndCapture(stream, &graph));
  if (!queued) return fail(why);
  CU(cudaGraphInstantiate(&exec, graph, 0));
  for (int i = 0; i < 50; ++i) CU(cudaGraphLaunch(exec, stream));
  CU(cudaStreamSynchronize(stream));
  std::vector<cudaEvent_t> events(static_cast<std::size_t>(2 * bench));
  for (cudaEvent_t& e : events) CU(cudaEventCreate(&e));
  for (std::size_t i = 0; i < static_cast<std::size_t>(bench); ++i) {
    CU(cudaEventRecord(events[2 * i], stream));
    CU(cudaGraphLaunch(exec, stream));
    CU(cudaEventRecord(events[2 * i + 1], stream));
  }
  CU(cudaStreamSynchronize(stream));
  std::vector<float> ms(static_cast<std::size_t>(bench));
  for (std::size_t i = 0; i < ms.size(); ++i)
    CU(cudaEventElapsedTime(&ms[i], events[2 * i], events[2 * i + 1]));
  std::ranges::sort(ms);
  const bool f32 = weights.sums == kirari::gpu::cuda::SpanNativeSums::F32;
  const char* mode = f32 ? "native FP16 (f32 sums)" : "native FP16";
  std::printf("SPAN %s %dx%d: median %.3f ms, min %.3f ms over %d launches (CUDA graph)\n", mode, width,
              height, static_cast<double>(ms[ms.size() / 2]), static_cast<double>(ms.front()), bench);
  return 0;
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
int main(int argc, char* const* argv) {
  if (argc < 6)
    return fail("usage: kirari_span_fp8_run PACKAGE HEIGHT WIDTH INPUT.f32 OUTPUT.f32 [--bench N]");
  int height = 0, width = 0;
  if (!number(argv[2], height) || !number(argv[3], width)) return fail("unreadable height or width");
  Options options;
  if (const std::string bad = read_options(argc, argv, options); !bad.empty())
    return fail("unknown or unreadable option: " + bad);
  const int bench = options.bench;
  const bool reference_mode = options.reference;
  if (const std::string why = size_refusal(height, width); !why.empty()) return fail(why);

  const auto package = load_package(argv[1]);
  if (!package) return fail(package.error().detail);

  const auto weights = weights_for(*package, options);
  cudaDeviceProp props{};
  CU(cudaGetDeviceProperties(&props, 0));
  if (const char* why_not = device_refusal(props)) return fail(why_not);

  kirari::gpu::cuda::SpanFp8Status status = kirari::gpu::cuda::SpanFp8Status::Ok;
  std::string why;
  std::unique_ptr<kirari::gpu::cuda::SpanFp8Reference> reference;
  std::unique_ptr<SpanFp8Net> net;
  if (reference_mode) {
    reference = kirari::gpu::cuda::SpanFp8Reference::create(weights, height, width, status, why);
    if (!reference) return fail(why);
  } else {
    net = SpanFp8Net::create(weights, height, width, status, why);
    if (!net) return fail(why);
  }

  const std::size_t pixels =
      std::size_t{3} * static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  std::vector<__half> in_half;
  if (!read_input(argv[4], pixels, in_half)) return fail("input unreadable or of the wrong size");

  void *workspace = nullptr, *input = nullptr, *output = nullptr;
  CU(cudaMalloc(&workspace, net ? static_cast<std::size_t>(net->workspace_bytes()) : 1U));
  CU(cudaMalloc(&input, pixels * 2));
  CU(cudaMalloc(&output, pixels * 8));
  CU(cudaMemcpy(input, in_half.data(), pixels * 2, cudaMemcpyHostToDevice));
  cudaStream_t stream = nullptr;
  CU(cudaStreamCreate(&stream));
  if (reference) {
    if (!reference->run(stream, input, output, why)) return fail(why);
  } else {
    net->bind(workspace);
    if (!net->launch(stream, input, output, why)) return fail(why);
  }
  CU(cudaStreamSynchronize(stream));

  std::vector<__half> out_half(pixels * 4);
  CU(cudaMemcpy(out_half.data(), output, pixels * 8, cudaMemcpyDeviceToHost));
  std::vector<float> out(pixels * 4);
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = __half2float(out_half[i]);
  std::ofstream file(argv[5], std::ios::binary);
  file.write(reinterpret_cast<const char*>(out.data()),
             static_cast<std::streamsize>(out.size() * sizeof(float)));
  if (!file) return fail("output not written");

  if (options.compare && net)
    if (const int failed = compare_to_reference(weights, height, width, input, stream, pixels, out);
        failed != 0)
      return failed;
  if (bench > 0 && net) return bench_graph(*net, weights, bench, height, width, input, output, stream);
  return 0;
}
