// Sections: Key and file; Check at load time; Engine.
#include "gpu/nvidia/nets/artcnn/engine.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <system_error>
#include <utility>

#include "core/binary_file.h"
#include "core/utf8_path.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/cuda_warn.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/nvidia/verdict/span_fp8_check.h"
#include "gpu/span_fp8/package.h"
#include "kernels/ref/half.h"
#include "onnx/artcnn_native.h"

// --- Key and file ---

namespace kirari::gpu::cuda {
namespace {

// A shipped ArtCNN is 51 or 190 KB: beyond 64 MB, it is not one.
constexpr std::uintmax_t kMaxBytes = std::uintmax_t{64} << 20U;

}  // namespace

bool is_artcnn_native(const std::filesystem::path& path) {
  return path.extension() == onnx::kArtcnnNativeExtension;
}

std::expected<std::vector<std::byte>, Refusal> read_artcnn(const std::filesystem::path& path) {
  auto bytes = core::read_binary_file(path, kMaxBytes);
  if (bytes) return std::move(*bytes);
  const bool truncated = bytes.error().kind == core::BinaryReadError::Kind::Truncated;
  return refuse(RefusalCode::FileUnreadable,
                std::format("native ArtCNN: {} {}", core::to_utf8(path),
                            truncated ? "truncated while being read" : "unreadable"));
}

}  // namespace kirari::gpu::cuda

// --- Check at load time ---

namespace kirari::gpu::cuda {
namespace {

// Side of the top-left crop that the processor computes; the last 8 pixels of each cropped axis see the
// crop's border (seven 3 × 3 and the bilinear) and are not compared.
constexpr int kCheckSide = 64;
constexpr int kCheckMargin = 8;

std::size_t index(int c, int y, int x, int height, int width) {
  return (static_cast<std::size_t>(c) * static_cast<std::size_t>(height) + static_cast<std::size_t>(y)) *
             static_cast<std::size_t>(width) +
         static_cast<std::size_t>(x);
}

// Frees the check's buffers whatever happens.
struct Scratch {
  void* input = nullptr;
  void* output = nullptr;
  cudaStream_t stream = nullptr;
  Scratch() = default;
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
  ~Scratch() {
    if (stream != nullptr) cudaStreamDestroy(stream);
    if (input != nullptr) cudaFree(input);
    if (output != nullptr) cudaFree(output);
  }
};

std::unexpected<Refusal> failed(cudaError_t error, const char* step) {
  return std::unexpected(trial_cuda_refusal(error, std::format("native ArtCNN: trial at load ({})", step)));
}

// The check image (native_check_pattern) goes through net on the card; its corner is compared with the
// processor's computation on the crop. Returns the PSNR; refusal under kArtcnnCheckDb or on a non-finite
// value.
std::expected<double, Refusal> check(const ArtcnnNet& net, const onnx::ArtcnnNative& model, int height,
                                     int width, void* workspace) {
  const int side_h = std::min(kCheckSide, height), side_w = std::min(kCheckSide, width);
  // A crop that covers the whole axis has no inner border: everything there is compared.
  const int exact_h = 2 * (side_h == height ? side_h : side_h - kCheckMargin);
  const int exact_w = 2 * (side_w == width ? side_w : side_w - kCheckMargin);
  // Only the crop is filled and sent: the compared corner does not read beyond it, the rest stays zero.
  std::vector<std::uint16_t> image(index(3, 0, 0, side_h, side_w));
  std::vector<float> crop(image.size());
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < side_h; ++y)
      for (int x = 0; x < side_w; ++x) {
        const std::uint16_t bits = kernels::ref::float_to_half(native_check_pattern(c, y, x));
        image[index(c, y, x, side_h, side_w)] = bits;
        crop[index(c, y, x, side_h, side_w)] = kernels::ref::half_to_float(bits);
      }
  Scratch s;
  const std::size_t in_bytes = index(3, 0, 0, height, width) * 2, out_bytes = in_bytes * 4;
  if (cudaError_t e = cudaMalloc(&s.input, in_bytes); e != cudaSuccess) return failed(e, "cudaMalloc");
  if (cudaError_t e = cudaMalloc(&s.output, out_bytes); e != cudaSuccess) return failed(e, "cudaMalloc");
  if (cudaError_t e = cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking); e != cudaSuccess)
    return failed(e, "cudaStreamCreate");
  if (cudaError_t e = cudaMemsetAsync(s.input, 0, in_bytes, s.stream); e != cudaSuccess)
    return failed(e, "cudaMemsetAsync");
  const std::size_t row = static_cast<std::size_t>(side_w) * 2,
                    in_pitch = static_cast<std::size_t>(width) * 2;
  for (int c = 0; c < 3; ++c)
    if (cudaError_t e =
            cudaMemcpy2DAsync(static_cast<unsigned char*>(s.input) + index(c, 0, 0, height, width) * 2,
                              in_pitch, image.data() + index(c, 0, 0, side_h, side_w), row, row,
                              static_cast<std::size_t>(side_h), cudaMemcpyHostToDevice, s.stream);
        e != cudaSuccess)
      return failed(e, "cudaMemcpy2DAsync");
  if (cudaError_t e = net.launch(s.stream, s.input, s.output, workspace); e != cudaSuccess)
    return failed(e, "launch");
  if (cudaError_t e = cudaStreamSynchronize(s.stream); e != cudaSuccess) return failed(e, "run");
  std::vector<std::uint16_t> corner(index(3, 0, 0, exact_h, exact_w));
  const std::size_t pitch = std::size_t{4} * static_cast<std::size_t>(width);  // 2W pixels FP16
  const std::size_t plane = pitch * std::size_t{2} * static_cast<std::size_t>(height);
  for (int c = 0; c < 3; ++c)
    if (cudaError_t e = cudaMemcpy2D(
            corner.data() + index(c, 0, 0, exact_h, exact_w), static_cast<std::size_t>(exact_w) * 2,
            static_cast<const unsigned char*>(s.output) + static_cast<std::size_t>(c) * plane, pitch,
            static_cast<std::size_t>(exact_w) * 2, static_cast<std::size_t>(exact_h), cudaMemcpyDeviceToHost);
        e != cudaSuccess)
      return failed(e, "cudaMemcpy2D");
  const std::vector<float> cpu = onnx::artcnn_forward(model, crop, side_h, side_w);
  double sum = 0.0;
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < exact_h; ++y)
      for (int x = 0; x < exact_w; ++x) {
        const double d = double{kernels::ref::half_to_float(corner[index(c, y, x, exact_h, exact_w)])} -
                         double{cpu[index(c, y, x, 2 * side_h, 2 * side_w)]};
        if (!std::isfinite(d))
          return refuse(RefusalCode::VendorCallFailed,
                        "native ArtCNN: non-finite output in the trial at load");
        sum += d * d;
      }
  const double mse = sum / (3.0 * exact_h * exact_w);
  const double psnr = mse <= 1e-20 ? 200.0 : 10.0 * std::log10(1.0 / mse);
  if (!(psnr >= kArtcnnCheckDb))
    return refuse(RefusalCode::VendorCallFailed,
                  std::format("native ArtCNN: the card's output departs from the CPU computation ({:.1f} dB, "
                              "{:.0f} dB expected at least)",
                              psnr, kArtcnnCheckDb));
  return psnr;
}

// The layers for the kernels: the luma folded into the first (3 → C, weights w · luma[c], exact in real
// numbers), the rest as is.
ArtcnnLayers kernel_layers(const onnx::ArtcnnNative& model) {
  ArtcnnLayers out;
  for (std::size_t i = 0; i < out.conv.size(); ++i) {
    const onnx::RifeNativeLayer& from = model.layers[i];
    RifeNativeConv& to = out.conv[i];
    to.cin = from.cin;
    to.cout = from.cout;
    to.weights = from.weights;
    to.bias = from.bias;
    to.slope = from.slope;
  }
  RifeNativeConv& first = out.conv[0];
  first.cin = 3;
  first.weights.clear();
  for (const float w : model.layers[0].weights)  // [cout][9][1] to [cout][9][3]
    for (const float l : model.luma) first.weights.push_back(w * l);
  out.luma = model.luma;
  out.low = model.low;
  out.high = model.high;
  return out;
}

}  // namespace
}  // namespace kirari::gpu::cuda

// --- Engine ---

namespace kirari::gpu::cuda {

std::expected<std::unique_ptr<ArtcnnEngine>, Refusal> ArtcnnEngine::load(
    const std::filesystem::path& path, std::uint32_t crc, int height, int width,
    const std::shared_ptr<SharedActivations>& shared) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "native ArtCNN: activation area missing");
  auto bytes = read_artcnn(path);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  if (span_fp8::crc32(*bytes) != crc)
    return refuse(RefusalCode::GraphInvalid, "native ArtCNN: file rewritten since its build");
  auto model = onnx::artcnn_native(*bytes);
  if (!model) return std::unexpected(std::move(model.error()));
  std::unique_ptr<ArtcnnEngine> engine(new ArtcnnEngine());
  std::string why;
  cudaError_t failure = cudaSuccess;
  engine->net_ = ArtcnnNet::create(kernel_layers(*model), height, width, why, failure);
  // A refused upload keeps its code (GpuMemoryExhausted…), so that the fallback can free memory.
  if (!engine->net_ && failure != cudaSuccess)
    return std::unexpected(cuda_refusal(failure, "native ArtCNN: weight upload"));
  if (!engine->net_) return refuse(RefusalCode::FormatUnsupported, why);
  engine->inputs_ = {model->input};
  engine->outputs_ = {model->output};
  engine->input_ = Shape{.dims = {1, 3, height, width}};
  engine->output_ = Shape{.dims = {1, 3, std::int64_t{2} * height, std::int64_t{2} * width}};
  engine->channels_ = model->channels;
  const std::int64_t need = engine->net_->workspace_bytes();
  if (shared->bytes() < need) {
    // Checked on a private zone first: a refused ArtCNN does not leave the lane's zone enlarged.
    void* own = nullptr;
    if (cudaError_t e = cudaMalloc(&own, static_cast<std::size_t>(need)); e != cudaSuccess)
      return failed(e, "cudaMalloc");
    auto db = check(*engine->net_, *model, height, width, own);
    cuda_warn(cudaFree(own), "cudaFree");
    if (!db) return std::unexpected(std::move(db.error()));
    engine->check_db_ = *db;
    if (auto ok = shared->reserve(need); !ok) return std::unexpected(std::move(ok.error()));
    return engine;
  }
  if (auto ok = shared->reserve(need); !ok) return std::unexpected(std::move(ok.error()));
  // The lanes finish before the check on its private stream, which writes into the zone.
  if (cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) return failed(e, "cudaDeviceSynchronize");
  shared->used(engine.get(), need);
  auto db = check(*engine->net_, *model, height, width, shared->data());
  if (!db) return std::unexpected(std::move(db.error()));
  engine->check_db_ = *db;
  return engine;
}

std::expected<void, Refusal> ArtcnnEngine::enqueue(cudaStream_t stream,
                                                   const std::shared_ptr<SharedActivations>& arena,
                                                   std::span<const Tensor> inputs,
                                                   std::span<const Tensor> outputs) {
  if (inputs.size() != 1 || outputs.size() != 1)
    return refuse(RefusalCode::ShapeInvalid, "native ArtCNN: one input and one output expected");
  const Tensor& in = inputs[0];
  const Tensor& out = outputs[0];
  if (in.type != TensorType::F16 || !(in.shape == input_) || out.type != TensorType::F16 ||
      !(out.shape == output_))
    return refuse(RefusalCode::ShapeInvalid,
                  "native ArtCNN: tensors of a shape or type different from the engine");
  if (!arena) return refuse(RefusalCode::GraphInvalid, "native ArtCNN: activation area missing");
  const std::int64_t need = net_->workspace_bytes();
  if (auto ok = arena->reserve(need); !ok) return ok;
  arena->used(this, need);  // the bottom of the zone, like a whole engine
  // NOLINTBEGIN(performance-no-int-to-ptr): a tensor carries its CUDA address as an integer
  const auto* source = reinterpret_cast<const void*>(in.handle + in.offset);
  auto* target = reinterpret_cast<void*>(out.handle + out.offset);
  // NOLINTEND(performance-no-int-to-ptr)
  if (cudaError_t e = net_->launch(stream, source, target, arena->data()); e != cudaSuccess)
    return std::unexpected(cuda_refusal(e, "native ArtCNN"));
  return {};
}

}  // namespace kirari::gpu::cuda
