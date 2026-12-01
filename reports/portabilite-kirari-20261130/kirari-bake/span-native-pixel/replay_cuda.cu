#include <algorithm>
#include <array>
#include <iostream>
#include <string_view>

#include "contract.h"
#include "gpu/cuda/backend/span_native_conv.cuh"

namespace {
namespace fs = std::filesystem;
namespace sn = kirari::gpu::cuda::span_native;
using kirari::gpu::cuda::RingPacking;
using namespace kirari::bake::pixel;

void check(cudaError_t status) {
  require(status == cudaSuccess, cudaGetErrorString(status));
}

template <class T>
class Buffer {
 public:
  explicit Buffer(const std::vector<T>& host) {
    check(cudaMalloc(&data_, host.size() * sizeof(T)));
    check(cudaMemcpy(data_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~Buffer() { (void)cudaFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  T* data() const { return data_; }

 private:
  T* data_ = nullptr;
};

class Surface {
 public:
  Surface(Shape shape, cudaChannelFormatDesc desc) : p_(shape) {
    check(cudaMallocArray(&array_, &desc, p_.surf_width, p_.surf_height, cudaArraySurfaceLoadStore));
    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array_;
    check(cudaCreateSurfaceObject(&object_, &resource));
  }
  ~Surface() {
    (void)cudaDestroySurfaceObject(object_);
    (void)cudaFreeArray(array_);
  }
  Surface(const Surface&) = delete;
  Surface& operator=(const Surface&) = delete;

  cudaSurfaceObject_t object() const { return object_; }
  template <class T>
  void upload(const std::vector<T>& source) const {
    const auto row = p_.surf_width * sizeof(T);
    check(cudaMemcpy2DToArray(array_, 0, 0, source.data(), row, row, p_.surf_height, cudaMemcpyHostToDevice));
  }
  template <class T>
  void download(std::vector<T>& result) const {
    const auto row = p_.surf_width * sizeof(T);
    check(
        cudaMemcpy2DFromArray(result.data(), row, array_, 0, 0, row, p_.surf_height, cudaMemcpyDeviceToHost));
  }

 private:
  Shape p_;
  cudaArray_t array_ = nullptr;
  cudaSurfaceObject_t object_ = 0;
};

void launch(const Shape& shape, const sn::Params& p) {
  const dim3 grid{(shape.width + sn::kTW - 1) / sn::kTW,
                  (shape.row_end - shape.row_begin + sn::kTH - 1) / sn::kTH};
  const auto shared = sn::smem_bytes(64, 48, 9);
  // clang-format off
  sn::conv_kernel<64, 48, 9, 1, sn::Src::kNhwc, sn::Mode::kPixel, false, sn::Acc::kF16>
      <<<grid, sn::kThreads, shared>>>(p);
  // clang-format on
  check(cudaGetLastError());
}

template <class T>
void ring(const fs::path& seed, cudaChannelFormatDesc format, RingPacking packing, Shape shape,
          sn::Params params, const fs::path& out) {
  const Surface surface(shape, format);
  auto pixels = load<T>(seed, shape.surf_width * shape.surf_height);
  surface.upload(pixels);
  params.surface = {.object = surface.object(), .packing = packing, .dither = shape.dither != 0};
  launch(shape, params);
  surface.download(pixels);
  save(out, pixels.data(), pixels.size() * sizeof(T));
}
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3 || argc == 5,
          "usage : replay_cuda FIXTURE --verify-pack | FIXTURE --local-authorized {planar|rgba16|rgb10a2} "
          "SORTIE");
  const fs::path folder(argv[1]);
  const auto shape = kirari::bake::pixel::shape(folder / "params.bin");
  const auto frame_words = shape.width * shape.height * 64;
  const auto source = load<std::uint16_t>(folder / "weight-cuda-source.f16", 9 * 64 * 48);
  const auto weights = load<std::uint32_t>(folder / "weights.u32", kWeights);
  require(sn::pack(source.data(), 48, 9, 64) == weights, "poids différents de span_native::pack");
  if (argc == 3 && std::string_view(argv[2]) == "--verify-pack") {
    std::cout << "mots_poids_cuda_exacts=" << weights.size() << '\n';
    return 0;
  }
  require(argc == 5 && std::string_view(argv[2]) == "--local-authorized" && !fs::exists(argv[4]),
          "mode explicite et nouvelle sortie requis");
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties, 0));
  constexpr std::array<unsigned char, 16> uuid{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                                               0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
  require(
      properties.major == 8 && properties.minor == 9 &&
          std::equal(uuid.begin(), uuid.end(), reinterpret_cast<const unsigned char*>(properties.uuid.bytes)),
      "RTX 4070 Ti du banc attendue");
  Buffer<std::uint16_t> stem(load<std::uint16_t>(folder / "stem.f16", frame_words));
  Buffer<std::uint32_t> packed(weights), mask(load<std::uint32_t>(folder / "mask.u32", mask_words(shape)));
  Buffer<float> bias(load<float>(folder / "bias.f32", 48));
  sn::Params p;
  p.in[0] = reinterpret_cast<const __half*>(stem.data());
  p.w = reinterpret_cast<const uint4*>(packed.data());
  p.bias = bias.data();
  p.fw = static_cast<int>(shape.width);
  p.fh = static_cast<int>(shape.height);
  p.y0 = static_cast<int>(shape.row_begin);
  p.y1 = static_cast<int>(shape.row_end);
  p.surf_w = static_cast<int>(shape.surf_width);
  p.surf_h = static_cast<int>(shape.surf_height);
  p.mask = shape.use_mask ? mask.data() : nullptr;

  const std::string_view sink(argv[3]);
  if (sink == "planar") {
    auto host = load<std::uint16_t>(folder / "seed-planar.f16", shape.width * shape.height * 48);
    Buffer<std::uint16_t> buffer(host);
    p.out = reinterpret_cast<__half*>(buffer.data());
    launch(shape, p);
    const auto bytes = host.size() * sizeof(host[0]);
    check(cudaMemcpy(host.data(), buffer.data(), bytes, cudaMemcpyDeviceToHost));
    save(argv[4], host.data(), bytes);
  } else if (sink == "rgba16") {
    ring<std::uint64_t>(folder / "seed-rgba16.u16", cudaCreateChannelDesc<ushort4>(), RingPacking::Rgba16,
                        shape, p, argv[4]);
  } else {
    require(sink == "rgb10a2", "format de sortie inconnu");
    ring<std::uint32_t>(folder / "seed-rgb10a2.u32", cudaCreateChannelDesc<unsigned>(), RingPacking::Rgb10a2,
                        shape, p, argv[4]);
  }
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
