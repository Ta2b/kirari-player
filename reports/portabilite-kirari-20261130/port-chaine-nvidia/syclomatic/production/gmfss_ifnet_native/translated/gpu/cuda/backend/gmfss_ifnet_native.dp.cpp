#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>

#include "gpu/cuda/backend/gmfss_ifnet_native.h"
#include "gpu/cuda/backend/rife_native_layer.h"
#include "gpu/cuda/backend/warp_lib.dp.hpp"

namespace kirari::gpu::cuda {
namespace {

constexpr int kPitchIn = 16;
constexpr int kPitchOut = 24;
constexpr int kThreads = 128;

struct Images {
  const sycl::half* a;
  const sycl::half* b;
  const sycl::half* time;
  int h;
  int w;
};

struct Blocks {
  const sycl::half* out[4];
};

// La transposée écrit 24 canaux HWC. PixelShuffle CRD relit quatre de ces canaux par plan.
float shuffled(const sycl::half* out, int x, int y, int width, int c) {
  const int phase = 2 * (y & 1) + (x & 1);
  const auto p = static_cast<std::size_t>(y / 2) * (width / 2) + x / 2;
  return sycl::vec<sycl::half, 1>(out[p * kPitchOut + 4 * c + phase])
      .convert<float, sycl::rounding_mode::automatic>()[0];
}

struct Relift {
  warp::Axis x[4];
  warp::Axis y[4];
  int widths[4];
};

template <int Count>
Relift relift(int x, int y, int w, int h) {
  Relift r;
#pragma unroll
  for (int k = 0; k < Count; ++k) {
    const int d = 8 >> k;
    r.widths[k] = w / d;
    r.x[k] = warp::coarse_axis(x, 1.F / d, r.widths[k]);
    r.y[k] = warp::coarse_axis(y, 1.F / d, h / d);
  }
  return r;
}

template <int Count>
float accumulated(const Blocks& blocks, const Relift& r, int c) {
  float flow = 0.F;
#pragma unroll
  for (int k = 0; k < Count; ++k) {
    const warp::Axis ax = r.x[k], ay = r.y[k];
    const sycl::half* src = blocks.out[k];
    const int w = r.widths[k];
    const float resized = warp::rounded(
        warp::lerp2(shuffled(src, ax.i0, ay.i0, w, c), shuffled(src, ax.i1, ay.i0, w, c),
                    shuffled(src, ax.i0, ay.i1, w, c), shuffled(src, ax.i1, ay.i1, w, c), ax, ay));
    const float delta = c == 4 ? resized : warp::rounded(resized * static_cast<float>(8 >> k));
    flow = k == 0 ? delta : warp::rounded(flow + delta);
  }
  return flow;
}

// La grille de l'ONNX est en FP32 : [−1, 1], align_corners et bord répété.
float grid_position(int p, float flow, int size) {
  const float denom = static_cast<float>(size - 1);
  /*
  DPCT1013:24: The rounding mode could not be specified and the generated code may have different accuracy
  than the original code. Verify the correctness. SYCL math built-in function rounding mode is aligned with
  OpenCL C 1.2 standard.
  */
  const float grid = static_cast<float>(p) * 2.F / denom + -1.F;
  /*
  DPCT1013:25: The rounding mode could not be specified and the generated code may have different accuracy
  than the original code. Verify the correctness. SYCL math built-in function rounding mode is aligned with
  OpenCL C 1.2 standard.
  */
  const float displaced = grid + flow / (denom * .5F);
  /*
  DPCT1013:26: The rounding mode could not be specified and the generated code may have different accuracy
  than the original code. Verify the correctness. SYCL math built-in function rounding mode is aligned with
  OpenCL C 1.2 standard.
  */
  return displaced + 1.F * .5F * denom;
}

template <int Count>
warp::Tap motion_tap(const Images& im, const Blocks& blocks, const Relift& r, int x, int y,
                                int source) {
  const int c = 2 * source;
  const float u = grid_position(x, accumulated<Count>(blocks, r, c), im.w);
  const float v = grid_position(y, accumulated<Count>(blocks, r, c + 1), im.h);
  return warp::tap_at(0, 0, u, v, {0, 0, im.w, im.h});
}

// Resize demi-pixel par un entier pair : seuls les quatre pixels autour du centre contribuent.
template <int K>
/*
DPCT1110:8: The total declared local variable size in device function ifnet_input exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void ifnet_input(Images im, Blocks blocks, sycl::half* out) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  constexpr int d = 8 >> K;
  const int w = im.w / d, h = im.h / d;
  const int p =
      static_cast<int>(item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2));
  if (p >= w * h) return;
  const int x0 = (p % w) * d + (d - 1) / 2;
  const int y0 = (p / w) * d + (d - 1) / 2;
  const int plane = im.h * im.w;
  float sum[12]{};
  const sycl::half* source[]{im.a, im.b};
  constexpr int taps = d == 1 ? 1 : 4;
#pragma unroll
  for (int j = 0; j < taps; ++j) {
    const int x = x0 + (j & 1), y = y0 + (j >> 1);
    if constexpr (K == 0) {
#pragma unroll
      for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int c = 0; c < 3; ++c) sum[3 * s + c] +=
            sycl::vec<sycl::half, 1>(source[s][c * plane + y * im.w + x])
                .convert<float, sycl::rounding_mode::automatic>()[0];
    } else {
      const Relift r = relift<K>(x, y, im.w, im.h);
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int c = 2 * s;
        const float u = accumulated<K>(blocks, r, c);
        const float v = accumulated<K>(blocks, r, c + 1);
        const warp::Tap t =
            warp::tap_at(0, 0, grid_position(x, u, im.w), grid_position(y, v, im.h), {0, 0, im.w, im.h});
#pragma unroll
        for (int rgb = 0; rgb < 3; ++rgb)
          sum[3 * s + rgb] += warp::rounded(warp::bilinear(source[s] + rgb * plane, t, im.w));
        sum[8 + c] += u;
        sum[9 + c] += v;
      }
      sum[7] += accumulated<K>(blocks, r, 4);
    }
  }
  sycl::half* to = out + static_cast<std::size_t>(p) * kPitchIn;
#pragma unroll
  for (int c = 0; c < 6; ++c)
      to[c] = sycl::vec<float, 1>(sum[c] / taps).convert<sycl::half, sycl::rounding_mode::rte>()[0];
  to[6] = *im.time;
  if constexpr (K > 0) {
    to[7] = sycl::vec<float, 1>(sum[7] / taps).convert<sycl::half, sycl::rounding_mode::rte>()[0];
#pragma unroll
    for (int c = 8; c < 12; ++c) to[c] = sycl::vec<float, 1>(warp::rounded(sum[c] / taps) / d)
                                             .convert<sycl::half, sycl::rounding_mode::rte>()[0];
  }
#pragma unroll
  for (int c = K == 0 ? 7 : 12; c < kPitchIn; ++c)
      to[c] = sycl::vec<float, 1>(0.F).convert<sycl::half, sycl::rounding_mode::rte>()[0];
}

/*
DPCT1110:9: The total declared local variable size in device function ifnet_output exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void ifnet_output(Images im, Blocks blocks, sycl::half* out) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int p =
      static_cast<int>(item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2));
  const int plane = im.h * im.w;
  if (p >= plane) return;
  const int x = p % im.w, y = p / im.w;
  const Relift r = relift<4>(x, y, im.w, im.h);
  const warp::Tap a = motion_tap<4>(im, blocks, r, x, y, 0);
  const warp::Tap b = motion_tap<4>(im, blocks, r, x, y, 1);
  const float alpha = warp::rounded(1.F / (1.F + sycl::native::exp(-accumulated<4>(blocks, r, 4))));
  const float beta = warp::rounded(1.F - alpha);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int offset = c * plane;
    const float l = warp::rounded(warp::bilinear(im.a + offset, a, im.w));
    const float r = warp::rounded(warp::bilinear(im.b + offset, b, im.w));
    out[offset + p] = sycl::vec<float, 1>(warp::rounded(l * alpha) + warp::rounded(r * beta))
                          .convert<sycl::half, sycl::rounding_mode::rte>()[0];
  }
}

class Ifnet final : public GmfssIfnetNative {
 public:
  Ifnet(std::unique_ptr<RifeNativeNet> net, int h, int w) : net_(std::move(net)), h_(h), w_(w) {}

  dpct::err0 allocate() try {
    dpct::err0 result = workspace_.allocate(static_cast<std::size_t>(net_->workspace_bytes()));
    /*
    DPCT1001:27: The statement could not be removed.
    */
    /*
    DPCT1000:28: Error handling if-stmt was detected but could not be rewritten.
    */
    if (result != 0) return result;
    const auto plane = static_cast<std::size_t>(h_) * w_;
    result = input_.allocate(plane * kPitchIn * sizeof(sycl::half));
    for (std::size_t k = 0; k < out_.size() && result == 0; ++k) {
      const int d = 2 * RifeNativeNet::kIfnetScales[k];
      result = out_[k].allocate((plane / (d * d)) * kPitchOut * sizeof(sycl::half));
    }
    return result;
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }

  dpct::err0 run(dpct::queue_ptr stream, const void* a, const void* b, const void* time,
                 void* out) const override try {
    if (a == nullptr || b == nullptr || time == nullptr || out == nullptr) return 1;
    const Images im{static_cast<const sycl::half*>(a), static_cast<const sycl::half*>(b),
                    static_cast<const sycl::half*>(time), h_, w_};
    const Blocks blocks{{out_[0].as<sycl::half>(), out_[1].as<sycl::half>(), out_[2].as<sycl::half>(),
                         out_[3].as<sycl::half>()}};
    dpct::err0 result = block<0>(stream, im, blocks);
    if (result == 0) result = block<1>(stream, im, blocks);
    if (result == 0) result = block<2>(stream, im, blocks);
    if (result == 0) result = block<3>(stream, im, blocks);
    /*
    DPCT1001:29: The statement could not be removed.
    */
    /*
    DPCT1000:30: Error handling if-stmt was detected but could not be rewritten.
    */
    if (result != 0) return result;
        {
            dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

            stream->parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for(w_ * h_)) * sycl::range<3>(1, 1, kThreads),
                                  sycl::range<3>(1, 1, kThreads)),
                [=](sycl::nd_item<3> item_ct1) {
                    ifnet_output(im, blocks, static_cast<sycl::half*>(out));
                });
        }
    /*
    DPCT1010:31: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError
    function call was replaced with 0. You need to rewrite this code.
    */
    return 0;
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }

 private:
  static int blocks_for(int elements) { return (elements + kThreads - 1) / kThreads; }

  template <int K>
  dpct::err0 block(dpct::queue_ptr stream, const Images& im, const Blocks& blocks) const try {
    constexpr int d = RifeNativeNet::kIfnetScales[K];
    auto* x = input_.as<sycl::half>();
        {
            dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

            stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, blocks_for((w_ / d) * (h_ / d))) *
                                                       sycl::range<3>(1, 1, kThreads),
                                                   sycl::range<3>(1, 1, kThreads)),
                                 [=](sycl::nd_item<3> item_ct1) {
                                     ifnet_input<K>(im, blocks, x);
                                 });
        }
    /*
    DPCT1010:34: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError
    function call was replaced with 0. You need to rewrite this code.
    */
    const dpct::err0 result = 0;
    /*
    DPCT1001:32: The statement could not be removed.
    */
    /*
    DPCT1000:33: Error handling if-stmt was detected but could not be rewritten.
    */
    if (result != 0) return result;
    return net_->block(stream, K, x, out_[K].as<void>(), workspace_.as<void>(), nullptr, nullptr);
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }

  std::unique_ptr<RifeNativeNet> net_;
  int h_;
  int w_;
  rife_native::Buffer workspace_, input_;
  std::array<rife_native::Buffer, 4> out_;
};

}  // namespace

std::unique_ptr<GmfssIfnetNative> GmfssIfnetNative::create(const std::array<RifeNativePiece, 4>& pieces,
                                                           int height, int width, dpct::queue_ptr stream,
                                                           std::string& error) try {
  auto net = RifeNativeNet::create_ifnet(pieces, height, width, stream, error);
  if (!net) return nullptr;
  auto ifnet = std::make_unique<Ifnet>(std::move(net), height, width);
  /*
  DPCT1000:36: Error handling if-stmt was detected but could not be rewritten.
  */
  if (const dpct::err0 result = ifnet->allocate(); result != 0) {
    /*
    DPCT1009:37: SYCL reports errors using exceptions and does not use error codes. Please replace the
    "get_error_string_dummy(...)" with a real error-handling function.
    */
    /*
    DPCT1001:35: The statement could not be removed.
    */
    error = dpct::get_error_string_dummy(result);
    return nullptr;
  }
  return ifnet;
}
catch (sycl::exception const& exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}  // namespace kirari::gpu::cuda
