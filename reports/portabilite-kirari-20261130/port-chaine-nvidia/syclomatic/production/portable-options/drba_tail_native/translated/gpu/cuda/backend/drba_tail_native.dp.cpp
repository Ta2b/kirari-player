#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/cuda/backend/drba_tail_native.h"
#include "gpu/cuda/backend/drba_tail_wino.dp.hpp"
#include "gpu/cuda/backend/rife_native_layer.h"

namespace kirari::gpu::cuda {
namespace {

namespace rn = rife_native;
constexpr int kWidth = 120;
constexpr int kHeight = 68;
constexpr int kChannels = 96;
constexpr int kPackedInput = 112;
constexpr int kMidChannels = 48;
constexpr int kFlowAndMask = 20;
constexpr int kFixedChannels = 48;
constexpr std::size_t kMiddleBytes = 4U * kWidth * kHeight * kMidChannels * sizeof(sycl::half);
constexpr std::size_t kStateBytes = kWidth * kHeight * kChannels * sizeof(sycl::half);
constexpr std::size_t kCacheOffset = kMiddleBytes + 2U * kStateBytes;

// La première couche somme les 48 canaux fixes en premier. Sauver ses fragments
// FP32 avant les prises mobiles permet de reprendre la même suite de MMA, au
// même arrondi. Le cache n'a besoin d'être relu que si le moteur a déjà gardé
// les images de la paire.
template <bool Reuse>
/*
DPCT1110:12: The total declared local variable size in device function conv_with_cache exceeds 128 bytes and
may cause high register pressure. Consult with your hardware vendor to find the total register size available
and adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void conv_with_cache(rn::Params p, sycl::float4* cache, const sycl::nd_item<3>& item_ct1,
                     uint8_t* dpct_local) {
  constexpr int Kc = 16, CT = 48, Rows = 1, S = 2, KH = 3;
  using Geometry = rn::Geometry<KH, S, Rows>;
  auto raw = (unsigned char*)dpct_local;
  auto* const tile = reinterpret_cast<sycl::half*>(raw);
  const int thread = static_cast<int>(item_ct1.get_local_id(2)), warp = thread / 32, lane = thread % 32;
  const int ty = static_cast<int>(item_ct1.get_group(1)) * Geometry::kTH,
            tx = static_cast<int>(item_ct1.get_group(2)) * rn::kTW;
  const int z = static_cast<int>(item_ct1.get_group(0));
  const int kcs = p.cin / 16;
  const auto* weights = p.w + static_cast<long>(z) * KH * KH * kcs * (CT / 16) * 32;
  const auto block = (static_cast<std::size_t>(item_ct1.get_group(0)) * item_ct1.get_group_range(1) +
                      item_ct1.get_group(1)) *
                         item_ct1.get_group_range(2) +
                     item_ct1.get_group(2);
  auto* const partial = cache + (12 * block * rn::kThreads) + thread;
  rn::Frag<rn::Acc::kF32> acc[2][6];
#pragma unroll
  for (int f = 0; f < 2; ++f) {
#pragma unroll
    for (int n = 0; n < 6; ++n) {
      if constexpr (!Reuse) {
        acc[f][n].clear();
      } else {
        /*
        DPCT1098:34: The '*' expression is used instead of the __ldg call. These two expressions do not
        provide the exact same functionality. Check the generated code for potential precision and/or
        performance issues.
        */
        const auto a = *(partial + (6 * f + n) * rn::kThreads);
        acc[f][n].r[0] = a.x();
        acc[f][n].r[1] = a.y();
        acc[f][n].r[2] = a.z();
        acc[f][n].r[3] = a.w();
      }
    }
  }
  constexpr int kFixedChunks = kFixedChannels / Kc;
  const int begin = Reuse ? kFixedChunks : 0;
#pragma unroll 1
  for (int q = begin; q < kcs; ++q) {
    /*
    DPCT1118:14: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:38: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    if (q != begin) item_ct1.barrier();
    rn::load_nhwc<Kc, S, Geometry::kIR, Geometry::kIC, false>(tile, p, q * Kc, ty * S - 1, tx * S - 1,
                                                              item_ct1);
    rn::cp_async_wait_all();
    /*
    DPCT1118:13: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:37: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    rn::accumulate<Kc, CT, KH, S, Rows, rn::Acc::kF32, false>(acc, tile, weights, q, kcs, 0, 9, warp, lane,
                                                              item_ct1);
    if constexpr (!Reuse) {
      if (q + 1 == kFixedChunks) {
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
          for (int n = 0; n < 6; ++n) {
            const auto& a = acc[f][n].r;
            partial[(6 * f + n) * rn::kThreads] = sycl::float4(a[0], a[1], a[2], a[3]);
          }
      }
    }
  }
  /*
  DPCT1065:35: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  rn::stage<CT, Rows, rn::Acc::kF32>(acc, tile, p.bias + z * CT, warp, lane);
  /*
  DPCT1065:36: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  rn::store<CT, Rows, rn::Out::kNhwc>(tile, p, ty, tx, 0, z * CT, item_ct1);
}

template <class T>
dpct::err0 upload_sync(rn::Buffer& buffer, const std::vector<T>& values, dpct::queue_ptr stream) try {
  const auto status = buffer.upload(values.data(), values.size() * sizeof(T), stream);
  return status == 0 ? DPCT_CHECK_ERROR(stream->wait()) : status;
}
catch (sycl::exception const& exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

struct Boundary {
  rn::Layer layer;
  dpct::err0 prepare(const RifeNativeConv& description, dpct::queue_ptr stream, int height, int width,
                     int in_pitch, int out_pitch) try {
    auto conv = description;
    if (conv.transposed) {
      // DepthToSpace ne fournit que les quatre flots et le masque au warp
      // final.
      conv.cout = kFlowAndMask;
      conv.weights.resize(static_cast<std::size_t>(conv.cout) * 16U * static_cast<std::size_t>(conv.cin));
      conv.bias.resize(static_cast<std::size_t>(conv.cout));
    }
    layer.kind = conv.transposed ? rn::Kind::kPhase : rn::Kind::kHalf;
    layer.ih = height;
    layer.iw = width;
    layer.in_ld = in_pitch;
    layer.out_ch = conv.cout;
    layer.out_ld = out_pitch;
    layer.cin = (conv.cin + 15) / 16 * 16;
    layer.oh = conv.transposed ? height : height / 2;
    layer.ow = conv.transposed ? width : width / 2;
    const auto dense = rn::dense_weights(conv, layer.kind, layer.cin);
    const int ct = conv.transposed ? 32 : 48;
    const int rows = conv.transposed ? 2 : 1;
    layer.sums = RifeNativeSums::kF32;
    layer.phases = dense.phases;
    layer.cout = dense.cout;
    layer.tiles = dense.cout / ct;
    layer.grid = dpct::dim3(static_cast<unsigned>((layer.ow + rn::kTW - 1) / rn::kTW),
                            static_cast<unsigned>((layer.oh + rn::kWarps * rows - 1) / (rn::kWarps * rows)),
                            static_cast<unsigned>(dense.phases * layer.tiles));
    layer.smem = rn::smem_bytes(16, ct, rn::kernel_size(layer.kind), rn::stride_of(layer.kind), rows);
    if (conv.transposed) layer.launch = rn::pick_for(layer.sums, layer.kind, 16, ct, rows);
    const auto packed = rn::packed_weights(dense, ct);
    const auto slopes = conv.slope;
    /*
    DPCT1001:39: The statement could not be removed.
    */
    /*
    DPCT1000:40: Error handling if-stmt was detected but could not be rewritten.
    */
    if (auto result = upload_sync(layer.w, packed, stream); result != 0) return result;
    /*
    DPCT1001:41: The statement could not be removed.
    */
    /*
    DPCT1000:42: Error handling if-stmt was detected but could not be rewritten.
    */
    if (auto result = upload_sync(layer.bias, dense.bias, stream); result != 0) return result;
    if (!slopes.empty()) {
      /*
      DPCT1001:43: The statement could not be removed.
      */
      /*
      DPCT1000:44: Error handling if-stmt was detected but could not be rewritten.
      */
      if (auto result = upload_sync(layer.slope, slopes, stream); result != 0) return result;
    }
    return 0;
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }

  rn::Params params(const sycl::half* input, sycl::half* output) const {
    return {.in = input,
            .in_ld = layer.in_ld,
            .ih = layer.ih,
            .iw = layer.iw,
            .out = output,
            .out_ld = layer.out_ld,
            .out_ch = layer.out_ch,
            .oh = layer.oh,
            .ow = layer.ow,
            .w = layer.w.as<const sycl::uint4>(),
            .bias = layer.bias.as<const float>(),
            .slope = layer.slope.as<const float>(),
            .cin = layer.cin,
            .tiles = layer.tiles};
  }
};

struct Residual {
  rn::Buffer weights, bias, scale;
};

bool compatible_recipe(std::span<const RifeNativeConv> layers) {
  return layers.size() == 11 && layers.front().cin == 109 && layers.front().cout == kMidChannels &&
         layers[1].cin == kMidChannels && layers[1].cout == kChannels && layers.back().cin == kChannels &&
         layers.back().cout == 52 && layers.back().transposed && !layers.front().transposed &&
         !layers[1].transposed && layers.front().stride == 2 && layers[1].stride == 2;
}

class Native final : public DrbaTailNative {
 public:
  dpct::err0 setup(std::span<const RifeNativeConv> layers, dpct::queue_ptr stream) try {
    if (!compatible_recipe(layers)) return 1;
    const std::vector<float> slopes(static_cast<std::size_t>(kChannels), 0.2F);
    /*
    DPCT1001:45: The statement could not be removed.
    */
    /*
    DPCT1000:46: Error handling if-stmt was detected but could not be rewritten.
    */
    if (auto status = upload_sync(slopes_, slopes, stream); status != 0) return status;
    /*
    DPCT1000:48: Error handling if-stmt was detected but could not be rewritten.
    */
    if (auto status =
            boundary_[0].prepare(layers[0], stream, 4 * kHeight, 4 * kWidth, kPackedInput, kMidChannels);
        status != 0)
      /*
      DPCT1001:47: The statement could not be removed.
      */
      return status;
    /*
    DPCT1000:50: Error handling if-stmt was detected but could not be rewritten.
    */
    if (auto status =
            boundary_[1].prepare(layers[1], stream, 2 * kHeight, 2 * kWidth, kMidChannels, kChannels);
        status != 0)
      /*
      DPCT1001:49: The statement could not be removed.
      */
      return status;
    /*
    DPCT1000:52: Error handling if-stmt was detected but could not be rewritten.
    */
    if (auto status = boundary_[2].prepare(layers.back(), stream, kHeight, kWidth, kChannels, kOutputPitch);
        status != 0)
      /*
      DPCT1001:51: The statement could not be removed.
      */
      return status;
    for (std::size_t i = 0; i < residuals_.size(); ++i) {
      const auto& layer = layers[i + 2];
      if (layer.cin != kChannels || layer.cout != kChannels || layer.stride != 1 || layer.transposed ||
          layer.scale.size() != kChannels)
        return 1;
      auto& gpu = residuals_[i];
      auto unscaled = layer;
      unscaled.scale.clear();  // garder l'arrondi FP16 avant la multiplication résiduelle
      const auto dense = rn::dense_weights(unscaled, rn::Kind::kSame, kChannels);
      const auto packed = drba_tail_wino::pack(dense);
      /*
      DPCT1001:53: The statement could not be removed.
      */
      /*
      DPCT1000:54: Error handling if-stmt was detected but could not be rewritten.
      */
      if (auto status = upload_sync(gpu.weights, packed, stream); status != 0) return status;
      /*
      DPCT1001:55: The statement could not be removed.
      */
      /*
      DPCT1000:56: Error handling if-stmt was detected but could not be rewritten.
      */
      if (auto status = upload_sync(gpu.bias, dense.bias, stream); status != 0) return status;
      /*
      DPCT1001:57: The statement could not be removed.
      */
      /*
      DPCT1000:58: Error handling if-stmt was detected but could not be rewritten.
      */
      if (auto status = upload_sync(gpu.scale, layer.scale, stream); status != 0) return status;
    }
    return workspace_.allocate(workspace_bytes());
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }

  std::size_t workspace_bytes() const {
    const dpct::dim3 grid = boundary_[0].layer.grid;
    return kCacheOffset +
           static_cast<std::size_t>(grid.x) * grid.y * grid.z * rn::kThreads * 12U * sizeof(sycl::float4);
  }

  dpct::err0 enqueue(dpct::queue_ptr stream, const void* input, void* output, bool reuse) const override {
    auto* const base = workspace_.as<std::byte>();
    auto* const mid = reinterpret_cast<sycl::half*>(base);
    auto* state = reinterpret_cast<sycl::half*>(base + kMiddleBytes);
    auto* next = reinterpret_cast<sycl::half*>(base + kMiddleBytes + kStateBytes);
    auto* const cache = reinterpret_cast<sycl::float4*>(base + kCacheOffset);
    const auto& first = boundary_[0];
    const auto& second = boundary_[1];
    const auto entry = first.params(static_cast<const sycl::half*>(input), mid);
    if (reuse)
    {
      dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

      stream->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(first.layer.smem), cgh);

        cgh.parallel_for(sycl::nd_range<3>(first.layer.grid * sycl::range<3>(1, 1, rn::kThreads),
                                           sycl::range<3>(1, 1, rn::kThreads)),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                           conv_with_cache<true>(
                               entry, cache, item_ct1,
                               dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                         });
      });
    } else {
      dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

      stream->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(first.layer.smem), cgh);

        cgh.parallel_for(sycl::nd_range<3>(first.layer.grid * sycl::range<3>(1, 1, rn::kThreads),
                                           sycl::range<3>(1, 1, rn::kThreads)),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                           conv_with_cache<false>(
                               entry, cache, item_ct1,
                               dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                         });
      });
    }
    {
      dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

      stream->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(second.layer.smem), cgh);

        auto second_params_mid_state_ct0 = second.params(mid, state);

        cgh.parallel_for(
            sycl::nd_range<3>(second.layer.grid * sycl::range<3>(1, 1, rn::kThreads),
                              sycl::range<3>(1, 1, rn::kThreads)),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
              rife_native::conv_kernel<16, 48, 3, 2, 1, rn::In::kNhwc, rn::Out::kNhwc, rn::Acc::kF32>(
                  second_params_mid_state_ct0, item_ct1,
                  dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
            });
      });
    }
    using Tile = drba_tail_wino::Tile<kChannels, 16, kChannels>;
    const dpct::dim3 grid((kWidth + 15) / 16, (kHeight + Tile::kHeight - 1) / Tile::kHeight);
    for (const auto& layer : residuals_) {
      const rn::Params params{.in = state,
                              .in_ld = kChannels,
                              .ih = kHeight,
                              .iw = kWidth,
                              .out = next,
                              .out_ld = kChannels,
                              .out_ch = kChannels,
                              .oh = kHeight,
                              .ow = kWidth,
                              .w = layer.weights.as<const sycl::uint4>(),
                              .bias = layer.bias.as<const float>(),
                              .slope = slopes_.as<const float>(),
                              .skip = state,
                              .skip_ld = kChannels,
                              .cin = kChannels};
      drba_tail_wino::launch<kChannels, 16, kChannels>(grid, Tile::kBytes, stream, params,
                                                       layer.scale.as<const float>());
      std::swap(state, next);
    }
    const auto& projection = boundary_[2];
    projection.layer.launch(projection.layer.grid, projection.layer.smem, stream,
                            projection.params(state, static_cast<sycl::half*>(output)));
    /*
    DPCT1010:59: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError
    function call was replaced with 0. You need to rewrite this code.
    */
    return 0;
  }

 private:
  std::array<Boundary, 3> boundary_;
  std::array<Residual, 8> residuals_;
  rn::Buffer slopes_;
  rn::Buffer workspace_;
};

}  // namespace

std::unique_ptr<DrbaTailNative> DrbaTailNative::create(std::span<const RifeNativeConv> layers,
                                                       dpct::queue_ptr stream, dpct::err0& error) try {
  auto native = std::make_unique<Native>();
  error = native->setup(layers, stream);
  /*
  DPCT1001:60: The statement could not be removed.
  */
  /*
  DPCT1000:61: Error handling if-stmt was detected but could not be rewritten.
  */
  if (error != 0) return {};
  return native;
}
catch (sycl::exception const& exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}  // namespace kirari::gpu::cuda
