#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "gpu/cuda/backend/gmflow_backbone_kernels.dp.hpp"
#include "gpu/cuda/backend/gmflow_convex_kernels.h"
#include "gpu/cuda/backend/gmflow_convex_math.h"
#include "gpu/cuda/backend/gmflow_convex_net.h"
#include "gpu/cuda/backend/rife_native_layer.h"
#include <cmath>

namespace kirari::gpu::cuda {
namespace {

namespace gb = gmflow_backbone;
namespace rn = rife_native;
using namespace gmflow_convex;
constexpr int kHidden = 256;
constexpr int kDirections = 2;
constexpr int kRows = 2;
constexpr int kHeight = gb::kWarps * kRows;
constexpr int kSmemLimit = 48 * 1024;
static_assert(kInput == kChannels);

bool weights_match(const prepare::GmflowConv& c, int kernel, int cin, int cout) {
  return c.kernel == kernel && c.cin == cin && c.cout == cout &&
         c.weights.size() == static_cast<std::size_t>(kernel * kernel * cin * cout) &&
         c.bias.size() == static_cast<std::size_t>(cout);
}

struct Conv {
  rn::Buffer w, bias;
  gb::Params p;
  dpct::dim3 grid;

  bool build(const prepare::GmflowConv& c, int padded_in, int ct, int height, int width,
             std::string& error) try {
  dpct::device_ext& dev_ct1 = dpct::get_current_device();
  sycl::queue& q_ct1 = dev_ct1.in_order_queue();
    rn::Dense dense{.cout = c.cout, .taps = c.kernel * c.kernel, .cin = padded_in, .w = {}, .bias = {}};
    const auto vectors = static_cast<std::size_t>(c.cout * dense.taps);
    const auto in = static_cast<std::size_t>(c.cin);
    dense.w.resize(vectors * static_cast<std::size_t>(padded_in),
                   sycl::vec<float, 1>(0.F).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
    for (std::size_t i = 0; i < vectors; ++i) {
      const float* from = c.weights.data() + i * in;
      sycl::half* to = dense.w.data() + i * static_cast<std::size_t>(padded_in);
      std::transform(from, from + in, to, [](float v) {
                                                        return sycl::vec<float, 1>(v).convert<sycl::half, sycl::rounding_mode::rte>()[0]; });
    }
    const auto packed = rn::packed_weights(dense, ct);
    dpct::err0 result = w.upload(packed.data(), packed.size() * sizeof(std::uint32_t), &q_ct1);
    if (result == 0)
      result = bias.upload(c.bias.data(), c.bias.size() * sizeof(float), &q_ct1);
    const dpct::err0 synced = DPCT_CHECK_ERROR(q_ct1.wait());
    if (result == 0) result = synced;
    /*
    DPCT1000:39: Error handling if-stmt was detected but could not be rewritten.
    */
    if (result != 0) {
      /*
      DPCT1009:40: SYCL reports errors using exceptions and does not use error codes. Please replace the
      "get_error_string_dummy(...)" with a real error-handling function.
      */
      /*
      DPCT1001:38: The statement could not be removed.
      */
      error = dpct::get_error_string_dummy(result);
      return false;
    }
    p = {.in_ld = padded_in,
         .ih = height,
         .iw = width,
         .out_ld = c.cout,
         .oh = height,
         .ow = width,
         .w = w.as<const sycl::uint4>(),
         .bias = bias.as<const float>(),
         .cin = padded_in,
         .tiles = c.cout / ct};
    grid = {static_cast<unsigned>((width + gb::kTW - 1) / gb::kTW),
            static_cast<unsigned>((height + kHeight - 1) / kHeight),
            static_cast<unsigned>(kDirections * p.tiles)};
    return true;
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }

  template <int Kc, int CT, int Kernel, bool Relu = false>
  dpct::err0 run(dpct::queue_ptr stream, const sycl::half* in, sycl::half* out) const {
    using G = rn::Geometry<Kernel, 1, kRows>;
    /*
    DPCT1083:14: The size of local memory in the migrated code may be different from the original code. Check
    that the allocated memory size in the migrated code is correct.
    */
    constexpr int input_bytes = G::kIR * G::kIC * (Kc + 8) * sizeof(sycl::half);
    constexpr int output_bytes =
        kHeight * gb::kTW * (CT + 8) * sizeof(sycl::half) + (Relu ? 0 : gb::kReduceBytes);
    constexpr int smem = std::max(input_bytes, output_bytes);
    static_assert(smem <= kSmemLimit);
    gb::Params shot = p;
    shot.in = in;
    shot.out = out;
        {
            dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

            stream->submit([&](sycl::handler& cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(smem), cgh);

                cgh.parallel_for(
                    sycl::nd_range<3>(grid * sycl::range<3>(1, 1, gb::kThreads),
                                      sycl::range<3>(1, 1, gb::kThreads)),
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                        gb::conv_kernel<Kc, CT, Kernel, 1, kRows, gb::In::kPlain, gb::Acc::kF32, Relu>(
                            shot, item_ct1,
                            dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                    });
            });
        }
    /*
    DPCT1010:41: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError
    function call was replaced with 0. You need to rewrite this code.
    */
    return 0;
  }
};

class Net final : public GmflowConvexNet {
 public:
  Net(int height, int width) : height_(height), width_(width) {}

  bool build(const prepare::GmflowUpsampler& weights, std::string& error) {
    return first_.build(weights.first, kInput, 32, height_, width_, error) &&
           mask_.build(weights.mask, kHidden, 16, height_, width_, error);
  }

  std::int64_t workspace_bytes() const override { return input_bytes() + tensor_bytes(kHidden); }

  dpct::err0 run(dpct::queue_ptr stream, const void* features, const float* flow, void* workspace,
                 float* output) const override try {
    if (workspace == nullptr || reinterpret_cast<std::uintptr_t>(workspace) % 16 != 0 ||
        features == workspace || flow == workspace || output == workspace || features == output ||
        flow == output || output == nullptr || reinterpret_cast<std::uintptr_t>(output) % alignof(float) != 0)
      return 1;
    auto* packed = static_cast<sycl::half*>(workspace);
    auto* hidden = reinterpret_cast<sycl::half*>(static_cast<std::byte*>(workspace) + input_bytes());
    dpct::err0 result = launch_gmflow_convex_input(stream, features, flow, height_, width_, packed);
    if (result == 0) result = first_.run<16, 32, 3, true>(stream, packed, hidden);
    // Après la 3 × 3, sa zone d'entrée reçoit les logits de même taille.
    if (result == 0) result = mask_.run<64, 16, 1>(stream, hidden, packed);
    if (result == 0) result = launch_gmflow_convex(stream, packed, flow, height_, width_, output);
    return result;
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }

 private:
  std::int64_t tensor_bytes(int channels) const {
    return std::int64_t{kDirections} * height_ * width_ * channels * sizeof(sycl::half);
  }
  std::int64_t input_bytes() const { return rn::align256(tensor_bytes(kInput)); }
  int height_;
  int width_;
  Conv first_, mask_;
};

}  // namespace

std::unique_ptr<GmflowConvexNet> GmflowConvexNet::create(const prepare::GmflowUpsampler& weights, int height,
                                                         int width, std::string& error) {
  if (const auto pixels = std::int64_t{height} * width;
      height < 1 || width < 1 || height > 65535 * kHeight ||
      pixels > (std::numeric_limits<int>::max() - 128) / (kDirections * (kInput / 2))) {
    error = "agrandissement convexe : taille au quart";
    return nullptr;
  }
  if (!weights_match(weights.first, 3, kFeatures + 2, kHidden) ||
      !weights_match(weights.mask, 1, kHidden, kChannels)) {
    error = "agrandissement convexe : formes des convolutions";
    return nullptr;
  }
  auto net = std::make_unique<Net>(height, width);
  if (!net->build(weights, error)) return nullptr;
  return net;
}

}  // namespace kirari::gpu::cuda
