// The end of a residual block of GMFlow's backbone and the convolutions that alone read it
// (backbone_units.h): the weights as the kernel of nets/gmflow/backbone_down.cuh takes them, and its
// launches.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/gmflow/backbone_down.cuh"
#include "gpu/nvidia/nets/gmflow/backbone_units.h"

namespace kirari::gpu::cuda::gmflow_backbone {
namespace {

using onnx::GmflowConv;

class Resident final : public Down {
 public:
  Resident(const Size& in, const Size& out, const Card& card)
      : grid_(down::Way::blocks(out.width, out.height, card.sms)) {
    p_.ih = in.height;
    p_.iw = in.width;
    p_.oh = out.height;
    p_.ow = out.width;
  }

  bool load(const GmflowConv& wide, const GmflowConv& narrow, std::string& error) {
    const std::vector<std::uint16_t> lowest(8, 0xfc00);  // −∞
    if (!sent(weights_, packed(wide, narrow), error) || !sent(wide_bias_, wide.bias, error) ||
        !sent(narrow_bias_, narrow.bias, error) || !sent(outside_, lowest, error) ||
        !done(cudaFuncSetAttribute(down::down_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   down::kShared),
              error))
      return false;
    p_.outside = outside_.as<const char>();
    p_.w = weights_.as<const uint4>();
    p_.wide.bias = wide_bias_.as<const float>();
    p_.narrow.bias = narrow_bias_.as<const float>();
    return true;
  }

  int parts() const override { return static_cast<int>(grid_); }
  void launch(cudaStream_t stream, const __half* skip, const __half* in, const float2* in_stats, Output wide,
              Output narrow) const override {
    down::Params p = p_;
    p.skip = reinterpret_cast<const char*>(skip);
    p.in = reinterpret_cast<const char*>(in);
    p.in_stats = in_stats;
    p.wide.to = wide.to;
    p.wide.sums = wide.sums;
    p.narrow.to = narrow.to;
    p.narrow.sums = narrow.sums;
    down::down_kernel<<<grid_, down::kThreads, down::kShared, stream>>>(p);
  }

 private:
  static bool done(cudaError_t result, std::string& error) {
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("weights of GMFlow's backbone: ") + cudaGetErrorString(result);
    return false;
  }
  template <class T>
  static bool sent(DeviceBuffer& to, const std::vector<T>& from, std::string& error) {
    return done(to.upload(from.data(), from.size() * sizeof(T)), error);
  }

  // In the order of Worker::weights: a lane has one output of each tile, two inputs out of eight.
  static std::vector<std::uint32_t> packed(const GmflowConv& wide, const GmflowConv& narrow) {
    std::vector<std::uint32_t> out(static_cast<std::size_t>(down::kFours) * down::kThreads * 4);
    for (int tid = 0; tid < down::kThreads; ++tid) {
      int n = 0;
      const auto step = [&](const GmflowConv& c, down::Tiles tiles, int tap, int k) {
        const auto weight = [&](int o, int i) -> std::uint32_t {
          const int at = (o * c.kernel * c.kernel + tap) * c.cin + i;
          return __half_as_ushort(__float2half_rn(c.weights[static_cast<std::size_t>(at)]));
        };
        for (int tile = 0; tile < tiles.count; ++tile)
          for (int half = 0; half < 2; ++half, ++n) {
            const int o = tiles.output(tile, tid >> 2 & 7), i = 16 * k + 8 * half + 2 * (tid & 3);
            out[static_cast<std::size_t>((n / 4 * down::kThreads + tid) * 4 + n % 4)] =
                weight(o, i) | weight(o, i + 1) << 16U;
          }
      };
      for (int tap = 0; tap < 9; ++tap)
        for (int k = 0; k < down::kInner; ++k) step(wide, down::wide_tiles(tid >> 5), tap, k);
      for (int k = 0; k < down::kInner; ++k) step(narrow, down::narrow_tiles(tid >> 5), 0, k);
    }
    return out;
  }

  unsigned grid_;
  down::Params p_;
  DeviceBuffer weights_, wide_bias_, narrow_bias_, outside_;
};

}  // namespace

std::unique_ptr<Down> make_down(const GmflowConv& wide, const GmflowConv& narrow, const Size& in,
                                const Size& out, const Card& card, std::string& error) {
  error.clear();
  const auto fits = [](const GmflowConv& c, int kernel) {
    return c.kernel == kernel && c.cin == down::kIn && c.cout == down::kOut;
  };
  if (!card.resident || !fits(wide, 3) || !fits(narrow, 1)) return nullptr;
  auto made = std::make_unique<Resident>(in, out, card);
  if (!made->load(wide, narrow, error)) return nullptr;
  return made;
}

}  // namespace kirari::gpu::cuda::gmflow_backbone
