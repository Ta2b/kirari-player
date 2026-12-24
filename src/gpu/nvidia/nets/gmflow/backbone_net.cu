// The CNN backbone of native GMFlow (nets/gmflow/net.h): the operations of the onnx/gmflow_backbone.h plan,
// one image after the other. A tensor has a place in a zone that both images share, by lifetime: two tensors
// that live together do not overlap, two that follow each other share the memory, and the end of a residual
// block takes the place of what it reads. So the L2 holds as much of them as it can.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmflow/backbone_units.h"
#include "gpu/nvidia/nets/gmflow/net.h"

namespace kirari::gpu::cuda::gmflow_backbone {
namespace {

constexpr int kNormChannels = 8;
constexpr int kNormGroups = 16;
constexpr int kChannels = onnx::kGmflowMaxChannels;

// The sums of the blocks of a convolution become (mean, inverse of the deviation) for each channel. A group
// always goes through the same blocks, then the groups are joined in a fixed order.
__global__ void norm_stats_kernel(const float* sums, float2* stats, int parts, int channels, float inv_count,
                                  float eps) {
  __shared__ float2 shared[kNormGroups][kNormChannels];
  const int lane = static_cast<int>(threadIdx.x);
  const int group = lane / kNormChannels;
  const int c = static_cast<int>(blockIdx.x) * kNormChannels + lane % kNormChannels;
  float s = 0.F, s2 = 0.F;
  for (int part = group; part < parts; part += kNormGroups) {
    const float* at = sums + static_cast<long>(part) * 2L * channels + c;
    s += at[0];
    s2 += at[channels];
  }
  shared[group][lane % kNormChannels] = make_float2(s, s2);
  __syncthreads();
  if (group == 0) {
#pragma unroll
    for (int g = 1; g < kNormGroups; ++g) {
      const float2 v = shared[g][lane];
      s += v.x;
      s2 += v.y;
    }
    const float m = s * inv_count;
    const float var = fmaxf(s2 * inv_count - m * m, 0.F);
    stats[c] = make_float2(m, rsqrtf(var + eps));
  }
}

// The end of a residual block: out = relu(skip' + in'), x' = (x - m) · r (then Relu if requested) when x has
// statistics, x otherwise. One thread per pixel and eight channels. out may be in or skip.
struct EndParams {
  const __half* in = nullptr;
  const float2* in_stats = nullptr;  // null: read as is
  bool in_relu = false;
  const __half* skip = nullptr;
  const float2* skip_stats = nullptr;
  bool skip_relu = false;
  __half* out = nullptr;
  int channels = 0;  // at most kChannels, by 8
  long pixels = 0;
};

__global__ void __launch_bounds__(256) block_end_kernel(EndParams p) {
  __shared__ float2 coef[2][kChannels];  // (m, r) of in, then of skip
  const int ld = p.channels;
  for (int c = static_cast<int>(threadIdx.x); c < ld; c += static_cast<int>(blockDim.x)) {
    const float2 none = make_float2(0.F, 1.F);
    coef[0][c] = p.in_stats != nullptr ? __ldg(p.in_stats + c) : none;
    coef[1][c] = p.skip_stats != nullptr ? __ldg(p.skip_stats + c) : none;
  }
  __syncthreads();
  const int groups = ld / 8;
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= p.pixels * groups) return;
  const int c0 = static_cast<int>(i % groups) * 8;
  const uint4 a = *reinterpret_cast<const uint4*>(p.in + i * 8);
  const uint4 b = *reinterpret_cast<const uint4*>(p.skip + i * 8);
  const std::uint32_t av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
  std::uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    __half2 ha, hb;
    *reinterpret_cast<std::uint32_t*>(&ha) = av[j / 2];
    *reinterpret_cast<std::uint32_t*>(&hb) = bv[j / 2];
    const float x = __half2float((j & 1) != 0 ? __high2half(ha) : __low2half(ha));
    const float y = __half2float((j & 1) != 0 ? __high2half(hb) : __low2half(hb));
    const float2 ca = coef[0][c0 + j], cb = coef[1][c0 + j];
    float xa = (x - ca.x) * ca.y, yb = (y - cb.x) * cb.y;
    if (p.in_relu) xa = fmaxf(xa, 0.F);
    if (p.skip_relu) yb = fmaxf(yb, 0.F);
    // In Half, the InorRelu and Inor outputs before the AddRelu residual: the roundings of the former
    // TensorRT path.
    if (p.in_stats != nullptr) xa = __half2float(__float2half_rn(xa));
    if (p.skip_stats != nullptr) yb = __half2float(__float2half_rn(yb));
    const __half h = __float2half_rn(fmaxf(xa + yb, 0.F));
    if ((j & 1) == 0) {
      w[j / 2] = __half_as_ushort(h);
    } else {
      w[j / 2] |= static_cast<std::uint32_t>(__half_as_ushort(h)) << 16U;
    }
  }
  *reinterpret_cast<uint4*>(p.out + i * 8) = make_uint4(w[0], w[1], w[2], w[3]);
}

}  // namespace
}  // namespace kirari::gpu::cuda::gmflow_backbone

namespace kirari::gpu::cuda {
namespace {

namespace gb = gmflow_backbone;
using onnx::GmflowBackbone;
using onnx::GmflowConv;
using onnx::GmflowOp;
using onnx::GmflowOpKind;

constexpr int kImages = 2;

constexpr std::size_t at(int id) {
  return static_cast<std::size_t>(id);
}

// The model's two trident branches read the same 3×3 weights, at strides 1 and 2. Stride 2 therefore selects
// the even-coordinate centres of the quarter convolution.
bool same_trident(const GmflowBackbone& b) {
  if (b.ops.size() < 2) return false;
  const GmflowOp& a = b.ops[b.ops.size() - 2];
  const GmflowOp& c = b.ops.back();
  return a.kind == GmflowOpKind::kConv && c.kind == GmflowOpKind::kConv && a.out == b.quarter &&
         c.out == b.eighth && a.stride == 1 && c.stride == 2 && a.conv == c.conv &&
         b.convs[at(a.conv)].kernel == 3 && a.in.tensor == c.in.tensor && a.in.stats == c.in.stats &&
         a.in.relu == c.in.relu && a.stats < 0 && c.stats < 0;
}

constexpr std::int64_t align256(std::int64_t bytes) {
  return (bytes + 255) / 256 * 256;
}

// --- Places ---

// A tensor of an image: its size, its place in the zone, its life (operations of the first write and the
// last read), and whether it is given at launch (the images, the two outputs). shares: the tensor whose
// place it takes, which nobody reads after it is written; its life then goes on in that one.
struct Placed {
  gb::Size size;
  std::int64_t bytes = 0;
  std::int64_t offset = 0;
  int first = 0;
  int last = -1;
  bool external = false;
  int shares = -1;
};

class Places {
 public:
  // The largest first, each as low as possible in the zone without overlapping an already placed tensor that
  // lives at the same time.
  void plan(const GmflowBackbone& b, int height, int width) {
    tensors_.assign(b.tensors.size(), Placed{});
    for (std::size_t i = 0; i < tensors_.size(); ++i) {
      Placed& t = tensors_[i];
      t.size = {.height = height >> b.tensors[i].level,
                .width = width >> b.tensors[i].level,
                .channels = b.tensors[i].channels};
      t.bytes = align256(std::int64_t{t.size.height} * t.size.width * t.size.channels * 2);
      t.first = static_cast<int>(b.ops.size());
      const auto id = static_cast<int>(i);
      t.external = id == b.image || id == b.quarter || id == b.eighth;
    }
    live(b);
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < tensors_.size(); ++i)
      if (!tensors_[i].external && tensors_[i].shares < 0) order.push_back(i);
    std::ranges::stable_sort(
        order, [&](std::size_t a, std::size_t c) { return tensors_[a].bytes > tensors_[c].bytes; });
    std::vector<std::size_t> placed;
    for (const std::size_t i : order) {
      Placed& t = tensors_[i];
      std::vector<std::pair<std::int64_t, std::int64_t>> taken;
      for (const std::size_t j : placed) {
        const Placed& u = tensors_[j];
        if (u.first <= t.last && t.first <= u.last) taken.emplace_back(u.offset, u.offset + u.bytes);
      }
      std::ranges::sort(taken);
      for (const auto& [begin, end] : taken) {
        if (t.offset + t.bytes <= begin) break;
        t.offset = std::max(t.offset, end);
      }
      bytes_ = std::max(bytes_, t.offset + t.bytes);
      placed.push_back(i);
    }
  }

  const gb::Size& size(int id) const { return tensors_[at(id)].size; }
  std::int64_t offset(int id) const { return tensors_[at(home(id))].offset; }
  std::int64_t bytes() const { return bytes_; }

 private:
  int home(int id) const {
    while (tensors_[at(id)].shares >= 0) id = tensors_[at(id)].shares;
    return id;
  }

  void live(const GmflowBackbone& b) {
    for (std::size_t s = 0; s < b.ops.size(); ++s) {
      const GmflowOp& op = b.ops[s];
      const auto now = static_cast<int>(s);
      Placed& out = tensors_[at(op.out)];
      out.first = std::min(out.first, now);
      out.last = std::max(out.last, now);
      tensors_[at(op.in.tensor)].last = now;
      if (op.kind == GmflowOpKind::kBlockEnd) tensors_[at(op.skip.tensor)].last = now;
    }
    for (std::size_t s = 0; s < b.ops.size(); ++s) {
      const GmflowOp& op = b.ops[s];
      if (op.kind != GmflowOpKind::kBlockEnd) continue;
      Placed& out = tensors_[at(op.out)];
      Placed& in = tensors_[at(home(op.in.tensor))];
      if (out.external || in.external || out.bytes != in.bytes ||
          tensors_[at(op.in.tensor)].last != static_cast<int>(s) || op.in.tensor == op.skip.tensor)
        continue;
      out.shares = op.in.tensor;
      in.last = std::max(in.last, out.last);
    }
  }

  std::vector<Placed> tensors_;
  std::int64_t bytes_ = 0;
};

// --- Network ---

struct Step {
  std::unique_ptr<gb::Unit> unit;  // none: the end of a residual block
  gb::EndParams end;
  int from = -1, skip = -1, to = -1;
  const float2* in_stats = nullptr;
  float2* out_stats = nullptr;
  int outputs = 0;
  float inv_pixels = 0.F;  // of the output
};

class Net final : public GmflowBackboneNet {
 public:
  bool plan(const GmflowBackbone& b, int height, int width, bool direct, std::string& error) {
    if (!std::ranges::all_of(b.ops, [&](const GmflowOp& op) { return valid(b, op); })) {
      error = "plan: an operation outside the tensors";
      return false;
    }
    bands::Card card;
    if (!resident::read_card(card, error)) return false;
    const gb::Card on{.sms = card.sms, .resident = !direct && resident::supported()};
    image_ = b.image;
    quarter_ = b.quarter;
    eighth_ = b.eighth;
    epsilon_ = b.epsilon;
    places_.plan(b, height, width);
    stats_bytes_ =
        align256(std::int64_t{std::max(b.stats, 1)} * gb::kChannels * static_cast<int>(sizeof(float2)));
    // The steps keep the statistics' addresses.
    if (!sent(stats_.allocate(static_cast<std::size_t>(stats_bytes_)), error)) return false;
    decimates_ = same_trident(b) && halves(places_.size(b.eighth), places_.size(b.quarter));
    steps_ = std::vector<Step>(b.ops.size() - (decimates_ ? 1 : 0));
    for (std::size_t i = 0; i < steps_.size(); ++i) {
      const bool ok = b.ops[i].kind == GmflowOpKind::kConv ? build_conv(b, b.ops[i], on, steps_[i], error)
                                                           : build_end(b.ops[i], steps_[i], error);
      if (!ok) {
        error = "operation " + std::to_string(i) + ": " + error;
        return false;
      }
    }
    return sent(sums_.allocate(static_cast<std::size_t>(sums_bytes_)), error) &&
           sent(zone_.allocate(static_cast<std::size_t>(places_.bytes())), error);
  }

  std::int64_t workspace_bytes() const override { return places_.bytes() + stats_bytes_ + sums_bytes_; }
  bool decimates() const override { return decimates_; }

  cudaError_t run(cudaStream_t stream, const void* images, GmflowFeatures& out,
                  bool reuse_left) const override {
    if (images == nullptr || out.quarter == nullptr || out.eighth == nullptr || out.quarter == out.eighth)
      return cudaErrorInvalidValue;
    // The transformer only read the quarter, but added the position to the eighth in place.
    const bool reuse = reuse_left && decimates_;
    const bool swapped = reuse && !out.quarter_swapped;
    for (int image = reuse ? 1 : 0; image < kImages; ++image) {
      const Given given{.image = of(images, image_, 3, image),
                        .quarter = of(out.quarter, quarter_, gb::kChannels, swapped ? 1 - image : image),
                        .eighth = of(out.eighth, eighth_, gb::kChannels, image)};
      for (const Step& step : steps_) launch(stream, step, given);
    }
    out.quarter_swapped = swapped;
    out.eighth_from_quarter = decimates_;
    return cudaGetLastError();
  }

 private:
  // The tensors of an image that are not in the zone.
  struct Given {
    __half *image, *quarter, *eighth;
  };

  static bool sent(cudaError_t result, std::string& error) {
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("GMFlow backbone memory: ") + cudaGetErrorString(result);
    return false;
  }

  static bool halves(const gb::Size& eighth, const gb::Size& quarter) {
    return eighth.width * 2 == quarter.width && eighth.height * 2 == quarter.height &&
           eighth.channels == quarter.channels;
  }

  __half* of(const void* pair, int id, int channels, int image) const {
    const gb::Size& s = places_.size(id);
    return static_cast<__half*>(const_cast<void*>(pair)) +
           std::int64_t{image} * s.height * s.width * channels;
  }
  __half* address(int id, const Given& given) const {
    if (id == image_) return given.image;
    if (id == quarter_) return given.quarter;
    if (id == eighth_) return given.eighth;
    return reinterpret_cast<__half*>(zone_.as<std::uint8_t>() + places_.offset(id));
  }
  float2* stats_at(int id) const {
    return id < 0 ? nullptr : stats_.as<float2>() + std::int64_t{id} * gb::kChannels;
  }

  void launch(cudaStream_t stream, const Step& step, const Given& given) const {
    const __half* const in = address(step.from, given);
    __half* const out = address(step.to, given);
    if (!step.unit) {
      gb::EndParams e = step.end;
      e.in = in;
      e.skip = address(step.skip, given);
      e.out = out;
      const long threads = e.pixels * (e.channels / 8);
      gb::block_end_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(e);
      return;
    }
    float* const sums = step.out_stats != nullptr ? sums_.as<float>() : nullptr;
    step.unit->launch(stream, in, step.in_stats, out, sums);
    if (sums == nullptr) return;
    gb::norm_stats_kernel<<<static_cast<unsigned>(step.outputs / gb::kNormChannels),
                            gb::kNormChannels * gb::kNormGroups, 0, stream>>>(
        sums, step.out_stats, step.unit->parts(), step.outputs, step.inv_pixels, epsilon_);
  }

  static bool valid(const GmflowBackbone& b, const GmflowOp& op) {
    const auto count = static_cast<int>(b.tensors.size());
    const auto in_range = [&](int id) { return id >= 0 && id < count; };
    const bool end = op.kind == GmflowOpKind::kBlockEnd;
    return in_range(op.in.tensor) && in_range(op.out) && (!end || in_range(op.skip.tensor)) &&
           (end || (op.conv >= 0 && op.conv < static_cast<int>(b.convs.size()))) && op.in.stats < b.stats &&
           op.skip.stats < b.stats && op.stats < b.stats;
  }

  bool build_conv(const GmflowBackbone& b, const GmflowOp& op, const gb::Card& card, Step& step,
                  std::string& error) {
    const GmflowConv& c = b.convs[at(op.conv)];
    const gb::Use use{.in = places_.size(op.in.tensor),
                      .out = places_.size(op.out),
                      .stride = op.stride,
                      .normalized = op.in.stats >= 0,
                      .summed = op.stats >= 0};
    if (c.cout != use.out.channels || c.cout > gb::kChannels || c.cout % gb::kNormChannels != 0 ||
        (c.kernel == 7 ? op.in.tensor != image_ : c.cin != use.in.channels) ||
        use.out.height * op.stride != use.in.height || use.out.width * op.stride != use.in.width ||
        op.in.relu != use.normalized) {
      error = "convolution: shapes";
      return false;
    }
    step.unit = gb::make_unit(b, c, use, card, error);
    if (!step.unit) return false;
    step.from = op.in.tensor;
    step.to = op.out;
    step.in_stats = stats_at(op.in.stats);
    step.out_stats = stats_at(op.stats);
    step.outputs = c.cout;
    step.inv_pixels = 1.F / static_cast<float>(static_cast<long>(use.out.height) * use.out.width);
    if (use.summed)
      sums_bytes_ = std::max(sums_bytes_, std::int64_t{step.unit->parts()} * 2 * c.cout *
                                              static_cast<std::int64_t>(sizeof(float)));
    return true;
  }

  bool build_end(const GmflowOp& op, Step& step, std::string& error) {
    const gb::Size &in = places_.size(op.in.tensor), &skip = places_.size(op.skip.tensor),
                   &out = places_.size(op.out);
    if (in.channels != out.channels || skip.channels != out.channels || in.height != out.height ||
        skip.height != out.height || out.channels % 8 != 0 || out.channels > gb::kChannels) {
      error = "block end: shapes";
      return false;
    }
    step.from = op.in.tensor;
    step.skip = op.skip.tensor;
    step.to = op.out;
    step.end.in_stats = stats_at(op.in.stats);
    step.end.in_relu = op.in.relu;
    step.end.skip_stats = stats_at(op.skip.stats);
    step.end.skip_relu = op.skip.relu;
    step.end.channels = out.channels;
    step.end.pixels = static_cast<long>(out.height) * out.width;
    return true;
  }

  int image_ = -1, quarter_ = -1, eighth_ = -1;
  float epsilon_ = 0.F;
  bool decimates_ = false;
  Places places_;
  std::vector<Step> steps_;
  std::int64_t stats_bytes_ = 0;
  std::int64_t sums_bytes_ = 1;
  DeviceBuffer zone_, stats_, sums_;
};

}  // namespace

std::unique_ptr<GmflowBackboneNet> GmflowBackboneNet::create(const onnx::GmflowBackbone& backbone, int height,
                                                             int width, std::string& error, bool direct) {
  if (height < 32 || width < 32 || height % 32 != 0 || width % 32 != 0) {
    error = "GMFlow frame size: multiples of 32 expected";
    return nullptr;
  }
  auto net = std::make_unique<Net>();
  if (!net->plan(backbone, height, width, direct, error)) return nullptr;
  return net;
}

}  // namespace kirari::gpu::cuda
