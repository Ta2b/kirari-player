// The CNN backbone of native GMFlow (nets/gmflow/net.h): the operations of the onnx/gmflow_backbone.h plan,
// one image after the other. A step does one of them, or one and those that alone read what it writes, which
// then has no place in memory: the end of a residual block with the two convolutions of stride 2 after it,
// and the last 1 × 1 with the 3 × 3 that follows, joined into one 3 × 3. A tensor has a place in a zone that
// both images share, by lifetime: two tensors that live together do not overlap, two that follow each other
// share the memory, and the end of a residual block takes the place of what it reads. So the L2 holds as much
// of them as it can.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/ptx.cuh"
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
    stats[c] = make_float2(m, ptx::rsqrt_fast(var + eps));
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
  const uint4 a = __ldg(reinterpret_cast<const uint4*>(p.in + i * 8));
  const uint4 b = __ldg(reinterpret_cast<const uint4*>(p.skip + i * 8));
  const __half2* const ha = reinterpret_cast<const __half2*>(&a);
  const __half2* const hb = reinterpret_cast<const __half2*>(&b);
  std::uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fa = __half22float2(ha[j]);
    const float2 fb = __half22float2(hb[j]);
    const float2 ca0 = coef[0][c0 + 2 * j], cb0 = coef[1][c0 + 2 * j];
    const float2 ca1 = coef[0][c0 + 2 * j + 1], cb1 = coef[1][c0 + 2 * j + 1];
    float xa0 = (fa.x - ca0.x) * ca0.y, yb0 = (fb.x - cb0.x) * cb0.y;
    float xa1 = (fa.y - ca1.x) * ca1.y, yb1 = (fb.y - cb1.x) * cb1.y;
    if (p.in_relu) {
      xa0 = fmaxf(xa0, 0.F);
      xa1 = fmaxf(xa1, 0.F);
    }
    if (p.skip_relu) {
      yb0 = fmaxf(yb0, 0.F);
      yb1 = fmaxf(yb1, 0.F);
    }
    // In Half, the InorRelu and Inor outputs before the AddRelu residual: the roundings of the former
    // TensorRT path.
    if (p.in_stats != nullptr) {
      xa0 = __half2float(__float2half_rn(xa0));
      xa1 = __half2float(__float2half_rn(xa1));
    }
    if (p.skip_stats != nullptr) {
      yb0 = __half2float(__float2half_rn(yb0));
      yb1 = __half2float(__float2half_rn(yb1));
    }
    const __half2 out2 = __floats2half2_rn(fmaxf(xa0 + yb0, 0.F), fmaxf(xa1 + yb1, 0.F));
    w[j] = *reinterpret_cast<const std::uint32_t*>(&out2);
  }
  *reinterpret_cast<uint4*>(p.out + i * 8) = make_uint4(w[0], w[1], w[2], w[3]);
}

// A 1 × 1 joined to the 3 × 3 that reads it gives its bias to the nine taps, those outside the image too: the
// pixels of the border give it back. taps: [tap][channels], what the bias gives by each.
struct EdgeParams {
  __half* out = nullptr;
  const float* taps = nullptr;
  int height = 0, width = 0, channels = 0;  // two rows and two columns at least; channels by 8
};
constexpr int border(int height, int width) {
  return 2 * (width + height - 2);
}

__global__ void __launch_bounds__(256) edge_kernel(EdgeParams p, int pixels) {
  const int groups = p.channels / 8, i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int pixel = i / groups, c0 = i % groups * 8, side = pixel - 2 * p.width;
  if (pixel >= pixels) return;
  const int y = side >= 0 ? 1 + side / 2 : pixel < p.width ? 0 : p.height - 1;
  const int x = side >= 0 ? (side & 1) * (p.width - 1) : pixel % p.width;
  float given[8] = {};
  for (int tap = 0; tap < 9; ++tap) {
    const int row = y + tap / 3 - 1, column = x + tap % 3 - 1;
    if (row >= 0 && row < p.height && column >= 0 && column < p.width) continue;
#pragma unroll
    for (int j = 0; j < 8; ++j) given[j] += p.taps[tap * p.channels + c0 + j];
  }
  __half* const to = p.out + (static_cast<long>(y) * p.width + x) * p.channels + c0;
#pragma unroll
  for (int j = 0; j < 8; ++j) to[j] = __float2half_rn(__half2float(to[j]) - given[j]);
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

// --- Steps ---

// The operations of a step, in order: the first one, then those that alone read what it writes.
using Group = std::vector<int>;

bool plain(const onnx::GmflowRead& read) {
  return read.stats < 0 && !read.relu;
}
std::vector<int> readers(const GmflowBackbone& b, int tensor, int ops) {
  std::vector<int> found;
  for (int i = 0; i < ops; ++i) {
    const GmflowOp& op = b.ops[at(i)];
    if (op.in.tensor == tensor || (op.kind == GmflowOpKind::kBlockEnd && op.skip.tensor == tensor))
      found.push_back(i);
  }
  return found;
}
bool is_conv(const GmflowBackbone& b, const GmflowOp& op, int kernel, int stride) {
  return op.kind == GmflowOpKind::kConv && b.convs[at(op.conv)].kernel == kernel && op.stride == stride;
}
// The end of a block whose shortcut is itself the end of a block, a sum of rectified values, and that two
// convolutions of stride 2 read alone, each before an InstanceNorm: the 3 × 3 first.
bool shrinks(const GmflowBackbone& b, const Group& group) {
  if (group.size() != 3) return false;
  const GmflowOp &end = b.ops[at(group[0])], &wide = b.ops[at(group[1])], &narrow = b.ops[at(group[2])];
  const auto same = [&](const GmflowOp& op) {
    return op.kind == GmflowOpKind::kBlockEnd && op.out == end.skip.tensor;
  };
  return end.kind == GmflowOpKind::kBlockEnd && end.in.stats >= 0 && end.in.relu && plain(end.skip) &&
         std::ranges::any_of(b.ops, same) && is_conv(b, wide, 3, 2) && is_conv(b, narrow, 1, 2) &&
         plain(wide.in) && plain(narrow.in) && wide.stats >= 0 && narrow.stats >= 0;
}
// A 1 × 1 that a 3 × 3 reads as it is.
bool joins(const GmflowBackbone& b, const Group& group) {
  if (group.size() != 2) return false;
  const GmflowOp &point = b.ops[at(group[0])], &wide = b.ops[at(group[1])];
  return is_conv(b, point, 1, 1) && is_conv(b, wide, 3, 1) && plain(point.in) && plain(wide.in) &&
         point.stats < 0;
}

// The two of them in one 3 × 3; taps: what the bias of the first gives by each tap (gb::edge_kernel).
GmflowConv joined(const GmflowConv& point, const GmflowConv& wide, std::vector<float>& taps) {
  constexpr std::size_t kTaps = 9;
  const auto inputs = static_cast<std::size_t>(point.cin), middle = static_cast<std::size_t>(point.cout),
             outputs = static_cast<std::size_t>(wide.cout);
  GmflowConv both{.kernel = 3, .cin = point.cin, .cout = wide.cout, .weights = {}, .bias = {}};
  taps.assign(kTaps * outputs, 0.F);
  std::vector<double> row(inputs);
  for (std::size_t o = 0; o < outputs; ++o) {
    double bias = static_cast<double>(wide.bias[o]);
    for (std::size_t tap = 0; tap < kTaps; ++tap) {
      std::ranges::fill(row, 0.);
      double given = 0.;
      for (std::size_t m = 0; m < middle; ++m) {
        const auto w = static_cast<double>(wide.weights[(o * kTaps + tap) * middle + m]);
        const float* const from = point.weights.data() + m * inputs;
        for (std::size_t i = 0; i < inputs; ++i) row[i] += w * static_cast<double>(from[i]);
        given += w * static_cast<double>(point.bias[m]);
      }
      for (const double v : row) both.weights.push_back(static_cast<float>(v));
      taps[tap * outputs + o] = static_cast<float>(given);
      bias += given;
    }
    both.bias.push_back(static_cast<float>(bias));
  }
  return both;
}

constexpr std::int64_t align256(std::int64_t bytes) {
  return (bytes + 255) / 256 * 256;
}

// --- Places ---

// A tensor of an image: its size, its place in the zone, its life (steps of the first write and the last
// read), and whether it has none: given at launch (the images, the two outputs), or passed on within a step.
// shares: the tensor whose place it takes, which nobody reads after it is written; its life then goes on in
// that one.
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
  void plan(const GmflowBackbone& b, const std::vector<Group>& steps, int height, int width) {
    tensors_.assign(b.tensors.size(), Placed{});
    for (std::size_t i = 0; i < tensors_.size(); ++i) {
      Placed& t = tensors_[i];
      t.size = {.height = height >> b.tensors[i].level,
                .width = width >> b.tensors[i].level,
                .channels = b.tensors[i].channels};
      t.bytes = align256(std::int64_t{t.size.height} * t.size.width * t.size.channels * 2);
      t.first = static_cast<int>(steps.size());
      const auto id = static_cast<int>(i);
      t.external = id == b.image || id == b.quarter || id == b.eighth;
    }
    live(b, steps);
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

  void live(const GmflowBackbone& b, const std::vector<Group>& steps) {
    for (std::size_t s = 0; s < steps.size(); ++s) {
      const auto now = static_cast<int>(s);
      const bool passes = steps[s].size() > 1;
      for (const int i : steps[s]) {
        const GmflowOp& op = b.ops[at(i)];
        Placed& out = tensors_[at(op.out)];
        out.first = std::min(out.first, now);
        out.last = std::max(out.last, now);
        if (passes && i == steps[s].front()) out.external = true;
        tensors_[at(op.in.tensor)].last = now;
        if (op.kind == GmflowOpKind::kBlockEnd) tensors_[at(op.skip.tensor)].last = now;
      }
    }
    for (std::size_t s = 0; s < steps.size(); ++s) {
      const GmflowOp& op = b.ops[at(steps[s].front())];
      if (op.kind != GmflowOpKind::kBlockEnd || steps[s].size() > 1) continue;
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

// What a convolution writes: the tensor, and its statistics if an InstanceNorm follows.
struct Written {
  int tensor = -1;
  float2* stats = nullptr;
  int outputs = 0;
  float inv_pixels = 0.F;
};
struct Step {
  std::unique_ptr<gb::Unit> unit;  // a convolution
  std::unique_ptr<gb::Down> down;  // the end of a residual block with the two convolutions that read it
  gb::EndParams end;               // neither: the end of a residual block
  int from = -1, skip = -1;
  const float2* in_stats = nullptr;
  Written out, narrow;
  gb::EdgeParams edge;  // of a joined convolution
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
    decimates_ = same_trident(b) && halves(b, height, width);
    const std::vector<Group> groups = grouped(b, on.resident);
    places_.plan(b, groups, height, width);
    stats_bytes_ =
        align256(std::int64_t{std::max(b.stats, 1)} * gb::kChannels * static_cast<int>(sizeof(float2)));
    // The steps keep the statistics' addresses.
    if (!sent(stats_.allocate(static_cast<std::size_t>(stats_bytes_)), error)) return false;
    steps_ = std::vector<Step>(groups.size());
    for (std::size_t i = 0; i < steps_.size(); ++i)
      if (!build(b, groups[i], on, steps_[i], error)) {
        error = "operation " + std::to_string(groups[i].front()) + ": " + error;
        return false;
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

  static bool halves(const GmflowBackbone& b, int height, int width) {
    const onnx::GmflowTensor &eighth = b.tensors[at(b.eighth)], &quarter = b.tensors[at(b.quarter)];
    return (height >> eighth.level) * 2 == height >> quarter.level &&
           (width >> eighth.level) * 2 == width >> quarter.level && eighth.channels == quarter.channels;
  }
  // The operations by steps; the second trident, which the first one contains, in none.
  std::vector<Group> grouped(const GmflowBackbone& b, bool resident) const {
    const int ops = static_cast<int>(b.ops.size()) - (decimates_ ? 1 : 0);
    std::vector<Group> groups;
    std::vector<bool> done(b.ops.size(), false);
    for (int i = 0; i < ops; ++i) {
      if (done[at(i)]) continue;
      const int out = b.ops[at(i)].out;
      Group group{i};
      if (out != b.quarter && out != b.eighth) {
        const std::vector<int> next = readers(b, out, ops);
        group.insert(group.end(), next.begin(), next.end());
      }
      if (!(resident && shrinks(b, group)) && !joins(b, group)) group.resize(1);
      for (const int op : group) done[at(op)] = true;
      groups.push_back(std::move(group));
    }
    return groups;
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
    float* const sums = sums_.as<float>();
    if (step.down) {
      const int parts = step.down->parts();
      float* const others = sums + std::int64_t{parts} * 2 * step.out.outputs;
      step.down->launch(stream, address(step.skip, given), in, step.in_stats,
                        {address(step.out.tensor, given), sums},
                        {address(step.narrow.tensor, given), others});
      statistics(stream, sums, parts, step.out);
      statistics(stream, others, parts, step.narrow);
      return;
    }
    __half* const out = address(step.out.tensor, given);
    if (step.unit) {
      step.unit->launch(stream, in, step.in_stats, out, step.out.stats != nullptr ? sums : nullptr);
      if (step.out.stats != nullptr) statistics(stream, sums, step.unit->parts(), step.out);
      if (step.edge.taps == nullptr) return;
      gb::EdgeParams e = step.edge;
      e.out = out;
      const int pixels = gb::border(e.height, e.width);
      gb::edge_kernel<<<static_cast<unsigned>((pixels * (e.channels / 8) + 255) / 256), 256, 0, stream>>>(
          e, pixels);
      return;
    }
    gb::EndParams e = step.end;
    e.in = in;
    e.skip = address(step.skip, given);
    e.out = out;
    const long threads = e.pixels * (e.channels / 8);
    gb::block_end_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(e);
  }
  void statistics(cudaStream_t stream, const float* sums, int parts, const Written& of) const {
    gb::norm_stats_kernel<<<static_cast<unsigned>(of.outputs / gb::kNormChannels),
                            gb::kNormChannels * gb::kNormGroups, 0, stream>>>(
        sums, of.stats, parts, of.outputs, of.inv_pixels, epsilon_);
  }

  static bool valid(const GmflowBackbone& b, const GmflowOp& op) {
    const auto count = static_cast<int>(b.tensors.size());
    const auto in_range = [&](int id) { return id >= 0 && id < count; };
    const bool end = op.kind == GmflowOpKind::kBlockEnd;
    return in_range(op.in.tensor) && in_range(op.out) && (!end || in_range(op.skip.tensor)) &&
           (end || (op.conv >= 0 && op.conv < static_cast<int>(b.convs.size()))) && op.in.stats < b.stats &&
           op.skip.stats < b.stats && op.stats < b.stats;
  }

  bool build(const GmflowBackbone& b, const Group& group, const gb::Card& card, Step& step,
             std::string& error) {
    const GmflowOp& op = b.ops[at(group.front())];
    if (group.size() == 3)
      return build_down(b, op, b.ops[at(group[1])], b.ops[at(group[2])], card, step, error);
    if (op.kind == GmflowOpKind::kBlockEnd) return build_end(op, step, error);
    if (group.size() == 1) return build_conv(b, b.convs[at(op.conv)], op.in, op, card, step, error);
    const GmflowOp& wide = b.ops[at(group[1])];
    std::vector<float> taps;
    const GmflowConv both = joined(b.convs[at(op.conv)], b.convs[at(wide.conv)], taps);
    if (!sent(edge_.upload(taps.data(), taps.size() * sizeof(float)), error)) return false;
    const gb::Size& out = places_.size(wide.out);
    step.edge = {
        .taps = edge_.as<const float>(), .height = out.height, .width = out.width, .channels = out.channels};
    return build_conv(b, both, op.in, wide, card, step, error);
  }

  Written written(const GmflowOp& op) const {
    const gb::Size& s = places_.size(op.out);
    return {.tensor = op.out,
            .stats = stats_at(op.stats),
            .outputs = s.channels,
            .inv_pixels = 1.F / static_cast<float>(static_cast<long>(s.height) * s.width)};
  }
  // The sums of a launch: its blocks, its outputs.
  void holds(int parts, int outputs) {
    sums_bytes_ = std::max(sums_bytes_, std::int64_t{parts} * 2 * outputs * static_cast<int>(sizeof(float)));
  }
  static bool strides(const gb::Size& in, const gb::Size& out, int stride) {
    return out.height * stride == in.height && out.width * stride == in.width;
  }

  // c on what `read` reads, written as op says.
  bool build_conv(const GmflowBackbone& b, const GmflowConv& c, const onnx::GmflowRead& read,
                  const GmflowOp& op, const gb::Card& card, Step& step, std::string& error) {
    const gb::Use use{.in = places_.size(read.tensor),
                      .out = places_.size(op.out),
                      .stride = op.stride,
                      .normalized = read.stats >= 0,
                      .summed = op.stats >= 0};
    if (c.cout != use.out.channels || c.cout > gb::kChannels || c.cout % gb::kNormChannels != 0 ||
        (c.kernel == 7 ? read.tensor != image_ : c.cin != use.in.channels) ||
        !strides(use.in, use.out, op.stride) || read.relu != use.normalized) {
      error = "convolution: shapes";
      return false;
    }
    step.unit = gb::make_unit(b, c, use, card, error);
    if (!step.unit) return false;
    step.from = read.tensor;
    step.in_stats = stats_at(read.stats);
    step.out = written(op);
    if (use.summed) holds(step.unit->parts(), c.cout);
    return true;
  }

  bool build_down(const GmflowBackbone& b, const GmflowOp& end, const GmflowOp& wide, const GmflowOp& narrow,
                  const gb::Card& card, Step& step, std::string& error) {
    const gb::Size &in = places_.size(end.in.tensor), &skip = places_.size(end.skip.tensor),
                   &out = places_.size(wide.out);
    if (skip.channels != in.channels || skip.height != in.height || skip.width != in.width ||
        !strides(in, out, 2) || !strides(in, places_.size(narrow.out), 2)) {
      error = "block end and its convolutions: shapes";
      return false;
    }
    step.down = gb::make_down(b.convs[at(wide.conv)], b.convs[at(narrow.conv)], in, out, card, error);
    if (!step.down) {
      if (error.empty()) error = "no kernel for the end of a block and its convolutions";
      return false;
    }
    step.from = end.in.tensor;
    step.skip = end.skip.tensor;
    step.in_stats = stats_at(end.in.stats);
    step.out = written(wide);
    step.narrow = written(narrow);
    holds(step.down->parts(), step.out.outputs + step.narrow.outputs);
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
    step.out = written(op);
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
  DeviceBuffer zone_, stats_, sums_, edge_;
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
