// The native RIFE (nets/rife/net.h): the layers of each piece planned once, their shape (nets/rife/plan.h)
// chosen at load time (a preset, the bench, or the reference shape), then one launch per layer. The
// activations between two layers alternate between two buffers of the work zone; a ResConv's input therefore
// stays readable for its residual addition. A split-K layer stores its partial sums in a third buffer, after
// the two.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/rife/plan.h"
#include "gpu/nvidia/tuned_device.h"

namespace kirari::gpu::cuda {
namespace {

namespace rn = rife_native;
using rn::Config;
using rn::Kind;
using rn::Layer;

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}
constexpr int pad8(int c) {
  return (c + 7) / 8 * 8;
}

// Where a piece reads and what it must write: input ih × iw with in_ld channels per pixel (0: the image in
// planes), expected output out_h × out_w (that of the transpose); glue_scales: for the last block at full
// resolution, the scales of the blocks before it, whose glue can be redone on the fly (empty otherwise).
struct Entry {
  int ih = 0, iw = 0, in_ld = 0, out_h = 0, out_w = 0;
  bool encoder = false;
  bool finish = false;  // the last block: its last layer can do the end (finish_layer)
  std::vector<int> glue_scales;
  int glue_reduce = 1;
  bool phase_output = false;  // the encoder whose transpose keeps its channels per pixel (DistilDRBA: 16)
};

class Net final : public RifeNativeNet {
 public:
  Net(RifeNativePrecision precision, cudaStream_t loading, bool encoder = true, bool autotune = true,
      bool direct_lite_1080 = false)
      : precision_(precision),
        loading_(loading),
        autotune_(autotune),
        direct_lite_1080_(direct_lite_1080),
        first_block_(encoder ? 1 : 0) {
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
      static_cast<void>(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, device));
    }
    sms_ = std::max(sms_, 1);
    // The glue, finish and resident shapes were tuned on the measurement card alone.
    tuned_ = tuned_device();
  }

  // The input, kind and output size of layer i of a piece that starts at at.
  static bool layer_shape(const RifeNativeConv& conv, std::size_t i, const Entry& at, Layer& layer,
                          std::string& error) {
    const bool image = at.encoder && i == 0 && at.in_ld == 0;
    layer.cin = pad16(conv.cin);
    layer.in_ld = image ? 0 : at.in_ld;
    if (!image && layer.cin != at.in_ld) {
      error = "layer " + std::to_string(i) + ": " + std::to_string(conv.cin) + " channels for a stride of " +
              std::to_string(at.in_ld);
      return false;
    }
    // The image kernel samples at stride 2: a first layer with another stride would come out wrong.
    if (image && (conv.cin != 3 || conv.stride != 2 || conv.transposed)) {
      error = "first encoder layer: stride-2 convolution over 3 channels expected";
      return false;
    }
    layer.ih = at.ih;
    layer.iw = at.iw;
    if (conv.transposed) {
      layer.kind = at.encoder && !at.phase_output ? Kind::kPlanes4 : Kind::kPhase;
      layer.oh = at.ih;
      layer.ow = at.iw;
    } else {
      layer.kind = image ? Kind::kImage : conv.stride == 2 ? Kind::kHalf : Kind::kSame;
      layer.oh = conv.stride == 2 ? (at.ih - 1) / 2 + 1 : at.ih;
      layer.ow = conv.stride == 2 ? (at.iw - 1) / 2 + 1 : at.iw;
    }
    return true;
  }

  // The layers of a piece, each tuned on the bench or taken over from tuned.
  bool plan(const RifeNativePiece& piece, Entry at, rn::Bench* bench, std::vector<RifeNativeTuned>& tuned,
            std::string& error) {
    const int index = static_cast<int>(pieces_.size());
    std::vector<Layer> layers(piece.size());
    for (std::size_t i = 0; i < piece.size(); ++i) {
      const RifeNativeConv& conv = piece[i];
      Layer& layer = layers[i];
      const bool last = i + 1 == piece.size();
      if (!layer_shape(conv, i, at, layer, error)) return false;
      layer.sums = last ? precision_.head : precision_.body;
      rn::Dense dense;
      const Tuning tuning{.piece = index, .layer = static_cast<int>(i), .bench = bench, .tuned = tuned};
      if (!build(conv, layer, last, dense, error) || !tune(tuning, conv, dense, layer, error) ||
          !ends(layer, dense, at, i == 0, last, error)) {
        error = "layer " + std::to_string(i) + ": " + error;
        return false;
      }
      if (last && (2 * layer.oh != at.out_h || 2 * layer.ow != at.out_w)) {
        error = "output size of the transposed one";
        return false;
      }
      at.ih = layer.oh;
      at.iw = layer.ow;
      at.in_ld = layer.out_ld;
      if (!last) peak_ = std::max(peak_, rn::align256(layer.out_bytes()));
      partial_ = std::max(partial_, layer.partial_bytes());
    }
    pieces_.push_back(std::move(layers));
    return true;
  }

  std::int64_t workspace_bytes() const override { return 2 * peak_ + partial_; }

  cudaError_t encode(cudaStream_t stream, const void* image, void* encoded, void* workspace,
                     bool hwc4) const override {
    if (first_block_ == 0) return cudaErrorInvalidValue;
    return run(stream, 0, image, encoded, workspace, {}, {.encode_hwc4 = hwc4});
  }
  cudaError_t block(cudaStream_t stream, int k, const void* x, void* y, void* workspace,
                    const FusedGlueParams* glue, const FusedFinishParams* finish) const override {
    if (k < 0) return cudaErrorInvalidValue;
    return run(stream, static_cast<std::size_t>(k) + static_cast<std::size_t>(first_block_), x, y, workspace,
               {}, {.glue = glue, .finish = finish});
  }
  bool can_finish(int k, const FusedFinishParams& finish) const override {
    const auto piece = static_cast<std::size_t>(k) + first_block_;
    return k >= 0 && piece < pieces_.size() && !pieces_[piece].empty() &&
           rn::finish_fits(pieces_[piece].back(), finish);
  }
  bool can_glue(int k) const override {
    const auto piece = static_cast<std::size_t>(k) + first_block_;
    return k >= 0 && piece < pieces_.size() && !pieces_[piece].empty() && pieces_[piece][0].glue != nullptr;
  }
  bool glues(int k) const override { return can_glue(k) && !apart_.contains(k); }
  void use_glue(int k, bool on) override {
    if (on)
      apart_.erase(k);
    else
      apart_.insert(k);
  }
  bool use_staged_glue(int k, bool on) override {
    if (!can_glue(k)) return false;
    Layer& first = pieces_[static_cast<std::size_t>(k) + static_cast<std::size_t>(first_block_)][0];
    if (first.staged_glue == nullptr) return false;
    first.stage_motion = on;
    return true;
  }
  bool staged_glue(int k) const override {
    return glues(k) &&
           pieces_[static_cast<std::size_t>(k) + static_cast<std::size_t>(first_block_)][0].stage_motion;
  }
  int layers(int piece) const override {
    return piece >= 0 && static_cast<std::size_t>(piece) < pieces_.size()
               ? static_cast<int>(pieces_[static_cast<std::size_t>(piece)].size())
               : 0;
  }
  cudaError_t profile(cudaStream_t stream, int piece, const void* in, void* out, void* workspace,
                      std::span<const cudaEvent_t> marks, const FusedGlueParams* glue) const override {
    if (piece < 0 || marks.size() != static_cast<std::size_t>(layers(piece)) + 1)
      return cudaErrorInvalidValue;
    return run(stream, static_cast<std::size_t>(piece), in, out, workspace, marks, {.glue = glue});
  }
  std::string layer_label(int piece, int i) const override {
    if (i < 0 || i >= layers(piece)) return "?";
    const Layer& l = pieces_[static_cast<std::size_t>(piece)][static_cast<std::size_t>(i)];
    if (l.glue != nullptr && glues(piece - first_block_))
      return "3×3 stride 2 " + std::to_string(l.cin) + "→" + std::to_string(l.cout) + " at " +
             std::to_string(l.ow) + "×" + std::to_string(l.oh) +
             ", input computed on the fly (glue), slice 16, tile " + std::to_string(l.cout) +
             (l.stage_motion ? ", 16 columns, flow and warp separate in the tile" : ", 1 row per warp") +
             ", sums " + rn::sums_name(l.sums);
    const std::string end = l.finish != nullptr ? ", fused end possible (first tile of 32 only)" : "";
    static constexpr const char* kKinds[] = {"3×3", "3×3 stride 2", "frame 3×3 stride 2", "transposed",
                                             "transposed in planes"};
    return std::string(kKinds[static_cast<int>(l.kind)]) + " " + std::to_string(l.cin) + "→" +
           std::to_string(l.cout) + " at " + std::to_string(l.ow) + "×" + std::to_string(l.oh) + ", slice " +
           std::to_string(l.cfg.kc) + ", tile " + std::to_string(l.cfg.ct) + ", " +
           std::to_string(l.cfg.rows) + (l.cfg.rows > 1 ? " rows" : " row") + " per warp, K in " +
           std::to_string(l.cfg.ksplit) + (l.cfg.ahead ? ", weights ahead" : "") +
           (l.cfg.bands > 0 ? ", stream up to " + std::to_string(l.cfg.bands) + " bands per block" : "") +
           (l.cfg.compact_encoder ? ", compact encoder" : "") +
           (l.cfg.resident_residual ? ", residual in shared memory" : "") + ", sums " +
           rn::sums_name(l.sums) +
           (l.rejected > 0 ? ", " + std::to_string(l.rejected) + " shapes set aside (different output)"
                           : "") +
           end;
  }

 private:
  // Bias and slope uploaded, weights in FP16; the output's dimensions.
  bool build(const RifeNativeConv& conv, Layer& layer, bool last, rn::Dense& dense, std::string& error) {
    if (layer.kind == Kind::kPlanes4 && conv.cout != 4) {
      error = "encoder's transposed one: 4 channels expected";
      return false;
    }
    layer.residual = !conv.scale.empty();
    layer.activation = !conv.slope.empty();
    dense = rn::dense_weights(conv, layer.kind, layer.cin);
    layer.phases = dense.phases;
    layer.cout = dense.cout;
    if (layer.kind == Kind::kPlanes4) {
      layer.out_ld = 0;
      layer.out_ch = 4;
    } else {
      layer.out_ld = last ? pad8(conv.cout) : layer.cout;
      layer.out_ch = layer.out_ld;
    }
    if (layer.activation) {
      std::vector<float> slope(static_cast<std::size_t>(pad16(conv.cout)), 0.F);
      std::copy(conv.slope.begin(), conv.slope.end(), slope.begin());
      if (!send(layer.slope, slope.data(), slope.size() * sizeof(float), error)) return false;
    }
    return send(layer.bias, dense.bias.data(), dense.bias.size() * sizeof(float), error);
  }

  // The loading lane belongs to the caller of create, who destroys it on return: forgotten there, an upload
  // after loading is refused instead of going to a destroyed stream.
  void loaded() { loaded_ = true; }

  bool send(DeviceBuffer& to, const void* from, std::size_t bytes, std::string& error) const {
    if (loaded_) {
      error = "native RIFE weights: upload after loading";
      return false;
    }
    const cudaError_t result = to.upload(from, bytes, loading_);
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("native RIFE weights: ") + cudaGetErrorString(result);
    return false;
  }

  bool upload_weights(DeviceBuffer& to, const rn::Dense& dense, int ct, std::string& error) const {
    const std::vector<std::uint32_t> packed = rn::packed_weights(dense, ct);
    return send(to, packed.data(), packed.size() * sizeof(std::uint32_t), error);
  }

  rn::GlueLaunch d2_glue(const Layer& layer, std::span<const int> scales) const {
    if (!tuned_ || layer.cout != 32) return nullptr;
    if (layer.sums == ConvSums::kF16 && std::ranges::all_of(scales, [](int scale) { return scale % 4 == 0; }))
      return rn::pick_d2_taps(scales);
    if (!autotune_ && layer.sums == ConvSums::kF32 && sms_ == 60 && layer.oh == 272 && layer.ow == 480)
      return rn::pick_d2_direct32(scales);
    return nullptr;
  }

  // The first layer of a block whose input is computed on the fly (scales: the scales of the blocks before
  // it, empty otherwise; reduce: the block's own, 1 or 2): its kernel, if there is one for its sums and its
  // channels (X of 28 channels, 32 stored; a stride-2 convolution without residual, all in one tile), and its
  // weights packed for it.
  bool glue_layer(Layer& layer, const rn::Dense& dense, const std::vector<int>& scales, int reduce,
                  std::string& error) const {
    if (scales.empty() || layer.kind != Kind::kHalf || layer.cin != 32 || layer.residual) return true;
    // The kernel is sized for sources coarser than X by a factor of at least 2 (at most 15 KB of gathering at
    // full resolution, 10 KB at half): a split that had a finer one keeps the glue apart. The 48 KB bound on
    // all its shared memory (tile and gathering), which these scales already meet, is only a guard: the
    // launch does not ask for more than the default carveout.
    if (std::ranges::any_of(scales, [reduce](int d) { return d < 2 * reduce; }) ||
        rn::glue_smem(scales, reduce) > 48 * 1024)
      return true;
    const int flows = static_cast<int>(scales.size());
    layer.glue = rn::pick_glue(layer.sums, flows, reduce, layer.cout);
    if (layer.glue == nullptr) return true;
    // At half resolution, two neighbouring outputs use the same four texels of each flow.
    if (reduce == 2) {
      if (const auto reuse = d2_glue(layer, scales)) layer.glue = reuse;
    }
    if (reduce == 1 && !autotune_ && tuned_ && sms_ == 60 && layer.oh == 544 && layer.ow == 960 &&
        layer.cout == 16 && layer.sums == ConvSums::kF32) {
      if (const auto fixed = rn::pick_d1_direct32(scales)) layer.glue = fixed;
    }
    layer.glue_scales = scales;
    layer.glue_reduce = reduce;
    layer.glue_grid = dim3(static_cast<unsigned>((layer.ow + rn::kTW - 1) / rn::kTW),
                           static_cast<unsigned>((layer.oh + rn::kWarps - 1) / rn::kWarps), 1U);
    layer.glue_smem = rn::glue_smem(scales, reduce);
    if (tuned_ && reduce == 1 && layer.sums == ConvSums::kF16 && layer.cout == 16) {
      layer.staged_glue_smem = rn::staged_glue_smem(scales);
      if (layer.staged_glue_smem <= 48 * 1024) {
        layer.staged_glue = rn::pick_staged_glue(scales);
        layer.staged_glue_grid = layer.glue_grid;
        layer.staged_glue_grid.x =
            static_cast<unsigned>((layer.ow + rn::kStagedGlueWidth - 1) / rn::kStagedGlueWidth);
      }
    }
    return upload_weights(layer.glue_w, dense, layer.cout, error);
  }

  // The kernels of a first or last layer that finish differently: the glue on the fly (glue_layer), the end
  // in the epilogue (finish_layer).
  bool ends(Layer& layer, const rn::Dense& dense, const Entry& at, bool first, bool last,
            std::string& error) const {
    return (!first || glue_layer(layer, dense, at.glue_scales, at.glue_reduce, error)) &&
           (!last || !at.finish || finish_layer(layer, dense, error));
  }

  // The last layer of the last block: its kernel that does the end in its epilogue, if there is one for the
  // tuned shape (same slice and same rows per warp, without split K), and its weights packed for a tile of 32
  // (the flow and the mask are in the first).
  bool finish_layer(Layer& layer, const rn::Dense& dense, std::string& error) const {
    if (layer.kind != Kind::kPhase || layer.cfg.ksplit != 1 || layer.cout % 32 != 0 || layer.out_ld < 20)
      return true;
    const bool shared_phases = tuned_ && layer.cin == 32 && layer.ow == 480 && layer.oh == 272 &&
                               (layer.sums == ConvSums::kF16 || (direct_lite_1080_ && sms_ == 60));
    layer.finish = rn::pick_finish(layer.sums, layer.cfg.kc, layer.cfg.rows, shared_phases);
    if (layer.finish == nullptr) return true;
    layer.finish_tiles = layer.cout / 32;
    const int th = rn::kWarps * layer.cfg.rows;
    layer.finish_grid = dim3(static_cast<unsigned>((layer.ow + rn::kTW - 1) / rn::kTW),
                             static_cast<unsigned>((layer.oh + th - 1) / th), 4U);
    layer.finish_smem = rn::smem_bytes(layer.cfg.kc, 32, rn::kernel_size(layer.kind), 1, layer.cfg.rows);
    if (layer.finish_smem > 48 * 1024) {  // the launch does not ask for more than the default carveout
      layer.finish = nullptr;
      return true;
    }
    return upload_weights(layer.finish_w, dense, 32, error);
  }

  static bool same_shape(const Config& a, const Config& b) {
    return a.kc == b.kc && a.ct == b.ct && a.rows == b.rows && a.ksplit == b.ksplit && a.ahead == b.ahead &&
           a.bands == b.bands && a.compact_encoder == b.compact_encoder &&
           a.resident_residual == b.resident_residual;
  }

  struct Tuning {
    int piece = 0, layer = 0;
    rn::Bench* bench;
    std::vector<RifeNativeTuned>& tuned;
  };

  // First compares the codes of the same K32 schedule. The K16 reference used for general tuning adds some
  // products in another order.
  void try_resident(rn::Bench& bench, Layer& layer, const void* weights, float fastest, Config& best) const {
    if (!tuned_ || layer.sums != ConvSums::kF16 || !rn::can_reside(layer, best)) return;
    const char* const resident_ab = std::getenv("KIRARI_AB_RIFE_RESIDENT");  // env: bench
    if (resident_ab != nullptr && std::strcmp(resident_ab, "0") == 0) return;
    std::string ignored;
    if (!bench.reference(rn::bench_shot(layer, weights), ignored)) return;
    Config resident = best;
    resident.resident_residual = true;
    if (!shape(layer, resident)) return;
    const auto timed = bench.time(rn::bench_shot(layer, weights), ignored);
    if (timed && !timed->differs && timed->ms < fastest) best = resident;
    (void)shape(layer, best);
  }

  // The layer's shape: the one tuned already keeps for these sums, otherwise the fastest on the bench among
  // those that return the output of the reference shape (slice and tile of 16, without split K: the
  // simplest), each with its weights packed for its tile. Nothing: the kept shape does not fit, ordinary
  // tuning takes over. False: shape accepted, but weight upload refused (do not try to mask this error with
  // another kernel).
  std::optional<bool> restore_tuned(const Tuning& at, const rn::Dense& dense, Layer& layer,
                                    const rn::Extent& extent, std::string& error) const {
    const auto known = std::ranges::find_if(at.tuned, [&](const RifeNativeTuned& t) {
      return t.piece == at.piece && t.layer == at.layer && t.sums == layer.sums;
    });
    if (known != at.tuned.end()) {
      const Config cfg{.kc = known->kc,
                       .ct = known->ct,
                       .rows = known->rows,
                       .ksplit = known->ksplit,
                       .ahead = known->ahead,
                       .bands = known->bands,
                       .compact_encoder = known->compact_encoder,
                       .resident_residual = known->resident_residual};
      // The compiled presets of the reference card are taken as they are, without the bench.
      if (!autotune_ && shape(layer, cfg)) return upload_weights(layer.w, dense, layer.cfg.ct, error);
      Config base = cfg;
      base.resident_residual = false;
      const auto allowed = base.bands > 0 ? rn::stream_configs(layer.sums, layer.kind, extent, sms_)
                                          : rn::configs(layer.sums, layer.kind, extent, sms_);
      if ((!base.bands || rn::can_stream(layer)) &&
          (!cfg.resident_residual ||
           (tuned_ && layer.sums == ConvSums::kF16 && rn::can_reside(layer, base))) &&
          std::ranges::any_of(allowed,
                              [&](const Config& candidate) { return same_shape(base, candidate); }) &&
          shape(layer, cfg))
        return upload_weights(layer.w, dense, layer.cfg.ct, error);
    }
    return std::nullopt;
  }

  bool tune(const Tuning& at, const RifeNativeConv& conv, const rn::Dense& dense, Layer& layer,
            std::string& error) const {
    const Config reference{.kc = 16, .ct = 16, .rows = rn::stride_of(layer.kind) == 2 ? 1 : 2, .ksplit = 1};
    const rn::Extent extent{
        .cin = layer.cin, .cout = layer.cout, .oh = layer.oh, .ow = layer.ow, .phases = layer.phases};
    if (const auto restored = restore_tuned(at, dense, layer, extent, error)) return *restored;
    if (!autotune_) {
      if (!shape(layer, reference)) {
        error = "no reference shape";
        return false;
      }
      return upload_weights(layer.w, dense, reference.ct, error);
    }
    std::array<DeviceBuffer, 3> packs;  // tiles of 16, 32 and 64
    const auto packed = [&](int ct) -> const void* {
      DeviceBuffer& pack = packs[ct == 16 ? 0 : ct == 32 ? 1 : 2];
      if (pack.as<void>() == nullptr && !upload_weights(pack, dense, ct, error)) return nullptr;
      return pack.as<void>();
    };
    if (!shape(layer, reference)) {
      error = "no reference shape";
      return false;
    }
    const void* w = packed(16);
    if (w == nullptr || !at.bench->reference(rn::bench_shot(layer, w), error)) return false;
    // Only the shapes that sum in the reference order: slice of 16 (slice then tap), K not split, no
    // streaming (slice of 64, tap then slice). The others cannot return the reference bits on every input,
    // even when they happen to on the bench's.
    auto configs = rn::configs(layer.sums, layer.kind, extent, sms_);
    std::erase_if(configs,
                  [](const Config& cfg) { return cfg.kc != 16 || cfg.ksplit != 1 || cfg.bands > 0; });
    Config best = reference;
    float fastest = std::numeric_limits<float>::infinity();
    layer.rejected = 0;
    for (const Config& cfg : configs) {
      const bool simplest = same_shape(cfg, reference);
      if (!shape(layer, cfg)) continue;
      w = packed(cfg.ct);
      if (w == nullptr) return false;
      const std::optional<rn::Bench::Timing> timed = at.bench->time(rn::bench_shot(layer, w), error);
      if (!timed) return false;
      if (timed->differs && !simplest) {
        ++layer.rejected;
        continue;
      }
      if (timed->ms < fastest) {
        fastest = timed->ms;
        best = cfg;
      }
    }
    if (fastest == std::numeric_limits<float>::infinity() || !shape(layer, best)) {
      error = "no kernel does the layer " + std::to_string(conv.cin) + "→" + std::to_string(conv.cout);
      return false;
    }
    try_resident(*at.bench, layer, packed(best.ct), fastest, best);
    at.tuned.push_back({.piece = at.piece,
                        .layer = at.layer,
                        .sums = layer.sums,
                        .kc = best.kc,
                        .ct = best.ct,
                        .rows = best.rows,
                        .ksplit = best.ksplit,
                        .ahead = best.ahead,
                        .bands = best.bands,
                        .compact_encoder = best.compact_encoder,
                        .resident_residual = best.resident_residual});
    return upload_weights(layer.w, dense, best.ct, error);
  }

  // What block does in place of the first or last layer: the glue (the first layer redoes it, rn::glue_fits),
  // the end (the last does it, rn::finish_fits; Y is not written). Null: nothing.
  struct Ends {
    const FusedGlueParams* glue = nullptr;
    const FusedFinishParams* finish = nullptr;
    bool encode_hwc4 = false;
  };

  // The layers of a piece; marks (empty outside profiling): an event before the first and after each one.
  cudaError_t run(cudaStream_t stream, std::size_t piece, const void* in, void* out, void* workspace,
                  std::span<const cudaEvent_t> marks, Ends ends) const {
    if (piece >= pieces_.size() || pieces_[piece].empty()) return cudaErrorInvalidValue;
    const std::vector<Layer>& layers = pieces_[piece];
    const FusedGlueParams* const glue = ends.glue;
    if (glue != nullptr && !rn::glue_fits(layers[0], *glue)) return cudaErrorInvalidValue;
    if (ends.finish != nullptr && !rn::finish_fits(layers.back(), *ends.finish)) return cudaErrorInvalidValue;
    auto* ws = static_cast<std::uint8_t*>(workspace);
    __half* const buffers[2] = {reinterpret_cast<__half*>(ws), reinterpret_cast<__half*>(ws + peak_)};
    auto* const partial = reinterpret_cast<float*>(ws + 2 * peak_);
    const auto mark = [&](std::size_t i) {
      return marks.empty() ? cudaSuccess
                           : cudaEventRecordWithFlags(marks[i], stream, cudaEventRecordExternal);
    };
    cudaError_t result = mark(0);
    const __half* from = static_cast<const __half*>(in);
    for (std::size_t i = 0; i < layers.size() && result == cudaSuccess; ++i) {
      __half* to = i + 1 == layers.size() ? static_cast<__half*>(out) : buffers[i % 2];
      if (i == 0 && glue != nullptr) {
        const Layer& l = layers[0];
        const auto p = rn::params(l, from, to, partial, l.glue_w.as<const void>());
        if (l.stage_motion)
          l.staged_glue(l.staged_glue_grid, l.staged_glue_smem, stream, p, *glue);
        else
          l.glue(l.glue_grid, l.glue_smem, stream, p, *glue);
      } else if (i + 1 == layers.size() && ends.finish != nullptr) {
        const Layer& l = layers[i];
        rn::Params p = rn::params(l, from, to, partial, l.finish_w.as<const void>());
        p.tiles = l.finish_tiles;
        l.finish(l.finish_grid, l.finish_smem, stream, p, with_window(*ends.finish));
      } else {
        const Layer& layer = layers[i];
        auto p = rn::params(layer, from, to, partial, layer.w.as<const void>());
        if (ends.encode_hwc4 && layer.kind == Kind::kPlanes4) p.out_ld = 4;
        rn::enqueue(layer, stream, p);
      }
      from = to;
      result = mark(i + 1);
    }
    return result != cudaSuccess ? result : cudaGetLastError();
  }

  RifeNativePrecision precision_;
  cudaStream_t loading_;  // the loading lane: uploads and bench, until create returns (loaded_)
  bool loaded_ = false;
  bool autotune_;
  bool direct_lite_1080_;
  int first_block_ = 1;
  int sms_ = 1;
  bool tuned_ = false;
  std::int64_t peak_ = 0;
  std::int64_t partial_ = 0;  // partial sums of the largest split-K layer
  std::set<int> apart_;       // the blocks that keep the glue apart (use_glue)
  std::vector<std::vector<Layer>> pieces_;
};

}  // namespace

std::unique_ptr<RifeNativeNet> RifeNativeNet::create_ifnet(const std::array<RifeNativePiece, 4>& pieces,
                                                           int height, int width, cudaStream_t stream,
                                                           std::string& error, bool autotune) {
  // Two stride-2 convolutions per block, then a stride-2 ConvTranspose.
  if (height <= 0 || width <= 0 || height % 32 != 0 || width % 32 != 0) {
    error = "expected IFNet size: multiples of 32";
    return nullptr;
  }
  std::optional<rn::Bench> bench;
  if (autotune) {
    bench.emplace(stream);
    if (!bench->ready()) {
      error = "CUDA events of the IFNet tuning";
      return nullptr;
    }
  }
  const RifeNativePrecision precision{ConvSums::kF32, ConvSums::kF32};
  auto net = std::make_unique<Net>(precision, stream, false, autotune);
  std::vector<RifeNativeTuned> tuned;
  for (std::size_t k = 0; k < pieces.size(); ++k) {
    const int d = kIfnetScales[k];
    if (pieces[k].empty()) {
      error = "empty IFNet block";
      return nullptr;
    }
    const Entry at{.ih = height / d,
                   .iw = width / d,
                   .in_ld = 16,
                   .out_h = height / (2 * d),
                   .out_w = width / (2 * d),
                   .glue_scales = {}};
    if (!net->plan(pieces[k], at, bench ? &*bench : nullptr, tuned, error)) {
      error = "IFNet block " + std::to_string(k) + ": " + error;
      return nullptr;
    }
  }
  net->loaded();
  return net;
}

std::unique_ptr<RifeNativeNet> RifeNativeNet::create_drba(const std::array<RifeNativePiece, 4>& pieces,
                                                          int enc_height, int enc_width,
                                                          const std::array<std::array<int, 2>, 3>& x_sizes,
                                                          cudaStream_t stream, std::string& error) {
  rn::Bench bench(stream);
  if (!bench.ready()) {
    error = "CUDA events of the tuning";
    return nullptr;
  }
  // FP32 sums everywhere: the model is fast, its precision is not trimmed. The kernels dedicated to 1920×1088
  // sum in FP32 too, except the eight residual Convs of block 2 (nets/drba/tail.cuh), in FP16 unless
  // precision is asked for (gpu::kStrictPrecision).
  const RifeNativePrecision precision{.body = ConvSums::kF32, .head = ConvSums::kF32};
  auto net = std::make_unique<Net>(precision, stream);
  std::vector<RifeNativeTuned> tuned;
  const Entry encoder{.ih = enc_height,
                      .iw = enc_width,
                      .in_ld = 0,
                      .out_h = enc_height,
                      .out_w = enc_width,
                      .encoder = true,
                      .glue_scales = {},
                      .phase_output = true};
  if (!net->plan(pieces[0], encoder, &bench, tuned, error)) {
    error = "DistilDRBA encoder: " + error;
    return nullptr;
  }
  for (std::size_t k = 0; k < x_sizes.size(); ++k) {
    const RifeNativePiece& piece = pieces[k + 1];
    if (piece.empty()) {
      error = "empty DistilDRBA block";
      return nullptr;
    }
    const Entry at{.ih = x_sizes[k][0],
                   .iw = x_sizes[k][1],
                   .in_ld = pad16(piece.front().cin),
                   .out_h = x_sizes[k][0] / 2,
                   .out_w = x_sizes[k][1] / 2,
                   .encoder = false,
                   .glue_scales = {}};
    if (!net->plan(piece, at, &bench, tuned, error)) {
      error = "DistilDRBA block " + std::to_string(k) + ": " + error;
      return nullptr;
    }
  }
  if (const cudaError_t result = cudaStreamSynchronize(stream); result != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = cudaGetErrorString(result);
    return nullptr;
  }
  net->loaded();
  return net;
}

std::unique_ptr<RifeNativeNet> RifeNativeNet::create(const std::vector<RifeNativePiece>& pieces,
                                                     const std::vector<int>& reduce, int height, int width,
                                                     RifeNativePrecision precision, cudaStream_t stream,
                                                     std::vector<RifeNativeTuned>& tuned, std::string& error,
                                                     bool autotune) {
  if (pieces.size() != reduce.size() + 1 || pieces.empty()) {
    error = "one encoder and one piece per block expected";
    return nullptr;
  }
  rn::Bench bench(stream);
  if (!bench.ready()) {
    error = "CUDA events of the tuning";
    return nullptr;
  }
  const bool direct_lite_1080 =
      !autotune && height == 1088 && width == 1920 && std::ranges::equal(reduce, std::array{8, 4, 2, 1});
  auto net = std::make_unique<Net>(precision, stream, true, autotune, direct_lite_1080);
  const Entry image{.ih = height,
                    .iw = width,
                    .in_ld = 0,
                    .out_h = height,
                    .out_w = width,
                    .encoder = true,
                    .glue_scales = {}};
  if (!net->plan(pieces[0], image, &bench, tuned, error)) {
    error = "encoder: " + error;
    return nullptr;
  }
  for (std::size_t k = 0; k < reduce.size(); ++k) {
    const int d = reduce[k];
    const int channels = k == 0 ? 15 : 28;
    Entry at{.ih = height / d,
             .iw = width / d,
             .in_ld = pad8(channels),
             .out_h = height / (2 * d),
             .out_w = width / (2 * d),
             .encoder = false,
             .glue_scales = {}};
    at.finish = k + 1 == reduce.size();
    // The input computed on the fly: the last block at full resolution, the one before at half.
    const bool last = k + 1 == reduce.size();
    if (k > 0 && ((last && d == 1) || (k + 2 == reduce.size() && d == 2))) {
      at.glue_scales.assign(reduce.begin(), reduce.begin() + static_cast<std::ptrdiff_t>(k));
      at.glue_reduce = d;
    }
    if (!net->plan(pieces[k + 1], at, &bench, tuned, error)) {
      error = "block " + std::to_string(k) + ": " + error;
      return nullptr;
    }
  }
  // The uploads on stream finished before another lane (playback) launches the network.
  if (const cudaError_t result = cudaStreamSynchronize(stream); result != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = std::string("loading: ") + cudaGetErrorString(result);
    return nullptr;
  }
  net->loaded();
  return net;
}

}  // namespace kirari::gpu::cuda
