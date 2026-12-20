// The fused RIFE engine of the CUDA backend (engine.h): the native network (net.cu) between the fused entry,
// glue and end, its buffers in the lane's activation zone (kernels/spec/rife_fused.h), the check at load and
// the compiled shape presets of the reference card (docs/engines.md, "Paths reserved for the reference
// card"). Reference: RIFE v4 (arXiv 2011.06294), the 4.22 lite and 4.25 models.
#include "gpu/nvidia/nets/rife/engine.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <format>
#include <optional>
#include <utility>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/rife/kernels.h"
#include "gpu/nvidia/tensor_access.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"

namespace kirari::gpu::cuda {

namespace {

// Chosen outside playback on an RTX 4070 Ti at 1920×1088; the measurement that keeps them belongs in
// docs/engines.md (still to be recorded there). The choices control the tiles, the slices and the parts of K
// of the FP32 sums: the parts of K change the order of the sums, hence the bits, against the reference shape.
struct NativeTile {
  int k = 16;
  int n = 16;
  int rows = 2;
  int split = 1;
  bool resident = false;
};

std::vector<RifeNativeTuned> native_preset(const RifeFusedKey& key) {
  constexpr std::array<int, kernels::kFusedMaxBlocks> scale425{8, 8, 4, 2, 1};
  constexpr std::array<int, kernels::kFusedMaxBlocks> scale422{8, 4, 2, 1, 0};
  const bool lite = key.plan.blocks == 4 && key.plan.reduce == scale422;
  if ((!lite && !(key.plan.blocks == 5 && key.plan.reduce == scale425)) || key.height != 1088 ||
      key.width != 1920)
    return {};

  int device = 0;
  cudaDeviceProp card{};
  if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&card, device) != cudaSuccess ||
      card.major != 8 || card.minor != 9 || card.multiProcessorCount != 60)
    return {};

  constexpr NativeTile ingress{32, 32, 1};
  constexpr NativeTile wide{32, 32, 2};
  constexpr NativeTile fine{.k = 32, .n = 32, .resident = true};
  using Block = std::array<NativeTile, 4>;  // input, reduction, residuals, head
  constexpr Block coarse{{{16, 32, 1}, ingress, {64, 16, 2}, {32, 16, 2}}};
  constexpr Block previous{{ingress, ingress, wide, wide}};
  constexpr std::array<Block, 5> full{{
      coarse,
      {{ingress, {32, 32, 1, 2}, {32, 32, 2, 3}, {32, 16, 2}}},
      {{{32, 16, 1}, {16, 32, 1}, wide, wide}},
      previous,
      {{{16, 16, 1}, {16, 32, 1}, fine, wide}},
  }};
  constexpr std::array<Block, 4> light{{
      coarse,
      {{ingress, ingress, {32, 16, 2}, wide}},
      previous,
      {{{32, 16, 1}, {16, 32, 1}, fine, wide}},
  }};

  std::vector<RifeNativeTuned> tuned;
  const auto use = [&](int piece, int layer, NativeTile tile, bool compact = false) {
    tuned.push_back({.piece = piece,
                     .layer = layer,
                     .sums = ConvSums::kF32,
                     .kc = tile.k,
                     .ct = tile.n,
                     .rows = tile.rows,
                     .ksplit = tile.split,
                     .compact_encoder = compact,
                     .resident_residual = tile.resident});
  };
  use(0, 0, {16, 16, 1}, true);
  use(0, 3, {16, 16, 1}, true);
  for (int i = 0; i < key.plan.blocks; ++i) {
    const auto& block = lite ? light[static_cast<std::size_t>(i)] : full[static_cast<std::size_t>(i)];
    use(i + 1, 0, block[0]);
    use(i + 1, 1, block[1]);
    for (int layer = 2; layer < 10; ++layer) use(i + 1, layer, block[2]);
    use(i + 1, 10, block[3]);
  }
  return tuned;
}

// Trial KIRARI_AB_RIFE_TUNE=1: without a preset (any other card or size), each layer is tuned on the bench
// among the shapes that return the bits of the reference shape, instead of taking the reference shape. The
// image does not change; the load time and the pair time are to be measured (docs/engines.md).
bool tune_without_preset() {
  const char* const tune = std::getenv("KIRARI_AB_RIFE_TUNE");  // env: bench
  return tune != nullptr && std::strcmp(tune, "1") == 0;
}

}  // namespace

RifeFusedEngine::~RifeFusedEngine() {
  if (zone_) zone_->drop_region(this);  // its region no longer pushes back those of the other fused engines
}

std::unique_ptr<RifeFusedEngine> RifeFusedEngine::for_key(const RifeFusedKey& key) {
  std::unique_ptr<RifeFusedEngine> engine(new RifeFusedEngine());
  engine->plan_ = key.plan;
  engine->height_ = key.height;
  engine->width_ = key.width;
  engine->motion_ = key.motion;
  engine->warp_ = key.warp;
  engine->outputs_ =
      key.motion ? std::vector<std::string>{"flow", "mask"} : std::vector<std::string>{"output"};
  engine->window_ = kernels::Window{.x = 0, .y = 0, .width = key.width, .height = key.height};
  return engine;
}

std::expected<void, Refusal> RifeFusedEngine::finish_loading(
    const std::shared_ptr<SharedActivations>& shared) {
  // Only the buffers the native blocks touch: a block computed on the fly writes no X (the last one only its
  // compact flow), a last block that does the end writes no Y. At 1920 × 1088 under RIFE 4.25, about 209 MB
  // of the lane's zone.
  kernels::RifeFusedUnused unused;
  for (int b = 1; b < plan_.blocks; ++b)
    if (glued(b))
      unused.x_pitch[static_cast<std::size_t>(b)] = b + 1 == plan_.blocks ? kRifeCompactFlowPitch : -1;
  const FusedFinishParams end{.height = height_, .width = width_, .x_pitch = last_x_pitch()};
  unused.y_last = fused_end(end);
  layout_ = kernels::rife_fused_layout(plan_, height_, width_, true, false, 0, unused);
  own_activation_ = net_->workspace_bytes();
  scratch_offset_ = scratch_offset_for(*shared);
  if (auto ok = use_zone(shared); !ok) return ok;
  return check_loaded(shared);
}

std::expected<std::unique_ptr<RifeFusedEngine>, Refusal> RifeFusedEngine::load(
    const RifeFusedKey& key, const std::vector<RifeNativePiece>& pieces,
    const std::shared_ptr<SharedActivations>& shared) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "CUDA RIFE: activation area missing");
  if (!kernels::rife_fused_size_valid(key.plan, key.height, key.width))
    return refuse(RefusalCode::ShapeInvalid, "CUDA RIFE: split or size outside the kernels");
  FusedScratch scratch;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking),
                           "CUDA RIFE: loading stream");
      !ok)
    return std::unexpected(std::move(ok.error()));

  const std::vector<int> reduce(key.plan.reduce.begin(), key.plan.reduce.begin() + key.plan.blocks);
  constexpr RifeNativePrecision precision{ConvSums::kF32, ConvSums::kF32};
  auto tuned = native_preset(key);
  const bool autotune = tuned.empty() && tune_without_preset();
  std::string error;
  auto net = RifeNativeNet::create(pieces, reduce, key.height, key.width, precision, scratch.stream, tuned,
                                   error, autotune);
  if (!net) return refuse(RefusalCode::FormatUnsupported, "CUDA RIFE: " + error);
  auto engine = for_key(key);
  engine->net_ = std::move(net);
  if (auto ok = engine->finish_loading(shared); !ok) return std::unexpected(std::move(ok.error()));
  return engine;
}

std::expected<void, Refusal> RifeFusedEngine::check_loaded(const std::shared_ptr<SharedActivations>& shared) {
  // An image of zeros three times through the whole chain, on a separate stream: cold run, capture, replay.
  const int h = height_;
  const int w = width_;
  const std::size_t in_bytes = std::size_t{kernels::kFusedInputPlanes} * static_cast<std::size_t>(h) *
                               static_cast<std::size_t>(w) * 2U;
  const std::size_t out_bytes =
      std::size_t{5} * static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 2U;
  FusedScratch scratch;
  void*& scratch_input = scratch.buffers[0];
  void*& scratch_output = scratch.buffers[1];
  const auto failed = [](cudaError_t error, const char* step) {
    return std::unexpected(trial_cuda_refusal(error, std::format("fused RIFE: trial at load ({})", step)));
  };
  if (cudaError_t e = cudaMalloc(&scratch_input, in_bytes); e != cudaSuccess) return failed(e, "cudaMalloc");
  if (cudaError_t e = cudaMalloc(&scratch_output, out_bytes); e != cudaSuccess)
    return failed(e, "cudaMalloc");
  if (cudaError_t e = cudaMemset(scratch_input, 0, in_bytes); e != cudaSuccess)
    return failed(e, "cudaMemset");
  if (cudaError_t e = cudaMemset(scratch_output, 0, out_bytes); e != cudaSuccess)
    return failed(e, "cudaMemset");
  if (cudaError_t e = cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking); e != cudaSuccess)
    return failed(e, "cudaStreamCreate");
  // The check writes into the lane's shared activation zone, on a stream of its own: the work still in flight
  // on the lanes (SPAN, another engine) finishes first. enqueue declares what it writes there: another engine
  // that kept its buffers there redoes them.
  if (auto ok = drain_trial_device("fused RIFE: end of the lanes before the trial"); !ok) return ok;
  const auto in = reinterpret_cast<std::uintptr_t>(scratch_input);
  const auto out = reinterpret_cast<std::uintptr_t>(scratch_output);
  const Tensor input = fused_tensor(in, 0, kernels::kFusedInputPlanes, h, w);
  std::vector<Tensor> outputs;
  if (motion_) {
    outputs = {
        fused_tensor(out, 0, 4, h, w),
        fused_tensor(out + 4U * static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 2U, 0, 1, h, w)};
  } else {
    outputs = {fused_tensor(out, 0, 3, h, w)};
  }
  for (int pass = 0; pass < 3; ++pass) {
    const Tensor inputs[]{input};
    auto queued = enqueue(scratch.stream, shared, inputs, outputs);
    auto checked = fused_trial::finish_outcome(std::move(queued),
                                               drain_trial(scratch.stream, "fused RIFE: end of the trial"));
    if (!checked) return checked;
  }
  // A capture refused during the check leaves the chain running without a graph: it is not a refusal. The
  // check's graphs, on addresses that disappear, no longer serve; the failure streaks start from zero, and
  // its notice goes with them. The encoding the check kept came from its buffers, freed on return: a chain
  // input allocated at the same address must not take it over.
  forget_passes();
  return {};
}

void RifeFusedEngine::set_window(const kernels::Window& window) {
  const bool inside = window.x >= 0 && window.y >= 0 && window.width >= 1 && window.height >= 1 &&
                      window.x + window.width <= width_ && window.y + window.height <= height_;
  window_ = inside ? window : kernels::Window{.x = 0, .y = 0, .width = width_, .height = height_};
}

std::size_t RifeFusedEngine::scratch_offset_for(SharedActivations& zone) {
  // Its own region, above the activations and the regions of the other fused engines of the zone: full RIFE
  // and half-size RIFE (per-pair scale) no longer erase each other's kept encoding.
  return static_cast<std::size_t>(
      zone.region_offset(this, own_activation_, static_cast<std::int64_t>(layout_.bytes)));
}

std::expected<void, Refusal> RifeFusedEngine::use_zone(const std::shared_ptr<SharedActivations>& zone) {
  const auto needed = static_cast<std::int64_t>(scratch_offset_ + layout_.bytes);
  if (auto ok = zone->reserve(needed); !ok) return ok;
  if (zone_ && zone_ != zone) zone_->drop_region(this);  // the region follows the engine into its new zone
  zone_ = zone;
  zone_generation_ = zone->generation();
  graphs_.clear();  // the captured graphs were captured on another address
  return {};
}

FusedGlueParams RifeFusedEngine::glue_params(const void* in, int block, std::byte* base, std::size_t encode_a,
                                             std::size_t encode_b, bool native) const {
  const int h = height_;
  const int w = width_;
  const auto at_ptr = [base](std::size_t offset) { return static_cast<void*>(base + offset); };
  const auto i = static_cast<std::size_t>(block);
  const kernels::FusedDims next = kernels::rife_fused_x(plan_, block, h, w);
  FusedGlueParams glue{
      .height = h,
      .width = w,
      .reduce = plan_.reduce[i],
      .out_height = next.height,
      .out_width = next.width,
      .flows = block,
      .input = in,
      .encode = at_ptr(encode_a),
      .encode_b = at_ptr(encode_b),
      .x = at_ptr(layout_.x[i]),
      .x_pitch = native && block + 1 == plan_.blocks ? kRifeCompactFlowPitch : pitch(next.channels),
      .encode_hwc4 = true};
  for (int k = 0; k < block; ++k) {
    const auto j = static_cast<std::size_t>(k);
    const kernels::FusedDims yk = kernels::rife_fused_y(plan_, k, h, w);
    glue.source[j] = {.y = at_ptr(layout_.y[j]),
                      .height = yk.height,
                      .width = yk.width,
                      .scale = plan_.reduce[j],
                      .pitch = pitch(yk.channels)};
  }
  return glue;
}

std::expected<void, Refusal> RifeFusedEngine::launch_glue(cudaStream_t stream, const void* in, int block,
                                                          std::byte* base, std::size_t encode_a,
                                                          std::size_t encode_b) {
  return cuda_check(launch_fused_glue(glue_params(in, block, base, encode_a, encode_b), stream),
                    "fused_glue<<<>>>");
}

std::expected<void, Refusal> RifeFusedEngine::run_block(cudaStream_t stream,
                                                        const std::shared_ptr<SharedActivations>& arena,
                                                        const void* in, int b, std::byte* base,
                                                        std::size_t encode_a, std::size_t encode_b,
                                                        const FusedFinishParams* finish) {
  const auto i = static_cast<std::size_t>(b);
  std::optional<FusedGlueParams> glue;
  if (net_->glues(b)) glue = glue_params(in, b, base, encode_a, encode_b, true);
  return cuda_check(net_->block(stream, b, base + layout_.x[i], base + layout_.y[i], arena->data(),
                                glue ? &*glue : nullptr, finish),
                    "native RIFE: block");
}

std::expected<void, Refusal> RifeFusedEngine::run(cudaStream_t stream,
                                                  const std::shared_ptr<SharedActivations>& arena,
                                                  const Tensor& input, std::span<const Tensor> outputs,
                                                  const Pass& pass) {
  const Encode encode = pass.encode;
  const unsigned a_slot = pass.a_slot;
  const int h = height_;
  const int w = width_;
  auto* base = static_cast<std::byte*>(arena->data()) + scratch_offset_;
  const auto at_ptr = [base](std::size_t offset) { return static_cast<void*>(base + offset); };
  const void* const in = tensor_address(input);

  // Two encoding slots (4 channels each): A in a_slot, B in the other, one image per encoder pass; image B is
  // in planes 3 to 5 of the input. Second: B's encoding from the previous call, intact, becomes A's without a
  // copy (a_slot has switched), and B is encoded in place of the old A.
  const std::size_t image_bytes =
      std::size_t{3} * static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 2U;
  const std::size_t encode_bytes =
      std::size_t{4} * static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 2U;
  const auto encode_image = [&](std::uint64_t image_offset,
                                std::size_t encode_offset) -> std::expected<void, Refusal> {
    return cuda_check(net_->encode(stream, static_cast<const std::byte*>(in) + image_offset,
                                   at_ptr(encode_offset), arena->data(), true),
                      "native RIFE: encoder");
  };
  const std::size_t encode_a = layout_.encode + a_slot * encode_bytes;
  const std::size_t encode_b = layout_.encode + (a_slot ^ 1U) * encode_bytes;
  if (encode == Encode::Both) {
    if (auto ok = encode_image(0, encode_a); !ok) return ok;
  }
  if (encode != Encode::None) {
    if (auto ok = encode_image(image_bytes, encode_b); !ok) return ok;
  }

  const kernels::FusedDims x0 = kernels::rife_fused_x(plan_, 0, h, w);
  if (auto ok = cuda_check(launch_fused_entry({.height = h,
                                               .width = w,
                                               .reduce = plan_.reduce[0],
                                               .out_height = x0.height,
                                               .out_width = x0.width,
                                               .input = in,
                                               .encode = at_ptr(encode_a),
                                               .encode_b = at_ptr(encode_b),
                                               .x = at_ptr(layout_.x[0]),
                                               .x_pitch = pitch(x0.channels),
                                               .encode_hwc4 = true},
                                              stream),
                           "fused_entry<<<>>>");
      !ok)
    return ok;
  const FusedFinishParams finish = finish_params(in, base, outputs);
  // The glue of a block whose native network computes the input on the fly does not run: the network redoes
  // it. The last block of a native network that can do the end does it in its last layer, to the bit.
  const bool fused = fused_end(finish);
  for (int b = 0; b < plan_.blocks; ++b) {
    const FusedFinishParams* const end = fused && b + 1 == plan_.blocks ? &finish : nullptr;
    if (auto ok = run_block(stream, arena, in, b, base, encode_a, encode_b, end); !ok) return ok;
    if (b + 1 < plan_.blocks && !glued(b + 1)) {
      if (auto ok = launch_glue(stream, in, b + 1, base, encode_a, encode_b); !ok) return ok;
    }
  }
  if (fused) return {};
  return cuda_check(launch_fused_finish(finish, stream), "fused_finish<<<>>>");
}

FusedFinishParams RifeFusedEngine::finish_params(const void* in, std::byte* base,
                                                 std::span<const Tensor> outputs) const {
  const int h = height_;
  const int w = width_;
  const auto at_ptr = [base](std::size_t offset) { return static_cast<void*>(base + offset); };
  const auto last = static_cast<std::size_t>(plan_.blocks - 1);
  const kernels::FusedDims y_last = kernels::rife_fused_y(plan_, plan_.blocks - 1, h, w);
  FusedFinishParams finish{.height = h,
                           .width = w,
                           .input = in,
                           .x_last = at_ptr(layout_.x[last]),
                           .y_last = at_ptr(layout_.y[last]),
                           .y_height = y_last.height,
                           .y_width = y_last.width,
                           .x_pitch = last_x_pitch(),
                           .y_pitch = pitch(y_last.channels)};
  if (motion_) {
    finish.flow = tensor_address(outputs[0]);
    finish.mask = tensor_address(outputs[1]);
  } else {
    finish.image = tensor_address(outputs[0]);
    finish.cubic = warp_ == kernels::RifeWarp::CatmullRom ? 1 : 0;
    finish.window_left = window_.x;
    finish.window_top = window_.y;
    finish.window_width = window_.width;
    finish.window_height = window_.height;
  }
  return finish;
}

std::expected<void, Refusal> RifeFusedEngine::enqueue(cudaStream_t stream,
                                                      const std::shared_ptr<SharedActivations>& arena,
                                                      std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs) {
  const Hint hint = std::exchange(hint_, Hint::None);
  if (!arena) return refuse(RefusalCode::GraphInvalid, "fused RIFE: activation area missing");
  if (inputs.size() != 1 || outputs.size() != outputs_.size())
    return refuse(RefusalCode::ShapeInvalid,
                  "fused RIFE: number of inputs or outputs different from the engine");
  const int h = height_;
  const int w = width_;
  const auto matches = [](const Tensor& t, const Shape& shape) {
    return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
  };
  if (!matches(inputs[0], Shape{.dims = {1, kernels::kFusedInputPlanes, h, w}}))
    return refuse(RefusalCode::ShapeInvalid,
                  "fused RIFE: input of a shape or type different from the engine");
  if (motion_ ? !(matches(outputs[0], Shape{.dims = {1, 4, h, w}}) &&
                  matches(outputs[1], Shape{.dims = {1, 1, h, w}}))
              : !matches(outputs[0], Shape{.dims = {1, 3, h, w}}))
    return refuse(RefusalCode::ShapeInvalid,
                  "fused RIFE: output of a shape or type different from the engine");
  // Launched on a lane other than the loading one, the zone has grown, or a whole engine of the zone has
  // activations higher than the buffers (a SPAN loaded afterwards): buffers taken again above, graphs
  // dropped.
  const std::size_t offset = scratch_offset_for(*arena);
  const auto needed = static_cast<std::int64_t>(offset + layout_.bytes);
  if (arena != zone_ || offset != scratch_offset_ || arena->bytes() < needed ||
      zone_generation_ != arena->generation()) {
    scratch_offset_ = offset;
    if (auto ok = use_zone(arena); !ok) {
      kept_.reset();
      return ok;
    }
  }
  const std::uintptr_t input = inputs[0].handle + inputs[0].offset;
  Pass pass{.encode = choose_encode(*arena, hint, input)};
  // A's slot: reset to zero for two new images, switched when B becomes A, kept otherwise.
  pass.a_slot = pass.encode == Encode::Both ? 0U : pass.encode == Encode::Second ? a_slot_ ^ 1U : a_slot_;
  kept_.reset();
  ++encodes_[static_cast<std::size_t>(pass.encode)];
  // The network's work zone, below the chain's buffers.
  arena->used(this, own_activation_);
  auto queued = enqueue_chain(stream, arena, inputs, outputs, pass);
  // Its buffers, above the activations of its pieces (which have declared themselves): the previous keeper,
  // if it was another fused engine, will redo them.
  arena->wrote(this, static_cast<std::int64_t>(scratch_offset_),
               static_cast<std::int64_t>(scratch_offset_ + layout_.bytes));
  if (queued) {
    arena->keep(this, static_cast<std::int64_t>(scratch_offset_),
                static_cast<std::int64_t>(scratch_offset_ + layout_.bytes));
    kept_ = Kept{
        .input = input, .zone = arena->data(), .generation = arena->generation(), .offset = scratch_offset_};
    a_slot_ = pass.a_slot;
  }
  return queued;
}

void RifeFusedEngine::forget_passes() {
  graphs_.clear();
  static_cast<void>(graphs_.take_notice());
  kept_.reset();
  hint_ = Hint::None;
}

bool RifeFusedEngine::kept_intact(const SharedActivations& arena) const {
  return kept_ && arena.kept_by(this) && kept_->zone == arena.data() &&
         kept_->generation == arena.generation() && kept_->offset == scratch_offset_;
}

RifeFusedEngine::Encode RifeFusedEngine::choose_encode(const SharedActivations& arena, Hint hint,
                                                       std::uintptr_t input) const {
  // The kept encoding serves if the zone, once taken, is that of the last call carried through to the end,
  // the buffers at the same place, and no other engine has written over them since (a SPAN that runs between
  // two calls only writes below them); everything else (another lane, a grown zone, another fused engine, a
  // failed call) encodes both images.
  const bool intact = kept_intact(arena);
  if (intact && kept_ && hint == Hint::TimesOnly && kept_->input == input) return Encode::None;
  if (intact && hint == Hint::Follows) return Encode::Second;
  return Encode::Both;
}

std::expected<void, Refusal> RifeFusedEngine::enqueue_chain(cudaStream_t stream,
                                                            const std::shared_ptr<SharedActivations>& arena,
                                                            std::span<const Tensor> inputs,
                                                            std::span<const Tensor> outputs,
                                                            const Pass& pass) {
  // The image's window, a parameter of the final warp: sixteen bits per field (sizes bounded by
  // rife_fused_size_valid).
  const auto field = [](int v) { return static_cast<std::uintptr_t>(static_cast<std::uint16_t>(v)); };
  const FusedGraphs::Key key{
      inputs[0].handle + inputs[0].offset,
      outputs[0].handle + outputs[0].offset,
      outputs.size() > 1 ? outputs[1].handle + outputs[1].offset : 0,
      field(window_.x) | field(window_.y) << 16U | field(window_.width) << 32U | field(window_.height) << 48U,
      reinterpret_cast<std::uintptr_t>(arena->data()),
      static_cast<std::uintptr_t>(arena->generation()),
      static_cast<std::uintptr_t>(pass.encode) | static_cast<std::uintptr_t>(pass.a_slot) << 8U};
  const auto chain = [&] { return run(stream, arena, inputs[0], outputs, pass); };
  return graphs_.launch(stream, key, chain);
}

}  // namespace kirari::gpu::cuda
