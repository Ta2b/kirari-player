// The fused RIFE engine of the CUDA backend (engine.h): its parts and their weights, what it lays out in the
// lane's shared area, the chain of launches and the check at load. Reference: RIFE v4 (arXiv 2011.06294), the
// 4.22 lite and 4.25 models.
#include "gpu/nvidia/nets/rife/engine.h"

#include <algorithm>
#include <array>
#include <format>
#include <optional>
#include <string_view>
#include <utility>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/rife/image.h"
#include "gpu/nvidia/tensor_access.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"

namespace kirari::gpu::cuda {

namespace {

// A part of the network that was not made: no kernel takes its layers (cudaErrorInvalidValue), or CUDA
// refused.
std::unexpected<Refusal> not_made(cudaError_t error, std::string_view part) {
  if (error == cudaErrorInvalidValue)
    return refuse(RefusalCode::FormatUnsupported, std::format("CUDA RIFE: {} outside the kernels", part));
  return std::unexpected(cuda_refusal(error, std::format("CUDA RIFE: {}", part)));
}

}  // namespace

// --- Loading ---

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

std::expected<void, Refusal> RifeFusedEngine::build(const std::vector<RifeNativePiece>& pieces,
                                                    cudaStream_t loading) {
  if (pieces.size() != static_cast<std::size_t>(plan_.blocks) + 1 ||
      std::ranges::any_of(pieces, [](const RifeNativePiece& piece) { return piece.empty(); }))
    return refuse(RefusalCode::FormatUnsupported, "CUDA RIFE: the encoder and one piece per block expected");
  cudaError_t error = cudaSuccess;
  frames_ = rife::Frames::create(height_, width_, error);
  if (!frames_) return not_made(error, "images of a pair");
  encoder_ = rife::Encoder::create(pieces.front(), height_, width_, loading, error);
  if (!encoder_) return not_made(error, "encoder");
  for (const RifeNativePiece& piece : std::span(pieces).subspan(1))
    if (auto ok = add_block(piece, loading); !ok) return ok;
  // The weights are there before another lane launches the network.
  if (error = cudaStreamSynchronize(loading); error != cudaSuccess) return not_made(error, "weights");
  lay_out();
  return {};
}

std::expected<void, Refusal> RifeFusedEngine::add_block(const RifeNativePiece& piece, cudaStream_t loading) {
  const std::size_t k = blocks_.size();
  const auto refused = [k](cudaError_t error, std::string_view part) {
    return not_made(error, std::format("{} of block {}", part, k));
  };
  constexpr std::size_t kAround = 3;  // the first two layers and the last one
  const auto broken = [](const RifeNativeConv& a, const RifeNativeConv& b) { return a.cout != b.cin; };
  if (piece.size() <= kAround || std::ranges::adjacent_find(piece, broken) != piece.end())
    return refused(cudaErrorInvalidValue, "layers");
  const int scale = plan_.reduce[k], before = k == 0 ? 0 : plan_.reduce[k - 1];
  const int height = height_ / (4 * scale), width = width_ / (4 * scale);  // after the first two layers
  Block& block = blocks_.emplace_back();
  cudaError_t error = cudaSuccess;
  block.glue = rife::Glue::create(piece.front(), scale, before, loading, error);
  if (!block.glue) return refused(error, "input");
  block.down = Down::create(piece[1], height, width, loading, error);
  if (!block.down) return refused(error, "second convolution");
  block.chain = residual::Chain::create(std::span(piece).subspan(2, piece.size() - kAround), height, width,
                                        loading, error);
  if (!block.chain) return refused(error, "residual layers");
  using Gives = rife::Head::Gives;
  const Gives gives = k + 1 == static_cast<std::size_t>(plan_.blocks) ? Gives::kMotion
                      : scale == before                               ? Gives::kAdded
                                                                      : Gives::kTables;
  block.head = rife::Head::create(piece.back(), gives, height, width, loading, error);
  if (!block.head) return refused(error, "last layer");
  return {};
}

std::size_t RifeFusedEngine::points(int scale) const {
  return static_cast<std::size_t>(height_ / scale) * static_cast<std::size_t>(width_ / scale);
}

std::size_t RifeFusedEngine::flow_bytes() const {
  return points(1) * 4 * sizeof(std::uint16_t);
}

void RifeFusedEngine::lay_out() {
  std::size_t end = 0;
  const auto place = [&end](std::size_t bytes) {
    const std::size_t at = end;
    end += kernels::fused_align(bytes);
    return at;
  };
  constexpr std::size_t kHalf = sizeof(std::uint16_t);
  for (int j = 0; j < rife::kFlowTables; ++j)
    layout_.flow[static_cast<std::size_t>(j)] = place(points(rife::table_scale(j)) * 4 * kHalf);
  const std::size_t finest = points(rife::table_scale(rife::kFlowTables - 1));
  layout_.features = place(finest * 8 * kHalf);
  layout_.mask = place(finest * kHalf);
  layout_.motion = place(motion_ ? 0 : flow_bytes() + points(1) * kHalf);
  // The encoder has finished before anything else is written.
  layout_.bytes = std::max(static_cast<std::int64_t>(end), encoder_->workspace_bytes());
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
  auto engine = for_key(key);
  if (auto ok = engine->build(pieces, scratch.stream); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = engine->check_loaded(shared); !ok) return std::unexpected(std::move(ok.error()));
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
  // The check writes into the lane's shared area, on a stream of its own: the work still in flight on the
  // lanes (SPAN, another engine) finishes first. enqueue declares what it writes there: an engine that kept
  // something there redoes it.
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
  // its notice goes with them. The images the check kept came from its buffers, freed on return: a chain
  // input allocated at the same address must not take them over.
  forget_passes();
  return {};
}

void RifeFusedEngine::set_window(const kernels::Window& window) {
  const bool inside = window.x >= 0 && window.y >= 0 && window.width >= 1 && window.height >= 1 &&
                      window.x + window.width <= width_ && window.y + window.height <= height_;
  window_ = inside ? window : kernels::Window{.x = 0, .y = 0, .width = width_, .height = height_};
}

// --- The chain ---

rife::Tables RifeFusedEngine::tables(std::byte* base) const {
  rife::Tables tables;
  for (int j = 0; j < rife::kFlowTables; ++j) {
    const int scale = rife::table_scale(j);
    tables.flow[j] = {.data = base + layout_.flow[static_cast<std::size_t>(j)],
                      .height = height_ / scale,
                      .width = width_ / scale};
  }
  tables.features = base + layout_.features;
  tables.mask = base + layout_.mask;
  return tables;
}

std::expected<void, Refusal> RifeFusedEngine::run(cudaStream_t stream, const SharedActivations& arena,
                                                  const Tensor& input, std::span<const Tensor> outputs,
                                                  const Pass& pass) const {
  auto* const base = static_cast<std::byte*>(arena.data());
  const auto* const in = static_cast<const std::byte*>(tensor_address(input));
  // The planes of the input (kernels/spec/rife.h): both images, then the instant, the same everywhere.
  const std::size_t plane = static_cast<std::size_t>(height_) * static_cast<std::size_t>(width_) * 2U;
  const rife::Frame& a = frames_->at(pass.a_slot);
  const rife::Frame& b = frames_->at(pass.a_slot ^ 1U);
  if (pass.encode == Encode::Both) {
    if (auto ok = cuda_check(encoder_->run(stream, in, a, base), "native RIFE: encoder"); !ok) return ok;
  }
  if (pass.encode != Encode::None) {
    if (auto ok = cuda_check(encoder_->run(stream, in + 3 * plane, b, base), "native RIFE: encoder"); !ok)
      return ok;
  }

  const rife::Glue::Inputs glue{.a = &a, .b = &b, .time = in + 6 * plane, .tables = tables(base)};
  const rife::Motion motion =
      motion_ ? rife::Motion{.flow = tensor_address(outputs[0]), .mask = tensor_address(outputs[1])}
              : rife::Motion{.flow = base + layout_.motion, .mask = base + layout_.motion + flow_bytes()};
  // What a first convolution leaves goes where the flow of the image will be: the last head then writes on
  // lines that the L2 holds, rather than have it send to the memory what nobody reads any more.
  void* const work = motion.flow;
  for (const Block& block : blocks_) {
    const residual::Chain& chain = *block.chain;
    if (auto ok = cuda_check(block.glue->run(stream, glue, height_, width_, work), "native RIFE: assembly");
        !ok)
      return ok;
    if (auto ok = cuda_check(block.down->run(stream, work, chain.input(), chain.gap()),
                             "native RIFE: second convolution");
        !ok)
      return ok;
    if (auto ok = cuda_check(chain.run(stream), "native RIFE: residual layers"); !ok) return ok;
    if (auto ok =
            cuda_check(block.head->run(stream, chain, glue.tables, motion), "native RIFE: end of a block");
        !ok)
      return ok;
  }
  if (motion_) return {};
  return cuda_check(rife::launch_image({.height = height_,
                                        .width = width_,
                                        .images = in,
                                        .motion = motion,
                                        .window = window_,
                                        .warp = warp_,
                                        .image = tensor_address(outputs[0])},
                                       stream),
                    "native RIFE: image");
}

std::expected<void, Refusal> RifeFusedEngine::check_tensors(std::span<const Tensor> inputs,
                                                            std::span<const Tensor> outputs) const {
  if (inputs.size() != 1 || outputs.size() != outputs_.size())
    return refuse(RefusalCode::ShapeInvalid,
                  "fused RIFE: number of inputs or outputs different from the engine");
  const int h = height_;
  const int w = width_;
  const auto matches = [](const Tensor& t, const Shape& shape) {
    return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
  };
  if (!matches(inputs[0], input_shape()))
    return refuse(RefusalCode::ShapeInvalid,
                  "fused RIFE: input of a shape or type different from the engine");
  if (motion_ ? !(matches(outputs[0], Shape{.dims = {1, 4, h, w}}) &&
                  matches(outputs[1], Shape{.dims = {1, 1, h, w}}))
              : !matches(outputs[0], Shape{.dims = {1, 3, h, w}}))
    return refuse(RefusalCode::ShapeInvalid,
                  "fused RIFE: output of a shape or type different from the engine");
  return {};
}

std::expected<void, Refusal> RifeFusedEngine::enqueue(cudaStream_t stream,
                                                      const std::shared_ptr<SharedActivations>& arena,
                                                      std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs) {
  const Hint hint = std::exchange(hint_, Hint::None);
  const std::optional<std::uintptr_t> encoded = std::exchange(encoded_, std::nullopt);
  if (!arena) return refuse(RefusalCode::GraphInvalid, "fused RIFE: activation area missing");
  if (auto ok = check_tensors(inputs, outputs); !ok) return ok;
  if (auto ok = arena->reserve(layout_.bytes); !ok) return ok;
  arena->used(this, layout_.bytes);  // the bottom of the area, like a whole engine
  if (arena != zone_ || arena->generation() != zone_generation_) {
    zone_ = arena;
    zone_generation_ = arena->generation();
    graphs_.clear();  // captured on another address
  }
  const std::uintptr_t input = inputs[0].handle + inputs[0].offset;
  Pass pass{.encode = choose_encode(hint, encoded, input)};
  // A's slot: the first for two new images, switched when B becomes A, kept otherwise.
  pass.a_slot = pass.encode == Encode::Both ? 0U : pass.encode == Encode::Second ? a_slot_ ^ 1U : a_slot_;
  ++encodes_[static_cast<std::size_t>(pass.encode)];
  auto queued = enqueue_chain(stream, *arena, inputs, outputs, pass);
  if (queued) {
    encoded_ = input;
    a_slot_ = pass.a_slot;
  }
  return queued;
}

void RifeFusedEngine::forget_passes() {
  graphs_.clear();
  static_cast<void>(graphs_.take_notice());
  encoded_.reset();
  hint_ = Hint::None;
}

RifeFusedEngine::Encode RifeFusedEngine::choose_encode(Hint hint, std::optional<std::uintptr_t> encoded,
                                                       std::uintptr_t input) {
  // Nothing kept: a first call, or one after a call that failed.
  if (!encoded) return Encode::Both;
  if (hint == Hint::TimesOnly && *encoded == input) return Encode::None;
  return hint == Hint::Follows ? Encode::Second : Encode::Both;
}

std::expected<void, Refusal> RifeFusedEngine::enqueue_chain(cudaStream_t stream,
                                                            const SharedActivations& arena,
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
      reinterpret_cast<std::uintptr_t>(arena.data()),
      static_cast<std::uintptr_t>(arena.generation()),
      static_cast<std::uintptr_t>(pass.encode) | static_cast<std::uintptr_t>(pass.a_slot) << 8U};
  const auto chain = [&] { return run(stream, arena, inputs[0], outputs, pass); };
  return graphs_.launch(stream, key, chain);
}

}  // namespace kirari::gpu::cuda
