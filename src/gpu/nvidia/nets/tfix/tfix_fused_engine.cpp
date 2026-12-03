// Sections : L'encodeur ; La fenêtre.
//
// TemporalFix fusionné vu comme deux gpu::Engine (tfix_fused_engine.h) : le chargement des morceaux
// TensorRT ou natifs, puis l'encodeur et la fenêtre mis en file, chacun en un graphe CUDA rejoué.
#include "gpu/nvidia/nets/tfix/tfix_fused_engine.h"

#include <algorithm>
#include <format>
#include <utility>

#include "core/utf8_path.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/tfix/tfix_fused_kernels.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"
#include "prepare/onnx_cache.h"
#include "prepare/onnx_frames.h"

namespace kirari::gpu::cuda {
namespace {

// Les noms des entrées de la fenêtre, ceux du graphe du cache de l'encodeur
// (app/play/engines/temporal_fix_model.h).
constexpr std::string_view kInput = "input";
constexpr std::string_view kFeatures = "features";

int work(int net, bool half) {
  return half ? 2 * net : net;
}

bool matches(const Tensor& t, const Shape& shape) {
  return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
}

std::expected<std::unique_ptr<TrtEngine>, Refusal> load_piece(
    nvinfer1::IRuntime& runtime, const std::filesystem::path& cache_dir, const std::string& file,
    const TfixPieceShapes& shapes, const std::shared_ptr<SharedActivations>& shared) {
  auto engine = TrtEngine::load(runtime, cache_dir / core::path_from_utf8(file), shared);
  if (!engine) return std::unexpected(std::move(engine.error()));
  if (!tfix_piece_matches(**engine, shapes))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("TemporalFix fusionné : moteur {} de forme inattendue", file));
  return engine;
}

void* base_at(void* base, std::size_t elements) {
  return static_cast<std::byte*>(base) + elements * 2U;
}

Shape dims_shape(std::int64_t n, const kernels::TfixDims& d) {
  return {.dims = {n, d.channels, d.height, d.width}};
}

}  // namespace

TfixPieceShapes tfix_piece_shapes(bool window, int piece, int h, int w) {
  if (!window)
    return {.input = {.dims = {1, kernels::kTfixImage, h, w}},
            .output = {.dims = {1, kernels::kTfixTraits, h, w}}};
  if (piece < kernels::kTfixLevels)
    return {.input = dims_shape(kernels::kTfixSupports, kernels::tfix_block_x(piece, h, w)),
            .output = dims_shape(kernels::kTfixSupports, kernels::tfix_block_y(piece, h, w))};
  const auto level = kernels::tfix_level(2, h, w, kernels::kTfixConf);
  return {.input = dims_shape(kernels::kTfixSupports, level),
          .output = {.dims = {kernels::kTfixSupports, 1, level.height, level.width}}};
}

bool tfix_piece_matches(const TrtEngine& engine, const TfixPieceShapes& shapes) {
  const auto pitch = [&](const Shape& shape) {
    return shapes.hwc8 ? static_cast<int>((shape.dims[1] + 7) / 8 * 8) : 0;
  };
  return engine.input_names().size() == 1 && engine.output_names().size() == 1 && engine.static_inputs() &&
         engine.input_shape(0) == shapes.input && engine.output_shape(0) == shapes.output &&
         engine.input_pitch(0) == pitch(shapes.input) && engine.output_pitch(0) == pitch(shapes.output);
}

// --- L'encodeur ---

std::expected<std::unique_ptr<TfixEncoderEngine>, Refusal> TfixEncoderEngine::load(
    nvinfer1::IRuntime& runtime, const std::filesystem::path& cache_dir, const TfixFusedKey& key,
    const std::shared_ptr<SharedActivations>& shared) {
  if (key.window || key.engines.size() != 1 || !kernels::tfix_size_valid(key.height, key.width))
    return refuse(RefusalCode::GraphInvalid, "TemporalFix fusionné : clé d'encodeur invalide");
  std::unique_ptr<TfixEncoderEngine> engine(new TfixEncoderEngine());
  engine->height_ = key.height;
  engine->width_ = key.width;
  engine->half_ = key.half;
  auto encode = load_piece(runtime, cache_dir, key.engines[0],
                           tfix_piece_shapes(false, 0, key.height, key.width), shared);
  if (!encode) return std::unexpected(std::move(encode.error()));
  engine->encode_ = std::move(*encode);
  return engine;
}

std::expected<std::unique_ptr<TfixEncoderEngine>, Refusal> TfixEncoderEngine::load_direct(
    const TfixFusedKey& key, const std::vector<RifeNativePiece>& pieces,
    const std::shared_ptr<SharedActivations>& shared) {
  if (key.window || !kernels::tfix_size_valid(key.height, key.width))
    return refuse(RefusalCode::GraphInvalid, "TemporalFix CUDA direct : clé d'encodeur invalide");
  std::unique_ptr<TfixEncoderEngine> engine(new TfixEncoderEngine());
  engine->height_ = key.height;
  engine->width_ = key.width;
  engine->half_ = key.half;
  std::string error;
  engine->native_ = TfixNativeNet::create(pieces, key.height, key.width, ConvSums::kF16, error);
  if (!engine->native_) return refuse(RefusalCode::FormatUnsupported, "TemporalFix CUDA direct : " + error);
  engine->native_on_ = true;
  if (auto ok = shared->reserve(engine->native_->encoder_workspace_bytes()); !ok)
    return std::unexpected(std::move(ok.error()));
  return engine;
}

Shape TfixEncoderEngine::input_shape() const {
  return {.dims = {1, kernels::kTfixImage, work(height_, half_), work(width_, half_)}};
}

Shape TfixEncoderEngine::output_shape() const {
  return {.dims = {1, kernels::tfix_packed_planes(height_, width_, half_), work(height_, half_),
                   work(width_, half_)}};
}

std::expected<void, Refusal> TfixEncoderEngine::enqueue(cudaStream_t stream,
                                                        const std::shared_ptr<SharedActivations>& arena,
                                                        std::span<const Tensor> inputs,
                                                        std::span<const Tensor> outputs) {
  if (inputs.size() != 1 || outputs.size() != 1 || !matches(inputs[0], input_shape()) ||
      !matches(outputs[0], output_shape()))
    return refuse(RefusalCode::ShapeInvalid,
                  "TemporalFix fusionné : encodeur, entrée ou sortie différente du moteur");
  const kernels::TfixPacked packed = kernels::tfix_packed(height_, width_, half_);
  const Tensor& rgb = inputs[0];
  const Tensor& out = outputs[0];
  void* const packed_ptr = fused_address(out);
  Tensor image = rgb;
  if (half_) {
    if (auto ok = cuda_check(launch_tfix_pool(fused_address(rgb), packed_ptr, height_, width_, stream),
                             "tfix_pool<<<>>>");
        !ok)
      return ok;
    image = fused_tensor(out.handle, out.offset + packed.image * 2U, kernels::kTfixImage, height_, width_);
  }
  const Tensor traits =
      fused_tensor(out.handle, out.offset + packed.traits * 2U, kernels::kTfixTraits, height_, width_);
  if (native_on_) {
    // Les activations des noyaux natifs au bas de la zone, comme celles d'un moteur entier.
    const std::int64_t bytes = native_->encoder_workspace_bytes();
    if (arena->bytes() < bytes) {
      if (auto ok = arena->reserve(bytes); !ok) return ok;
    }
    arena->used(this, bytes);
    if (auto ok =
            cuda_check(native_->encode(stream, fused_address(image), fused_address(traits), arena->data()),
                       "TemporalFix natif : encodeur");
        !ok)
      return ok;
  } else if (auto ok = encode_->enqueue_plain(stream, arena, std::span(&image, 1), std::span(&traits, 1));
             !ok) {
    return ok;
  }
  return cuda_check(launch_tfix_pyramid(fused_address(rgb), packed_ptr, height_, width_, half_, stream),
                    "tfix_pyramid<<<>>>");
}

// --- La fenêtre ---

TfixWindowEngine::~TfixWindowEngine() {
  if (zone_) zone_->drop_region(this);
}

Shape TfixWindowEngine::image_shape() const {
  return {.dims = {1, kernels::kTfixImage, work(height_, half_), work(width_, half_)}};
}

Shape TfixWindowEngine::packed_shape() const {
  return {.dims = {1, kernels::tfix_packed_planes(height_, width_, half_), work(height_, half_),
                   work(width_, half_)}};
}

std::expected<std::unique_ptr<TfixWindowEngine>, Refusal> TfixWindowEngine::load(
    nvinfer1::IRuntime& runtime, const std::filesystem::path& cache_dir, const TfixFusedKey& key,
    const std::shared_ptr<SharedActivations>& shared) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "TemporalFix fusionné : zone d'activation absente");
  if (!key.window || key.engines.size() != 4 || !kernels::tfix_size_valid(key.height, key.width))
    return refuse(RefusalCode::GraphInvalid, "TemporalFix fusionné : clé de fenêtre invalide");
  std::unique_ptr<TfixWindowEngine> engine(new TfixWindowEngine());
  const int h = key.height;
  const int w = key.width;
  engine->height_ = h;
  engine->width_ = w;
  engine->half_ = key.half;
  for (int r = 0; r < kernels::kTfixFrames; ++r)
    engine->inputs_.push_back(prepare::frame_input_name(kInput, r));
  for (int r = 0; r < kernels::kTfixFrames; ++r)
    engine->inputs_.push_back(prepare::feature_input_name(kFeatures, r));
  std::int64_t activation = 0;
  // Les moteurs de la fenêtre, en plans (anciens moteurs, plans préconstruits) ou en HWC8 : la clé le dit.
  engine->hwc8_ = key.hwc8;
  const auto shapes = [&](int piece) {
    TfixPieceShapes s = tfix_piece_shapes(true, piece, h, w);
    s.hwc8 = key.hwc8;
    return s;
  };
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    const auto i = static_cast<std::size_t>(b);
    auto block = load_piece(runtime, cache_dir, key.engines[i], shapes(b), shared);
    if (!block) return std::unexpected(std::move(block.error()));
    activation = std::max(activation, (*block)->activation_bytes());
    engine->blocks_[i] = std::move(*block);
  }
  auto conf = load_piece(runtime, cache_dir, key.engines[3], shapes(3), shared);
  if (!conf) return std::unexpected(std::move(conf.error()));
  activation = std::max(activation, (*conf)->activation_bytes());
  engine->conf_ = std::move(*conf);
  engine->layout_ = kernels::tfix_layout(h, w, key.half, engine->pixel());
  engine->trt_activation_ = activation;
  engine->own_activation_ = activation;
  engine->scratch_offset_ = engine->scratch_offset_for(*shared);
  if (auto ok = engine->use_zone(shared); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = engine->warm_up(shared); !ok) return std::unexpected(std::move(ok.error()));
  return engine;
}

std::expected<std::unique_ptr<TfixWindowEngine>, Refusal> TfixWindowEngine::load_direct(
    const TfixFusedKey& key, const std::vector<RifeNativePiece>& pieces,
    const std::shared_ptr<SharedActivations>& shared) {
  if (!shared)
    return refuse(RefusalCode::GraphInvalid, "TemporalFix CUDA direct : zone d'activation absente");
  if (!key.window || !kernels::tfix_size_valid(key.height, key.width))
    return refuse(RefusalCode::GraphInvalid, "TemporalFix CUDA direct : clé de fenêtre invalide");
  std::unique_ptr<TfixWindowEngine> engine(new TfixWindowEngine());
  engine->height_ = key.height;
  engine->width_ = key.width;
  engine->half_ = key.half;
  engine->hwc8_ = key.hwc8;
  for (int r = 0; r < kernels::kTfixFrames; ++r)
    engine->inputs_.push_back(prepare::frame_input_name(kInput, r));
  for (int r = 0; r < kernels::kTfixFrames; ++r)
    engine->inputs_.push_back(prepare::feature_input_name(kFeatures, r));
  std::string error;
  engine->native_ = TfixNativeNet::create(pieces, key.height, key.width, ConvSums::kF16, error);
  if (!engine->native_) return refuse(RefusalCode::FormatUnsupported, "TemporalFix CUDA direct : " + error);
  if (auto ok = engine->use_native(true, shared); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = engine->warm_up(shared); !ok) return std::unexpected(std::move(ok.error()));
  return engine;
}

// Une fenêtre de zéros trois fois par toute la chaîne, sur un flux à part : les quatorze entrées lisent les
// deux mêmes tampons.
std::expected<void, Refusal> TfixWindowEngine::warm_up(const std::shared_ptr<SharedActivations>& shared) {
  const int h = height_;
  const int w = width_;
  const bool half = half_;
  TfixWindowEngine* const engine = this;
  const auto plane = static_cast<std::size_t>(work(h, half)) * static_cast<std::size_t>(work(w, half)) * 2U;
  const std::size_t image_bytes = kernels::kTfixImage * plane;
  const std::size_t packed_bytes = static_cast<std::size_t>(kernels::tfix_packed_planes(h, w, half)) * plane;
  FusedScratch scratch;
  const auto failed = [](cudaError_t error, const char* step) {
    return std::unexpected(
        trial_cuda_refusal(error, std::format("TemporalFix fusionné : essai au chargement ({})", step)));
  };
  const std::array<std::size_t, 3> sizes{image_bytes, packed_bytes, image_bytes};
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    if (cudaError_t e = cudaMalloc(&scratch.buffers[i], sizes[i]); e != cudaSuccess)
      return failed(e, "cudaMalloc");
    if (cudaError_t e = cudaMemset(scratch.buffers[i], 0, sizes[i]); e != cudaSuccess)
      return failed(e, "cudaMemset");
  }
  if (cudaError_t e = cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking); e != cudaSuccess)
    return failed(e, "cudaStreamCreate");
  if (auto ok = drain_trial_device("TemporalFix fusionné : fin des voies avant essai"); !ok)
    return std::unexpected(std::move(ok.error()));
  const Shape image = engine->image_shape();
  const Shape packed = engine->packed_shape();
  std::vector<Tensor> inputs;
  inputs.reserve(2 * static_cast<std::size_t>(kernels::kTfixFrames));
  for (int r = 0; r < kernels::kTfixFrames; ++r)
    inputs.push_back({.type = TensorType::F16,
                      .shape = image,
                      .handle = reinterpret_cast<std::uintptr_t>(scratch.buffers[0]),
                      .offset = 0});
  for (int r = 0; r < kernels::kTfixFrames; ++r)
    inputs.push_back({.type = TensorType::F16,
                      .shape = packed,
                      .handle = reinterpret_cast<std::uintptr_t>(scratch.buffers[1]),
                      .offset = 0});
  const Tensor out{.type = TensorType::F16,
                   .shape = image,
                   .handle = reinterpret_cast<std::uintptr_t>(scratch.buffers[2]),
                   .offset = 0};
  for (int pass = 0; pass < 3; ++pass) {
    auto queued = engine->enqueue(scratch.stream, shared, inputs, std::span(&out, 1));
    auto checked = fused_trial::finish_outcome(
        std::move(queued),
        drain_trial(scratch.stream, "TemporalFix fusionné : fin de l'essai au chargement"));
    if (!checked) return std::unexpected(std::move(checked.error()));
  }
  engine->graphs_.clear();
  static_cast<void>(engine->graphs_.take_notice());
  return {};
}

std::size_t TfixWindowEngine::scratch_offset_for(SharedActivations& zone) {
  return static_cast<std::size_t>(
      zone.region_offset(this, own_activation_, static_cast<std::int64_t>(layout_.bytes())));
}

std::expected<void, Refusal> TfixWindowEngine::follow_zone(const std::shared_ptr<SharedActivations>& arena) {
  const std::size_t offset = scratch_offset_for(*arena);
  const auto needed = static_cast<std::int64_t>(offset + layout_.bytes());
  if (arena == zone_ && offset == scratch_offset_ && arena->bytes() >= needed &&
      zone_generation_ == arena->generation())
    return {};
  scratch_offset_ = offset;
  return use_zone(arena);
}

std::expected<void, Refusal> TfixWindowEngine::use_zone(const std::shared_ptr<SharedActivations>& zone) {
  const auto needed = static_cast<std::int64_t>(scratch_offset_ + layout_.bytes());
  if (auto ok = zone->reserve(needed); !ok) return ok;
  if (zone_ && zone_ != zone) zone_->drop_region(this);
  zone_ = zone;
  zone_generation_ = zone->generation();
  graphs_.clear();  // capturés sur une autre adresse
  return {};
}

std::expected<void, Refusal> TfixWindowEngine::run(cudaStream_t stream,
                                                   const std::shared_ptr<SharedActivations>& arena) {
  const int h = height_;
  const int w = width_;
  void* const base = static_cast<std::byte*>(arena->data()) + scratch_offset_;
  const auto at = [base](std::size_t elements) {
    return reinterpret_cast<std::uintptr_t>(base) + elements * 2U;
  };
  const TfixShape shape = tfix_shape(h, w, half_, base, pixel());
  const auto block = [&](int b) -> std::expected<void, Refusal> {
    const auto i = static_cast<std::size_t>(b);
    if (native_on_)
      return cuda_check(
          native_->window(stream, b, base_at(base, layout_.x[i]), base_at(base, layout_.y[i]), arena->data()),
          "TemporalFix natif : bloc");
    const kernels::TfixDims x = kernels::tfix_block_x(b, h, w);
    const kernels::TfixDims y = kernels::tfix_block_y(b, h, w);
    const Tensor in =
        fused_tensor(at(layout_.x[i]), 0, x.channels, x.height, x.width, kernels::kTfixSupports);
    const Tensor out =
        fused_tensor(at(layout_.y[i]), 0, y.channels, y.height, y.width, kernels::kTfixSupports);
    return blocks_[i]->enqueue_plain(stream, arena, std::span(&in, 1), std::span(&out, 1));
  };
  if (auto ok = cuda_check(launch_tfix_first(shape, stream), "tfix_first<<<>>>"); !ok) return ok;
  if (auto ok = block(0); !ok) return ok;
  for (int level = 1; level < kernels::kTfixLevels; ++level) {
    if (native_on_ && native_->glues(level)) {
      if (auto ok = cuda_check(
              native_->window_glued(stream, level, shape,
                                    base_at(base, layout_.y[static_cast<std::size_t>(level)]), arena->data()),
              "TemporalFix natif : bloc, colle comprise");
          !ok)
        return ok;
      continue;
    }
    if (auto ok = cuda_check(launch_tfix_glue(shape, level, stream), "tfix_glue<<<>>>"); !ok) return ok;
    if (auto ok = block(level); !ok) return ok;
  }
  if (auto ok = cuda_check(launch_tfix_conf(shape, stream), "tfix_conf<<<>>>"); !ok) return ok;
  if (native_on_) {
    if (auto ok = cuda_check(native_->window(stream, kernels::kTfixLevels, base_at(base, layout_.conf_in),
                                             base_at(base, layout_.conf_out), arena->data()),
                             "TemporalFix natif : tête");
        !ok)
      return ok;
    return cuda_check(launch_tfix_blend(shape, stream), "tfix_blend<<<>>>");
  }
  const kernels::TfixDims half_level = kernels::tfix_level(2, h, w, 1);
  const Tensor conf_in = fused_tensor(at(layout_.conf_in), 0, kernels::kTfixConf, half_level.height,
                                      half_level.width, kernels::kTfixSupports);
  const Tensor conf_out =
      fused_tensor(at(layout_.conf_out), 0, 1, half_level.height, half_level.width, kernels::kTfixSupports);
  if (auto ok = conf_->enqueue_plain(stream, arena, std::span(&conf_in, 1), std::span(&conf_out, 1)); !ok)
    return ok;
  return cuda_check(launch_tfix_blend(shape, stream), "tfix_blend<<<>>>");
}

std::expected<void, Refusal> TfixWindowEngine::enqueue(cudaStream_t stream,
                                                       const std::shared_ptr<SharedActivations>& arena,
                                                       std::span<const Tensor> inputs,
                                                       std::span<const Tensor> outputs) {
  const auto frames = static_cast<std::size_t>(kernels::kTfixFrames);
  if (inputs.size() != 2 * frames || outputs.size() != 1)
    return refuse(RefusalCode::ShapeInvalid,
                  "TemporalFix fusionné : nombre d'entrées ou de sorties différent du moteur");
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (!matches(inputs[i], i < frames ? image_shape() : packed_shape()))
      return refuse(
          RefusalCode::ShapeInvalid,
          std::format("TemporalFix fusionné : entrée {} de forme ou de type différents du moteur", i));
  }
  if (!matches(outputs[0], image_shape()))
    return refuse(RefusalCode::ShapeInvalid,
                  "TemporalFix fusionné : sortie de forme ou de type différents du moteur");
  if (auto ok = follow_zone(arena); !ok) return ok;
  // La table des adresses, copiée sur le flux avant la chaîne : hors du graphe, qui la lit.
  TfixTable table;
  for (std::size_t r = 0; r < frames; ++r) {
    table.rgb[r] = fused_address(inputs[r]);
    table.packed[r] = fused_address(inputs[frames + r]);
  }
  table.out = fused_address(outputs[0]);
  auto* device_table = static_cast<std::byte*>(arena->data()) + scratch_offset_ + layout_.table * 2U;
  if (auto ok =
          cuda_check(cudaMemcpyAsync(device_table, &table, sizeof(table), cudaMemcpyHostToDevice, stream),
                     "cudaMemcpyAsync (table TemporalFix)");
      !ok)
    return ok;
  // Les activations des noyaux natifs, sous les tampons de la fenêtre : comme celles d'un moteur entier.
  if (native_on_) arena->used(this, native_->workspace_bytes());
  const FusedGraphs::Key key{reinterpret_cast<std::uintptr_t>(arena->data()),
                             static_cast<std::uintptr_t>(arena->generation()),
                             scratch_offset_,
                             (native_on_ ? 1U : 0U) | (hwc8_ ? 2U : 0U),  // les noyaux et la disposition
                             0,
                             0,
                             0};
  auto queued = graphs_.launch(stream, key, [&] { return run(stream, arena); });
  arena->wrote(this, static_cast<std::int64_t>(scratch_offset_),
               static_cast<std::int64_t>(scratch_offset_ + layout_.bytes()));
  return queued;
}

}  // namespace kirari::gpu::cuda
