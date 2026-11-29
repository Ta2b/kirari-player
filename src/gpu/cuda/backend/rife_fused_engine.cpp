#include "gpu/cuda/backend/rife_fused_engine.h"

#include <algorithm>
#include <array>
#include <format>
#include <optional>
#include <utility>

#include "core/utf8_path.h"
#include "gpu/cuda/backend/cuda_status.h"
#include "gpu/cuda/backend/fused_trial_refusal.h"
#include "gpu/cuda/backend/rife_fused_kernels.h"

namespace kirari::gpu::cuda {

RifePieceContract rife_piece_contract(const RifeFusedKey& key, std::size_t piece, bool hwc8) {
  if (piece == 0)
    return {.input = {.dims = {1, 3, key.height, key.width}},
            .output = {.dims = {1, 4, key.height, key.width}}};
  const auto b = static_cast<int>(piece) - 1;
  const auto x = kernels::rife_fused_x(key.plan, b, key.height, key.width);
  const auto y = kernels::rife_fused_y(key.plan, b, key.height, key.width);
  return {.input = {.dims = {1, x.channels, x.height, x.width}},
          .output = {.dims = {1, y.channels, y.height, y.width}},
          .input_pitch = hwc8 ? kernels::rife_fused_hwc8_pitch(x.channels) : 0,
          .output_pitch = hwc8 ? kernels::rife_fused_hwc8_pitch(y.channels) : 0};
}

RifePieceContract rife_encoder_body_contract(const RifeFusedKey& key) {
  return {.input = {.dims = {1, 3, key.height, key.width}},
          .output = {.dims = {1, 16, key.height / 2, key.width / 2}},
          .output_pitch = 16};
}

static bool rife_piece_shapes_match(const TrtEngine& engine, const RifePieceContract& contract) {
  return engine.input_names().size() == 1 && engine.output_names().size() == 1 && engine.static_inputs() &&
         engine.input_shape(0) == contract.input && engine.output_shape(0) == contract.output;
}

bool rife_piece_matches(const TrtEngine& engine, const RifePieceContract& contract) {
  return rife_piece_shapes_match(engine, contract) && engine.input_pitch(0) == contract.input_pitch &&
         engine.output_pitch(0) == contract.output_pitch;
}
namespace {

// Pose la fenêtre d'accès persistante du flux (bytes 0 : la retire) ; les noyaux enfilés ou capturés ensuite
// la portent. hitRatio : la part de la fenêtre qui tient dans la réserve persistante.
cudaError_t set_l2_window(cudaStream_t stream, void* base, std::size_t bytes, std::size_t persisting) {
  cudaStreamAttrValue value{};
  value.accessPolicyWindow.base_ptr = base;
  value.accessPolicyWindow.num_bytes = bytes;
  value.accessPolicyWindow.hitRatio =
      bytes == 0 ? 0.0F : std::min(1.0F, static_cast<float>(persisting) / static_cast<float>(bytes));
  value.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
  value.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
  return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &value);
}

// Relevé hors lecture sur RTX 4070 Ti à 1920×1088. Les choix contrôlent
// seulement les tuiles et les tranches des sommes FP32.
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
  using Block = std::array<NativeTile, 4>;  // entrée, réduction, résidus, tête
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
                     .sums = RifeNativeSums::kF32,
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

}  // namespace

RifeFusedEngine::~RifeFusedEngine() {
  if (zone_) zone_->drop_region(this);  // sa région ne repousse plus celles des autres moteurs fusionnés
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
  // Les blocs grossiers, repris à chaud (next_warm) : ceux à la réduction du premier, sauf le dernier.
  while (engine->warm_blocks_ + 1 < key.plan.blocks &&
         key.plan.reduce[static_cast<std::size_t>(engine->warm_blocks_)] == key.plan.reduce[0]) {
    ++engine->warm_blocks_;
  }
  return engine;
}

std::expected<void, Refusal> RifeFusedEngine::finish_loading(const std::shared_ptr<SharedActivations>& shared,
                                                             std::int64_t activation) {
  layout_ = kernels::rife_fused_layout(plan_, height_, width_, hwc8_);
  own_activation_ = activation;
  scratch_offset_ = scratch_offset_for(*shared);
  if (auto ok = use_zone(shared); !ok) return ok;
  return check_loaded(shared);
}

std::expected<std::unique_ptr<RifeFusedEngine>, Refusal> RifeFusedEngine::load(
    nvinfer1::IRuntime& runtime, const std::filesystem::path& cache_dir, const RifeFusedKey& key,
    const std::shared_ptr<SharedActivations>& shared) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "RIFE fusionné : zone d'activation absente");
  if (!kernels::rife_fused_size_valid(key.plan, key.height, key.width) ||
      key.engines.size() != static_cast<std::size_t>(key.plan.blocks) + 1)
    return refuse(RefusalCode::GraphInvalid,
                  "RIFE fusionné : découpage ou taille que les noyaux ne prennent pas");
  auto engine = for_key(key);
  std::int64_t activation = 0;

  auto encode = TrtEngine::load(runtime, cache_dir / core::path_from_utf8(key.engines[0]), shared);
  if (!encode) return std::unexpected(std::move(encode.error()));
  // Une image à la fois (fusion3) : un moteur d'encodage de l'ancienne découpe, en lot de 2, est refusé.
  const bool encode_ok = rife_piece_matches(**encode, rife_piece_contract(key, 0, false));
  if (!encode_ok)
    return refuse(RefusalCode::ShapeInvalid, "RIFE fusionné : moteur d'encodage de forme inattendue");
  activation = std::max(activation, (*encode)->activation_bytes());
  engine->encode_ = std::move(*encode);
  auto blocks = engine->load_blocks(runtime, cache_dir, key, shared);
  if (!blocks) return std::unexpected(std::move(blocks.error()));
  activation = std::max(activation, *blocks);
  if (!key.encode_body.empty()) {
    auto body = TrtEngine::load(runtime, cache_dir / core::path_from_utf8(key.encode_body), shared);
    if (body && rife_piece_matches(**body, rife_encoder_body_contract(key)) &&
        (*body)->activation_bytes() <= activation)
      engine->encode_body_ = std::move(*body);
  }
  if (auto ok = engine->finish_loading(shared, activation); !ok)
    return std::unexpected(std::move(ok.error()));
  return engine;
}

std::expected<std::unique_ptr<RifeFusedEngine>, Refusal> RifeFusedEngine::load_native(
    const RifeFusedKey& key, const std::vector<RifeNativePiece>& pieces,
    const std::shared_ptr<SharedActivations>& shared) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "RIFE CUDA : zone d'activation absente");
  if (!kernels::rife_fused_size_valid(key.plan, key.height, key.width))
    return refuse(RefusalCode::ShapeInvalid, "RIFE CUDA : découpage ou taille hors des noyaux");
  FusedScratch scratch;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking),
                           "RIFE CUDA : flux de chargement");
      !ok)
    return std::unexpected(std::move(ok.error()));

  const std::vector<int> reduce(key.plan.reduce.begin(), key.plan.reduce.begin() + key.plan.blocks);
  constexpr RifeNativePrecision precision{RifeNativeSums::kF32, RifeNativeSums::kF32};
  auto tuned = native_preset(key);
  std::string error;
  auto net = RifeNativeNet::create(pieces, reduce, key.height, key.width, precision, scratch.stream, tuned,
                                   error, false);
  if (!net) return refuse(RefusalCode::FormatUnsupported, "RIFE CUDA : " + error);
  auto engine = for_key(key);
  engine->hwc8_ = true;
  engine->natives_.push_back(std::move(net));
  engine->set_route(std::vector<int>(pieces.size(), 0));
  if (auto ok = engine->finish_loading(shared, engine->native_workspace_); !ok)
    return std::unexpected(std::move(ok.error()));
  return engine;
}

std::expected<void, Refusal> RifeFusedEngine::check_loaded(const std::shared_ptr<SharedActivations>& shared) {
  // Une image de zéros trois fois par toute la chaîne, sur un flux à part : exécution à froid, capture,
  // rejeu.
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
    return std::unexpected(
        trial_cuda_refusal(error, std::format("RIFE fusionné : essai au chargement ({})", step)));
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
  // L'essai écrit dans la zone d'activation partagée de la voie, sur un flux à lui : le travail encore
  // en vol sur les voies (SPAN, un autre moteur) finit avant (A03-05). enqueue déclare ce qu'il y écrit :
  // un autre moteur qui y gardait ses tampons les refait.
  if (auto ok = drain_trial_device("RIFE fusionné : fin des voies avant essai"); !ok) return ok;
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
                                               drain_trial(scratch.stream, "RIFE fusionné : fin de l'essai"));
    if (!checked) return checked;
  }
  // Une capture refusée pendant l'essai laisse la chaîne tourner sans graphe : ce n'est pas un refus. Les
  // graphes de l'essai, sur des adresses qui disparaissent, ne servent plus ; les séries d'échecs repartent
  // de zéro, et sa notice part avec eux. L'encodage que l'essai a gardé venait de ses tampons, libérés au
  // retour : une entrée de la chaîne allouée à la même adresse ne doit pas le reprendre.
  forget_passes();
  return {};
}

// Les moteurs des blocs, de formes vérifiées, tous en plans ou tous en HWC8 (hwc8_) ; rend leurs plus
// grandes activations.
std::expected<std::int64_t, Refusal> RifeFusedEngine::load_blocks(
    nvinfer1::IRuntime& runtime, const std::filesystem::path& cache_dir, const RifeFusedKey& key,
    const std::shared_ptr<SharedActivations>& shared) {
  std::int64_t activation = 0;
  for (int b = 0; b < key.plan.blocks; ++b) {
    auto block = TrtEngine::load(
        runtime, cache_dir / core::path_from_utf8(key.engines[static_cast<std::size_t>(b) + 1]), shared);
    if (!block) return std::unexpected(std::move(block.error()));
    // Tous les blocs en plans, ou tous en HWC8 (construits ensemble, --inputIOFormats=hwc8) : les noyaux
    // écrivent X et lisent Y comme les moteurs les rangent.
    const auto piece = static_cast<std::size_t>(b) + 1;
    if (!rife_piece_shapes_match(**block, rife_piece_contract(key, piece, false)))
      return refuse(RefusalCode::ShapeInvalid,
                    std::format("RIFE fusionné : moteur du bloc {} de forme inattendue", b));
    const bool hwc8 = rife_piece_matches(**block, rife_piece_contract(key, piece, true));
    const bool planes = rife_piece_matches(**block, rife_piece_contract(key, piece, false));
    if (!(hwc8 || planes) || (b > 0 && hwc8 != hwc8_))
      return refuse(RefusalCode::FormatUnsupported,
                    std::format("RIFE fusionné : bloc {} rangé autrement que les autres", b));
    hwc8_ = hwc8;
    activation = std::max(activation, (*block)->activation_bytes());
    blocks_.push_back(std::move(*block));
  }
  return activation;
}

void RifeFusedEngine::set_window(const kernels::Window& window) {
  const bool inside = window.x >= 0 && window.y >= 0 && window.width >= 1 && window.height >= 1 &&
                      window.x + window.width <= width_ && window.y + window.height <= height_;
  window_ = inside ? window : kernels::Window{.x = 0, .y = 0, .width = width_, .height = height_};
}

std::expected<void, Refusal> RifeFusedEngine::run_trt_encoder(cudaStream_t stream,
                                                              const std::shared_ptr<SharedActivations>& arena,
                                                              const Tensor& image, const Tensor& encoded,
                                                              bool hwc4) {
  if (!encode_hybrid_)
    return encode_->enqueue_plain(stream, arena, std::span(&image, 1), std::span(&encoded, 1));
  // X du dernier bloc, encore libre : le corps de l'encodeur y range 16 canaux à demi-taille.
  const auto last = static_cast<std::size_t>(plan_.blocks - 1);
  const auto base = reinterpret_cast<std::uintptr_t>(arena->data());
  const Tensor hidden = fused_tensor(base, scratch_offset_ + layout_.x[last], 16, height_ / 2, width_ / 2);
  if (auto ok = encode_body_->enqueue_plain(stream, arena, std::span(&image, 1), std::span(&hidden, 1)); !ok)
    return ok;
  return cuda_check(
      encode_tail_->encode(stream, fused_address(hidden), fused_address(encoded), arena->data(), hwc4),
      "RIFE Lite : transposée de l'encodeur hybride");
}

std::size_t RifeFusedEngine::scratch_offset_for(SharedActivations& zone) {
  // Sa propre région, au-dessus des activations et des régions des autres moteurs fusionnés de la zone :
  // RIFE plein et RIFE demi-taille (échelle par paire) ne s'effacent plus l'un l'autre leur encodage gardé.
  return static_cast<std::size_t>(
      zone.region_offset(this, own_activation_, static_cast<std::int64_t>(layout_.bytes)));
}

std::expected<void, Refusal> RifeFusedEngine::use_zone(const std::shared_ptr<SharedActivations>& zone) {
  const auto needed = static_cast<std::int64_t>(scratch_offset_ + layout_.bytes);
  if (auto ok = zone->reserve(needed); !ok) return ok;
  if (zone_ && zone_ != zone) zone_->drop_region(this);  // la région suit le moteur dans sa nouvelle zone
  zone_ = zone;
  zone_generation_ = zone->generation();
  graphs_.clear();  // les graphes capturés l'étaient sur une autre adresse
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
      .encode_hwc4 = piece_net(0) != nullptr || encode_hybrid_};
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
                                                        const RifeNativeNet* net,
                                                        const FusedFinishParams* finish) {
  const auto i = static_cast<std::size_t>(b);
  if (net != nullptr) {
    std::optional<FusedGlueParams> glue;
    if (net->glues(b)) glue = glue_params(in, b, base, encode_a, encode_b, true);
    return cuda_check(net->block(stream, b, base + layout_.x[i], base + layout_.y[i], arena->data(),
                                 glue ? &*glue : nullptr, finish),
                      "RIFE natif : bloc");
  }
  const kernels::FusedDims x = kernels::rife_fused_x(plan_, b, height_, width_);
  const kernels::FusedDims y = kernels::rife_fused_y(plan_, b, height_, width_);
  const auto at = [base](std::size_t offset) { return reinterpret_cast<std::uintptr_t>(base + offset); };
  const Tensor block_in = fused_tensor(at(layout_.x[i]), 0, x.channels, x.height, x.width);
  const Tensor block_out = fused_tensor(at(layout_.y[i]), 0, y.channels, y.height, y.width);
  return blocks_[i]->enqueue_plain(stream, arena, std::span(&block_in, 1), std::span(&block_out, 1));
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
  const auto at = [base](std::size_t offset) { return reinterpret_cast<std::uintptr_t>(base + offset); };
  const auto at_ptr = [base](std::size_t offset) { return static_cast<void*>(base + offset); };
  const void* const in = fused_address(input);

  // Deux emplacements d'encodage (4 canaux chacun) : A dans a_slot, B dans l'autre, une image par passe de
  // l'encodeur ; l'image B est aux plans 3 à 5 de l'entrée. Second : l'encodage de B de l'appel précédent,
  // intact, devient celui de A sans copie (a_slot a basculé), et B s'encode à la place de l'ancien A.
  const std::size_t image_bytes =
      std::size_t{3} * static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 2U;
  const std::size_t encode_bytes =
      std::size_t{4} * static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 2U;
  const auto encode_image = [&](std::uint64_t image_offset,
                                std::size_t encode_offset) -> std::expected<void, Refusal> {
    if (const RifeNativeNet* net = piece_net(0))
      return cuda_check(net->encode(stream, static_cast<const std::byte*>(in) + image_offset,
                                    at_ptr(encode_offset), arena->data(), true),
                        "RIFE natif : encodeur");
    const Tensor image = fused_tensor(input.handle, input.offset + image_offset, 3, h, w);
    const Tensor encoded = fused_tensor(at(encode_offset), 0, 4, h, w);
    return run_trt_encoder(stream, arena, image, encoded, encode_hybrid_);
  };
  const std::size_t encode_a = layout_.encode + a_slot * encode_bytes;
  const std::size_t encode_b = layout_.encode + (a_slot ^ 1U) * encode_bytes;
  if (encode == Encode::Both) {
    if (auto ok = encode_image(0, encode_a); !ok) return ok;
  }
  if (encode != Encode::None) {
    if (auto ok = encode_image(image_bytes, encode_b); !ok) return ok;
  }

  // À chaud (P6.15), les Y des blocs grossiers restent ceux de l'appel précédent : la chaîne reprend à
  // l'entrée du premier bloc fin, que la colle bâtit sur eux.
  const int first = pass.first_block;
  if (first > 0) {
    if (!glued(first)) {
      if (auto ok = launch_glue(stream, in, first, base, encode_a, encode_b); !ok) return ok;
    }
  } else {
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
                                                 .encode_hwc4 = piece_net(0) != nullptr || encode_hybrid_},
                                                stream),
                             "fused_entry<<<>>>");
        !ok)
      return ok;
  }
  const FusedFinishParams finish = finish_params(in, base, outputs);
  // La colle d'un bloc dont le réseau natif calcule l'entrée à la volée ne passe pas : lui la refait.
  // Le dernier bloc d'un réseau natif qui sait faire la fin la fait dans sa dernière couche, au bit près.
  const bool fused = fused_end(finish);
  for (int b = first; b < plan_.blocks; ++b) {
    const FusedFinishParams* const end = fused && b + 1 == plan_.blocks ? &finish : nullptr;
    if (auto ok = run_block(stream, arena, in, b, base, encode_a, encode_b, piece_net(b + 1), end); !ok)
      return ok;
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
  FusedFinishParams finish{
      .height = h,
      .width = w,
      .input = in,
      .x_last = at_ptr(layout_.x[last]),
      .y_last = at_ptr(layout_.y[last]),
      .y_height = y_last.height,
      .y_width = y_last.width,
      .x_pitch = glued(plan_.blocks - 1)
                     ? kRifeCompactFlowPitch
                     : pitch(kernels::rife_fused_x(plan_, plan_.blocks - 1, h, w).channels),
      .y_pitch = pitch(y_last.channels)};
  if (motion_) {
    finish.flow = fused_address(outputs[0]);
    finish.mask = fused_address(outputs[1]);
  } else {
    finish.image = fused_address(outputs[0]);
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
  const bool warm = std::exchange(warm_next_, false);
  if (!arena) return refuse(RefusalCode::GraphInvalid, "RIFE fusionné : zone d'activation absente");
  if (inputs.size() != 1 || outputs.size() != outputs_.size())
    return refuse(RefusalCode::ShapeInvalid,
                  "RIFE fusionné : nombre d'entrées ou de sorties différent du moteur");
  const int h = height_;
  const int w = width_;
  const auto matches = [](const Tensor& t, const Shape& shape) {
    return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
  };
  if (!matches(inputs[0], Shape{.dims = {1, kernels::kFusedInputPlanes, h, w}}))
    return refuse(RefusalCode::ShapeInvalid,
                  "RIFE fusionné : entrée de forme ou de type différents du moteur");
  if (motion_ ? !(matches(outputs[0], Shape{.dims = {1, 4, h, w}}) &&
                  matches(outputs[1], Shape{.dims = {1, 1, h, w}}))
              : !matches(outputs[0], Shape{.dims = {1, 3, h, w}}))
    return refuse(RefusalCode::ShapeInvalid,
                  "RIFE fusionné : sortie de forme ou de type différents du moteur");
  // Lancé sur une autre voie que celle du chargement, la zone a grandi, ou un moteur entier de la zone a des
  // activations plus hautes que les tampons (un SPAN chargé après) : tampons repris au-dessus, graphes jetés.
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
  // L'emplacement de A : remis à zéro pour deux images neuves, basculé quand B devient A, gardé sinon.
  pass.a_slot = pass.encode == Encode::Both ? 0U : pass.encode == Encode::Second ? a_slot_ ^ 1U : a_slot_;
  // À chaud : le lecteur autorise la reprise des Y sur une paire calme, si ses tampons sont intacts.
  pass.first_block = warm && warm_ready_ && kept_intact(*arena) ? warm_blocks_ : 0;
  warm_ready_ = false;  // repris si la chaîne est enfilée jusqu'au bout
  kept_.reset();
  ++encodes_[static_cast<std::size_t>(pass.encode)];
  // Les activations des noyaux natifs, sous les tampons de la chaîne : comme celles d'un moteur entier.
  if (native_on_) arena->used(this, native_workspace_);
  auto queued = enqueue_chain(stream, arena, inputs, outputs, pass);
  // Ses tampons, au-dessus des activations de ses morceaux (qui se sont déclarés) : le gardien d'avant, s'il
  // était un autre moteur fusionné, les refera.
  arena->wrote(this, static_cast<std::int64_t>(scratch_offset_),
               static_cast<std::int64_t>(scratch_offset_ + layout_.bytes));
  if (queued) {
    arena->keep(this, static_cast<std::int64_t>(scratch_offset_),
                static_cast<std::int64_t>(scratch_offset_ + layout_.bytes));
    kept_ = Kept{
        .input = input, .zone = arena->data(), .generation = arena->generation(), .offset = scratch_offset_};
    a_slot_ = pass.a_slot;
    warm_ready_ = true;
  }
  return queued;
}

bool RifeFusedEngine::kept_intact(const SharedActivations& arena) const {
  return kept_ && arena.kept_by(this) && kept_->zone == arena.data() &&
         kept_->generation == arena.generation() && kept_->offset == scratch_offset_;
}

RifeFusedEngine::Encode RifeFusedEngine::choose_encode(const SharedActivations& arena, Hint hint,
                                                       std::uintptr_t input) const {
  // L'encodage gardé sert si la zone, une fois prise, est celle du dernier appel mené au bout, les tampons à
  // la même place, et qu'aucun autre moteur n'a écrit sur eux depuis (C03-01 : un SPAN qui passe entre deux
  // appels n'écrit que sous eux) ; tout le reste (autre voie, zone agrandie, autre moteur fusionné, appel en
  // échec) encode les deux images.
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
  // La fenêtre de l'image, paramètre du warp final : seize bits par champ (tailles bornées par
  // rife_fused_size_valid).
  const auto field = [](int v) { return static_cast<std::uintptr_t>(static_cast<std::uint16_t>(v)); };
  const FusedGraphs::Key key{
      inputs[0].handle + inputs[0].offset,
      outputs[0].handle + outputs[0].offset,
      outputs.size() > 1 ? outputs[1].handle + outputs[1].offset : 0,
      field(window_.x) | field(window_.y) << 16U | field(window_.width) << 32U | field(window_.height) << 48U,
      reinterpret_cast<std::uintptr_t>(arena->data()),
      static_cast<std::uintptr_t>(arena->generation()),
      static_cast<std::uintptr_t>(pass.encode) | static_cast<std::uintptr_t>(pass.a_slot) << 8U |
          static_cast<std::uintptr_t>(pass.first_block) << 16U |
          static_cast<std::uintptr_t>(l2_persisting_ != 0 && l2_max_window_ != 0) << 24U |
          route_code_ << 25U};
  const auto chain = [&] { return run(stream, arena, inputs[0], outputs, pass); };
  if (l2_persisting_ == 0 || l2_max_window_ == 0) return graphs_.launch(stream, key, chain);
  // Les deux emplacements de l'encodage (4 canaux FP16 chacun), relus par la colle de chaque bloc.
  auto* encode = static_cast<std::byte*>(arena->data()) + scratch_offset_ + layout_.encode;
  const std::size_t bytes = std::min(
      std::size_t{16} * static_cast<std::size_t>(height_) * static_cast<std::size_t>(width_), l2_max_window_);
  if (auto ok = cuda_check(set_l2_window(stream, encode, bytes, l2_persisting_), "cudaStreamSetAttribute");
      !ok)
    return ok;
  auto launched = graphs_.launch(stream, key, chain);
  // Retirée aussitôt : les autres moteurs de la voie (SPAN, moteurs entiers) n'en héritent pas.
  const cudaError_t reset = set_l2_window(stream, nullptr, 0, 0);
  if (!launched) return launched;
  return cuda_check(reset, "cudaStreamSetAttribute");
}

}  // namespace kirari::gpu::cuda
