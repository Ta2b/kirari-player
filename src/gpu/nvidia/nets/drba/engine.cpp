#include "gpu/nvidia/nets/drba/engine.h"

#include <algorithm>
#include <format>
#include <utility>

#include "core/utf8_path.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/drba/kernels.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"

namespace kirari::gpu::cuda {
namespace {

constexpr int kPackedX2 = 112;
constexpr int kPackedY2 = 56;
constexpr int kLastBlock = kernels::kDrbaFusedBlocks - 1;

}  // namespace

DrbaPieceContract drba_piece_contract(const DrbaFusedKey& key, std::size_t piece, bool hwc8) {
  const int h = key.height;
  const int w = key.width;
  const int t = key.plan.tail;
  if (piece == 0)
    return {.input = {.dims = {3, 3, h / t, w / t}},
            .output = {.dims = {3, kernels::kDrbaFusedEncodeChannels, h / t, w / t}}};
  const int b = static_cast<int>(piece) - 1;
  const auto x = kernels::drba_fused_x(key.plan, b, h, w);
  const auto y = kernels::drba_fused_y(key.plan, b, h, w);
  const bool packed = hwc8 && b == kLastBlock && t == 4 && h == 1088 && w == 1920;
  return {.input = {.dims = {1, x.channels, x.height, x.width}},
          .output = {.dims = {1, y.channels, y.height, y.width}},
          .input_pitch = packed ? kPackedX2 : 0,
          .output_pitch = packed ? kPackedY2 : 0};
}

static bool drba_piece_shapes_match(const TrtEngine& engine, const DrbaPieceContract& contract) {
  return engine.input_names().size() == 1 && engine.output_names().size() == 1 && engine.static_inputs() &&
         engine.input_shape(0) == contract.input && engine.output_shape(0) == contract.output;
}

bool drba_piece_matches(const TrtEngine& engine, const DrbaPieceContract& contract) {
  return drba_piece_shapes_match(engine, contract) && engine.input_pitch(0) == contract.input_pitch &&
         engine.output_pitch(0) == contract.output_pitch;
}

DrbaFusedEngine::~DrbaFusedEngine() {
  if (zone_) zone_->drop_region(this);  // sa région ne repousse plus celles des autres moteurs fusionnés
}

std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> DrbaFusedEngine::load(
    nvinfer1::IRuntime& runtime, const std::filesystem::path& cache_dir, const DrbaFusedKey& key,
    const std::shared_ptr<SharedActivations>& shared, std::span<const RifeNativeConv> native_tail) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "DistilDRBA fusionné : zone d'activation absente");
  if (!kernels::drba_fused_size_valid(key.plan, key.height, key.width) ||
      key.engines.size() != static_cast<std::size_t>(kernels::kDrbaFusedBlocks) + 1)
    return refuse(RefusalCode::GraphInvalid,
                  "DistilDRBA fusionné : découpage ou taille que les noyaux ne prennent pas");
  std::unique_ptr<DrbaFusedEngine> engine(new DrbaFusedEngine());
  engine->plan_ = key.plan;
  engine->height_ = key.height;
  engine->width_ = key.width;
  const int h = key.height;
  const int w = key.width;
  if (h == 1088 && w == 1920) {
    int device = 0, major = 0, minor = 0;
    engine->ada_1080p_ =
        cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
        major == 8 && minor == 9;
  }
  std::int64_t activation = 0;

  auto encode = TrtEngine::load(runtime, cache_dir / core::path_from_utf8(key.engines[0]), shared);
  if (!encode) return std::unexpected(std::move(encode.error()));
  const bool encode_ok = drba_piece_matches(**encode, drba_piece_contract(key, 0, false));
  if (!encode_ok)
    return refuse(RefusalCode::ShapeInvalid, "DistilDRBA fusionné : moteur d'encodage de forme inattendue");
  activation = std::max(activation, (*encode)->activation_bytes());
  engine->encode_ = std::move(*encode);
  auto blocks = engine->load_blocks(runtime, cache_dir, key, shared);
  if (!blocks) return std::unexpected(std::move(blocks.error()));
  activation = std::max(activation, *blocks);
  engine->set_layout();
  engine->own_activation_ = activation;
  engine->scratch_offset_ = engine->scratch_offset_for(*shared);
  if (auto ok = engine->use_zone(shared); !ok) return std::unexpected(std::move(ok.error()));

  if (auto ok = engine->check_loaded(shared, native_tail); !ok) return std::unexpected(std::move(ok.error()));
  return engine;
}

void DrbaFusedEngine::set_layout() {
  layout_ = kernels::drba_fused_layout(plan_, height_, width_);
  if (packed_tail_) {
    const auto reduced_plane =
        static_cast<std::size_t>(height_ / plan_.tail) * static_cast<std::size_t>(width_ / plan_.tail);
    const auto planar_tail = layout_.x[kLastBlock];
    packed_x_ = planar_tail + kernels::drba_fused_align(58U * reduced_plane * 2U);
    layout_.y[kLastBlock] = packed_x_ + kernels::drba_fused_align(kPackedX2 * reduced_plane * 2U);
    layout_.bytes = layout_.y[kLastBlock] + kernels::drba_fused_align(kPackedY2 * (reduced_plane / 4U) * 2U);
  }
  if (cuda_encode_) {
    cuda_encode_offset_ = kernels::drba_fused_align(layout_.bytes);
    layout_.bytes = cuda_encode_offset_ + kernels::drba_fused_align(DrbaBatchEncoder::scratch_bytes());
  }
}

std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> DrbaFusedEngine::load_cuda(
    const DrbaFusedKey& key, const std::shared_ptr<SharedActivations>& shared,
    const std::array<RifeNativePiece, 4>& recipe, bool ada) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "DistilDRBA CUDA direct : zone d'activation absente");
  if (key.width != 1920 || key.height != 1088 || key.plan.tail != 4) return load_generic(key, shared, recipe);
  auto engine = std::unique_ptr<DrbaFusedEngine>(new DrbaFusedEngine());
  engine->plan_ = key.plan;
  engine->height_ = key.height;
  engine->width_ = key.width;
  engine->ada_1080p_ = ada;
  engine->packed_tail_ = true;
  engine->hot_glue_ = ada;
  engine->hot_xor_ = ada;
  engine->cold_glue_ = ada;

  FusedScratch upload;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&upload.stream, cudaStreamNonBlocking),
                           "DistilDRBA CUDA direct : voie des poids");
      !ok)
    return std::unexpected(std::move(ok.error()));
  cudaError_t error = cudaSuccess;
  engine->cuda_encode_ = DrbaBatchEncoder::create(recipe[0], error);
  if (auto ok = cuda_check(error, "DistilDRBA CUDA direct : encodeur"); !ok)
    return std::unexpected(std::move(ok.error()));
  for (int block = 0; block < 2; ++block) {
    engine->coarse_[static_cast<std::size_t>(block)] =
        DrbaCoarseNative::create(block, recipe[static_cast<std::size_t>(block) + 1], upload.stream, error);
    if (auto ok = cuda_check(error, std::format("DistilDRBA CUDA direct : bloc {}", block)); !ok)
      return std::unexpected(std::move(ok.error()));
  }
  engine->tail_ = DrbaTailNative::create(recipe[3], upload.stream, error);
  if (auto ok = cuda_check(error, "DistilDRBA CUDA direct : bloc 2"); !ok)
    return std::unexpected(std::move(ok.error()));
  engine->set_layout();
  engine->scratch_offset_ = engine->scratch_offset_for(*shared);
  if (auto ok = engine->use_zone(shared); !ok) return std::unexpected(std::move(ok.error()));
  return engine;
}

namespace {

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}
constexpr int kGenericYPitch = 56;  // les 52 canaux de Y_k par pixel, au pas du moteur commun

}  // namespace

std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> DrbaFusedEngine::load_generic(
    const DrbaFusedKey& key, const std::shared_ptr<SharedActivations>& shared,
    const std::array<RifeNativePiece, 4>& recipe) {
  const int h = key.height, w = key.width, t = key.plan.tail;
  if (!kernels::drba_fused_size_valid(key.plan, h, w))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("DistilDRBA CUDA direct : taille {}×{} hors du plan", w, h));
  auto engine = std::unique_ptr<DrbaFusedEngine>(new DrbaFusedEngine());
  engine->plan_ = key.plan;
  engine->height_ = h;
  engine->width_ = w;
  std::array<std::array<int, 2>, 3> sizes{};
  std::size_t in_bytes = static_cast<std::size_t>(h / t) * static_cast<std::size_t>(w / t) *
                         kernels::kDrbaFusedEncodeChannels * 2U;  // un encodage par pixel
  std::size_t out_bytes = 0;
  for (int b = 0; b < kernels::kDrbaFusedBlocks; ++b) {
    const kernels::DrbaFusedDims x = kernels::drba_fused_x(key.plan, b, h, w);
    const kernels::DrbaFusedDims y = kernels::drba_fused_y(key.plan, b, h, w);
    sizes[static_cast<std::size_t>(b)] = {x.height, x.width};
    in_bytes = std::max(in_bytes, static_cast<std::size_t>(x.height) * static_cast<std::size_t>(x.width) *
                                      static_cast<std::size_t>(pad16(x.channels)) * 2U);
    out_bytes = std::max(out_bytes, static_cast<std::size_t>(y.height) * static_cast<std::size_t>(y.width) *
                                        kGenericYPitch * 2U);
  }
  FusedScratch upload;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&upload.stream, cudaStreamNonBlocking),
                           "DistilDRBA CUDA direct : voie des poids");
      !ok)
    return std::unexpected(std::move(ok.error()));
  std::string error;
  engine->generic_ = RifeNativeNet::create_drba(recipe, h / t, w / t, sizes, upload.stream, error);
  if (!engine->generic_) {
    if (const auto lost = clear_error(); lost != cudaSuccess)
      return std::unexpected(lost_refusal(lost, "DistilDRBA CUDA direct : réglage"));
    return refuse(RefusalCode::FormatUnsupported, "DistilDRBA CUDA direct : " + error);
  }
  const auto workspace =
      static_cast<std::size_t>(std::max<std::int64_t>(engine->generic_->workspace_bytes(), 256));
  for (auto [buffer, bytes] :
       {std::pair{&engine->generic_workspace_, workspace}, std::pair{&engine->generic_in_, in_bytes},
        std::pair{&engine->generic_out_, out_bytes}})
    if (auto ok = cuda_check(buffer->allocate(bytes), "DistilDRBA CUDA direct : tampons"); !ok)
      return std::unexpected(std::move(ok.error()));
  engine->set_layout();
  engine->scratch_offset_ = engine->scratch_offset_for(*shared);
  if (auto ok = engine->use_zone(shared); !ok) return std::unexpected(std::move(ok.error()));
  return engine;
}

// Les trois images réduites, une à une : l'encodeur commun écrit 16 canaux par pixel, remis en plans là où
// l'encodeur de TensorRT les écrit ; drba_post fait ensuite les échelles 1/2 et 1/4.
std::expected<void, Refusal> DrbaFusedEngine::encode_generic(cudaStream_t stream, std::byte* base) {
  const int t = plan_.tail, eh = height_ / t, ew = width_ / t;
  const std::size_t plane = static_cast<std::size_t>(eh) * static_cast<std::size_t>(ew) * 2U;
  std::byte* const images = base + layout_.x[kLastBlock];
  std::byte* const encoded = images + kernels::kDrbaFusedImagePlanes * plane;
  for (std::size_t i = 0; i < 3; ++i) {
    if (auto ok = cuda_check(generic_->encode(stream, images + i * 3U * plane, generic_in_.as<void>(),
                                              generic_workspace_.as<void>()),
                             "DistilDRBA CUDA direct : encodeur");
        !ok)
      return ok;
    if (auto ok = cuda_check(
            launch_drba_pixels_to_planes(
                generic_in_.as<void>(), encoded + i * kernels::kDrbaFusedEncodeChannels * plane,
                kernels::kDrbaFusedEncodeChannels, kernels::kDrbaFusedEncodeChannels, eh, ew, stream),
            "drba_pixels_to_planes<<<>>>");
        !ok)
      return ok;
  }
  return cuda_check(launch_drba_post({.enc_height = eh,
                                      .enc_width = ew,
                                      .x2 = images,
                                      .x1 = base + layout_.x[1],
                                      .x0 = base + layout_.x[0]},
                                     stream),
                    "drba_post<<<>>>");
}

// Un bloc : X_k en plans → par pixel, le bloc commun, Y_k par pixel → en plans pour la colle et la fin.
std::expected<void, Refusal> DrbaFusedEngine::block_generic(cudaStream_t stream, std::byte* base, int block) {
  const auto i = static_cast<std::size_t>(block);
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(plan_, block, height_, width_);
  const kernels::DrbaFusedDims y = kernels::drba_fused_y(plan_, block, height_, width_);
  if (auto ok =
          cuda_check(launch_drba_planes_to_pixels(base + layout_.x[i], generic_in_.as<void>(), x.channels,
                                                  pad16(x.channels), x.height, x.width, stream),
                     "drba_planes_to_pixels<<<>>>");
      !ok)
    return ok;
  if (auto ok = cuda_check(generic_->block(stream, block, generic_in_.as<void>(), generic_out_.as<void>(),
                                           generic_workspace_.as<void>(), nullptr, nullptr),
                           "DistilDRBA CUDA direct : bloc");
      !ok)
    return ok;
  return cuda_check(launch_drba_pixels_to_planes(generic_out_.as<void>(), base + layout_.y[i], y.channels,
                                                 kGenericYPitch, y.height, y.width, stream),
                    "drba_pixels_to_planes<<<>>>");
}

std::expected<std::int64_t, Refusal> DrbaFusedEngine::load_blocks(
    nvinfer1::IRuntime& runtime, const std::filesystem::path& cache_dir, const DrbaFusedKey& key,
    const std::shared_ptr<SharedActivations>& shared) {
  const int t = key.plan.tail;
  std::int64_t activation = 0;
  for (int b = 0; b < kernels::kDrbaFusedBlocks; ++b) {
    auto block = TrtEngine::load(
        runtime, cache_dir / core::path_from_utf8(key.engines[static_cast<std::size_t>(b) + 1]), shared);
    if (!block) return std::unexpected(std::move(block.error()));
    const auto piece = static_cast<std::size_t>(b) + 1;
    const auto planar = drba_piece_contract(key, piece, false);
    const bool ok = drba_piece_shapes_match(**block, planar);
    if (!ok)
      return refuse(RefusalCode::ShapeInvalid,
                    std::format("DistilDRBA fusionné : moteur du bloc {} de forme inattendue", b));
    const bool packed = b == kLastBlock && t == 4 && ada_1080p_ &&
                        drba_piece_matches(**block, drba_piece_contract(key, piece, true));
    if (!packed && !drba_piece_matches(**block, planar)) {
      return refuse(RefusalCode::FormatUnsupported,
                    std::format("DistilDRBA fusionné : rangement inattendu du bloc {}", b));
    }
    packed_tail_ |= packed;
    activation = std::max(activation, (*block)->activation_bytes());
    blocks_[static_cast<std::size_t>(b)] = std::move(*block);
  }
  return activation;
}

std::expected<void, Refusal> DrbaFusedEngine::check_loaded(const std::shared_ptr<SharedActivations>& shared,
                                                           std::span<const RifeNativeConv> native_tail) {
  const int h = height_;
  const int w = width_;
  // Une paire de zéros trois fois par toute la chaîne, sur un flux à part : exécution à froid, capture,
  // rejeu.
  const std::size_t in_bytes = std::size_t{kernels::kDrbaFusedInputPlanes} * static_cast<std::size_t>(h) *
                               static_cast<std::size_t>(w) * 2U;
  // Cinq plans : l'image (trois) pour la variante image, le flot (quatre) et le masque (un) pour la variante
  // mouvement.
  const std::size_t plane_bytes = static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 2U;
  const std::size_t out_bytes = std::size_t{5} * plane_bytes;
  FusedScratch scratch;
  void*& scratch_input01 = scratch.buffers[0];
  void*& scratch_input12 = scratch.buffers[1];
  void*& scratch_output = scratch.buffers[2];
  const auto failed = [](cudaError_t error, const char* step) {
    return std::unexpected(
        trial_cuda_refusal(error, std::format("DistilDRBA fusionné : essai au chargement ({})", step)));
  };
  for (void** buffer : {&scratch_input01, &scratch_input12}) {
    if (cudaError_t e = cudaMalloc(buffer, in_bytes); e != cudaSuccess) return failed(e, "cudaMalloc");
    if (cudaError_t e = cudaMemset(*buffer, 0, in_bytes); e != cudaSuccess) return failed(e, "cudaMemset");
  }
  if (cudaError_t e = cudaMalloc(&scratch_output, out_bytes); e != cudaSuccess)
    return failed(e, "cudaMalloc");
  if (cudaError_t e = cudaMemset(scratch_output, 0, out_bytes); e != cudaSuccess)
    return failed(e, "cudaMemset");
  if (cudaError_t e = cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking); e != cudaSuccess)
    return failed(e, "cudaStreamCreate");
  // L'essai écrit dans la zone d'activation partagée de la voie, sur un flux à lui : le travail encore
  // en vol sur les voies (SPAN, un autre moteur) finit avant (A03-05). enqueue déclare ce qu'il y écrit :
  // un autre moteur qui y gardait ses tampons les refait.
  if (auto ok = drain_trial_device("DistilDRBA fusionné : fin des voies avant essai"); !ok) return ok;
  if (packed_tail_ && !native_tail.empty()) {
    auto trial = try_native_tail(scratch.stream, shared, native_tail);
    if (!trial && fused_trial::fatal(trial.error().code)) return std::unexpected(std::move(trial.error()));
    tail_notice_ = trial ? std::move(*trial) : std::move(trial.error().detail);
  }
  const auto out = reinterpret_cast<std::uintptr_t>(scratch_output);
  const Tensor inputs[]{fused_tensor(reinterpret_cast<std::uintptr_t>(scratch_input01), 0,
                                     kernels::kDrbaFusedInputPlanes, h, w),
                        fused_tensor(reinterpret_cast<std::uintptr_t>(scratch_input12), 0,
                                     kernels::kDrbaFusedInputPlanes, h, w)};
  const Tensor image[]{fused_tensor(out, 0, 3, h, w)};
  const Tensor motion[]{fused_tensor(out, 0, 4, h, w), fused_tensor(out + 4U * plane_bytes, 0, 1, h, w)};
  // Les deux variantes, chacune exécutée, capturée et rejouée (C03-06) : l'appelant choisit la sienne à
  // chaque appel (le warp après SPAN prend le flot et le masque), un noyau qui ne tourne pas se voit ici.
  for (const std::span<const Tensor> outputs :
       {std::span<const Tensor>(image), std::span<const Tensor>(motion)}) {
    for (int pass = 0; pass < 3; ++pass) {
      auto queued = enqueue(scratch.stream, shared, inputs, outputs);
      auto checked = fused_trial::finish_outcome(
          std::move(queued), drain_trial(scratch.stream, "DistilDRBA fusionné : fin de l'essai"));
      if (!checked) return checked;
    }
  }
  if (tail_) {
    const auto trial = verify_glue(scratch.stream, shared, inputs, motion);
    if (!trial && fused_trial::fatal(trial.error().code)) return std::unexpected(trial.error());
    tail_notice_ += cold_glue_  ? ", colles froide et chaude exactes XOR"
                    : hot_xor_  ? ", colle chaude exacte XOR"
                    : hot_glue_ ? ", colle chaude exacte"
                                : ", colle chaude écartée";
  }
  // Une capture refusée pendant l'essai laisse la chaîne tourner sans graphe : ce n'est pas un refus. Les
  // graphes de l'essai, sur des adresses qui disparaissent, ne servent plus ; les séries d'échecs repartent
  // de zéro, et sa notice part avec eux. Ce que l'essai a gardé dans la zone (D6) désignait ses tampons,
  // libérés au retour : une paire de la chaîne allouée à la même adresse ne doit pas le reprendre.
  graphs_.clear();
  static_cast<void>(graphs_.take_notice());
  kept_.reset();
  times_only_next_ = false;
  return {};
}

std::size_t DrbaFusedEngine::scratch_offset_for(SharedActivations& zone) {
  // Sa propre région, au-dessus des activations et des régions des autres moteurs fusionnés de la zone :
  // RIFE plein et RIFE demi-taille (échelle par paire) ne s'effacent plus l'un l'autre leur encodage gardé.
  return static_cast<std::size_t>(
      zone.region_offset(this, own_activation_, static_cast<std::int64_t>(layout_.bytes)));
}

std::expected<void, Refusal> DrbaFusedEngine::follow_zone(const std::shared_ptr<SharedActivations>& arena) {
  const std::size_t offset = scratch_offset_for(*arena);
  const auto needed = static_cast<std::int64_t>(offset + layout_.bytes);
  if (arena == zone_ && offset == scratch_offset_ && arena->bytes() >= needed &&
      zone_generation_ == arena->generation())
    return {};
  scratch_offset_ = offset;
  return use_zone(arena);
}

std::expected<void, Refusal> DrbaFusedEngine::use_zone(const std::shared_ptr<SharedActivations>& zone) {
  const auto needed = static_cast<std::int64_t>(scratch_offset_ + layout_.bytes);
  if (auto ok = zone->reserve(needed); !ok) return ok;
  if (zone_ && zone_ != zone) zone_->drop_region(this);  // la région suit le moteur dans sa nouvelle zone
  zone_ = zone;
  zone_generation_ = zone->generation();
  graphs_.clear();  // les graphes capturés l'étaient sur une autre adresse
  return {};
}

std::expected<void, Refusal> DrbaFusedEngine::run(cudaStream_t stream,
                                                  const std::shared_ptr<SharedActivations>& arena,
                                                  std::span<const Tensor> inputs,
                                                  std::span<const Tensor> outputs, bool times_only,
                                                  bool scalar_time) {
  const int h = height_;
  const int w = width_;
  const int t = plan_.tail;
  auto* base = static_cast<std::byte*>(arena->data()) + scratch_offset_;
  const auto at = [base](std::size_t offset) { return reinterpret_cast<std::uintptr_t>(base + offset); };
  const auto at_ptr = [base](std::size_t offset) { return static_cast<void*>(base + offset); };
  const void* const pair01 = fused_address(inputs[0]);
  const void* const pair12 = fused_address(inputs[1]);

  if (auto ok = cuda_check(launch_drba_pre({.height = h,
                                            .width = w,
                                            .reduce0 = kernels::drba_fused_reduce(plan_, 0),
                                            .reduce1 = kernels::drba_fused_reduce(plan_, 1),
                                            .reduce2 = kernels::drba_fused_reduce(plan_, 2),
                                            .pair01 = pair01,
                                            .pair12 = pair12,
                                            .x0 = at_ptr(layout_.x[0]),
                                            .x1 = at_ptr(layout_.x[1]),
                                            .x2 = at_ptr(layout_.x[2]),
                                            .times_only = times_only,
                                            .scalar_time = scalar_time,
                                            .compact_x2 = packed_tail_},
                                           stream),
                           "drba_pre<<<>>>");
      !ok)
    return ok;
  // Les images réduites et leurs encodages de l'appel précédent sont toujours là (D6) : seul le temps change.
  if (!times_only) {
    // L'encodeur lit les images réduites au début de X_2 et y écrit les encodages juste après.
    const std::size_t enc_plane = static_cast<std::size_t>(h / t) * static_cast<std::size_t>(w / t);
    if (generic_) {
      if (auto ok = encode_generic(stream, base); !ok) return ok;
    } else if (cuda_encode_) {
      const auto offset = kernels::kDrbaFusedImagePlanes * enc_plane * 2U;
      if (auto ok = cuda_check(
              cuda_encode_->enqueue(stream, at_ptr(layout_.x[2]), at_ptr(layout_.x[2] + offset),
                                    at_ptr(layout_.x[1] + offset / 4U), at_ptr(layout_.x[0] + offset / 16U),
                                    at_ptr(cuda_encode_offset_)),
              "DistilDRBA CUDA direct : encodeur");
          !ok)
        return ok;
    } else {
      const Tensor images = fused_tensor(at(layout_.x[2]), 0, 3, h / t, w / t, 3);
      const Tensor encoded = fused_tensor(at(layout_.x[2]), kernels::kDrbaFusedImagePlanes * enc_plane * 2U,
                                          kernels::kDrbaFusedEncodeChannels, h / t, w / t, 3);
      if (auto ok = encode_->enqueue_plain(stream, arena, std::span(&images, 1), std::span(&encoded, 1)); !ok)
        return ok;
      if (auto ok = cuda_check(launch_drba_post({.enc_height = h / t,
                                                 .enc_width = w / t,
                                                 .x2 = at_ptr(layout_.x[2]),
                                                 .x1 = at_ptr(layout_.x[1]),
                                                 .x0 = at_ptr(layout_.x[0])},
                                                stream),
                               "drba_post<<<>>>");
          !ok)
        return ok;
    }
    // Le dernier bloc natif lit directement les plans fixes à la sortie de l'encodeur.
    if (packed_tail_ && !tail_) {
      if (auto ok = cuda_check(
              launch_drba_pack_x2(at_ptr(layout_.x[kLastBlock]), at_ptr(packed_x_), h / t, w / t, stream),
              "drba_pack_x2<<<>>>");
          !ok)
        return ok;
    }
  }
  if (auto ok = run_blocks(stream, arena, pair01, times_only, scalar_time); !ok) return ok;
  const auto last = static_cast<std::size_t>(kernels::kDrbaFusedBlocks - 1);
  return cuda_check(launch_drba_finish(
                        {
                            .height = h,
                            .width = w,
                            .upscale = t,
                            .y = at_ptr(layout_.y[last]),
                            .pair01 = pair01,
                            .pair12 = pair12,
                            .out = outputs.size() == 1 ? fused_address(outputs[0]) : nullptr,
                            .flow = outputs.size() == 2 ? fused_address(outputs[0]) : nullptr,
                            .mask = outputs.size() == 2 ? fused_address(outputs[1]) : nullptr,
                            .y_pitch = tail_          ? DrbaTailNative::kOutputPitch
                                       : packed_tail_ ? kPackedY2
                                                      : 0,
                            .shared_resize = ada_1080p_,
                        },
                        stream),
                    "drba_finish<<<>>>");
}

std::expected<void, Refusal> DrbaFusedEngine::run_blocks(cudaStream_t stream,
                                                         const std::shared_ptr<SharedActivations>& arena,
                                                         const void* pair01, bool times_only,
                                                         bool scalar_time) {
  const int h = height_, w = width_;
  auto* base = static_cast<std::byte*>(arena->data()) + scratch_offset_;
  const auto at = [base](std::size_t offset) { return reinterpret_cast<std::uintptr_t>(base + offset); };
  const auto at_ptr = [base](std::size_t offset) { return static_cast<void*>(base + offset); };
  DrbaGlueParams fused{};
  for (int b = 0; b < kernels::kDrbaFusedBlocks; ++b) {
    const auto i = static_cast<std::size_t>(b);
    if (tail_ && b == kLastBlock) {
      if (auto ok = cuda_check(
              tail_->enqueue(stream, at_ptr(packed_x_), at_ptr(layout_.y[i]), times_only,
                             fused.y == nullptr ? nullptr : &fused, hot_xor_, at_ptr(layout_.x[i])),
              "DistilDRBA : bloc 2 natif");
          !ok)
        return ok;
      break;
    }
    if (generic_) {
      if (auto ok = block_generic(stream, base, b); !ok) return ok;
    } else if (cuda_encode_) {
      if (auto ok =
              cuda_check(coarse_[i]->enqueue(stream, at_ptr(layout_.x[i]), at_ptr(layout_.y[i]), times_only),
                         "DistilDRBA CUDA direct : bloc intermédiaire");
          !ok)
        return ok;
    } else {
      const kernels::DrbaFusedDims x = kernels::drba_fused_x(plan_, b, h, w);
      const kernels::DrbaFusedDims y = kernels::drba_fused_y(plan_, b, h, w);
      const auto in = packed_tail_ && b == kLastBlock ? packed_x_ : layout_.x[i];
      const Tensor block_in = fused_tensor(at(in), 0, x.channels, x.height, x.width);
      const Tensor block_out = fused_tensor(at(layout_.y[i]), 0, y.channels, y.height, y.width);
      if (auto ok =
              blocks_[i]->enqueue_plain(stream, arena, std::span(&block_in, 1), std::span(&block_out, 1));
          !ok)
        return ok;
    }
    if (b + 1 < kernels::kDrbaFusedBlocks) {
      const kernels::DrbaFusedDims next = kernels::drba_fused_x(plan_, b + 1, h, w);
      const DrbaGlueParams glue{
          .height = next.height,
          .width = next.width,
          .y = at_ptr(layout_.y[i]),
          .pair01 = pair01,
          .full_height = h,
          .full_width = w,
          .x = at_ptr(layout_.x[i + 1]),
          .packed_x2 = packed_tail_ && b + 1 == kLastBlock ? at_ptr(packed_x_) : nullptr,
          .compact_time = packed_tail_ && b + 1 == kLastBlock,
          .scalar_time = scalar_time};
      if (b + 1 == kLastBlock && (times_only ? hot_glue_ : cold_glue_)) {
        fused = glue;
      } else {
        const auto launch =
            b == 0 && ada_1080p_ && plan_.tail == 4 ? launch_drba_glue_b1_interleaved : launch_drba_glue;
        if (auto ok = cuda_check(launch(glue, stream), "drba_glue<<<>>>"); !ok) return ok;
      }
    }
  }
  return {};
}

std::expected<void, Refusal> DrbaFusedEngine::enqueue(cudaStream_t stream,
                                                      const std::shared_ptr<SharedActivations>& arena,
                                                      std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs, bool scalar_time) {
  // L'annonce ne vaut que pour cet appel, refusé ou non (C03-05) : un refus de forme ne la laisse pas à la
  // paire suivante, qui réécrit les mêmes tampons.
  const bool announced = std::exchange(times_only_next_, false);
  if (inputs.size() != 2 || (outputs.size() != 1 && outputs.size() != 2))
    return refuse(RefusalCode::ShapeInvalid,
                  "DistilDRBA fusionné : nombre d'entrées ou de sorties différent du moteur");
  const int h = height_;
  const int w = width_;
  const auto matches = [](const Tensor& t, const Shape& shape) {
    return t.type == TensorType::F16 && t.shape == shape && t.handle != 0;
  };
  if (!matches(inputs[0], input_shape()) || !matches(inputs[1], input_shape()))
    return refuse(RefusalCode::ShapeInvalid,
                  "DistilDRBA fusionné : entrée de forme ou de type différents du moteur");
  const bool motion = outputs.size() == 2;
  if (!motion && !matches(outputs[0], Shape{.dims = {1, 3, h, w}}))
    return refuse(RefusalCode::ShapeInvalid,
                  "DistilDRBA fusionné : sortie de forme ou de type différents du moteur");
  if (motion && (!matches(outputs[0], Shape{.dims = {1, 4, h, w}}) ||
                 !matches(outputs[1], Shape{.dims = {1, 1, h, w}})))
    return refuse(RefusalCode::ShapeInvalid,
                  "DistilDRBA fusionné : flot 1×4 et masque 1×1 à la taille du moteur attendus");
  // Lancé sur une autre voie que celle du chargement, la zone a grandi, ou un moteur entier de la zone a des
  // activations plus hautes que les tampons (un SPAN chargé après) : tampons repris au-dessus, graphes jetés.
  if (auto ok = follow_zone(arena); !ok) {
    kept_.reset();
    return ok;
  }
  // D6 : les mêmes paires, la même zone, les tampons à la même place, que personne n'a touchés depuis l'appel
  // précédent mené au bout (un moteur entier de la zone n'écrit que sous eux, C03-01).
  const std::uintptr_t pair01 = inputs[0].handle + inputs[0].offset;
  const std::uintptr_t pair12 = inputs[1].handle + inputs[1].offset;
  const bool times_only = announced && kept_ && arena->kept_by(this) && kept_->zone == arena->data() &&
                          kept_->generation == arena->generation() && kept_->offset == scratch_offset_ &&
                          kept_->pair01 == pair01 && kept_->pair12 == pair12;
  kept_.reset();
  auto queued = enqueue_chain(stream, arena, inputs, outputs, times_only, scalar_time);
  // Ses tampons, au-dessus des activations de ses morceaux (qui se sont déclarés).
  arena->wrote(this, static_cast<std::int64_t>(scratch_offset_),
               static_cast<std::int64_t>(scratch_offset_ + layout_.bytes));
  if (queued) {
    arena->keep(this, static_cast<std::int64_t>(scratch_offset_),
                static_cast<std::int64_t>(scratch_offset_ + layout_.bytes));
    kept_ = Kept{.pair01 = pair01,
                 .pair12 = pair12,
                 .zone = arena->data(),
                 .generation = arena->generation(),
                 .offset = scratch_offset_};
  }
  return queued;
}

std::expected<void, Refusal> DrbaFusedEngine::enqueue_chain(cudaStream_t stream,
                                                            const std::shared_ptr<SharedActivations>& arena,
                                                            std::span<const Tensor> inputs,
                                                            std::span<const Tensor> outputs, bool times_only,
                                                            bool scalar_time) {
  const bool motion = outputs.size() == 2;
  const FusedGraphs::Key key{inputs[0].handle + inputs[0].offset,
                             inputs[1].handle + inputs[1].offset,
                             outputs[0].handle + outputs[0].offset,
                             motion ? outputs[1].handle + outputs[1].offset : 0,
                             reinterpret_cast<std::uintptr_t>(arena->data()),
                             static_cast<std::uintptr_t>(arena->generation()),
                             (times_only ? 1U : 0U) | (scalar_time ? 2U : 0U)};
  return graphs_.launch(stream, key,
                        [&] { return run(stream, arena, inputs, outputs, times_only, scalar_time); });
}

}  // namespace kirari::gpu::cuda
