// Sections : Clé et fichier ; Essai au chargement ; Moteur.
#include "gpu/nvidia/nets/artcnn/engine.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <system_error>
#include <utility>

#include "core/utf8_path.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/nvidia/verdict/span_fp8_check.h"
#include "gpu/span_fp8/package.h"
#include "kernels/ref/half.h"
#include "prepare/artcnn_native.h"

// --- Clé et fichier ---

namespace kirari::gpu::cuda {
namespace {

constexpr std::string_view kKeyPrefix = "artcnn-native:";
// Un ArtCNN livré fait 51 ou 190 Ko : au-delà de 64 Mo, ce n'en est pas un.
constexpr std::uintmax_t kMaxBytes = std::uintmax_t{64} << 20U;

}  // namespace

std::string artcnn_artifact_key(std::uint32_t crc, int height, int width) {
  return std::format("{}{:08x}:{}x{}", kKeyPrefix, crc, height, width);
}

std::optional<std::uint32_t> artcnn_artifact_crc(std::string_view key) {
  if (!key.starts_with(kKeyPrefix)) return std::nullopt;
  key.remove_prefix(kKeyPrefix.size());
  const std::string_view hex = key.substr(0, key.find(':'));
  std::uint32_t crc = 0;
  const auto [end, error] = std::from_chars(hex.data(), hex.data() + hex.size(), crc, 16);
  if (error != std::errc{} || end != hex.data() + hex.size() || hex.size() != 8) return std::nullopt;
  return crc;
}

std::optional<Shape> artcnn_artifact_shape(std::string_view key) {
  constexpr std::size_t kCrc = 9;  // huit chiffres et le deux-points
  if (!artcnn_artifact_crc(key) || key.size() <= kKeyPrefix.size() + kCrc) return std::nullopt;
  key.remove_prefix(kKeyPrefix.size() + kCrc);
  const std::size_t cross = key.find('x');
  if (cross == std::string_view::npos) return std::nullopt;
  int height = 0, width = 0;
  const std::string_view h = key.substr(0, cross), w = key.substr(cross + 1);
  const auto [h_end, h_error] = std::from_chars(h.data(), h.data() + h.size(), height);
  const auto [w_end, w_error] = std::from_chars(w.data(), w.data() + w.size(), width);
  if (h_error != std::errc{} || w_error != std::errc{} || h_end != h.data() + h.size() ||
      w_end != w.data() + w.size() || height <= 0 || width <= 0)
    return std::nullopt;
  return Shape{.dims = {1, 3, height, width}};
}

bool is_artcnn_native(const std::filesystem::path& path) {
  return path.extension() == prepare::kArtcnnNativeExtension;
}

std::expected<std::vector<std::byte>, Refusal> read_artcnn(const std::filesystem::path& path) {
  std::error_code error;
  const std::uintmax_t size =
      std::filesystem::is_regular_file(path, error) ? std::filesystem::file_size(path, error) : 0;
  if (error || size == 0 || size > kMaxBytes)
    return refuse(RefusalCode::FileUnreadable,
                  std::format("ArtCNN natif : {} illisible", core::to_utf8(path)));
  std::vector<std::byte> bytes(static_cast<std::size_t>(size));
  std::ifstream file(path, std::ios::binary);
  file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
  if (!file || file.gcount() != static_cast<std::streamsize>(size))
    return refuse(RefusalCode::FileUnreadable,
                  std::format("ArtCNN natif : {} tronqué pendant sa lecture", core::to_utf8(path)));
  return bytes;
}

}  // namespace kirari::gpu::cuda

// --- Essai au chargement ---

namespace kirari::gpu::cuda {
namespace {

// Côté de la découpe du haut à gauche que le processeur calcule ; les 8 derniers pixels de chaque axe
// découpé voient le bord de la découpe (sept 3 × 3 et le bilinéaire) et ne se comparent pas.
constexpr int kCheckSide = 64;
constexpr int kCheckMargin = 8;

std::size_t index(int c, int y, int x, int height, int width) {
  return (static_cast<std::size_t>(c) * static_cast<std::size_t>(height) + static_cast<std::size_t>(y)) *
             static_cast<std::size_t>(width) +
         static_cast<std::size_t>(x);
}

// Libère les tampons de l'essai quoi qu'il arrive.
struct Scratch {
  void* input = nullptr;
  void* output = nullptr;
  cudaStream_t stream = nullptr;
  Scratch() = default;
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
  ~Scratch() {
    if (stream != nullptr) cudaStreamDestroy(stream);
    if (input != nullptr) cudaFree(input);
    if (output != nullptr) cudaFree(output);
  }
};

std::unexpected<Refusal> failed(cudaError_t error, const char* step) {
  return std::unexpected(
      trial_cuda_refusal(error, std::format("ArtCNN natif : essai au chargement ({})", step)));
}

// L'image d'essai (native_check_pattern) passe par net sur la carte ; son coin se compare au calcul du
// processeur sur la découpe. Rend le PSNR ; refus sous kArtcnnCheckDb ou sur une valeur non finie.
std::expected<double, Refusal> check(const ArtcnnNet& net, const prepare::ArtcnnNative& model, int height,
                                     int width, void* workspace) {
  const int side_h = std::min(kCheckSide, height), side_w = std::min(kCheckSide, width);
  // Une découpe qui couvre tout l'axe n'a pas de bord intérieur : tout s'y compare.
  const int exact_h = 2 * (side_h == height ? side_h : side_h - kCheckMargin);
  const int exact_w = 2 * (side_w == width ? side_w : side_w - kCheckMargin);
  std::vector<std::uint16_t> image(index(3, 0, 0, height, width));
  std::vector<float> crop(index(3, 0, 0, side_h, side_w));
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) {
        const std::uint16_t bits = kernels::ref::float_to_half(native_check_pattern(c, y, x));
        image[index(c, y, x, height, width)] = bits;
        if (y < side_h && x < side_w)
          crop[index(c, y, x, side_h, side_w)] = kernels::ref::half_to_float(bits);
      }
  Scratch s;
  const std::size_t in_bytes = image.size() * 2, out_bytes = in_bytes * 4;
  if (cudaError_t e = cudaMalloc(&s.input, in_bytes); e != cudaSuccess) return failed(e, "cudaMalloc");
  if (cudaError_t e = cudaMalloc(&s.output, out_bytes); e != cudaSuccess) return failed(e, "cudaMalloc");
  if (cudaError_t e = cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking); e != cudaSuccess)
    return failed(e, "cudaStreamCreate");
  if (cudaError_t e = cudaMemcpyAsync(s.input, image.data(), in_bytes, cudaMemcpyHostToDevice, s.stream);
      e != cudaSuccess)
    return failed(e, "cudaMemcpyAsync");
  if (cudaError_t e = net.launch(s.stream, s.input, s.output, workspace); e != cudaSuccess)
    return failed(e, "lancement");
  if (cudaError_t e = cudaStreamSynchronize(s.stream); e != cudaSuccess) return failed(e, "exécution");
  std::vector<std::uint16_t> corner(index(3, 0, 0, exact_h, exact_w));
  const std::size_t pitch = std::size_t{4} * static_cast<std::size_t>(width);  // 2W pixels FP16
  const std::size_t plane = pitch * std::size_t{2} * static_cast<std::size_t>(height);
  for (int c = 0; c < 3; ++c)
    if (cudaError_t e = cudaMemcpy2D(
            corner.data() + index(c, 0, 0, exact_h, exact_w), static_cast<std::size_t>(exact_w) * 2,
            static_cast<const unsigned char*>(s.output) + static_cast<std::size_t>(c) * plane, pitch,
            static_cast<std::size_t>(exact_w) * 2, static_cast<std::size_t>(exact_h), cudaMemcpyDeviceToHost);
        e != cudaSuccess)
      return failed(e, "cudaMemcpy2D");
  const std::vector<float> cpu = prepare::artcnn_forward(model, crop, side_h, side_w);
  double sum = 0.0;
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < exact_h; ++y)
      for (int x = 0; x < exact_w; ++x) {
        const double d = double{kernels::ref::half_to_float(corner[index(c, y, x, exact_h, exact_w)])} -
                         double{cpu[index(c, y, x, 2 * side_h, 2 * side_w)]};
        if (!std::isfinite(d))
          return refuse(RefusalCode::VendorCallFailed,
                        "ArtCNN natif : sortie non finie à l'essai au chargement");
        sum += d * d;
      }
  const double mse = sum / (3.0 * exact_h * exact_w);
  const double psnr = mse <= 1e-20 ? 200.0 : 10.0 * std::log10(1.0 / mse);
  if (!(psnr >= kArtcnnCheckDb))
    return refuse(
        RefusalCode::VendorCallFailed,
        std::format("ArtCNN natif : la sortie de la carte s'écarte du calcul du processeur ({:.1f} dB, "
                    "{:.0f} dB attendus au moins)",
                    psnr, kArtcnnCheckDb));
  return psnr;
}

// Les couches pour les noyaux : la luma repliée dans la première (3 → C, poids w · luma[c], exact en
// réels), le reste tel quel.
ArtcnnLayers kernel_layers(const prepare::ArtcnnNative& model) {
  ArtcnnLayers out;
  for (std::size_t i = 0; i < out.conv.size(); ++i) {
    const prepare::RifeNativeLayer& from = model.layers[i];
    RifeNativeConv& to = out.conv[i];
    to.cin = from.cin;
    to.cout = from.cout;
    to.weights = from.weights;
    to.bias = from.bias;
    to.slope = from.slope;
  }
  RifeNativeConv& first = out.conv[0];
  first.cin = 3;
  first.weights.clear();
  for (const float w : model.layers[0].weights)  // [cout][9][1] vers [cout][9][3]
    for (const float l : model.luma) first.weights.push_back(w * l);
  out.luma = model.luma;
  out.low = model.low;
  out.high = model.high;
  return out;
}

}  // namespace
}  // namespace kirari::gpu::cuda

// --- Moteur ---

namespace kirari::gpu::cuda {

std::expected<std::unique_ptr<ArtcnnEngine>, Refusal> ArtcnnEngine::load(
    const std::filesystem::path& path, std::uint32_t crc, int height, int width,
    const std::shared_ptr<SharedActivations>& shared) {
  if (!shared) return refuse(RefusalCode::GraphInvalid, "ArtCNN natif : zone d'activation absente");
  auto bytes = read_artcnn(path);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  if (span_fp8::crc32(*bytes) != crc)
    return refuse(RefusalCode::GraphInvalid, "ArtCNN natif : fichier réécrit depuis sa construction");
  auto model = prepare::artcnn_native(*bytes);
  if (!model) return std::unexpected(std::move(model.error()));
  std::unique_ptr<ArtcnnEngine> engine(new ArtcnnEngine());
  std::string why;
  engine->net_ = ArtcnnNet::create(kernel_layers(*model), height, width, why);
  if (!engine->net_) return refuse(RefusalCode::FormatUnsupported, why);
  engine->inputs_ = {model->input};
  engine->outputs_ = {model->output};
  engine->input_ = Shape{.dims = {1, 3, height, width}};
  engine->output_ = Shape{.dims = {1, 3, std::int64_t{2} * height, std::int64_t{2} * width}};
  engine->channels_ = model->channels;
  const std::int64_t need = engine->net_->workspace_bytes();
  if (auto ok = shared->reserve(need); !ok) return std::unexpected(std::move(ok.error()));
  // Les voies finissent avant l'essai sur son flux privé, qui écrit dans la zone (A02-03).
  if (cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) return failed(e, "cudaDeviceSynchronize");
  shared->used(engine.get(), need);
  auto db = check(*engine->net_, *model, height, width, shared->data());
  if (!db) return std::unexpected(std::move(db.error()));
  engine->check_db_ = *db;
  return engine;
}

std::expected<void, Refusal> ArtcnnEngine::enqueue(cudaStream_t stream,
                                                   const std::shared_ptr<SharedActivations>& arena,
                                                   std::span<const Tensor> inputs,
                                                   std::span<const Tensor> outputs) {
  if (inputs.size() != 1 || outputs.size() != 1)
    return refuse(RefusalCode::ShapeInvalid, "ArtCNN natif : une entrée et une sortie attendues");
  const Tensor& in = inputs[0];
  const Tensor& out = outputs[0];
  if (in.type != TensorType::F16 || !(in.shape == input_) || out.type != TensorType::F16 ||
      !(out.shape == output_))
    return refuse(RefusalCode::ShapeInvalid,
                  "ArtCNN natif : tenseurs de forme ou de type différents du moteur");
  if (!arena) return refuse(RefusalCode::GraphInvalid, "ArtCNN natif : zone d'activation absente");
  const std::int64_t need = net_->workspace_bytes();
  if (auto ok = arena->reserve(need); !ok) return ok;
  arena->used(this, need);  // le bas de la zone, comme un moteur entier (C03-01)
  // NOLINTBEGIN(performance-no-int-to-ptr) : un tenseur porte son adresse CUDA en entier
  const auto* source = reinterpret_cast<const void*>(in.handle + in.offset);
  auto* target = reinterpret_cast<void*>(out.handle + out.offset);
  // NOLINTEND(performance-no-int-to-ptr)
  if (cudaError_t e = net_->launch(stream, source, target, arena->data()); e != cudaSuccess)
    return std::unexpected(cuda_refusal(e, "ArtCNN natif"));
  return {};
}

}  // namespace kirari::gpu::cuda
