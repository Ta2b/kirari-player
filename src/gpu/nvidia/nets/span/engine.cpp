// Sections: Engine; Moving tiles.
#include "gpu/nvidia/nets/span/engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <system_error>
#include <utility>
#include <vector>

#include "core/binary_file.h"
#include "core/utf8_path.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/cuda_warn.h"
#include "gpu/nvidia/io/slice_kernels.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/nvidia/verdict/span_fp8_check.h"
#include "gpu/span_fp8/package.h"
#include "kernels/ref/half.h"

// --- Engine ---

namespace kirari::gpu::cuda {
namespace {

// Frees the check buffers whatever happens.
struct Scratch {
  void* input = nullptr;
  void* output = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr, stop = nullptr;
  ~Scratch() {
    if (start != nullptr) cudaEventDestroy(start);
    if (stop != nullptr) cudaEventDestroy(stop);
    if (stream != nullptr) cudaStreamDestroy(stream);
    if (input != nullptr) cudaFree(input);
    if (output != nullptr) cudaFree(output);
  }
};

// An image of zeros through the kernels, on a separate stream, and a glance at the output: finite, or the
// loading is refused and the player moves to the next SPAN variant (load_span, chain_setup.cpp).
std::expected<void, Refusal> smoke_test(SpanFp8Net& net, int height, int width) {
  const std::size_t in_bytes =
      std::size_t{3} * static_cast<std::size_t>(height) * static_cast<std::size_t>(width) * 2;
  const std::size_t out_bytes = in_bytes * 4;
  Scratch scratch;
  const auto failed = [](cudaError_t error, const char* step) {
    static_cast<void>(cudaGetLastError());
    return refuse(RefusalCode::VendorCallFailed,
                  std::format("SPAN : essai au chargement ({}) : {}", step, cudaGetErrorString(error)));
  };
  if (cudaError_t e = cudaMalloc(&scratch.input, in_bytes); e != cudaSuccess) return failed(e, "cudaMalloc");
  if (cudaError_t e = cudaMalloc(&scratch.output, out_bytes); e != cudaSuccess)
    return failed(e, "cudaMalloc");
  if (cudaError_t e = cudaMemset(scratch.input, 0, in_bytes); e != cudaSuccess)
    return failed(e, "cudaMemset");
  if (cudaError_t e = cudaMemset(scratch.output, 0xFF, out_bytes); e != cudaSuccess)
    return failed(e, "cudaMemset");
  if (cudaError_t e = cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking); e != cudaSuccess)
    return failed(e, "cudaStreamCreate");
  if (std::string why; !net.launch(scratch.stream, scratch.input, scratch.output, why))
    return refuse(RefusalCode::VendorCallFailed, "SPAN : essai au chargement : " + why);
  if (cudaError_t e = cudaStreamSynchronize(scratch.stream); e != cudaSuccess) return failed(e, "exécution");
  // The last row of the output: 0xFFFF (NaN) as long as nothing wrote there, finite halves afterwards.
  // Bounded to half the output: a small image (fewer than 342 pixels) has fewer than 8,192 bytes of it.
  const std::size_t probe_count = std::min<std::size_t>(4096, out_bytes / 4);
  std::vector<std::uint16_t> probe(probe_count);
  if (cudaError_t e = cudaMemcpy(
          probe.data(), static_cast<const std::uint8_t*>(scratch.output) + out_bytes - probe_count * 2,
          probe_count * 2, cudaMemcpyDeviceToHost);
      e != cudaSuccess)
    return failed(e, "cudaMemcpy");
  for (const std::uint16_t bits : probe)
    if ((bits & 0x7C00U) == 0x7C00U)
      return refuse(RefusalCode::VendorCallFailed, "SPAN : essai au chargement : sortie non finie");
  return {};
}

constexpr double kKernelTrialDb = 50.0;
// CRC of the FP16 package derived from 2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.
constexpr std::uint32_t kPerformanceFp16Crc = 0x30469c4eU;
constexpr std::uint32_t kPerformanceSharp1Fp16Crc = 0x29ac8c66U;

struct PreciseTrial {
  const SpanFp8Weights& weights;
  void* workspace;
};
struct KernelTrial {
  double db = 0.0;
  std::optional<double> fp32_gain_db;
  float reference_ms = 0.F, native_ms = 0.F;
  bool same_bits = false;
};

// Three patterns in the same image: dithered edges, saturated colours and shadow details.
std::vector<std::uint16_t> trial_image(int height, int width) {
  constexpr int kTile = 64;
  constexpr auto kTileSize = static_cast<std::size_t>(kTile);
  const auto plane = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  std::vector<std::uint16_t> image(3 * plane);
  for (int c = 0; c < 3; ++c) {
    std::array<std::array<std::uint16_t, kTileSize * kTileSize>, 3> motifs{};
    for (int y = 0; y < kTile; ++y)
      for (int x = 0; x < kTile; ++x) {
        const auto i = static_cast<std::size_t>(y) * kTileSize + static_cast<std::size_t>(x);
        const float m = native_check_pattern(c, y, x);
        motifs[0][i] = kernels::ref::float_to_half(m);
        motifs[1][i] = ((x / 9 + y / 7) % 3 == c) ? 0x3c00U : 0U;
        motifs[2][i] = kernels::ref::float_to_half(m * 0.08F);
      }
    for (int y = 0; y < height; ++y) {
      auto* dst = image.data() + static_cast<std::size_t>(c) * plane +
                  static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
      const auto band = 3 * static_cast<std::size_t>(y) / static_cast<std::size_t>(height);
      const auto* row = motifs[band].data() + static_cast<std::size_t>(y % kTile) * kTileSize;
      for (int x = 0; x < width; x += kTile) std::copy_n(row, std::min(kTile, width - x), dst + x);
    }
  }
  return image;
}

// Three small bands cover the full width, the three channels and the two vertical borders.
std::expected<std::vector<std::uint16_t>, Refusal> trial_bands(const void* output, int h, int w,
                                                               std::string_view label) {
  const int rows = std::min(16, h);
  const std::size_t row = static_cast<std::size_t>(w), stride = row * static_cast<std::size_t>(h);
  const std::size_t band = row * static_cast<std::size_t>(rows);
  std::vector<std::uint16_t> result(9 * band);
  auto* dst = result.data();
  for (int y : {0, (h - rows) / 2, h - rows})
    for (std::size_t c = 0; c < 3; ++c) {
      const auto* src =
          static_cast<const std::uint16_t*>(output) + c * stride + row * static_cast<std::size_t>(y);
      if (auto ok = cuda_check(cudaMemcpy(dst, src, band * sizeof(*dst), cudaMemcpyDeviceToHost),
                               std::format("SPAN : lecture de l'essai {}", label));
          !ok)
        return std::unexpected(std::move(ok.error()));
      dst += band;
    }
  return result;
}

double trial_db(const std::vector<std::uint16_t>& reference, const std::vector<std::uint16_t>& candidate) {
  const std::size_t per = reference.size() / 3;
  double worst = 200.;
  for (std::size_t b = 0; b < 3; ++b) {
    double squared = 0.;
    for (std::size_t i = b * per; i < (b + 1) * per; ++i) {
      const double diff = double{kernels::ref::half_to_float(candidate[i])} -
                          double{kernels::ref::half_to_float(reference[i])};
      if (!std::isfinite(diff)) return std::numeric_limits<double>::quiet_NaN();
      squared += diff * diff;
    }
    if (squared > 0.) worst = std::min(worst, 10. * std::log10(static_cast<double>(per) / squared));
  }
  return worst;
}

// The C48 Performance amplifies rounding errors near saturated colours. Comparing the two f16 accumulations
// with each other measures their disagreement, not their distance from the computation with f32 sums.
std::optional<double> precision_gain(std::span<const std::uint16_t> fp32,
                                     std::span<const std::uint16_t> direct,
                                     std::span<const std::uint16_t> winograd) {
  const std::size_t per = fp32.size() / 3;
  const std::size_t tail = per - 1 - per / 1000;
  std::vector<float> direct_error(per), wino_error(per);
  double gain = 200.0;
  for (std::size_t b = 0; b < 3; ++b) {
    double direct_square = 0., wino_square = 0.;
    for (std::size_t i = 0; i < per; ++i) {
      const std::size_t pos = b * per + i;
      const float want = kernels::ref::half_to_float(fp32[pos]);
      const float da = std::abs(kernels::ref::half_to_float(direct[pos]) - want);
      const float wa = std::abs(kernels::ref::half_to_float(winograd[pos]) - want);
      if (!std::isfinite(da) || !std::isfinite(wa)) return std::nullopt;
      direct_error[i] = da;
      wino_error[i] = wa;
      direct_square += double{da} * da;
      wino_square += double{wa} * wa;
    }
    if (wino_square > direct_square) return std::nullopt;
    std::ranges::nth_element(direct_error, direct_error.begin() + static_cast<std::ptrdiff_t>(tail));
    std::ranges::nth_element(wino_error, wino_error.begin() + static_cast<std::ptrdiff_t>(tail));
    if (wino_error[tail] > direct_error[tail]) return std::nullopt;
    if (wino_square > 0.) gain = std::min(gain, 10. * std::log10(direct_square / wino_square));
  }
  return gain;
}

std::expected<void, Refusal> trial_step(cudaError_t error, const char* step, std::string_view label) {
  return cuda_check(error, std::format("SPAN : essai {} ({})", label, step));
}

std::expected<void, Refusal> launch_trial(const Scratch& scratch, SpanFp8Net& net, std::string_view label) {
  std::string why;
  if (net.launch_body(scratch.stream, scratch.input, why) &&
      net.launch_tail(scratch.stream, scratch.output, {}, why))
    return {};
  if (auto ok = trial_step(cudaStreamSynchronize(scratch.stream), "lancement", label); !ok) return ok;
  return refuse(RefusalCode::VendorCallFailed, std::format("essai {} : {}", label, why));
}

std::expected<float, Refusal> measure_trial(const Scratch& scratch, SpanFp8Net& net, std::string_view label) {
  if (auto ok = trial_step(cudaEventRecord(scratch.start, scratch.stream), "début", label); !ok)
    return std::unexpected(std::move(ok.error()));
  if (auto ok = launch_trial(scratch, net, label); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = trial_step(cudaEventRecord(scratch.stop, scratch.stream), "fin", label); !ok)
    return std::unexpected(std::move(ok.error()));
  if (auto ok = trial_step(cudaEventSynchronize(scratch.stop), "chronométrage", label); !ok)
    return std::unexpected(std::move(ok.error()));
  float ms = 0.F;
  if (auto ok = trial_step(cudaEventElapsedTime(&ms, scratch.start, scratch.stop), "temps", label); !ok)
    return std::unexpected(std::move(ok.error()));
  if (!(ms > 0.F) || !std::isfinite(ms))
    return refuse(RefusalCode::VendorCallFailed, std::format("essai {} : temps CUDA invalide", label));
  return ms;
}

std::expected<KernelTrial, Refusal> compare_kernels(SpanFp8Net& reference, SpanFp8Net& candidate, int height,
                                                    int width, std::string_view label,
                                                    const PreciseTrial* precise = nullptr) {
  Scratch scratch;
  const auto image = trial_image(height, width);
  const std::size_t in_bytes = image.size() * sizeof(image[0]), out_bytes = 4 * in_bytes;
  const auto step = [label](cudaError_t e, const char* what) { return trial_step(e, what, label); };
  if (auto ok = step(cudaMalloc(&scratch.input, in_bytes), "entrée"); !ok)
    return std::unexpected(std::move(ok.error()));
  if (auto ok = step(cudaMalloc(&scratch.output, out_bytes), "sortie"); !ok)
    return std::unexpected(std::move(ok.error()));
  if (auto ok = step(cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking), "flux"); !ok)
    return std::unexpected(std::move(ok.error()));
  if (auto ok =
          step(cudaMemcpyAsync(scratch.input, image.data(), in_bytes, cudaMemcpyHostToDevice, scratch.stream),
               "motif");
      !ok)
    return std::unexpected(std::move(ok.error()));
  const auto fetch = [&](SpanFp8Net& net) -> std::expected<std::vector<std::uint16_t>, Refusal> {
    if (auto ok = step(cudaMemsetAsync(scratch.output, 0xff, out_bytes, scratch.stream), "initialisation");
        !ok)
      return std::unexpected(std::move(ok.error()));
    if (auto ok = launch_trial(scratch, net, label); !ok) return std::unexpected(std::move(ok.error()));
    if (auto ok = step(cudaStreamSynchronize(scratch.stream), "chauffe"); !ok)
      return std::unexpected(std::move(ok.error()));
    return trial_bands(scratch.output, 2 * height, 2 * width, label);
  };
  const auto want = fetch(reference);
  if (!want) return std::unexpected(want.error());
  const auto got = fetch(candidate);
  if (!got) return std::unexpected(got.error());
  const double db = trial_db(*want, *got);
  std::optional<double> fp32_gain;
  if (!(db >= kKernelTrialDb)) {
    if (precise != nullptr && std::isfinite(db)) {
      auto weights = precise->weights;
      weights.sums = SpanNativeSums::F32;
      weights.winograd = SpanWinograd::Off;
      SpanFp8Status status = SpanFp8Status::Ok;
      std::string why;
      auto judge = SpanFp8Net::create(weights, height, width, status, why);
      if (!judge || judge->workspace_bytes() != reference.workspace_bytes())
        return refuse(RefusalCode::VendorCallFailed, "essai Winograd : référence FP32 indisponible");
      judge->bind(precise->workspace);
      const auto fp32 = fetch(*judge);
      if (!fp32) return std::unexpected(fp32.error());
      fp32_gain = precision_gain(*fp32, *want, *got);
    }
    if (!fp32_gain)
      return refuse(RefusalCode::VendorCallFailed,
                    std::format("essai {} à {:.1f} dB contre la voie actuelle, seuil {:.0f}", label, db,
                                kKernelTrialDb));
  }

  for (auto* event : {&scratch.start, &scratch.stop})
    if (auto ok = step(cudaEventCreate(event), "événement"); !ok)
      return std::unexpected(std::move(ok.error()));
  std::array<std::array<float, 3>, 2> times{};
  SpanFp8Net* const nets[]{&reference, &candidate};
  for (std::size_t round = 0; round < times[0].size(); ++round)
    for (std::size_t i = 0; i < times.size(); ++i) {
      const std::size_t choice = round % 2 == 0 ? i : 1 - i;
      auto ms = measure_trial(scratch, *nets[choice], label);
      if (!ms) return std::unexpected(std::move(ms.error()));
      times[choice][round] = *ms;
    }
  for (auto& samples : times) std::ranges::sort(samples);
  return KernelTrial{.db = db,
                     .fp32_gain_db = fp32_gain,
                     .reference_ms = times[0][1],
                     .native_ms = times[1][1],
                     .same_bits = *want == *got};
}

// The zero check, then the judgement against the processor's computation (span_fp8_check.h): the kernels also
// run on architectures where nobody has seen them.
std::expected<std::optional<double>, Refusal> try_kernels(SpanFp8Net& net, const span_fp8::Package& package,
                                                          int height, int width) {
  if (auto ok = smoke_test(net, height, width); !ok) return std::unexpected(std::move(ok.error()));
  return check_native(net, package, height, width);
}

}  // namespace

std::expected<std::vector<std::byte>, Refusal> read_span_fp8_package(const std::filesystem::path& path) {
  auto bytes = core::read_binary_file(path, span_fp8::kMaxPackageBytes);
  if (bytes) return std::move(*bytes);
  const bool truncated = bytes.error().kind == core::BinaryReadError::Kind::Truncated;
  return refuse(RefusalCode::FileUnreadable,
                std::format("paquet SPAN {} {}", core::to_utf8(path),
                            truncated ? "tronqué pendant sa lecture" : "illisible"));
}

bool is_span_fp8_package(const std::filesystem::path& path) {
  return path.extension() == ".span8";
}

SpanFp8Engine::~SpanFp8Engine() {
  drop_graphs();
  release_tiles();
}

void SpanFp8Engine::drop_graphs() {
  for (BodyGraphs* graphs : {&full_graphs_, &tiled_graphs_}) {
    for (cudaGraphExec_t exec : graphs->execs) {
      if (exec != nullptr) cudaGraphExecDestroy(exec);
    }
    graphs->execs.clear();
    graphs->book.clear();
  }
}

std::expected<std::unique_ptr<SpanFp8Engine>, Refusal> SpanFp8Engine::load(
    const std::filesystem::path& package, std::uint32_t crc, int height, int width,
    const std::shared_ptr<SharedActivations>& shared, bool vertical_winograd, bool sharp1_winograd) {
  auto bytes = read_span_fp8_package(package);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  // A background preparation may have rewritten the package since the build: weights that no receipt covers
  // at this size do not load under the old key, the chain redoes the search.
  if (span_fp8::crc32(*bytes) != crc)
    return refuse(RefusalCode::GraphInvalid, "SPAN : paquet réécrit depuis sa construction");
  auto parsed = span_fp8::parse(*bytes);
  if (!parsed) return std::unexpected(std::move(parsed.error()));
  if (!parsed->fp16)
    return refuse(RefusalCode::FormatUnsupported, "SPAN : paquet FP8, plus calculé (FP16 natif seulement)");
  bytes->clear();
  if (const std::string why = span_fp8::size_refusal(height, width); !why.empty())
    return refuse(RefusalCode::FormatUnsupported, "SPAN : " + why);
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string why;
  SpanFp8Weights weights = span_fp8_view(*parsed);
  std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, height, width, status, why);
  if (!net)
    return refuse(status == SpanFp8Status::OutOfMemory ? RefusalCode::GpuMemoryExhausted
                                                       : RefusalCode::VendorCallFailed,
                  "SPAN : envoi des poids : " + why);
  std::unique_ptr<SpanFp8Engine> engine(new SpanFp8Engine());
  engine->net_ = std::move(net);
  if (weights.channels == 48 && weights.blocks == 5) {
    if (crc == kPerformanceFp16Crc) engine->performance_fp16_ = PerformanceFp16::Standard;
    if (sharp1_winograd && crc == kPerformanceSharp1Fp16Crc)
      engine->performance_fp16_ = PerformanceFp16::Sharp1;
  }
  engine->sums_ = weights.sums;
  engine->input_ = Shape{.dims = {1, 3, height, width}};
  engine->output_ = Shape{.dims = {1, 3, 2 * std::int64_t{height}, 2 * std::int64_t{width}}};
  if (!shared) return refuse(RefusalCode::GraphInvalid, "SPAN : zone d'activation absente");
  bool allocation_refused = false;
  auto placed = engine->place_for_load(*parsed, weights, shared, vertical_winograd, allocation_refused);
  if (placed) return engine;
  // The band of 32 and its halo fit in 64 rows for 2 to 8 blocks.
  if (!allocation_refused || parsed->real_channels != 64 || weights.sums != SpanNativeSums::F16 ||
      height / 2 <= 64)
    return std::unexpected(std::move(placed.error()));

  const auto full_bytes = engine->net_->workspace_bytes();
  engine->net_.reset();  // do not keep two sets of weights in memory under pressure
  weights.band = 32;
  weights.compact_workspace = true;
  engine->net_ = SpanFp8Net::create(weights, height, width, status, why);
  if (!engine->net_)
    return refuse(status == SpanFp8Status::OutOfMemory ? RefusalCode::GpuMemoryExhausted
                                                       : RefusalCode::VendorCallFailed,
                  "SPAN FP16 : préparation de la zone compacte : " + why);
  if (engine->net_->workspace_bytes() >= full_bytes) return std::unexpected(std::move(placed.error()));
  if (auto compact = engine->place_for_load(*parsed, weights, shared, vertical_winograd, allocation_refused);
      !compact)
    return std::unexpected(std::move(compact.error()));
  engine->runtime_notice_ =
      std::format("SPAN FP16 : zone compacte après refus de mémoire ({} Mio contre {} Mio)",
                  engine->net_->workspace_bytes() >> 20, full_bytes >> 20);
  return engine;
}

std::expected<bool, Refusal> SpanFp8Engine::try_vertical_net(const span_fp8::Package& package,
                                                             SpanFp8Weights weights, void* workspace) {
  const auto reject = [&](const std::string& detail) -> std::expected<bool, Refusal> {
    if (const auto lost = clear_error(); lost != cudaSuccess)
      return std::unexpected(lost_refusal(lost, "SPAN FP16 : essai Winograd vertical"));
    winograd_notice_ = "SPAN FP16 : Winograd vertical écarté, " + detail;
    return false;
  };
  const int height = static_cast<int>(input_.dims[2]), width = static_cast<int>(input_.dims[3]);
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string why;
  const bool sharp1 = performance_fp16_ == PerformanceFp16::Sharp1;
  weights.winograd = sharp1 ? SpanWinograd::VerticalSecondDirect : SpanWinograd::VerticalUnrolled;
  auto candidate = SpanFp8Net::create(weights, height, width, status, why);
  if (!candidate) return reject("poids : " + why);
  if (candidate->workspace_bytes() != net_->workspace_bytes()) return reject("taille de la zone différente");
  candidate->bind(workspace);
  const PreciseTrial precise{weights, workspace};
  auto compared = compare_kernels(*net_, *candidate, height, width, "Winograd vertical",
                                  performance_fp16_ != PerformanceFp16::None ? &precise : nullptr);
  if (!compared) {
    if (compared.error().code == RefusalCode::DeviceLost) return std::unexpected(std::move(compared.error()));
    return reject(compared.error().detail);
  }
  // The choice does not depend on the timer: on Ada at 1080p, vertical Winograd is kept as soon as it passes
  // parity, so that the image does not change from one launch to the next. The time stays in the log.
  auto result = std::format("{:.2f} ms contre {:.2f} ms, parité {:.1f} dB", compared->native_ms,
                            compared->reference_ms, compared->db);
  if (compared->fp32_gain_db)
    result += std::format(", gain de {:.2f} dB ou plus face aux sommes FP32", *compared->fp32_gain_db);

  auto checked = try_kernels(*candidate, package, height, width);
  if (!checked) {
    if (checked.error().code == RefusalCode::DeviceLost) return std::unexpected(std::move(checked.error()));
    return reject(checked.error().detail);
  }
  if (sharp1) result += ", deuxième convolution de chaque bloc directe";
  winograd_notice_ = "SPAN FP16 : Winograd vertical retenu, " + result;
  native_check_db_ = *checked;
  net_ = std::move(candidate);
  if (performance_fp16_ == PerformanceFp16::Standard && height == 1080 && width == 1920 &&
      span_ada_device()) {
    if (auto relu = try_direct_relu(weights, workspace, height, width); !relu)
      return std::unexpected(std::move(relu.error()));
  }
  return true;
}

std::expected<void, Refusal> SpanFp8Engine::try_direct_relu(SpanFp8Weights weights, void* workspace,
                                                            int height, int width) {
  constexpr std::string_view label = "magasins ReLU C48";
  const auto retain = [&](const std::string& detail) -> std::expected<void, Refusal> {
    if (const auto lost = clear_error(); lost != cudaSuccess)
      return std::unexpected(lost_refusal(lost, label));
    winograd_notice_ += std::format(" ; {} écartés, {}", label, detail);
    return {};
  };
  weights.winograd = SpanWinograd::VerticalDirectRelu;
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string why;
  auto candidate = SpanFp8Net::create(weights, height, width, status, why);
  if (!candidate) return retain("poids : " + why);
  if (candidate->workspace_bytes() != net_->workspace_bytes()) return retain("taille de la zone différente");
  candidate->bind(workspace);
  auto compared = compare_kernels(*net_, *candidate, height, width, label);
  if (!compared) {
    if (compared.error().code == RefusalCode::DeviceLost) return std::unexpected(std::move(compared.error()));
    return retain(compared.error().detail);
  }
  if (!compared->same_bits) return retain("les codes FP16 diffèrent dans les bandes d'essai");
  const auto times = std::format("{:.2f} ms contre {:.2f} ms", compared->native_ms, compared->reference_ms);
  if (compared->native_ms >= 0.98F * compared->reference_ms) return retain(times);
  winograd_notice_ += std::format(" ; {} retenus, {}", label, times);
  net_ = std::move(candidate);
  return {};
}

std::expected<void, Refusal> SpanFp8Engine::validate_nets(const span_fp8::Package& package,
                                                          const SpanFp8Weights& weights, void* workspace,
                                                          bool vertical_winograd) {
  const int height = static_cast<int>(input_.dims[2]), width = static_cast<int>(input_.dims[3]);
  const bool balanced = weights.channels == span_fp8::kChannels && weights.blocks == span_fp8::kBlocks;
  if (performance_fp16_ == PerformanceFp16::Sharp1) {
    const char* enable = std::getenv("KIRARI_AB_SPAN_SHARP1_WINOGRAD");  // env: bench
    if (enable != nullptr && std::string_view(enable) == "0") vertical_winograd = false;
  }
  if (vertical_winograd && weights.sums == SpanNativeSums::F16 &&
      (balanced || performance_fp16_ != PerformanceFp16::None) && !weights.compact_workspace &&
      height == 1080 && width == 1920) {
    auto selected = try_vertical_net(package, weights, workspace);
    if (!selected) return std::unexpected(std::move(selected.error()));
    if (*selected) return {};
  }
  auto tried = try_kernels(*net_, package, height, width);
  if (!tried) return std::unexpected(std::move(tried.error()));
  native_check_db_ = *tried;
  return {};
}

std::expected<void, Refusal> SpanFp8Engine::place_for_load(const span_fp8::Package& package,
                                                           const SpanFp8Weights& weights,
                                                           const std::shared_ptr<SharedActivations>& shared,
                                                           bool vertical_winograd, bool& allocation_refused) {
  const std::int64_t need = net_->workspace_bytes();
  const auto bind_shared = [&]() -> std::expected<void, Refusal> {
    auto ok = use_zone(shared);
    allocation_refused = !ok && ok.error().code == RefusalCode::GpuMemoryExhausted;
    return ok;
  };
  if (shared->bytes() < need) {
    // Try on a private zone before enlarging the whole lane's zone.
    void* own = nullptr;
    if (cudaError_t e = cudaMalloc(&own, static_cast<std::size_t>(need)); e != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      allocation_refused = e == cudaErrorMemoryAllocation;
      return refuse(allocation_refused ? RefusalCode::GpuMemoryExhausted : RefusalCode::VendorCallFailed,
                    std::format("SPAN : zone d'essai de {} Mo : {}", need >> 20, cudaGetErrorString(e)));
    }
    net_->bind(own);
    std::unique_ptr<void, void (*)(void*)> temporary(own,
                                                     [](void* ptr) { cuda_warn(cudaFree(ptr), "cudaFree"); });
    auto tried = validate_nets(package, weights, own, vertical_winograd);
    temporary.reset();  // free the check zone before enlarging the shared arena
    if (!tried) return tried;
    return bind_shared();
  }
  if (auto ok = bind_shared(); !ok) return ok;
  // The lanes finish before the check on its private stream. Signal the use of the zone to the engines that
  // keep data there between two frames, including DistilDRBA.
  if (cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return refuse(
        RefusalCode::VendorCallFailed,
        std::format("SPAN : essai au chargement (cudaDeviceSynchronize) : {}", cudaGetErrorString(e)));
  }
  shared->used(this, need);
  return validate_nets(package, weights, shared->data(), vertical_winograd);
}

std::expected<void, Refusal> SpanFp8Engine::use_zone(const std::shared_ptr<SharedActivations>& zone) {
  if (auto ok = zone->reserve(net_->workspace_bytes()); !ok) return ok;
  // An enlarged zone (generation change) or another lane: the kernels' parameters carry addresses.
  if (zone != zone_ || zone->generation() != generation_) {
    drop_graphs();  // the graphs carry the old zone's addresses
    net_->bind(zone->data());
    zone_ = zone;
    generation_ = zone->generation();
  }
  return {};
}

std::expected<void, Refusal> SpanFp8Engine::enqueue(cudaStream_t stream,
                                                    const std::shared_ptr<SharedActivations>& arena,
                                                    std::span<const Tensor> inputs,
                                                    std::span<const Tensor> outputs) {
  return enqueue_body(stream, arena, inputs, outputs).and_then([&] {
    return enqueue_tail(stream, outputs, {});
  });
}

std::expected<void, Refusal> SpanFp8Engine::enqueue_body(cudaStream_t stream,
                                                         const std::shared_ptr<SharedActivations>& arena,
                                                         std::span<const Tensor> inputs,
                                                         std::span<const Tensor> outputs, bool ring) {
  end_tiles();  // an earlier call stopped between the body and the tail does not leave its masks
  tiles_on_ = false;
  const bool surface_only = ring && outputs.empty();
  // By tiles, the previous output is needed in the tensor: the surface alone computes the whole image. With
  // the tensor and the slot, the tail writes its tiles into both, enqueue_tail copies the rest.
  if (surface_only) tile_job_.reset();
  if (inputs.size() != 1 || (!surface_only && outputs.size() != 1))
    return refuse(RefusalCode::ShapeInvalid, "SPAN : une entrée et une sortie attendues");
  const Tensor& in = inputs[0];
  if (in.type != TensorType::F16 || !(in.shape == input_))
    return refuse(RefusalCode::ShapeInvalid, "SPAN : entrée de forme ou de type différents du moteur");
  if (!surface_only && (outputs[0].type != TensorType::F16 || !(outputs[0].shape == output_)))
    return refuse(RefusalCode::ShapeInvalid, "SPAN : sortie de forme ou de type différents du moteur");
  if (!arena) return refuse(RefusalCode::GraphInvalid, "SPAN : zone d'activation absente");
  if (auto ok = use_zone(arena); !ok) return ok;
  arena->used(this, net_->workspace_bytes());  // the bottom of the zone, like a whole engine
  // NOLINTBEGIN(performance-no-int-to-ptr): a tensor carries its CUDA address as an integer
  const void* source = reinterpret_cast<const void*>(in.handle + in.offset);
  // NOLINTEND(performance-no-int-to-ptr)
  auto tiled = surface_only ? std::expected<bool, Refusal>{false}
                            : start_tiles(stream, outputs[0].handle + outputs[0].offset);
  if (!tiled) return std::unexpected(std::move(tiled.error()));
  tiles_on_ = *tiled;
  // The mask's content has just been queued on stream, before the body. The masked graph always points to the
  // same device mask and reads its new content at each replay.
  auto ok = body(stream, source, *tiled);
  if (!ok && *tiled) end_tiles();
  return ok;
}

std::expected<void, Refusal> SpanFp8Engine::enqueue_tail(cudaStream_t stream, std::span<const Tensor> outputs,
                                                         const SpanFp8Ring& ring) {
  if (outputs.size() != 1 && !(outputs.empty() && ring.surface.object != 0))
    return refuse(RefusalCode::ShapeInvalid, "SPAN : une sortie attendue");
  // NOLINTNEXTLINE(performance-no-int-to-ptr): a tensor carries its CUDA address as an integer
  void* target = outputs.empty() ? nullptr : reinterpret_cast<void*>(outputs[0].handle + outputs[0].offset);
  std::string why;
  const bool launched = net_->launch_tail(stream, target, ring, why);
  // By tiles to a slot: the tail only wrote its tiles there; the rest comes from the output, which holds the
  // previous image outside these tiles (start_tiles). Same code as write_rgba16: the slot is that of a whole
  // copy, to the bit.
  cudaError_t copied = cudaSuccess;
  if (launched && tiles_on_ && target != nullptr && ring.surface.object != 0) {
    const kernels::SpanTileGrid grid = span_tile_grid();
    copied = launch_write_rgba16_untiled(WriteParams{.rgb = target,
                                                     .width = static_cast<int>(output_.dims[3]),
                                                     .height = static_cast<int>(output_.dims[2]),
                                                     .surface = ring.surface},
                                         tile_masks_ + kSpanBodyMaskWords, grid.tile_w * grid.scale,
                                         grid.tile_h * grid.scale, grid.cols, grid.rows, stream);
  }
  tiles_on_ = false;
  end_tiles();
  if (!launched) return refuse(RefusalCode::VendorCallFailed, "SPAN : " + why);
  if (copied != cudaSuccess)
    return std::unexpected(cuda_refusal(copied, "SPAN tuiles : copie vers l'emplacement"));
  return {};
}

std::expected<void, Refusal> SpanFp8Engine::body(cudaStream_t stream, const void* source, bool tiled) {
  const auto direct = [&]() -> std::expected<void, Refusal> {
    if (std::string why; !net_->launch_body(stream, source, why))
      return refuse(RefusalCode::VendorCallFailed, "SPAN : " + why);
    return {};
  };
  BodyGraphs& graphs = tiled ? tiled_graphs_ : full_graphs_;
  const GraphBook<std::uintptr_t>::Pick pick = graphs.book.next(reinterpret_cast<std::uintptr_t>(source));
  if (pick.step == GraphStep::Direct || pick.step == GraphStep::Overflow || pick.step == GraphStep::Warm)
    return direct();  // Warm: the first launch of an address, outside capture
  if (graphs.execs.size() <= pick.index) graphs.execs.resize(pick.index + 1, nullptr);
  cudaGraphExec_t& exec = graphs.execs[pick.index];
  if (pick.step == GraphStep::Capture) {
    // A slot taken over by another set of addresses (full registry, GraphBook) keeps the old graph.
    if (exec != nullptr) {
      cudaGraphExecDestroy(exec);
      exec = nullptr;
    }
    cudaGraph_t captured = nullptr;
    std::string why;
    bool queued = false;
    cudaError_t error = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (error == cudaSuccess) {
      queued = net_->launch_body(stream, source, why);
      error = cudaStreamEndCapture(stream, &captured);  // also ends an invalidated capture
    }
    if (error == cudaSuccess && queued && captured != nullptr)
      error = cudaGraphInstantiate(&exec, captured, 0);
    if (captured != nullptr) cudaGraphDestroy(captured);
    const bool ok = error == cudaSuccess && queued && captured != nullptr;
    graphs.book.captured(
        ok, !queued ? why : std::string(error != cudaSuccess ? cudaGetErrorString(error) : "graphe vide"));
    if (!ok) {
      // Capture refused: nothing ran (the capture records without executing), the direct launch does the
      // work.
      exec = nullptr;
      if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
        return std::unexpected(lost_refusal(lost, "SPAN : capture du graphe"));
      return direct();
    }
  }
  // Replay. Refused without a sticky error: graph destroyed, direct launch, recapture at the next pass (after
  // GraphBook::kMaxLaunchFailures refusals, graphs turned off); a sticky error: lost context.
  const cudaError_t launched = cudaGraphLaunch(exec, stream);
  if (launched == cudaSuccess) return {};
  if (sticky(launched)) return std::unexpected(cuda_refusal(launched, "SPAN : cudaGraphLaunch"));
  cudaGraphExecDestroy(exec);
  exec = nullptr;
  graphs.book.launch_failed(pick.index);
  if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
    return std::unexpected(lost_refusal(lost, "SPAN : cudaGraphLaunch"));
  return direct();
}

}  // namespace kirari::gpu::cuda

// --- Moving tiles ---

// The moving tiles of the native FP16 SPAN (kernels/spec/span_tiles.h, nets/span/engine.h): the player's
// request, the shift of the previous output and the upload of the masks of each layer then of the core. The
// masks go through a rotating pinned host memory: the copy reads the host when the stream gets there, a slot
// is only rewritten once its copy is done (its event).

namespace kirari::gpu::cuda {

kernels::SpanTileGrid SpanFp8Engine::span_tile_grid() const {
  const kernels::SpanTileGrid grid = net_ ? net_->tile_grid() : kernels::SpanTileGrid{};
  return grid.usable() ? grid : kernels::SpanTileGrid{};
}

bool SpanFp8Engine::next_span_tiles(std::span<const std::uint8_t> core, int shift_x, int shift_y,
                                    const Tensor* previous) {
  tile_job_.reset();
  const kernels::SpanTileGrid grid = span_tile_grid();
  if (!grid.accepts_shift(shift_x, shift_y) || core.size() != static_cast<std::size_t>(grid.count()))
    return false;
  if ((shift_x != 0 || shift_y != 0) && previous == nullptr) return false;
  if (previous != nullptr && (previous->type != TensorType::F16 || !(previous->shape == output_)))
    return false;
  // Called by the player without the backend's safety net (guarded_backend.h): nothing leaves the module.
  try {
    tile_job_ = TileJob{.core = std::vector<std::uint8_t>(core.begin(), core.end()),
                        .shift_x = shift_x,
                        .shift_y = shift_y,
                        .previous = previous != nullptr ? previous->handle + previous->offset : 0,
                        .source = previous != nullptr ? *previous : Tensor{},
                        .reads = previous != nullptr};
  } catch (...) {
    tile_job_.reset();
    return false;
  }
  return true;
}

std::expected<bool, Refusal> SpanFp8Engine::start_tiles(cudaStream_t stream, std::uintptr_t output) {
  std::optional<TileJob> job = std::exchange(tile_job_, std::nullopt);
  if (!job) return false;
  const kernels::SpanTileGrid grid = span_tile_grid();
  // The previous output in the output itself: nothing to copy, but no shift possible in place.
  const bool in_place = job->previous == 0 || job->previous == output;
  if (in_place && (job->shift_x != 0 || job->shift_y != 0)) return false;
  const auto failed = [](cudaError_t error, const char* step) {
    return std::unexpected(cuda_refusal(error, std::format("SPAN tuiles : {}", step)));
  };
  if (tile_masks_ == nullptr && !allocate_tiles()) return false;
  if (!in_place) {
    // NOLINTBEGIN(performance-no-int-to-ptr): a tensor carries its CUDA address as an integer
    const void* from = reinterpret_cast<const void*>(job->previous);
    void* to = reinterpret_cast<void*>(output);
    // NOLINTEND(performance-no-int-to-ptr)
    if (job->shift_x == 0 && job->shift_y == 0) {
      const std::size_t bytes =
          static_cast<std::size_t>(output_.dims[1] * output_.dims[2] * output_.dims[3]) * 2U;
      if (cudaError_t e = cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, stream);
          e != cudaSuccess)
        return failed(e, "copie de la sortie d'avant");
    } else if (std::string why; !net_->shift_output(stream, from, to, job->shift_x * grid.scale,
                                                    job->shift_y * grid.scale, why)) {
      return refuse(RefusalCode::VendorCallFailed, "SPAN tuiles : " + why);
    }
  }
  if (job->core != uploaded_core_) {
    // The calls of the same engine are ordered between lanes, including the upload and the read of the masks.
    const std::size_t slot = static_cast<std::size_t>(tile_stage_);
    if (cudaError_t e = cudaEventSynchronize(tile_sent_[slot]); e != cudaSuccess)
      return failed(e, "attente d'un envoi de masques");
    std::uint32_t* host = tile_staging_[slot];
    net_->pack_tile_layers(job->core, host);
    constexpr std::size_t kMaskWords = kSpanBodyMaskWords + kernels::kSpanTileMaskWords;
    kernels::pack_span_tiles(job->core, std::span(host + kSpanBodyMaskWords, kernels::kSpanTileMaskWords));
    const std::size_t bytes = kMaskWords * sizeof(std::uint32_t);
    uploaded_core_.clear();
    if (cudaError_t e = cudaMemcpyAsync(tile_masks_, host, bytes, cudaMemcpyHostToDevice, stream);
        e != cudaSuccess)
      return failed(e, "envoi des masques");
    if (cudaError_t e = cudaEventRecord(tile_sent_[slot], stream); e != cudaSuccess) {
      // The copy may have started without an event: wait before reusing the pinned buffer.
      static_cast<void>(cudaStreamSynchronize(stream));
      return failed(e, "cudaEventRecord");
    }
    uploaded_core_ = std::move(job->core);
    tile_stage_ = (tile_stage_ + 1) % kTileStages;
  }
  net_->set_tile_masks(tile_masks_, tile_masks_ + kSpanBodyMaskWords, true);
  return true;
}

bool SpanFp8Engine::allocate_tiles() {
  const std::size_t bytes = (kSpanBodyMaskWords + kernels::kSpanTileMaskWords) * sizeof(std::uint32_t);
  void* device = nullptr;
  bool ok = cudaMalloc(&device, bytes) == cudaSuccess;
  tile_masks_ = ok ? static_cast<std::uint32_t*>(device) : nullptr;
  for (std::size_t i = 0; ok && i < tile_staging_.size(); ++i) {
    void* host = nullptr;
    ok = cudaMallocHost(&host, bytes) == cudaSuccess;
    tile_staging_[i] = ok ? static_cast<std::uint32_t*>(host) : nullptr;
    if (ok) std::fill_n(tile_staging_[i], bytes / sizeof(std::uint32_t), 0U);
    ok = ok && cudaEventCreateWithFlags(&tile_sent_[i], cudaEventDisableTiming) == cudaSuccess;
  }
  if (ok) return true;
  static_cast<void>(cudaGetLastError());
  release_tiles();
  return false;
}

void SpanFp8Engine::end_tiles() {
  if (net_) net_->set_tile_masks(nullptr, nullptr);
}

void SpanFp8Engine::release_tiles() {
  end_tiles();
  for (cudaEvent_t& event : tile_sent_) {
    if (event != nullptr) {
      static_cast<void>(cudaEventSynchronize(event));
      cudaEventDestroy(event);
    }
    event = nullptr;
  }
  for (std::uint32_t*& host : tile_staging_) {
    if (host != nullptr) cudaFreeHost(host);
    host = nullptr;
  }
  if (tile_masks_ != nullptr) cudaFree(tile_masks_);
  tile_masks_ = nullptr;
  uploaded_core_.clear();
}

}  // namespace kirari::gpu::cuda
