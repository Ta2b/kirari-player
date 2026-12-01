// Qualification des réglages GridNet déjà connus, avec même IFNet produit nonconv.
// Aucun nouveau noyau ; garde intégrale avant événements, un unique GridNet par essai.
#define main original_split_probe_main
#include "../gmfss-ifnet-gridnet-split/probe.cpp"
#undef main

#include <algorithm>
#include <bit>
#include <cmath>
#include <cuda_fp16.h>
#include <optional>
#include <ranges>
#include <vector>

#include "gpu/cuda/backend/gmfss_ifnet_native.h"
#include "gpu/cuda/backend/gmfss_mix.h"

namespace {
constexpr std::size_t kPlane = 2ULL * kH * 2ULL * kW, kPixels = 3 * kPlane;
struct Event {
  cudaEvent_t v{};
  Event() { ck(cudaEventCreate(&v)); }
  ~Event() { cudaEventDestroy(v); }
};
template <class T>
std::vector<T> values(const fs::path& p, std::size_t count) {
  require(fs::file_size(p) == count * sizeof(T), "taille fixture " + p.string());
  std::vector<T> out(count);
  std::ifstream file(p, std::ios::binary);
  require(
      bool(file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(T)))),
      "lecture fixture " + p.string());
  return out;
}
struct Metrics {
  std::array<double, 3> db{};
  double maximum = 0, p99 = 0;
};
Metrics metrics(std::span<const float> reference, std::span<const __half> image) {
  Metrics result;
  std::vector<float> errors(kPixels);
  std::array<double, 3> square{};
  for (std::size_t i = 0; i < kPixels; ++i) {
    const float value = __half2float(image[i]);
    require(std::isfinite(value) && value >= 0.F && value <= 1.F, "pixel non fini/hors [0,1]");
    const float e = std::abs(reference[i] - value);
    require(std::isfinite(e), "oracle invalide");
    errors[i] = e;
    result.maximum = std::max(result.maximum, static_cast<double>(e));
    square[i / kPlane] += static_cast<double>(e * e);
  }
  for (std::size_t c = 0; c < 3; ++c)
    result.db[c] = -10 * std::log10(square[c] / static_cast<double>(kPlane));
  constexpr double q = .99 * static_cast<double>(kPixels - 1);
  constexpr std::size_t lo = static_cast<std::size_t>(q);
  std::nth_element(errors.begin(), errors.begin() + lo, errors.end());
  const auto a = errors[lo];
  std::nth_element(errors.begin() + lo + 1, errors.begin() + lo + 1, errors.end());
  result.p99 = a + (q - lo) * (errors[lo + 1] - a);
  return result;
}
bool pass(const Metrics& got, const Metrics& bound) {
  return got.maximum <= 1.1 * bound.maximum && got.p99 <= 1.1 * bound.p99 &&
         std::ranges::all_of(std::views::iota(0U, 3U),
                             [&](auto c) { return got.db[c] >= std::max(73., bound.db[c] - .25); });
}

struct Inputs {
  std::array<Device, 9> raw;
  cuda::GmfssNativeInputs native;
  explicit Inputs(const fs::path& dir) {
    constexpr std::array names{"half0",     "half1",     "time",      "warped0_1", "warped0_2",
                               "warped0_3", "warped1_1", "warped1_2", "warped1_3"};
    constexpr std::array channels{3, 3, 1, 67, 128, 192, 67, 128, 192};
    constexpr std::array heights{kH, kH, 1, kH, kH / 2, kH / 4, kH, kH / 2, kH / 4};
    constexpr std::array widths{kW, kW, 1, kW, kW / 2, kW / 4, kW, kW / 2, kW / 4};
    for (std::size_t i = 0; i < names.size(); ++i)
      raw[i].upload(dir / (std::string(names[i]) + ".f16"), fp16_bytes(channels[i], heights[i], widths[i]));
    for (std::size_t l = 0; l < 3; ++l) {
      native.warped0[l] = raw[3 + l].ptr;
      native.warped1[l] = raw[6 + l].ptr;
    }
  }
  void bind_ifnet(trt::ICudaEngine& e, trt::IExecutionContext& c, void* mid) {
    bind(e, c, "half0", 3, kH, kW, trt::TensorIOMode::kINPUT, raw[0].ptr);
    bind(e, c, "half1", 3, kH, kW, trt::TensorIOMode::kINPUT, raw[1].ptr);
    bind(e, c, "time", 1, 1, 1, trt::TensorIOMode::kINPUT, raw[2].ptr);
    bind(e, c, kMid, 3, kH, kW, trt::TensorIOMode::kOUTPUT, mid);
    native.rife = mid;
  }
};
struct Fixture {
  std::string name;
  fs::path inputs, oracle, baseline;
};
struct Variant {
  std::string name;
  cuda::RifeNativeSums body, head;
  unsigned mask = 0U;
};
using Sum = cuda::RifeNativeSums;
constexpr Metrics kSyntheticReference{
    {69.7045104608717, 71.89993344795458, 69.53840647119793}, 0.003895878791809082, 0.0006896555423736572};
void print_metrics(std::string_view variant, std::string_view fixture, const Metrics& m, bool accepted) {
  std::cout << "quality," << variant << ',' << fixture << ',' << m.db[0] << ',' << m.db[1] << ',' << m.db[2]
            << ',' << m.maximum << ',' << m.p99 << ',' << accepted << '\n';
}

void experiment(const fs::path& model, const fs::path& plan, const fs::path& shape_hints,
                const std::array<Fixture, 3>& fixtures, const fs::path& out, bool tune, bool ablation,
                bool ladder, bool native_ifnet) {
  auto grid = prep::gmfss_grid(fusion(model));
  require(grid && grid->steps.size() == 45, "GridNet source non qualifié");
  grid->folded_tail_verified = true;
  std::vector<cuda::GmfssConvTuned> known;
  if (tune) {
    auto bytes = read(shape_hints, fs::file_size(shape_hints));
    prep::Sha256 sha;
    sha.update(bytes);
    require(sha.hex() == "4732f89f606da377cfa4eafbebd3cb410e7cef677e9b71df8135df16cb000c31",
            "formes historiques différentes");
    auto parsed =
        cuda::gmfss_mix::parse_conv_hints({reinterpret_cast<const char*>(bytes.data()), bytes.size()});
    require(parsed && parsed->size() == 66, "formes historiques incomplètes");
    known = std::move(*parsed);
  }
  ck(cudaSetDevice(0));
  int version{};
  ck(cudaRuntimeGetVersion(&version));
  require(version == 13050 && getInferLibVersion() == NV_TENSORRT_VERSION && getInferLibBuildVersion() == 63,
          "runtime");
  Stream stream;
  Logger logger;
  std::unique_ptr<trt::IRuntime> runtime;
  std::unique_ptr<trt::ICudaEngine> engine;
  std::unique_ptr<trt::IExecutionContext> ctx;
  std::unique_ptr<cuda::GmfssIfnetNative> ifnet_cuda;
  const auto size = fs::file_size(plan);
  require(native_ifnet ? size == 10736271
                       : (size == 228763620 || size == 228760108 || size == 228746932 || size == 177818300 ||
                          size == 177803660),
          "taille IFNet non attestée");
  auto blob = read(plan, size);
  prep::Sha256 psha;
  psha.update(blob);
  const auto digest = psha.hex();
  require(
      (native_ifnet && size == 10736271 &&
       digest == "10889bcf408bb272864eb331d93702fe443b36020b192798be219d33f7c59d2a") ||
          (size == 228763620 &&
           digest == "f7243a3ab34b17c7dc3789df97e61a7d0c70cb8f019266b56d9e28017f8e5b8e") ||
          (size == 228760108 &&
           digest == "5514dfc99c56902383f1c41b05b6c418b0e8bbe9f9acd1a08d2763d63c95e2ab") ||
          (size == 228746932 &&
           digest == "82a2f03b1e5e9fd4ac81793b0cc8a3be5bdc3e56cd524ab2375fa35496028c5a") ||
          (size == 177818300 &&
           digest == "ed841f66531d6ac7df07e7ab6cd828ce7b4500889acf7733f03d894083100ffb") ||
          (size == 177803660 && digest == "03ef8385e64178f1129a19a2591089306fc8d539cde055f18c40d1e8fbf6804d"),
      "plan IFNet hors inventaire attesté");
  std::cout << "plan," << digest << '\n';
  std::string error;
  if (native_ifnet) {
    auto layers = prep::gmfss_ifnet_blocks(blob, kH, kW);
    require(bool(layers), layers ? "" : layers.error().detail);
    std::array<cuda::RifeNativePiece, 4> pieces;
    for (std::size_t k = 0; k < pieces.size(); ++k)
      for (auto& layer : (*layers)[k])
        pieces[k].push_back({.transposed = layer.transposed,
                             .cin = layer.cin,
                             .cout = layer.cout,
                             .stride = layer.stride,
                             .weights = std::move(layer.weights),
                             .bias = std::move(layer.bias),
                             .slope = std::move(layer.slope),
                             .scale = std::move(layer.scale)});
    ifnet_cuda = cuda::GmfssIfnetNative::create(pieces, kH, kW, stream.value, error, false);
    require(bool(ifnet_cuda), "IFNet CUDA fixe : " + error);
  } else {
    runtime.reset(trt::createInferRuntime(logger));
    require(bool(runtime), "runtime");
    engine.reset(runtime->deserializeCudaEngine(blob.data(), blob.size()));
    require(engine && engine->getNbIOTensors() == 4, "plan IFNet");
    ctx.reset(engine->createExecutionContext());
    require(bool(ctx), "contexte");
  }
  Device mid, output;
  mid.allocate(fp16_bytes(3, kH, kW));
  output.allocate(kPixels * sizeof(__half));
  auto native = cuda::GmfssNativeNet::create(*grid, kH, kW, stream.value, error, true, tune, known);
  require(native && native->pieces() == 4, error);
  const auto& tuning = native->tuning();
  std::cout << "tuning," << tune << ',' << tuning.layers << ',' << tuning.measured << ',' << tuning.restored
            << ',' << tuning.rejected << ',' << native->workspace_bytes() << '\n';
  require(!tune || tuning.restored > 0, "aucune forme historique reprise");
  const auto hints = cuda::gmfss_mix::conv_hints_text(tuning.chosen);
  save(out / "conv-hints.txt", hints.data(), hints.size());
  for (const auto& note : tuning.notes) std::cout << "tuning-note," << note << '\n';
  std::optional<Variant> chosen;
  float baseline_ms = 0.F, best_ms = 0.F;
  unsigned admissible_mask = 0U;
  std::vector<Variant> variants{
      {"prod", Sum::kF16, Sum::kF32}, {"mixed", Sum::kMixed, Sum::kF32}, {"f32", Sum::kF32, Sum::kF32}};
  if (ablation)
    variants = {{"mixed", Sum::kMixed, Sum::kF32, 0U},
                {"line0", Sum::kMixed, Sum::kF32, 1U},
                {"line1", Sum::kMixed, Sum::kF32, 2U},
                {"line2", Sum::kMixed, Sum::kF32, 4U},
                {"queue", Sum::kMixed, Sum::kF32, 8U}};
  if (ladder)
    variants = {{"combined-14", Sum::kMixed, Sum::kF32, 14U},
                {"mixed", Sum::kMixed, Sum::kF32, 0U},
                {"fixed-f32", Sum::kF32, Sum::kF32, 0U}};
  const auto configure = [&](const Variant& v) {
    native->use_folded_tail(false);
    native->use_planar_ring(false);
    native->use_planar_head(false);
    native->use_tail(false);
    std::array<cuda::RifeNativePrecision, 4> precision{
        {{v.body, v.body}, {v.body, v.body}, {v.body, v.body}, {v.body, v.head}}};
    if (ablation || ladder)
      for (std::size_t i = 0; i < precision.size(); ++i)
        if (v.mask & (1U << i)) precision[i] = {Sum::kF16, i == 3 ? Sum::kF32 : Sum::kF16};
    native->use(precision);
    const bool head = !(ladder && v.name == "fixed-f32") && native->planar_head_ready();
    native->use_planar_head(head);
    const bool ring = native->planar_ring_ready();
    native->use_planar_ring(ring);
    const bool tail = !(ladder && v.name == "fixed-f32") && native->tail_ready();
    native->use_tail(tail);
    const bool folded = precision[3].body == Sum::kF16 && native->folded_tail_ready();
    native->use_folded_tail(folded);
    std::cout << "route," << v.name << ',' << head << ',' << ring << ',' << tail << ',' << folded << '\n';
  };
  const auto bind_input = [&](Inputs& in) {
    if (native_ifnet)
      in.native.rife = mid.ptr;
    else
      in.bind_ifnet(*engine, *ctx, mid.ptr);
  };
  const auto run_ifnet = [&](const Inputs& in) {
    if (native_ifnet)
      ck(ifnet_cuda->run(stream.value, in.raw[0].ptr, in.raw[1].ptr, in.raw[2].ptr, mid.ptr));
    else
      require(ctx->enqueueV3(stream.value), "IFNet TRT");
  };
  const auto measure = [&](std::string_view label, std::string_view variant) {
    Inputs in(fixtures[1].inputs);
    bind_input(in);
    for (int i = 0; i < 8; ++i) {
      run_ifnet(in);
      ck(native->run(stream.value, in.native, output.ptr));
    }
    ck(cudaStreamSynchronize(stream.value));
    Event a, b, c;
    std::array<float, 20> total{}, ifnet{}, gridtime{};
    for (std::size_t i = 0; i < total.size(); ++i) {
      ck(cudaEventRecord(a.v, stream.value));
      run_ifnet(in);
      ck(cudaEventRecord(b.v, stream.value));
      ck(native->run(stream.value, in.native, output.ptr));
      ck(cudaEventRecord(c.v, stream.value));
      ck(cudaEventSynchronize(c.v));
      ck(cudaEventElapsedTime(&total[i], a.v, c.v));
      ck(cudaEventElapsedTime(&ifnet[i], a.v, b.v));
      ck(cudaEventElapsedTime(&gridtime[i], b.v, c.v));
    }
    const auto med = [](auto t) {
      std::sort(t.begin(), t.end());
      return .5F * (t[9] + t[10]);
    };
    std::cout << label << ',' << variant << ",fusion," << med(total) << ",ifnet," << med(ifnet) << ",gridnet,"
              << med(gridtime) << '\n';
    return med(total);
  };
  for (std::size_t index = 0; index < variants.size(); ++index) {
    const Variant v = variants[index];
    if (ladder && v.name == "fixed-f32") {
      ck(cudaStreamSynchronize(stream.value));
      native.reset();
      native = cuda::GmfssNativeNet::create(*grid, kH, kW, stream.value, error, false, false);
      require(native && native->tuning().measured == 0, "repli FP32 fixe absent : " + error);
    }
    configure(v);
    bool all = true;
    for (const auto& f : fixtures) {
      Inputs in(f.inputs);
      bind_input(in);
      if (!native_ifnet && index == 0 && f.name == "synthetic") {
        std::unique_ptr<trt::IEngineInspector> inspector(engine->createEngineInspector());
        require(inspector && inspector->setExecutionContext(ctx.get()), "Inspector contextualisé absent");
        const std::string info = inspector->getEngineInformation(trt::LayerInformationFormat::kJSON);
        require(!info.empty(), "Inspector vide");
        save(out / "ifnet.layers.json", info.data(), info.size());
      }
      ck(cudaMemsetAsync(output.ptr, 0xff, kPixels * sizeof(__half), stream.value));
      run_ifnet(in);
      ck(native->run(stream.value, in.native, output.ptr));
      std::vector<__half> rgb(kPixels);
      ck(cudaMemcpyAsync(rgb.data(), output.ptr, kPixels * sizeof(__half), cudaMemcpyDeviceToHost,
                         stream.value));
      ck(cudaStreamSynchronize(stream.value));
      auto ref = values<float>(f.oracle, kPixels);
      auto measured = metrics(ref, rgb);
      auto baseline =
          f.baseline.empty() ? kSyntheticReference : metrics(ref, values<__half>(f.baseline, kPixels));
      bool good = pass(measured, baseline);
      print_metrics(v.name, f.name, measured, good);
      save(out / (v.name + "-" + f.name + ".f16"), reinterpret_cast<const char*>(rgb.data()),
           rgb.size() * sizeof(__half));
      all = all && good;
    }
    if (all) {
      if (!ablation) {
        chosen = v;
        break;
      }
      const float ms = measure("timed", v.name);
      if (index == 0) {
        baseline_ms = best_ms = ms;
        chosen = v;
      } else {
        if (index <= 4 && ms <= baseline_ms + .25F) admissible_mask |= v.mask;
        if (ms < best_ms && ms <= baseline_ms * .95F) {
          best_ms = ms;
          chosen = v;
        }
      }
    }
    if (ablation && index == 0) require(all, "base mixte historique rouge");
    if (ablation && index == 4 && std::popcount(admissible_mask) >= 2)
      variants.push_back(
          {"combined-" + std::to_string(admissible_mask), Sum::kMixed, Sum::kF32, admissible_mask});
  }
  require(chosen.has_value(), "aucune précision GridNet admise par les trois oracles");
  if (ablation && chosen->mask) {
    configure(variants[0]);
    const float a1 = measure("abba", variants[0].name);
    configure(*chosen);
    const float b1 = measure("abba", chosen->name);
    const float b2 = measure("abba", chosen->name);
    configure(variants[0]);
    const float a2 = measure("abba", variants[0].name);
    if ((b1 + b2) > .95F * (a1 + a2)) chosen = variants[0];
  }
  configure(*chosen);
  native->trim();
  measure("chosen", chosen->name);
}
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 14 && (std::string_view(argv[1]) == "hints" || std::string_view(argv[1]) == "fixed" ||
                         std::string_view(argv[1]) == "ablation" || std::string_view(argv[1]) == "ladder" ||
                         std::string_view(argv[1]) == "native-ladder"),
          "grid_precision_probe hints|fixed MODEL PLAN HINTS SYN_IN SYN_ORACLE HIST_IN HIST_ORACLE HIST_BASE "
          "SECOND_IN SECOND_ORACLE SECOND_BASE OUT");
  const std::array<Fixture, 3> fixtures{{{"synthetic", argv[5], argv[6], {}},
                                         {"historical", argv[7], argv[8], argv[9]},
                                         {"second", argv[10], argv[11], argv[12]}}};
  experiment(argv[2], argv[3], argv[4], fixtures, argv[13], std::string_view(argv[1]) != "fixed",
             std::string_view(argv[1]) == "ablation",
             std::string_view(argv[1]) == "ladder" || std::string_view(argv[1]) == "native-ladder",
             std::string_view(argv[1]) == "native-ladder");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
