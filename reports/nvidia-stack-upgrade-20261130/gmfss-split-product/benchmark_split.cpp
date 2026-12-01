// Banc de fusion isolé, même flux non bloquant et mêmes neuf entrées réelles pour les deux routes.
// Le lecteur complet est validé séparément ; aucun recouvrement ni CUDA Graph ajouté ici.
#define main original_split_probe_main
#include "../gmfss-ifnet-gridnet-split/probe.cpp"
#undef main

#include <algorithm>
#include <chrono>
#include <vector>

namespace {
struct Event {
  cudaEvent_t value{};
  Event() { ck(cudaEventCreate(&value)); }
  ~Event() { cudaEventDestroy(value); }
};

std::size_t free_bytes() {
  std::size_t free{}, total{};
  ck(cudaMemGetInfo(&free, &total));
  return free;
}

std::int64_t used_between(std::size_t start, std::size_t end) {
  return static_cast<std::int64_t>(start) - static_cast<std::int64_t>(end);
}

struct InputSet {
  std::array<Device, 9> gpu;
  static constexpr std::array names{"half0",     "half1",     "time",      "warped0_1", "warped0_2",
                                    "warped0_3", "warped1_1", "warped1_2", "warped1_3"};
  static constexpr std::array channels{3, 3, 1, 67, 128, 192, 67, 128, 192};
  static constexpr std::array heights{kH, kH, 1, kH, kH / 2, kH / 4, kH, kH / 2, kH / 4};
  static constexpr std::array widths{kW, kW, 1, kW, kW / 2, kW / 4, kW, kW / 2, kW / 4};
  explicit InputSet(const fs::path& dir) {
    for (std::size_t i = 0; i < names.size(); ++i)
      gpu[i].upload(dir / (std::string(names[i]) + ".f16"), fp16_bytes(channels[i], heights[i], widths[i]));
  }
};

void bench(bool split, bool measure, const fs::path& model, const fs::path& plan, const fs::path& input,
           const fs::path& route_report, const fs::path& out_path) {
  require(!fs::exists(route_report) && !fs::exists(out_path), "sortie existante");
  auto graph = fusion(model);
  ck(cudaSetDevice(0));
  int version = 0;
  ck(cudaRuntimeGetVersion(&version));
  require(version == 13050 && getInferLibVersion() == NV_TENSORRT_VERSION && getInferLibBuildVersion() == 63,
          "runtime différent");
  cudaDeviceProp device{};
  ck(cudaGetDeviceProperties(&device, 0));
  require(device.major == 8 && device.minor == 9 && std::string(device.name) == "NVIDIA GeForce RTX 4070 Ti",
          "GPU hors périmètre");
  Stream stream;
  InputSet inputs(input);
  Device output;
  constexpr auto output_bytes = fp16_bytes(3, 2 * kH, 2 * kW);
  output.allocate(output_bytes);
  ck(cudaStreamSynchronize(stream.value));
  const auto before = free_bytes();
  const auto size = fs::file_size(plan);
  require(size > 0 && size <= (split ? 384ULL : 64ULL) * 1024 * 1024, "plan hors budget");
  const auto blob = read(plan, size);
  prep::Sha256 plan_sha;
  plan_sha.update(blob);
  Logger logger;
  std::unique_ptr<trt::IRuntime> runtime(trt::createInferRuntime(logger));
  require(bool(runtime), "runtime TensorRT absent");
  std::unique_ptr<trt::ICudaEngine> engine(runtime->deserializeCudaEngine(blob.data(), blob.size()));
  require(engine && engine->getNbIOTensors() == (split ? 4 : 10) && engine->getNbOptimizationProfiles() == 1,
          "moteur/route inattendu");
  std::unique_ptr<trt::IExecutionContext> context(engine->createExecutionContext());
  require(bool(context), "contexte absent");
  const auto after_trt = free_bytes();
  for (std::size_t i = 0; i < (split ? 3U : 9U); ++i)
    bind(*engine, *context, inputs.names[i], inputs.channels[i], inputs.heights[i], inputs.widths[i],
         trt::TensorIOMode::kINPUT, inputs.gpu[i].ptr);
  Device mid;
  std::unique_ptr<cuda::GmfssNativeNet> native;
  cuda::GmfssNativeInputs native_inputs{};
  if (split) {
    auto grid = prep::gmfss_grid(graph);
    require(bool(grid), grid ? "" : grid.error().detail);
    mid.allocate(fp16_bytes(3, kH, kW));
    bind(*engine, *context, kMid, 3, kH, kW, trt::TensorIOMode::kOUTPUT, mid.ptr);
    native_inputs.rife = mid.ptr;
    for (std::size_t l = 0; l < 3; ++l) {
      native_inputs.warped0[l] = inputs.gpu[3 + l].ptr;
      native_inputs.warped1[l] = inputs.gpu[6 + l].ptr;
    }
    std::string error;
    native = cuda::GmfssNativeNet::create(*grid, kH, kW, stream.value, error, false, false);
    require(native && native->pieces() == 4 && native->tuning().measured == 0, error);
    using Sum = cuda::RifeNativeSums;
    std::array<cuda::RifeNativePrecision, 4> precision;
    precision.fill({Sum::kF32, Sum::kF32});
    native->use(precision);
    native->use_join(false);
    native->use_tail(false);
    native->use_folded_tail(false);
    native->use_planar_head(false);
    native->use_planar_ring(false);
  } else {
    bind(*engine, *context, "out", 3, 2 * kH, 2 * kW, trt::TensorIOMode::kOUTPUT, output.ptr);
  }
  ck(cudaStreamSynchronize(stream.value));
  const auto after_allocation = free_bytes();
  const auto enqueue = [&] {
    require(context->enqueueV3(stream.value), "enqueue TRT refusé");
    if (split) ck(native->run(stream.value, native_inputs, output.ptr));
  };
  std::vector<std::uint16_t> host(output_bytes / 2);
  ck(cudaMemsetAsync(output.ptr, 0xff, output_bytes, stream.value));
  enqueue();
  ck(cudaMemcpyAsync(host.data(), output.ptr, output_bytes, cudaMemcpyDeviceToHost, stream.value));
  ck(cudaStreamSynchronize(stream.value));
  for (auto v : host) require((v & 0x7c00U) != 0x7c00U, "fusion non finie");
  save(out_path, reinterpret_cast<const char*>(host.data()), output_bytes);
  if (!measure) {
    std::unique_ptr<trt::IEngineInspector> inspector(engine->createEngineInspector());
    require(inspector && inspector->setExecutionContext(context.get()), "Inspector contextualisé absent");
    const std::string layers = inspector->getEngineInformation(trt::LayerInformationFormat::kJSON);
    require(!layers.empty(), "Inspector vide");
    save(route_report.parent_path() / (route_report.stem().string() + ".layers.json"), layers.data(),
         layers.size());
    std::ofstream out(route_report, std::ios::noreplace);
    require(bool(out), "rapport");
    out << "{\"route\":\"" << (split ? "split" : "whole") << "\",\"plan_sha\":\"" << plan_sha.hex()
        << "\",\"plan_bytes\":" << size << ",\"verification_only\":true}\n";
    return;
  }
  constexpr int warm = 8, count = 20;
  for (int n = 0; n < warm; ++n) enqueue();
  ck(cudaStreamSynchronize(stream.value));
  const auto after_warm = free_bytes();
  Event begin, middle, end;
  std::array<float, count> milliseconds{}, ifnet_ms{}, grid_ms{};
  for (std::size_t i = 0; i < milliseconds.size(); ++i) {
    ck(cudaEventRecord(begin.value, stream.value));
    require(context->enqueueV3(stream.value), "enqueue TRT refusé");
    if (split) {
      ck(cudaEventRecord(middle.value, stream.value));
      ck(native->run(stream.value, native_inputs, output.ptr));
    }
    ck(cudaEventRecord(end.value, stream.value));
    ck(cudaEventSynchronize(end.value));
    ck(cudaEventElapsedTime(&milliseconds[i], begin.value, end.value));
    if (split) {
      ck(cudaEventElapsedTime(&ifnet_ms[i], begin.value, middle.value));
      ck(cudaEventElapsedTime(&grid_ms[i], middle.value, end.value));
    }
  }
  const auto after_samples = free_bytes();
  auto ordered = milliseconds;
  std::sort(ordered.begin(), ordered.end());
  std::ofstream out(route_report, std::ios::noreplace);
  require(bool(out), "rapport");
  out << "{\"route\":\"" << (split ? "split" : "whole") << "\",\"plan_sha\":\"" << plan_sha.hex()
      << "\",\"plan_bytes\":" << size
      << ",\"grid_workspace_bytes\":" << (native ? native->workspace_bytes() : 0)
      << ",\"trt_memory_delta\":" << used_between(before, after_trt)
      << ",\"route_memory_delta\":" << used_between(before, after_allocation)
      << ",\"warm_memory_delta\":" << used_between(before, after_warm)
      << ",\"sample_memory_delta\":" << used_between(before, after_samples) << ",\"sample_ms\":[";
  for (std::size_t i = 0; i < milliseconds.size(); ++i) out << (i ? "," : "") << milliseconds[i];
  out << "],\"median_ms\":" << .5F * (ordered[9] + ordered[10]) << ",\"p95_ms_nearest_rank\":" << ordered[18];
  if (split) {
    auto component = [&](std::string_view name, auto values) {
      std::sort(values.begin(), values.end());
      out << ",\"" << name << "_median_ms\":" << .5F * (values[9] + values[10]) << ",\"" << name
          << "_p95_ms\":" << values[18];
    };
    component("ifnet", ifnet_ms);
    component("gridnet", grid_ms);
  }
  out << "}\n";
}
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 7,
          "benchmark_split split|whole|verify-split|verify-whole FUSION.onnx PLAN.engine INPUTS REPORT.json "
          "OUTPUT.f16");
  const std::string_view mode = argv[1];
  require(mode == "split" || mode == "whole" || mode == "verify-split" || mode == "verify-whole",
          "route inconnue");
  bench(mode.ends_with("split"), !mode.starts_with("verify-"), argv[2], argv[3], argv[4], argv[5], argv[6]);
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
