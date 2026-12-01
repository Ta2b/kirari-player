// TensorRT 11.5.0.63, qualification NCHW FP16 stricte. Aucun GPU avant --require-gpu.
// Stdin/stdout : octets little-endian IEEE binary16, sans conversion sur l'hôte.
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include <NvInferRuntime.h>
#include <NvInferVersion.h>
#include <cuda_runtime_api.h>

static_assert(NV_TENSORRT_MAJOR == 11 && NV_TENSORRT_MINOR == 5 &&
              NV_TENSORRT_PATCH == 0 && NV_TENSORRT_BUILD == 63);
static_assert(std::endian::native == std::endian::little);

namespace {
using Shape = std::array<std::int64_t, 4>;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void check_cuda(cudaError_t result, const char* action) {
  if (result != cudaSuccess)
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(result));
}

int integer(const char* text, int lower, int upper) {
  std::size_t used{};
  const auto value = std::stoll(text, &used);
  require(text[used] == '\0' && value >= lower && value <= upper, "entier hors contrat");
  return static_cast<int>(value);
}

std::size_t count(const Shape& shape) {
  std::uint64_t total = 1;
  for (const auto dim : shape) {
    require(dim > 0 && dim <= 4096, "forme hors contrat");
    total *= static_cast<std::uint64_t>(dim);
    require(total <= 64ULL * 1024 * 1024, "volume hors contrat");
  }
  return static_cast<std::size_t>(total);
}

Shape dimensions(const nvinfer1::Dims& dims) {
  require(dims.nbDims == 4, "rang TensorRT différent du NCHW");
  return {dims.d[0], dims.d[1], dims.d[2], dims.d[3]};
}

Shape strides(const Shape& shape) {
  return {shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1};
}

std::string json_string(std::string_view text) {
  std::string result = "\"";
  for (char ch : text) {
    if (ch == '"' || ch == '\\') result += '\\';
    require(static_cast<unsigned char>(ch) >= 0x20, "texte non imprimable");
    result += ch;
  }
  return result + '"';
}

void write_shape(std::ostream& stream, const Shape& shape) {
  stream << '[' << shape[0] << ',' << shape[1] << ',' << shape[2] << ',' << shape[3] << ']';
}

class Logger final : public nvinfer1::ILogger {
public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING && message) std::fprintf(stderr, "TRT: %s\n", message);
  }
};

struct Stream {
  cudaStream_t value{};
  Stream() { check_cuda(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "cudaStreamCreate"); }
  ~Stream() {
    if (value) { (void)cudaStreamSynchronize(value); (void)cudaStreamDestroy(value); }
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
};

struct DeviceBuffer {
  void* value{};
  explicit DeviceBuffer(std::size_t bytes) { check_cuda(cudaMalloc(&value, bytes), "cudaMalloc"); }
  ~DeviceBuffer() { if (value) (void)cudaFree(value); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Context {
  std::unique_ptr<nvinfer1::IExecutionContext> value;
  cudaStream_t stream;
  Context(nvinfer1::ICudaEngine& engine, cudaStream_t s)
      : value(engine.createExecutionContext()), stream(s) { require(value != nullptr, "context TRT refusé"); }
  ~Context() { if (value) { (void)cudaStreamSynchronize(stream); value.reset(); } }
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
};

struct Event {
  cudaEvent_t value{};
  Event() { check_cuda(cudaEventCreate(&value), "cudaEventCreate"); }
  ~Event() { if (value) (void)cudaEventDestroy(value); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
};

struct CloseFile {
  void operator()(std::FILE* file) const noexcept { (void)std::fclose(file); }
};

std::vector<char> read_plan(const std::filesystem::path& path) {
  const auto bytes = std::filesystem::file_size(path);
  require(bytes > 0 && bytes < 256ULL * 1024 * 1024, "taille plan hors contrat");
  std::vector<char> data(static_cast<std::size_t>(bytes));
  std::ifstream file(path, std::ios::binary);
  require(static_cast<bool>(file.read(data.data(), static_cast<std::streamsize>(data.size()))), "plan tronqué");
  return data;
}

void check_tensor(const nvinfer1::ICudaEngine& engine, const char* name,
                  nvinfer1::TensorIOMode mode, const Shape& shape) {
  require(engine.getTensorIOMode(name) == mode, "nom/mode du binding différent");
  require(engine.getTensorLocation(name) == nvinfer1::TensorLocation::kDEVICE, "binding non GPU");
  require(engine.getTensorDataType(name) == nvinfer1::DataType::kHALF, "binding non FP16");
  // TRT 11.5 NvInferRuntime.h : les deux métriques de composant vectorisé
  // retournent -1 pour un tensor non-vectorized, y compris kLINEAR. Les deux
  // octets scalaires proviennent du DataType kHALF, pas de ces getters.
  require(engine.getTensorFormat(name, 0) == nvinfer1::TensorFormat::kLINEAR &&
          engine.getTensorVectorizedDim(name, 0) == -1 &&
          engine.getTensorComponentsPerElement(name, 0) == -1 &&
          engine.getTensorBytesPerComponent(name, 0) == -1, "binding non CHW linéaire FP16");
  require(dimensions(engine.getTensorShape(name)) == shape, "forme statique engine différente");
}

int run(int argc, char** argv) {
  require((argc == 15 || argc == 17) && std::string_view(argv[1]) == "--require-gpu",
          "usage: trt_f16_runner --require-gpu INDEX NOM PLAN INPUT OUTPUT C H W OUT_C OUT_H OUT_W INSPECTOR REPS");
  const auto gpu = integer(argv[2], 0, 127);
  const std::string device_name = argv[3];
  const std::string input_name = argv[5], output_name = argv[6];
  require(!device_name.empty() && !input_name.empty() && !output_name.empty() &&
          input_name != output_name, "identité/noms requis");
  const Shape input_shape{1, integer(argv[7], 1, 4096), integer(argv[8], 1, 4096), integer(argv[9], 1, 4096)};
  const Shape output_shape{1, integer(argv[10], 1, 4096), integer(argv[11], 1, 4096), integer(argv[12], 1, 4096)};
  const auto input_count = count(input_shape), output_count = count(output_shape);
  const auto reps = integer(argv[14], 0, 1000);
  const auto warmups = argc == 17 ? integer(argv[15], 1, 10) : 1;
  const auto host_reps = argc == 17 ? integer(argv[16], 1, 30) : 0;
  const std::filesystem::path inspector_path = argv[13];
  require(!std::filesystem::exists(inspector_path), "ne pas remplacer un inspector attesté");
  std::vector<std::uint16_t> input(input_count), output(output_count);
  std::cin.read(reinterpret_cast<char*>(input.data()), static_cast<std::streamsize>(input_count * 2));
  require(static_cast<bool>(std::cin) && std::cin.peek() == std::char_traits<char>::eof(),
          "octets stdin FP16 différents du contrat");
  for (auto value : input) require((value & 0x7c00u) != 0x7c00u, "entrée FP16 non finie");
  auto plan = read_plan(argv[4]);
  require(getInferLibVersion() == NV_TENSORRT_VERSION, "version runtime TensorRT différente");

  const int binary_fd = dup(STDOUT_FILENO);
  require(binary_fd >= 0 && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0, "isolation stdout refusée");
  std::unique_ptr<std::FILE, CloseFile> binary(fdopen(binary_fd, "wb"));
  require(static_cast<bool>(binary), "flux binaire refusé");

  int devices{};
  check_cuda(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
  require(gpu < devices, "index CUDA indisponible");
  cudaDeviceProp properties{};
  check_cuda(cudaGetDeviceProperties(&properties, gpu), "cudaGetDeviceProperties");
  require(device_name == properties.name && properties.major == 8 && properties.minor == 9,
          "identité CUDA/SM différente du témoin RTX Ada");
  check_cuda(cudaSetDevice(gpu), "cudaSetDevice");

  Logger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
  require(runtime != nullptr, "runtime TRT refusé");
  const auto deserialize_start = Clock::now();
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(plan.data(), plan.size()));
  require(engine != nullptr, "désérialisation TRT refusée");
  const auto deserialize_ms = std::chrono::duration<double, std::milli>(Clock::now() - deserialize_start).count();
  require(engine->getNbIOTensors() == 2 && engine->getNbOptimizationProfiles() == 1,
          "nombre de bindings/profils différent du témoin statique");
  check_tensor(*engine, input_name.c_str(), nvinfer1::TensorIOMode::kINPUT, input_shape);
  check_tensor(*engine, output_name.c_str(), nvinfer1::TensorIOMode::kOUTPUT, output_shape);
  require(engine->getProfilingVerbosity() == nvinfer1::ProfilingVerbosity::kDETAILED,
          "plan sans profilingVerbosity détaillé");

  Stream stream;
  DeviceBuffer input_device(input_count * 2), output_device(output_count * 2);
  Context context(*engine, stream.value);
  require(dimensions(context.value->getTensorShape(input_name.c_str())) == input_shape &&
          dimensions(context.value->getTensorShape(output_name.c_str())) == output_shape &&
          dimensions(context.value->getTensorStrides(input_name.c_str())) == strides(input_shape) &&
          dimensions(context.value->getTensorStrides(output_name.c_str())) == strides(output_shape),
          "strides ou forme d'exécution non NCHW contiguë");
  require(context.value->setTensorAddress(input_name.c_str(), input_device.value) &&
          context.value->setTensorAddress(output_name.c_str(), output_device.value), "setTensorAddress refusé");
  {
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(engine->createEngineInspector());
    require(inspector && inspector->setExecutionContext(context.value.get()), "context inspector refusé");
    const auto* info = inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
    require(info && *info, "inspector vide");
    std::ofstream file(inspector_path);
    require(static_cast<bool>(file << info), "écriture inspector refusée");
  }

  check_cuda(cudaMemcpyAsync(input_device.value, input.data(), input_count * 2,
                             cudaMemcpyHostToDevice, stream.value), "upload FP16");
  check_cuda(cudaStreamSynchronize(stream.value), "upload synchronize");
  // Premier passage indépendant, toujours avant les éventuels événements.
  for (int i = 0; i < warmups; ++i) {
    require(context.value->enqueueV3(stream.value), "enqueueV3 qualification refusé");
    check_cuda(cudaStreamSynchronize(stream.value), "qualification synchronize");
  }
  std::vector<double> host_times;
  for (int i = 0; i < host_reps; ++i) {
    const auto start = Clock::now();
    require(context.value->enqueueV3(stream.value), "enqueueV3 service refusé");
    check_cuda(cudaStreamSynchronize(stream.value), "service synchronize");
    host_times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  std::vector<float> times;
  if (reps > 0) {
    Event start, stop;
    for (int iteration = 0; iteration < reps; ++iteration) {
      check_cuda(cudaEventRecord(start.value, stream.value), "cudaEventRecord start");
      require(context.value->enqueueV3(stream.value), "enqueueV3 série refusé");
      check_cuda(cudaEventRecord(stop.value, stream.value), "cudaEventRecord stop");
      check_cuda(cudaEventSynchronize(stop.value), "cudaEventSynchronize");
      float ms{};
      check_cuda(cudaEventElapsedTime(&ms, start.value, stop.value), "cudaEventElapsedTime");
      times.push_back(ms);
    }
  }
  check_cuda(cudaMemcpyAsync(output.data(), output_device.value, output_count * 2,
                             cudaMemcpyDeviceToHost, stream.value), "download FP16");
  check_cuda(cudaStreamSynchronize(stream.value), "download synchronize");
  require(std::fwrite(output.data(), sizeof(std::uint16_t), output_count, binary.get()) == output_count &&
          std::fflush(binary.get()) == 0, "sortie FP16 refusée");

  std::cerr << "KIRARI_TRT_RESULT {\"trt_version\":\"11.5.0.63\",\"runtime_version\":" << getInferLibVersion()
            << ",\"device\":" << json_string(properties.name) << ",\"device_index\":" << gpu
            << ",\"sm\":" << properties.major * 10 + properties.minor
            << ",\"input_name\":" << json_string(input_name) << ",\"output_name\":" << json_string(output_name)
            << ",\"precision\":\"fp16\",\"input_format\":\"LINEAR_CHW\",\"output_format\":\"LINEAR_CHW\""
            << ",\"input_format_desc\":" << json_string(engine->getTensorFormatDesc(input_name.c_str(), 0))
            << ",\"output_format_desc\":" << json_string(engine->getTensorFormatDesc(output_name.c_str(), 0))
            << ",\"nonvectorized_component_getters\":-1"
            << ",\"input_shape\":";
  write_shape(std::cerr, input_shape);
  std::cerr << ",\"output_shape\":";
  write_shape(std::cerr, output_shape);
  std::cerr << ",\"input_strides\":";
  write_shape(std::cerr, strides(input_shape));
  std::cerr << ",\"output_strides\":";
  write_shape(std::cerr, strides(output_shape));
  std::cerr << ",\"explicit_h2d_count\":1,\"explicit_d2h_count\":1,\"logical_h2d_bytes\":" << input_count * 2
            << ",\"logical_d2h_bytes\":" << output_count * 2
            << ",\"aux_streams\":" << engine->getNbAuxStreams()
            << ",\"context_memory_bytes\":" << engine->getDeviceMemorySizeV2()
            << ",\"profile_count\":" << engine->getNbOptimizationProfiles()
            << ",\"inspector_contextual\":true,\"cuda_event_ms_resident\":[";
  for (std::size_t j = 0; j < times.size(); ++j) {
    if (j) std::cerr << ',';
    std::cerr << times[j];
  }
  std::cerr << "],\"warmups\":" << warmups << ",\"host_service_ms_resident\":[";
  for (std::size_t j = 0; j < host_times.size(); ++j) {
    if (j) std::cerr << ',';
    std::cerr << host_times[j];
  }
  std::cerr << ']';
  if (reps) std::cerr << ",\"deserialize_ms_host_separate\":" << deserialize_ms;
  std::cerr << "}\n";
  return 0;
}
} // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "ECHEC TRT FP16: " << error.what() << '\n';
    return 2;
  }
}
