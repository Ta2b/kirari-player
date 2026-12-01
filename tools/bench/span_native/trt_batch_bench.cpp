// Banc isolé : deux appels série dans un contexte TensorRT contre un seul lot de deux.
// Aucun noyau CUDA ; les deux variantes lisent les mêmes vues HWC8 sur le même stream.
#include <NvInferRuntime.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

std::vector<char> read(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  require(in && in.tellg() > 0, "fichier absent ou vide");
  std::vector<char> data(static_cast<std::size_t>(in.tellg()));
  in.seekg(0);
  require(static_cast<bool>(in.read(data.data(), static_cast<std::streamsize>(data.size()))),
          "lecture courte");
  return data;
}

struct Logger final : nvinfer1::ILogger {
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << message << '\n';
  }
};

struct Stream {
  cudaStream_t value{};
  Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { static_cast<void>(cudaStreamDestroy(value)); }
};

struct Device {
  void* data = nullptr;
  explicit Device(std::size_t bytes) { check(cudaMalloc(&data, bytes)); }
  ~Device() { static_cast<void>(cudaFree(data)); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void* at(std::size_t offset = 0) const { return static_cast<std::byte*>(data) + offset; }
};

struct Binding {
  const char* name = nullptr;
  std::array<std::int64_t, 4> shape{};
  std::size_t bytes = 0;
};

struct Network {
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  Binding input, output;

  Network(nvinfer1::IRuntime& runtime, const std::string& path, int batch) {
    const auto bytes = read(path);
    engine.reset(runtime.deserializeCudaEngine(bytes.data(), bytes.size()));
    require(engine != nullptr, "désérialisation refusée");
    context.reset(engine->createExecutionContext());
    require(context != nullptr && engine->getNbIOTensors() == 2, "contexte ou E/S inattendus");
    for (int i = 0; i < 2; ++i) {
      const char* name = engine->getIOTensorName(i);
      const auto shape = context->getTensorShape(name);
      require(shape.nbDims == 4 && shape.d[0] == batch && shape.d[1] > 0 && shape.d[2] > 0 && shape.d[3] > 0,
              "forme statique NCHW inattendue");
      require(engine->getTensorDataType(name) == nvinfer1::DataType::kHALF &&
                  engine->getTensorFormat(name) == nvinfer1::TensorFormat::kHWC8 &&
                  engine->getTensorVectorizedDim(name) == 1 &&
                  engine->getTensorComponentsPerElement(name) == 8,
              "format HWC8 FP16 requis");
      const auto stride = context->getTensorStrides(name);
      const auto vectors = (shape.d[1] + 7) / 8;
      require(stride.nbDims == 4 && stride.d[0] == shape.d[2] * shape.d[3] * vectors && stride.d[1] == 1 &&
                  stride.d[2] == shape.d[3] * vectors && stride.d[3] == vectors,
              "strides HWC8 non contigus");
      Binding& bound = engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT ? input : output;
      require(bound.name == nullptr, "E/S ambiguës");
      bound = {name,
               {shape.d[0], shape.d[1], shape.d[2], shape.d[3]},
               static_cast<std::size_t>(shape.d[0] * shape.d[2] * shape.d[3] * vectors * 8 * 2)};
    }
    require(input.name != nullptr && output.name != nullptr, "une entrée et une sortie requises");
  }

  void run(void* in, void* out, cudaStream_t stream) {
    require(context->setTensorAddress(input.name, in) && context->setTensorAddress(output.name, out),
            "liaison des tenseurs refusée");
    require(context->enqueueV3(stream), "enqueueV3 refusé");
  }
};

struct Graph {
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  template <class F>
  Graph(cudaStream_t stream, const F& enqueue) {
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
      enqueue();
    } catch (...) {
      static_cast<void>(cudaStreamEndCapture(stream, &graph));
      if (graph) static_cast<void>(cudaGraphDestroy(graph));
      throw;
    }
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
  }
  ~Graph() {
    if (executable) static_cast<void>(cudaGraphExecDestroy(executable));
    if (graph) static_cast<void>(cudaGraphDestroy(graph));
  }
  void run(cudaStream_t stream) const { check(cudaGraphLaunch(executable, stream)); }
};

void write(const std::string& path, const Device& source, std::size_t bytes, cudaStream_t stream) {
  std::vector<char> data(bytes);
  check(cudaMemcpyAsync(data.data(), source.data, bytes, cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  std::ofstream file(path, std::ios::binary);
  require(static_cast<bool>(file.write(data.data(), static_cast<std::streamsize>(data.size()))),
          "écriture courte");
}

void timing(const Graph& graph, cudaStream_t stream, int pass, bool batched, int count) {
  for (int i = 0; i < 200; ++i) graph.run(stream);
  check(cudaStreamSynchronize(stream));
  std::vector<cudaEvent_t> begin(count), end(count);
  for (int i = 0; i < count; ++i) {
    check(cudaEventCreate(&begin[i]));
    check(cudaEventCreate(&end[i]));
  }
  for (int i = 0; i < count; ++i) {
    check(cudaEventRecord(begin[i], stream));
    graph.run(stream);
    check(cudaEventRecord(end[i], stream));
  }
  check(cudaStreamSynchronize(stream));
  for (int i = 0; i < count; ++i) {
    float ms = 0;
    check(cudaEventElapsedTime(&ms, begin[i], end[i]));
    std::cout << pass << ',' << (batched ? "batch2" : "serial2") << ',' << i << ',' << ms << '\n';
    check(cudaEventDestroy(begin[i]));
    check(cudaEventDestroy(end[i]));
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 6, "usage : single.plan batch.plan input.hwc8.f16 verify-dir|timing iterations");
    const int count = std::stoi(argv[5]);
    require(count > 0 && count <= 10000, "itérations invalides");
    Logger logger;
    Stream stream;
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    require(runtime != nullptr, "runtime absent");
    Network one(*runtime, argv[1], 1), two(*runtime, argv[2], 2);
    for (int i = 1; i < 4; ++i)
      require(one.input.shape[i] == two.input.shape[i] && one.output.shape[i] == two.output.shape[i],
              "formes différentes");
    require(two.input.bytes == 2 * one.input.bytes && two.output.bytes == 2 * one.output.bytes,
            "tailles différentes");
    const auto host = read(argv[3]);
    require(host.size() == two.input.bytes, "taille de l'entrée physique différente");
    Device in(two.input.bytes), serial_out(two.output.bytes), batch_out(two.output.bytes);
    check(cudaMemcpyAsync(in.data, host.data(), host.size(), cudaMemcpyHostToDevice, stream.value));
    const auto serial = [&] {
      one.run(in.at(), serial_out.at(), stream.value);
      one.run(in.at(one.input.bytes), serial_out.at(one.output.bytes), stream.value);
    };
    const auto batch = [&] { two.run(in.at(), batch_out.at(), stream.value); };
    serial();
    batch();
    check(cudaStreamSynchronize(stream.value));
    Graph serial_graph(stream.value, serial), batch_graph(stream.value, batch);
    if (std::string(argv[4]) != "timing") {
      serial_graph.run(stream.value);
      batch_graph.run(stream.value);
      write(std::string(argv[4]) + "/serial.raw", serial_out, two.output.bytes, stream.value);
      write(std::string(argv[4]) + "/batch.raw", batch_out, two.output.bytes, stream.value);
    } else {
      std::cout << "pass,variant,iteration,ms\n";
      const std::array<bool, 8> order{false, true, true, false, false, true, true, false};
      for (std::size_t i = 0; i < order.size(); ++i)
        timing(order[i] ? batch_graph : serial_graph, stream.value, static_cast<int>(i + 1), order[i], count);
    }
    check(cudaStreamSynchronize(stream.value));
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
