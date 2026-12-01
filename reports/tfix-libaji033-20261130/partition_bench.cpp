// Banc expérimental : B6 contre des groupes indépendants, en série puis en parallèle.
// Les entrées sont identiques; chaque contexte possède des bindings alignés par cudaMalloc.
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
void check(cudaError_t error) { require(error == cudaSuccess, cudaGetErrorString(error)); }

struct Logger : nvinfer1::ILogger {
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << message << '\n';
  }
};

std::vector<char> read(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(stream && stream.tellg() > 0, "fichier introuvable/vide");
  std::vector<char> bytes(static_cast<std::size_t>(stream.tellg()));
  stream.seekg(0);
  require(static_cast<bool>(stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))), "lecture courte");
  return bytes;
}

void write(const std::filesystem::path& path, const std::vector<char>& bytes) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  require(static_cast<bool>(stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()))), "écriture courte");
}

struct Stream {
  cudaStream_t value{};
  Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { if (value) (void)cudaStreamDestroy(value); }
  Stream(const Stream&) = delete;
};
struct Event {
  cudaEvent_t value{};
  explicit Event(unsigned flags = cudaEventDefault) { check(cudaEventCreateWithFlags(&value, flags)); }
  ~Event() { if (value) (void)cudaEventDestroy(value); }
  Event(const Event&) = delete;
};
struct Device {
  void* value{};
  explicit Device(std::size_t bytes) { check(cudaMalloc(&value, bytes)); }
  ~Device() { if (value) (void)cudaFree(value); }
  Device(const Device&) = delete;
};

struct Binding {
  std::string name;
  std::array<std::int64_t, 4> shape{};
  std::size_t bytes{};
};

Binding binding(nvinfer1::ICudaEngine& e, nvinfer1::IExecutionContext& c, const char* name, int batch) {
  const auto d = c.getTensorShape(name);
  const auto s = c.getTensorStrides(name);
  require(d.nbDims == 4 && s.nbDims == 4 && d.d[0] == batch && d.d[1] > 0 && d.d[2] > 0 && d.d[3] > 0,
          "forme fixe NCHW requise");
  require(e.getTensorDataType(name) == nvinfer1::DataType::kHALF &&
              e.getTensorFormat(name) == nvinfer1::TensorFormat::kLINEAR && e.getTensorVectorizedDim(name) == -1,
          "binding FP16 CHW linéaire requis");
  require(s.d[0] == d.d[1] * d.d[2] * d.d[3] && s.d[1] == d.d[2] * d.d[3] && s.d[2] == d.d[3] && s.d[3] == 1,
          "strides non contigus");
  return {name, {d.d[0], d.d[1], d.d[2], d.d[3]}, static_cast<std::size_t>(d.d[0] * s.d[0] * 2)};
}

struct Group {
  // La destruction des streams et buffers suit la fin des rejeux, avant l'engine.
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  Device in, out;
  Stream stream;
  Event done{cudaEventDisableTiming};
  Group(nvinfer1::ICudaEngine& engine, const Binding& input, const Binding& output, const char* raw)
      : context(engine.createExecutionContext()), in(input.bytes), out(output.bytes) {
    require(context != nullptr, "création contexte refusée");
    require(context->setTensorAddress(input.name.c_str(), in.value) && context->setTensorAddress(output.name.c_str(), out.value),
            "bindings refusés");
    check(cudaMemcpy(in.value, raw, input.bytes, cudaMemcpyHostToDevice));
  }
  void enqueue(cudaStream_t s) { require(context->enqueueV3(s), "enqueueV3 refusé"); }
};

struct Network {
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  Binding input, output;
  std::vector<std::unique_ptr<Group>> groups;
  Event fork{cudaEventDisableTiming};

  Network(nvinfer1::IRuntime& rt, const std::filesystem::path& plan, int batch, const std::vector<char>& raw) {
    require(batch > 0 && 6 % batch == 0, "partition des six appuis requise");
    const auto bytes = read(plan);
    engine.reset(rt.deserializeCudaEngine(bytes.data(), bytes.size()));
    require(engine && engine->getNbIOTensors() == 2, "engine/deux bindings attendus");
    {
      std::unique_ptr<nvinfer1::IExecutionContext> ctx(engine->createExecutionContext());
      require(ctx != nullptr, "contexte de contrôle refusé");
      for (int i = 0; i < 2; ++i) {
        const char* name = engine->getIOTensorName(i);
        auto& b = engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT ? input : output;
        require(b.name.empty(), "bindings ambigus");
        b = binding(*engine, *ctx, name, batch);
      }
    }
    require(!input.name.empty() && !output.name.empty() && raw.size() == input.bytes * (6 / batch), "entrée brute invalide");
    for (int i = 0; i < 6 / batch; ++i)
      groups.emplace_back(std::make_unique<Group>(*engine, input, output, raw.data() + i * input.bytes));
  }

  void enqueue(cudaStream_t root, bool parallel) {
    if (!parallel) {
      for (auto& g : groups) g->enqueue(root);
      return;
    }
    check(cudaEventRecord(fork.value, root));
    for (auto& g : groups) {
      check(cudaStreamWaitEvent(g->stream.value, fork.value, 0));
      g->enqueue(g->stream.value);
      check(cudaEventRecord(g->done.value, g->stream.value));
    }
    for (auto& g : groups) check(cudaStreamWaitEvent(root, g->done.value, 0));
  }

  std::vector<char> download() {
    std::vector<char> raw(groups.size() * output.bytes);
    for (std::size_t i = 0; i < groups.size(); ++i)
      check(cudaMemcpy(raw.data() + i * output.bytes, groups[i]->out.value, output.bytes, cudaMemcpyDeviceToHost));
    return raw;
  }
};

struct Graph {
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  Graph(Network& n, cudaStream_t root, bool parallel) {
    n.enqueue(root, parallel);  // warm-up hors capture
    check(cudaStreamSynchronize(root));
    check(cudaStreamBeginCapture(root, cudaStreamCaptureModeThreadLocal));
    try { n.enqueue(root, parallel); }
    catch (...) { (void)cudaStreamEndCapture(root, &graph); if (graph) (void)cudaGraphDestroy(graph); throw; }
    check(cudaStreamEndCapture(root, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
  }
  ~Graph() { if (exec) (void)cudaGraphExecDestroy(exec); if (graph) (void)cudaGraphDestroy(graph); }
  void run(cudaStream_t root) { check(cudaGraphLaunch(exec, root)); }
};

void timing(Graph& graph, cudaStream_t root, const char* mode, int cycle, int window) {
  for (int i = 0; i < 40; ++i) graph.run(root);
  check(cudaStreamSynchronize(root));
  Event begin, end;
  for (int i = 0; i < 30; ++i) {
    check(cudaEventRecord(begin.value, root)); graph.run(root); check(cudaEventRecord(end.value, root));
    check(cudaEventSynchronize(end.value));
    float ms = 0; check(cudaEventElapsedTime(&ms, begin.value, end.value));
    std::cout << "sample," << mode << ',' << cycle << ',' << window << ',' << i << ',' << ms << '\n';
  }
}
void memory(const char* phase) {
  std::size_t available = 0, total = 0; check(cudaMemGetInfo(&available, &total));
  std::cout << "memory," << phase << ',' << available << ',' << total << '\n';
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 8, "usage: partition_bench parity|bench serial|parallel B6.plan Bn.plan N INPUT.f16 OUTDIR");
    const std::string mode = argv[1];
    require(mode == "parity" || mode == "bench", "mode invalide");
    const std::string lane = argv[2];
    require(lane == "serial" || lane == "parallel", "voie invalide");
    const int batch = std::stoi(argv[5]);
    require(batch == 1 || batch == 2 || batch == 3, "N=1,2,3 requis");
    const auto raw = read(argv[6]);
    const std::filesystem::path out = argv[7];
    require(std::filesystem::is_directory(out), "dossier existant requis");
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> rt(nvinfer1::createInferRuntime(logger));
    require(rt != nullptr, "runtime refusé");
    Stream root;
    memory("before");
    Network a(*rt, argv[3], 6, raw); memory("baseline");
    Network b(*rt, argv[4], batch, raw); memory("partition");
    require(a.input.name == b.input.name && a.output.name == b.output.name && a.input.bytes == b.input.bytes * b.groups.size() &&
                a.output.bytes == b.output.bytes * b.groups.size(), "contrat batch différent");
    for (int i = 1; i < 4; ++i) require(a.input.shape[i] == b.input.shape[i] && a.output.shape[i] == b.output.shape[i], "forme par appui différente");
    // Un contexte appartient à une seule capture; la série et le parallèle sont deux processus.
    Graph base(a, root.value, false), trial(b, root.value, lane == "parallel");
    memory("captured");
    base.run(root.value); check(cudaStreamSynchronize(root.value)); const auto ref = a.download();
    trial.run(root.value); check(cudaStreamSynchronize(root.value)); const auto partition = b.download();
    if (mode == "parity") {
      write(out / "baseline.f16", ref); write(out / "partition.f16", partition);
      return 0;
    }
    require(ref == read(out / "baseline.f16") && partition == read(out / "partition.f16"), "sortie différente du passage de parité");
    // Le pilote doit d'abord qualifier ces deux fichiers contre l'oracle indépendant.
    for (int cycle = 0; cycle < 2; ++cycle)
      for (int window = 0; window < 4; ++window) {
        const bool selected = (window == 1 || window == 2) != (cycle == 1);
        timing(selected ? trial : base, root.value, selected ? lane.c_str() : "baseline", cycle, window);
      }
    check(cudaStreamSynchronize(root.value));
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
