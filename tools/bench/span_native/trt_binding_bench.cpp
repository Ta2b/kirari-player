// Banc isolé des liaisons TensorRT : même moteur, contexte, stream et calcul.
// Aucun changement produit. Les pointeurs sont soit fixes, soit alternés.
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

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
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
};

struct Device {
  void* data = nullptr;
  explicit Device(std::size_t bytes) { check(cudaMalloc(&data, bytes)); }
  ~Device() { static_cast<void>(cudaFree(data)); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void* at(std::size_t offset = 0) const { return static_cast<std::byte*>(data) + offset; }
};

struct Event {
  cudaEvent_t value{};
  Event() { check(cudaEventCreate(&value)); }
  ~Event() { static_cast<void>(cudaEventDestroy(value)); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
};

struct Binding {
  const char* name = nullptr;
  std::int64_t channels = 0;
  std::int64_t height = 0;
  std::int64_t width = 0;
  std::int64_t pitch = 0;
  std::size_t bytes = 0;
};

struct Network {
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::vector<std::unique_ptr<Stream>> aux;
  std::vector<cudaStream_t> aux_handles;
  // Le contexte est détruit avant ses streams auxiliaires et son moteur.
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  Binding input, output;
  void* last_in = nullptr;
  void* last_out = nullptr;

  Network(nvinfer1::IRuntime& runtime, const std::string& path) {
    const auto bytes = read(path);
    engine.reset(runtime.deserializeCudaEngine(bytes.data(), bytes.size()));
    require(engine != nullptr, "désérialisation refusée");
    context.reset(engine->createExecutionContext());
    require(context != nullptr && engine->getNbIOTensors() == 2, "contexte ou E/S inattendus");
    for (int i = 0; i < 2; ++i) {
      const char* name = engine->getIOTensorName(i);
      const auto shape = context->getTensorShape(name);
      require(shape.nbDims == 4 && shape.d[0] == 1 && shape.d[1] > 0 && shape.d[2] > 0 && shape.d[3] > 0,
              "forme statique NCHW inattendue");
      require(engine->getTensorDataType(name) == nvinfer1::DataType::kHALF &&
                  engine->getTensorFormat(name) == nvinfer1::TensorFormat::kHWC8 &&
                  engine->getTensorVectorizedDim(name) == 1 && engine->getTensorComponentsPerElement(name) == 8,
              "format HWC8 FP16 requis");
      const auto stride = context->getTensorStrides(name);
      const auto vectors = (shape.d[1] + 7) / 8;
      require(stride.nbDims == 4 && stride.d[0] == shape.d[2] * shape.d[3] * vectors && stride.d[1] == 1 &&
                  stride.d[2] == shape.d[3] * vectors && stride.d[3] == vectors,
              "strides HWC8 non contigus");
      Binding& bound = engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT ? input : output;
      require(bound.name == nullptr, "E/S ambiguës");
      bound = {name, shape.d[1], shape.d[2], shape.d[3], vectors * 8,
               static_cast<std::size_t>(shape.d[2] * shape.d[3] * vectors * 8 * 2)};
    }
    require(input.name != nullptr && output.name != nullptr, "une entrée et une sortie requises");
    // Chaque adresse liée (y compris celle du deuxième slot) doit respecter
    // l'alignement minimal de setTensorAddress documenté par TensorRT 11.5.
    require(input.bytes % 256 == 0 && output.bytes % 256 == 0, "slots HWC8 non alignés à 256 octets");
    for (int i = 0; i < engine->getNbAuxStreams(); ++i) {
      aux.push_back(std::make_unique<Stream>());
      aux_handles.push_back(aux.back()->value);
    }
  }

  void bind(void* in, void* out, bool cached) {
    if (!cached || last_in != in) {
      require(context->setTensorAddress(input.name, in), "entrée refusée");
      last_in = in;
    }
    if (!cached || last_out != out) {
      require(context->setTensorAddress(output.name, out), "sortie refusée");
      last_out = out;
    }
  }

  void enqueue(cudaStream_t stream) {
    if (!aux_handles.empty())
      context->setAuxStreams(aux_handles.data(), static_cast<int>(aux_handles.size()));
    require(context->enqueueV3(stream), "enqueueV3 refusé");
  }

  void run(void* in, void* out, cudaStream_t stream, bool cached) {
    bind(in, out, cached);
    enqueue(stream);
  }
};

std::vector<char> download(const Device& source, std::size_t bytes, cudaStream_t stream,
                           std::size_t offset = 0) {
  std::vector<char> host(bytes);
  check(cudaMemcpyAsync(host.data(), source.at(offset), bytes, cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  return host;
}

bool logical_equal(const std::vector<char>& a, const std::vector<char>& b, const Binding& format,
                   std::size_t first_a, std::size_t first_b) {
  const auto pixels = static_cast<std::size_t>(format.height * format.width);
  const auto pitch_bytes = static_cast<std::size_t>(format.pitch * 2);
  const auto logical_bytes = static_cast<std::size_t>(format.channels * 2);
  for (std::size_t i = 0; i < pixels; ++i) {
    for (std::size_t j = 0; j < logical_bytes; ++j) {
      if (a[first_a + i * pitch_bytes + j] != b[first_b + i * pitch_bytes + j]) return false;
    }
  }
  return true;
}

void write(const std::string& path, const std::vector<char>& data) {
  std::ofstream out(path, std::ios::binary);
  require(static_cast<bool>(out.write(data.data(), static_cast<std::streamsize>(data.size()))),
          "écriture courte");
}

// Deux entrées différentes et deux sorties. Empoisonner la destination avant
// chaque enfilage évite qu'une ancienne sortie A laisse passer un retour A
// qui n'aurait pas été effectivement réassocié. Vérifier aussi les réutilisations
// consécutives des deux slots, avec des poisons différents.
void verify(Network& net, const Device& in, Device& out, cudaStream_t stream, const std::string& directory) {
  constexpr std::array<int, 6> slots{0, 1, 0, 0, 1, 1};
  const auto run = [&](bool cached) {
    check(cudaMemsetAsync(out.data, 0, 2 * net.output.bytes, stream));
    std::array<std::vector<char>, 6> outputs;
    for (std::size_t step = 0; step < slots.size(); ++step) {
      const auto i = static_cast<std::size_t>(slots[step]);
      const int fill = step % 2 == 0 ? 0xA5 : 0x5A;
      check(cudaMemsetAsync(out.at(i * net.output.bytes), fill, net.output.bytes, stream));
      net.run(in.at(i * net.input.bytes), out.at(i * net.output.bytes), stream, cached);
      outputs[step] = download(out, net.output.bytes, stream, i * net.output.bytes);
    }
    return outputs;
  };
  // Le premier appel en cache exerce aussi l'initialisation à froid.
  const auto cached = run(true);
  const auto always = run(false);
  require(!logical_equal(always[0], always[1], net.output, 0, 0),
          "entrées impropres au contrôle : sorties A et B identiques");
  for (std::size_t step = 0; step < slots.size(); ++step) {
    require(logical_equal(always[step], cached[step], net.output, 0, 0), "parité logique perdue");
    require(logical_equal(always[static_cast<std::size_t>(slots[step])], always[step], net.output, 0, 0),
            "retour au slot non reproductible");
  }
  // Conserver le format historique des deux sorties finales, sans multiplier
  // les écritures disque du banc. Toutes les étapes ont été vérifiées ci-dessus.
  const auto save = [&](const auto& outputs, const std::string& name) {
    auto pair = outputs[3];
    pair.insert(pair.end(), outputs.back().begin(), outputs.back().end());
    write(directory + "/" + name + ".raw", pair);
  };
  save(always, "always");
  save(cached, "cached");
  std::cerr << "Parité FP16 logique A/B/A/A/B/B : bit-identique à chaque étape (padding non comparé)\n";
}

double ns(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::nano>(end - begin).count();
}

void host_timing(Network& net, const Device& in, Device& out, cudaStream_t stream, bool alternating,
                 bool cached, int pass, int count) {
  const auto slot = [&](int i) { return alternating ? static_cast<std::size_t>(i % 2) : 0U; };
  for (int i = 0; i < 200; ++i) {
    const auto s = slot(i);
    net.run(in.at(s * net.input.bytes), out.at(s * net.output.bytes), stream, cached);
  }
  check(cudaStreamSynchronize(stream));
  std::vector<std::array<double, 2>> times(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    const auto s = slot(i);
    const auto a = Clock::now();
    net.bind(in.at(s * net.input.bytes), out.at(s * net.output.bytes), cached);
    const auto b = Clock::now();
    net.enqueue(stream);
    const auto c = Clock::now();
    times[static_cast<std::size_t>(i)] = {ns(a, b), ns(b, c)};
  }
  check(cudaStreamSynchronize(stream));
  for (int i = 0; i < count; ++i) {
    const auto& t = times[static_cast<std::size_t>(i)];
    std::cout << (alternating ? "alternate" : "fixed") << ',' << pass << ','
              << (cached ? "cached" : "always") << ',' << i << ',' << t[0] << ',' << t[1] << ",\n";
  }
}

// Une deuxième série indépendante mesure le GPU, sans les horloges hôte
// autour des bindings. Les deux voies portent les mêmes événements.
void gpu_timing(Network& net, const Device& in, Device& out, cudaStream_t stream, bool alternating,
                bool cached, int pass, int count) {
  std::vector<Event> first(static_cast<std::size_t>(count)), last(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    const auto s = alternating ? static_cast<std::size_t>(i % 2) : 0U;
    net.bind(in.at(s * net.input.bytes), out.at(s * net.output.bytes), cached);
    check(cudaEventRecord(first[static_cast<std::size_t>(i)].value, stream));
    net.enqueue(stream);
    check(cudaEventRecord(last[static_cast<std::size_t>(i)].value, stream));
  }
  check(cudaStreamSynchronize(stream));
  for (int i = 0; i < count; ++i) {
    float ms = 0;
    check(cudaEventElapsedTime(&ms, first[static_cast<std::size_t>(i)].value,
                               last[static_cast<std::size_t>(i)].value));
    std::cout << (alternating ? "alternate" : "fixed") << ',' << pass << ','
              << (cached ? "cached" : "always") << ',' << i << ",,," << ms << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 5, "usage : plan pair.hwc8.f16 dossier-verification|timing iterations");
    const int count = std::stoi(argv[4]);
    require(count > 0 && count <= 10000, "itérations invalides");
    Logger logger;
    Stream stream;
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    require(runtime != nullptr, "runtime absent");
    Network net(*runtime, argv[1]);
    const auto host = read(argv[2]);
    require(host.size() == 2 * net.input.bytes, "deux entrées HWC8 contiguës attendues");
    Device in(host.size()), out(2 * net.output.bytes);
    check(cudaMemcpyAsync(in.data, host.data(), host.size(), cudaMemcpyHostToDevice, stream.value));
    if (std::string(argv[3]) != "timing") {
      verify(net, in, out, stream.value, argv[3]);
    } else {
      std::cout << "pattern,pass,path,iteration,bind_ns,enqueue_ns,gpu_ms\n";
      const std::array<bool, 8> order{false, true, true, false, false, true, true, false};
      for (bool alternating : {false, true}) {
        for (std::size_t i = 0; i < order.size(); ++i) {
          host_timing(net, in, out, stream.value, alternating, order[i], static_cast<int>(i + 1), count);
          gpu_timing(net, in, out, stream.value, alternating, order[i], static_cast<int>(i + 1), count);
        }
      }
    }
    check(cudaStreamSynchronize(stream.value));
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
