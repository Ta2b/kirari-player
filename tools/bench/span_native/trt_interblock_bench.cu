// Banc de frontière RIFE 4.25, B1 -> vraie colle CUDA -> B2 contre le moteur de fusion.
// Les deux graphes voient les mêmes vues de production, la même arène d'activations et le même stream.
// Si un candidat ne peut pas exposer ces formats, ses reformats de frontière sont inclus dans son graphe.
#include <NvInferRuntime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu/cuda/backend/rife_fused_kernels.h"

namespace {
using namespace kirari::gpu::cuda;
using Shape = std::array<int, 4>;
using Half = std::uint16_t;

void require(bool ok, const std::string& why) {
  if (!ok) throw std::runtime_error(why);
}

void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <class T>
std::vector<T> read(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  require(f && f.tellg() > 0, "fichier absent : " + path.string());
  const auto size = static_cast<std::size_t>(f.tellg());
  require(size % sizeof(T) == 0, "taille de fichier incorrecte");
  std::vector<T> data(size / sizeof(T));
  f.seekg(0);
  require(static_cast<bool>(f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size))),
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
  explicit Device(std::size_t bytes) { check(cudaMalloc(&data, std::max<std::size_t>(bytes, 256))); }
  ~Device() { static_cast<void>(cudaFree(data)); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void* at(std::size_t offset = 0) const { return static_cast<std::byte*>(data) + offset; }
};

std::size_t elements(Shape s, int pitch) {
  return static_cast<std::size_t>(s[2]) * s[3] * (pitch > 0 ? pitch : s[1]);
}

std::vector<Half> pack(const std::vector<Half>& planar, Shape s, int pitch) {
  require(planar.size() == elements(s, 0), "forme de l'entrée CPU incorrecte");
  if (pitch == 0) return planar;
  const std::size_t pixels = static_cast<std::size_t>(s[2]) * s[3];
  std::vector<Half> out(pixels * static_cast<std::size_t>(pitch), 0);
  for (std::size_t p = 0; p < pixels; ++p)
    for (int c = 0; c < s[1]; ++c) out[p * pitch + c] = planar[static_cast<std::size_t>(c) * pixels + p];
  return out;
}

void upload(const Device& d, const std::vector<Half>& src) {
  check(cudaMemcpy(d.data, src.data(), src.size() * sizeof(Half), cudaMemcpyHostToDevice));
}

void write_planar(const std::filesystem::path& path, const Device& d, Shape s, int pitch) {
  std::vector<Half> packed(elements(s, pitch));
  check(cudaMemcpy(packed.data(), d.data, packed.size() * sizeof(Half), cudaMemcpyDeviceToHost));
  std::vector<Half> out(elements(s, 0));
  const std::size_t pixels = static_cast<std::size_t>(s[2]) * s[3];
  for (std::size_t p = 0; p < pixels; ++p)
    for (int c = 0; c < s[1]; ++c)
      out[static_cast<std::size_t>(c) * pixels + p] =
          pitch == 0 ? packed[static_cast<std::size_t>(c) * pixels + p] : packed[p * pitch + c];
  std::ofstream f(path, std::ios::binary);
  require(static_cast<bool>(f.write(reinterpret_cast<const char*>(out.data()),
                                    static_cast<std::streamsize>(out.size() * sizeof(Half)))),
          "écriture courte");
}

struct Binding {
  std::string name;
  Shape shape{};
  int pitch = 0;
  bool input = false;
  std::size_t bytes() const { return elements(shape, pitch) * sizeof(Half); }
};

struct Network {
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  std::map<std::string, Binding> bindings;
  std::vector<std::string> inputs, outputs;

  Network(nvinfer1::IRuntime& runtime, const std::filesystem::path& path) {
    const auto bytes = read<char>(path);
    engine.reset(runtime.deserializeCudaEngine(bytes.data(), bytes.size()));
    require(engine != nullptr, "désérialisation refusée : " + path.string());
    context.reset(
        engine->createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
    require(context != nullptr, "contexte refusé");
    for (int i = 0; i < engine->getNbIOTensors(); ++i) {
      const char* name = engine->getIOTensorName(i);
      const auto dims = context->getTensorShape(name);
      const auto stride = context->getTensorStrides(name);
      require(dims.nbDims == 4 && dims.d[0] == 1 && dims.d[1] > 0 && dims.d[2] > 0 && dims.d[3] > 0,
              "forme statique NCHW attendue");
      require(engine->getTensorDataType(name) == nvinfer1::DataType::kHALF && stride.nbDims == 4,
              "FP16 requis");
      Binding b{
          .name = name,
          .shape = {1, static_cast<int>(dims.d[1]), static_cast<int>(dims.d[2]), static_cast<int>(dims.d[3])},
          .input = engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT};
      const auto format = engine->getTensorFormat(name);
      const int c = b.shape[1], h = b.shape[2], w = b.shape[3];
      if (format == nvinfer1::TensorFormat::kLINEAR) {
        require(stride.d[0] == static_cast<std::int64_t>(c) * h * w && stride.d[1] == h * w &&
                    stride.d[2] == w && stride.d[3] == 1,
                "strides CHW non contigus");
      } else if (format == nvinfer1::TensorFormat::kHWC8) {
        b.pitch = (c + 7) / 8 * 8;
        const int vectors = b.pitch / 8;
        require(engine->getTensorVectorizedDim(name) == 1 &&
                    engine->getTensorComponentsPerElement(name) == 8 &&
                    stride.d[0] == static_cast<std::int64_t>(h) * w * vectors && stride.d[1] == 1 &&
                    stride.d[2] == w * vectors && stride.d[3] == vectors,
                "strides HWC8 non contigus");
      } else if (format == nvinfer1::TensorFormat::kHWC) {
        b.pitch = c;
        require(stride.d[0] == static_cast<std::int64_t>(h) * w * c && stride.d[1] == 1 &&
                    stride.d[2] == w * c && stride.d[3] == c,
                "strides HWC non contigus");
      } else {
        throw std::runtime_error("format externe non pris en charge : " + std::string(name));
      }
      std::cerr << path.filename() << ' ' << name << ' ' << engine->getTensorFormatDesc(name)
                << " pitch=" << b.pitch << '\n';
      bindings.emplace(name, b);
      (b.input ? inputs : outputs).emplace_back(name);
    }
  }
  const Binding& at(const std::string& name) const { return bindings.at(name); }
  void bind(const std::string& name, void* address) {
    require(context->setTensorAddress(name.c_str(), address), "liaison refusée : " + name);
  }
  std::size_t arena_bytes() const { return static_cast<std::size_t>(engine->getDeviceMemorySizeV2()); }
  void set_arena(Device& d, std::size_t bytes) {
    context->setDeviceMemoryV2(d.data, static_cast<std::int64_t>(bytes));
  }
  void run(cudaStream_t stream) { require(context->enqueueV3(stream), "enqueueV3 refusé"); }
};

// Un graphe capturé ne doit plus voir son contexte modifié. Chaque voie du
// banc de capture utilise donc ses propres contextes TensorRT du même moteur,
// avec les mêmes adresses et une seule arène utilisée en série. Les streams
// auxiliaires, si le plan en demande, restent non bloquants et propres au contexte.
struct CaptureContext {
  std::vector<std::unique_ptr<Stream>> aux;
  std::vector<cudaStream_t> aux_handles;
  std::unique_ptr<nvinfer1::IExecutionContext> context;

  CaptureContext(const Network& net, const Device& arena, std::size_t arena_size, void* input,
                 void* output) {
    context.reset(net.engine->createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
    require(context != nullptr, "contexte de capture refusé");
    context->setDeviceMemoryV2(arena.data, static_cast<std::int64_t>(arena_size));
    require(context->setTensorAddress(net.inputs[0].c_str(), input) &&
                context->setTensorAddress(net.outputs[0].c_str(), output),
            "liaison de capture refusée");
    for (int i = 0; i < net.engine->getNbAuxStreams(); ++i) {
      aux.push_back(std::make_unique<Stream>());
      aux_handles.push_back(aux.back()->value);
    }
  }

  void run(cudaStream_t stream) {
    if (!aux_handles.empty())
      context->setAuxStreams(aux_handles.data(), static_cast<int>(aux_handles.size()));
    require(context->enqueueV3(stream), "enqueueV3 du contexte de capture refusé");
  }
};

// Reformat de témoin uniquement : si le constructeur refuse le format physique de production, ces copies
// sont comptées sur le même stream, dans le graphe du challenger. Les canaux de padding sont mis à zéro.
__global__ void layout_copy(const Half* src, Half* dst, int channels, int pixels, int from, int to) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int count = pixels * (to > 0 ? to : channels);
  if (i >= count) return;
  const int p = to > 0 ? i / to : i % pixels;
  const int c = to > 0 ? i % to : i / pixels;
  dst[i] = c < channels ? src[from > 0 ? p * from + c : c * pixels + p] : 0;
}

struct Adapter {
  const Binding& binding;
  void* canonical;
  int canonical_pitch;
  std::unique_ptr<Device> converted;
  Adapter(const Binding& b, Shape s, void* ptr, int pitch)
      : binding(b), canonical(ptr), canonical_pitch(pitch) {
    require(b.shape == s, "forme refusée : " + b.name);
    if (b.pitch != pitch) {
      converted = std::make_unique<Device>(b.bytes());
      std::cerr << "reformat inclus : " << b.name << ' ' << pitch << " -> " << b.pitch << '\n';
    }
  }
  void bind(Network& n) const { n.bind(binding.name, converted ? converted->data : canonical); }
  void run(cudaStream_t stream) const {
    if (!converted) return;
    const int pixels = binding.shape[2] * binding.shape[3], channels = binding.shape[1];
    const int from = binding.input ? canonical_pitch : binding.pitch;
    const int to = binding.input ? binding.pitch : canonical_pitch;
    const void* src = binding.input ? canonical : converted->data;
    void* dst = binding.input ? converted->data : canonical;
    const int count = pixels * (to > 0 ? to : channels);
    layout_copy<<<(count + 255) / 256, 256, 0, stream>>>(static_cast<const Half*>(src),
                                                         static_cast<Half*>(dst), channels, pixels, from, to);
    check(cudaGetLastError());
  }
};

struct Graph {
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  template <class F>
  Graph(cudaStream_t stream, F enqueue) {
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
      enqueue();
    } catch (...) {
      static_cast<void>(cudaStreamEndCapture(stream, &graph));
      if (graph) static_cast<void>(cudaGraphDestroy(graph));
      throw;
    }
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
  }
  ~Graph() {
    if (exec) static_cast<void>(cudaGraphExecDestroy(exec));
    if (graph) static_cast<void>(cudaGraphDestroy(graph));
  }
  void run(cudaStream_t stream) const { check(cudaGraphLaunch(exec, stream)); }
};

void timings(const Graph& g, cudaStream_t stream, int pass, bool fused, int count) {
  for (int i = 0; i < 200; ++i) g.run(stream);
  check(cudaStreamSynchronize(stream));
  std::vector<cudaEvent_t> begin(count), end(count);
  for (int i = 0; i < count; ++i) {
    check(cudaEventCreate(&begin[i]));
    check(cudaEventCreate(&end[i]));
    check(cudaEventRecord(begin[i], stream));
    g.run(stream);
    check(cudaEventRecord(end[i], stream));
  }
  check(cudaStreamSynchronize(stream));
  for (int i = 0; i < count; ++i) {
    float ms = 0;
    check(cudaEventElapsedTime(&ms, begin[i], end[i]));
    std::cout << pass << ',' << (fused ? "fused" : "native_glue") << ',' << i << ',' << ms << '\n';
    check(cudaEventDestroy(begin[i]));
    check(cudaEventDestroy(end[i]));
  }
}

// Même séquence B1/colle/B2, seuls les points de capture changent. La capture
// composite doit être jugée contre les graphes locaux et contre l'enfilage direct,
// sans changer les pointeurs, la zone d'activations ou le calcul.
template <class Run>
void capture_timings(const Run& run, cudaStream_t stream, const char* comparison, int pass,
                     const char* path, int count, bool paced = false) {
  for (int i = 0; i < 200; ++i) run();
  check(cudaStreamSynchronize(stream));
  std::vector<cudaEvent_t> begin(count), end(count);
  std::vector<double> host(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    check(cudaEventCreate(&begin[i]));
    check(cudaEventCreate(&end[i]));
  }
  for (int i = 0; i < count; ++i) {
    // Le service hôte en file vide est distinct de la saturation. L'attente
    // de la séquence précédente doit rester hors de l'intervalle mesuré.
    if (paced) check(cudaStreamSynchronize(stream));
    check(cudaEventRecord(begin[i], stream));
    const auto start = std::chrono::steady_clock::now();
    run();
    const auto finish = std::chrono::steady_clock::now();
    host[static_cast<std::size_t>(i)] = std::chrono::duration<double, std::nano>(finish - start).count();
    check(cudaEventRecord(end[i], stream));
  }
  check(cudaStreamSynchronize(stream));
  for (int i = 0; i < count; ++i) {
    float ms = 0;
    check(cudaEventElapsedTime(&ms, begin[i], end[i]));
    std::cout << comparison << ',' << pass << ',' << path << ',' << i << ','
              << host[static_cast<std::size_t>(i)] << ',' << ms << '\n';
    check(cudaEventDestroy(begin[i]));
    check(cudaEventDestroy(end[i]));
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 8,
            "usage : B1.plan B2.plan fusion.plan dossier-entrees 0.25|0.75 verify-dir|timing|capture-verify=DIR|capture-timing|capture-paced iterations");
    Stream stream;
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    require(runtime != nullptr, "runtime absent");
    Network b1(*runtime, argv[1]), b2(*runtime, argv[2]), fused(*runtime, argv[3]);
    const bool plugin_layout = fused.inputs.size() == 5 && fused.bindings.contains("source");
    require(b1.inputs.size() == 1 && b1.outputs.size() == 1 && b2.inputs.size() == 1 &&
                b2.outputs.size() == 1 && (fused.inputs.size() == 7 || plugin_layout) &&
                fused.outputs.size() == 2,
            "nombre d'E/S inattendu");
    const auto& x1 = b1.at(b1.inputs[0]);
    const auto& y1 = b1.at(b1.outputs[0]);
    const auto& x2 = b2.at(b2.inputs[0]);
    const auto& y2 = b2.at(b2.outputs[0]);
    const int h = x1.shape[2] * 8, w = x1.shape[3] * 8;
    require(x1.shape == Shape{1, 28, h / 8, w / 8} && y1.shape == Shape{1, 52, h / 16, w / 16} &&
                x2.shape == Shape{1, 28, h / 4, w / 4} && y2.shape == Shape{1, 52, h / 8, w / 8} &&
                x1.pitch == 32 && x2.pitch == 32 && y1.pitch == 56 && y2.pitch == 56,
            "témoin HWC8 de production exigé");
    const Shape rgb_shape{1, 3, h, w}, enc_shape{1, 4, h, w}, scalar{1, 1, 1, 1};
    const std::filesystem::path root = argv[4], frame = root / (std::string("t") + argv[5]);
    const std::size_t plane = static_cast<std::size_t>(h) * w;
    const auto bytes = [](Shape s, int p) { return elements(s, p) * sizeof(Half); };
    Device input(11 * plane * sizeof(Half)), enca(bytes(enc_shape, 4)), encb(bytes(enc_shape, 4)),
        prev(bytes(y1.shape, 56)), in1(x1.bytes()), mid(x2.bytes()), base_y1(y1.bytes()), base_y2(y2.bytes()),
        fused_y1(y1.bytes()), fused_y2(y2.bytes());
    std::vector<Half> image(11 * plane, 0);
    const auto rgb_a = read<Half>(root / "rgb_a.f16"), rgb_b = read<Half>(root / "rgb_b.f16");
    const auto time = read<Half>(frame / "time.f16");
    require(rgb_a.size() == 3 * plane && rgb_b.size() == 3 * plane && time.size() == 1, "source invalide");
    std::copy(rgb_a.begin(), rgb_a.end(), image.begin());
    std::copy(rgb_b.begin(), rgb_b.end(), image.begin() + static_cast<std::ptrdiff_t>(3 * plane));
    image[6 * plane] = time[0];  // convention du moteur de production, un seul half lu
    upload(input, image);
    upload(enca, pack(read<Half>(root / "enc_a.f16"), enc_shape, 4));
    upload(encb, pack(read<Half>(root / "enc_b.f16"), enc_shape, 4));
    upload(prev, pack(read<Half>(frame / "prev_y0.f16"), y1.shape, 56));
    upload(in1, pack(read<Half>(frame / "block1_Resize_output_0.f16"), x1.shape, 32));
    b1.bind(x1.name, in1.data);
    b1.bind(y1.name, base_y1.data);
    b2.bind(x2.name, mid.data);
    b2.bind(y2.name, base_y2.data);
    std::vector<Adapter> adapters;
    adapters.reserve(9);
    adapters.emplace_back(fused.at(x1.name), x1.shape, in1.data, 32);
    adapters.emplace_back(fused.at("prev_y0"), y1.shape, prev.data, 56);
    if (plugin_layout) {
      // La vraie colle lit une adresse de source unique (A/B/scalaire en plan 6). Les encodages
      // HWC4 physiques sont ici des formes NHWC logiques et LINEAR ; pas de conversion nécessaire.
      require(fused.at("source").pitch == 0 && fused.at("enc_a").pitch == 0 && fused.at("enc_b").pitch == 0,
              "format plugin différent de la vraie colle");
      adapters.emplace_back(fused.at("source"), Shape{1, 7, h, w}, input.data, 0);
      adapters.emplace_back(fused.at("enc_a"), Shape{1, h, w, 4}, enca.data, 0);
      adapters.emplace_back(fused.at("enc_b"), Shape{1, h, w, 4}, encb.data, 0);
    } else {
      adapters.emplace_back(fused.at("rgb_a"), rgb_shape, input.data, 0);
      adapters.emplace_back(fused.at("rgb_b"), rgb_shape, input.at(3 * plane * sizeof(Half)), 0);
      adapters.emplace_back(fused.at("enc_a"), enc_shape, enca.data, 4);
      adapters.emplace_back(fused.at("enc_b"), enc_shape, encb.data, 4);
      adapters.emplace_back(fused.at("time"), scalar, input.at(6 * plane * sizeof(Half)), 0);
    }
    adapters.emplace_back(fused.at(y1.name), y1.shape, fused_y1.data, 56);
    adapters.emplace_back(fused.at(y2.name), y2.shape, fused_y2.data, 56);
    for (const auto& a : adapters) a.bind(fused);
    const std::size_t arena_size = std::max({b1.arena_bytes(), b2.arena_bytes(), fused.arena_bytes()});
    Device arena(arena_size);
    std::cerr << "arena_bytes B1=" << b1.arena_bytes() << " B2=" << b2.arena_bytes()
              << " fusion=" << fused.arena_bytes() << '\n';
    b1.set_arena(arena, arena_size);
    b2.set_arena(arena, arena_size);
    fused.set_arena(arena, arena_size);
    FusedGlueParams g{.height = h,
                      .width = w,
                      .reduce = 4,
                      .out_height = h / 4,
                      .out_width = w / 4,
                      .flows = 2,
                      .input = input.data,
                      .encode = enca.data,
                      .encode_b = encb.data,
                      .x = mid.data,
                      .x_pitch = 32,
                      .encode_hwc4 = true};
    g.source[0] = {.y = prev.data, .height = h / 16, .width = w / 16, .scale = 8, .pitch = 56};
    g.source[1] = {.y = base_y1.data, .height = h / 16, .width = w / 16, .scale = 8, .pitch = 56};
    const auto baseline = [&] {
      b1.run(stream.value);
      check(launch_fused_glue(g, stream.value));
      b2.run(stream.value);
    };
    const auto candidate = [&] {
      for (const auto& a : adapters)
        if (a.binding.input) a.run(stream.value);
      fused.run(stream.value);
      for (const auto& a : adapters)
        if (!a.binding.input) a.run(stream.value);
    };
    baseline();
    check(cudaStreamSynchronize(stream.value));
    const std::string mode = argv[6];
    if (mode.starts_with("capture-verify=") || mode == "capture-timing" || mode == "capture-paced") {
      CaptureContext direct_b1(b1, arena, arena_size, in1.data, base_y1.data),
          direct_b2(b2, arena, arena_size, mid.data, base_y2.data),
          local_b1(b1, arena, arena_size, in1.data, base_y1.data),
          local_b2(b2, arena, arena_size, mid.data, base_y2.data),
          composite_b1(b1, arena, arena_size, in1.data, base_y1.data),
          composite_b2(b2, arena, arena_size, mid.data, base_y2.data);
      const auto chain = [&](CaptureContext& first, CaptureContext& last) {
        first.run(stream.value);
        check(launch_fused_glue(g, stream.value));
        last.run(stream.value);
      };
      const auto direct = [&] { chain(direct_b1, direct_b2); };
      const auto local_enqueue = [&] { chain(local_b1, local_b2); };
      const auto composite_enqueue = [&] { chain(composite_b1, composite_b2); };
      // Un premier enqueue non capturé pour chaque contexte initialise l'état TRT.
      direct();
      local_enqueue();
      composite_enqueue();
      check(cudaStreamSynchronize(stream.value));
      // Les trois captures locales conservent la même arène et sont lancées
      // strictement l'une après l'autre sur le stream de production.
      Graph first(stream.value, [&] { local_b1.run(stream.value); });
      Graph glue(stream.value, [&] { check(launch_fused_glue(g, stream.value)); });
      Graph last(stream.value, [&] { local_b2.run(stream.value); });
      Graph composite(stream.value, composite_enqueue);
      const auto local = [&] {
        first.run(stream.value);
        glue.run(stream.value);
        last.run(stream.value);
      };
      const auto all = [&] { composite.run(stream.value); };
      if (mode.starts_with("capture-verify=")) {
        const auto out = std::filesystem::path(mode.substr(std::string("capture-verify=").size()));
        require(!std::filesystem::exists(out), "dossier de vérification déjà présent");
        std::filesystem::create_directories(out);
        const auto save = [&](const auto& run, const std::string& label, int poison) {
          check(cudaMemsetAsync(base_y1.data, poison, y1.bytes(), stream.value));
          check(cudaMemsetAsync(mid.data, poison, x2.bytes(), stream.value));
          check(cudaMemsetAsync(base_y2.data, poison, y2.bytes(), stream.value));
          run();
          check(cudaStreamSynchronize(stream.value));
          write_planar(out / (label + "-y1.f16"), base_y1, y1.shape, 56);
          write_planar(out / (label + "-x2.f16"), mid, x2.shape, 32);
          write_planar(out / (label + "-y2.f16"), base_y2, y2.shape, 56);
        };
        save(direct, "direct", 0xA5);
        save(local, "local", 0x5A);
        save(all, "composite", 0x00);
        return 0;
      }
      const int count = std::stoi(argv[7]);
      require(count > 0 && count <= 10000, "itérations invalides");
      const bool paced = mode == "capture-paced";
      const std::array<bool, 8> order{false, true, true, false, false, true, true, false};
      std::cout << "comparison,pass,path,iteration,host_ns,gpu_ms\n";
      for (std::size_t i = 0; i < order.size(); ++i) {
        if (order[i])
          capture_timings(local, stream.value, "direct-local", static_cast<int>(i + 1), "local", count, paced);
        else
          capture_timings(direct, stream.value, "direct-local", static_cast<int>(i + 1), "direct", count, paced);
      }
      for (std::size_t i = 0; i < order.size(); ++i) {
        if (order[i])
          capture_timings(all, stream.value, "local-composite", static_cast<int>(i + 1), "composite", count, paced);
        else
          capture_timings(local, stream.value, "local-composite", static_cast<int>(i + 1), "local", count, paced);
      }
      return 0;
    }
    candidate();
    check(cudaStreamSynchronize(stream.value));
    Graph a(stream.value, baseline), b(stream.value, candidate);
    if (mode != "timing") {
      const std::filesystem::path out = mode;
      std::filesystem::create_directories(out);
      a.run(stream.value);
      check(cudaStreamSynchronize(stream.value));
      write_planar(out / "baseline-y1.f16", base_y1, y1.shape, 56);
      write_planar(out / "baseline-x2.f16", mid, x2.shape, 32);
      write_planar(out / "baseline-y2.f16", base_y2, y2.shape, 56);
      b.run(stream.value);
      check(cudaStreamSynchronize(stream.value));
      write_planar(out / "fused-y1.f16", fused_y1, y1.shape, 56);
      write_planar(out / "fused-y2.f16", fused_y2, y2.shape, 56);
      return 0;
    }
    const int count = std::stoi(argv[7]);
    require(count > 0 && count <= 10000, "itérations invalides");
    std::cout << "pass,path,iteration,ms\n";
    for (int i = 0; i < 8; ++i) {
      const bool f = i % 4 == 1 || i % 4 == 2;
      timings(f ? b : a, stream.value, i, f, count);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
