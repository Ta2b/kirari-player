// Banc de correction : même plan et mêmes buffers, contextes immuables contre reproduction
// EXPÉRIMENTALE non couverte par TensorRT. Chronos dans le mode conforme cost seulement.
#include <NvInferRuntime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(bool ok, const std::string& why) {
  if (!ok) throw std::runtime_error(why);
}

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

std::vector<char> read(const char* path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  require(in && in.tellg() > 0, "fichier absent ou vide");
  std::vector<char> data(static_cast<std::size_t>(in.tellg()));
  in.seekg(0);
  require(static_cast<bool>(in.read(data.data(), static_cast<std::streamsize>(data.size()))),
          "lecture courte");
  return data;
}

struct Logger final : nvinfer1::ILogger {
  void log(Severity level, const char* message) noexcept override {
    if (level <= Severity::kWARNING) std::cerr << message << '\n';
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
  std::size_t size = 0;
  explicit Device(std::size_t bytes) : size(bytes) {
    if (bytes != 0) check(cudaMalloc(&data, bytes));
  }
  ~Device() {
    if (data != nullptr) static_cast<void>(cudaFree(data));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void* at(std::size_t offset = 0) const { return static_cast<std::byte*>(data) + offset; }
};

struct Graph {
  cudaGraphExec_t exec = nullptr;
  Graph() = default;
  ~Graph() {
    if (exec != nullptr) static_cast<void>(cudaGraphExecDestroy(exec));
  }
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  Graph(Graph&& other) noexcept : exec(std::exchange(other.exec, nullptr)) {}
  Graph& operator=(Graph&&) = delete;
  void launch(cudaStream_t stream) const { check(cudaGraphLaunch(exec, stream)); }
};

template <class Run>
Graph capture(cudaStream_t stream, Run&& run) {
  cudaGraph_t graph = nullptr;
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  try {
    run();
  } catch (...) {
    static_cast<void>(cudaStreamEndCapture(stream, &graph));
    if (graph != nullptr) static_cast<void>(cudaGraphDestroy(graph));
    throw;
  }
  const cudaError_t end = cudaStreamEndCapture(stream, &graph);
  if (end != cudaSuccess) {
    if (graph != nullptr) static_cast<void>(cudaGraphDestroy(graph));
    check(end);
  }
  require(graph != nullptr, "graphe vide");
  Graph result;
  const cudaError_t status = cudaGraphInstantiate(&result.exec, graph, 0);
  check(cudaGraphDestroy(graph));
  check(status);
  return result;
}

struct Port {
  std::string name;
  std::size_t bytes = 0;
  std::size_t rows = 0;     // pixels en HWC8, un seul segment en plans
  std::size_t stride = 0;   // octets entre deux segments
  std::size_t logical = 0;  // octets significatifs dans chaque segment
};

Port port(const nvinfer1::ICudaEngine& engine, const nvinfer1::IExecutionContext& ctx, const char* name) {
  const auto dims = ctx.getTensorShape(name);
  const auto stride = ctx.getTensorStrides(name);
  require(dims.nbDims == 4 && dims.d[0] == 1 && dims.d[1] > 0 && dims.d[2] > 0 && dims.d[3] > 0 &&
              stride.nbDims == 4 && engine.getTensorDataType(name) == nvinfer1::DataType::kHALF &&
              engine.getTensorLocation(name) == nvinfer1::TensorLocation::kDEVICE,
          "E/S FP16 statiques B=1 GPU requises");
  const auto c = dims.d[1];
  const auto h = dims.d[2];
  const auto w = dims.d[3];
  const auto pixels = static_cast<std::size_t>(h * w);
  Port p{.name = name};
  if (engine.getTensorFormat(name) == nvinfer1::TensorFormat::kHWC8) {
    const auto vc = (c + 7) / 8;
    require(engine.getTensorComponentsPerElement(name) == 8 && engine.getTensorVectorizedDim(name) == 1 &&
                stride.d[0] == h * w * vc && stride.d[1] == 1 && stride.d[2] == w * vc && stride.d[3] == vc,
            "strides HWC8 inattendus");
    p.rows = pixels;
    p.stride = static_cast<std::size_t>(vc * 8 * 2);
    p.logical = static_cast<std::size_t>(c * 2);
  } else {
    require(engine.getTensorFormat(name) == nvinfer1::TensorFormat::kLINEAR && stride.d[0] == c * h * w &&
                stride.d[1] == h * w && stride.d[2] == w && stride.d[3] == 1,
            "format ou strides plans inattendus");
    p.rows = 1;
    p.logical = p.stride = static_cast<std::size_t>(c) * pixels * 2U;
  }
  p.bytes = p.rows * p.stride;
  require(p.bytes % 256 == 0, "une adresse de slot ne serait pas alignée à 256 octets");
  return p;
}

struct Context {
  cudaStream_t main;
  std::vector<std::unique_ptr<Stream>> aux;
  std::vector<cudaStream_t> handles;
  std::unique_ptr<nvinfer1::IExecutionContext> ctx;
  Context(nvinfer1::ICudaEngine& engine, const Device& arena, cudaStream_t stream) : main(stream) {
    ctx.reset(engine.createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
    require(ctx != nullptr, "création de contexte refusée");
    ctx->setDeviceMemoryV2(arena.data, static_cast<std::int64_t>(arena.size));
    for (int i = 0; i < engine.getNbAuxStreams(); ++i) {
      aux.push_back(std::make_unique<Stream>());
      handles.push_back(aux.back()->value);
    }
  }
  ~Context() {
    static_cast<void>(cudaStreamSynchronize(main));
    ctx.reset();  // avant ses éventuels streams auxiliaires
  }
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  void bind(const Port& in, const Port& out, const Device& dev_in, const Device& dev_out, std::size_t slot) {
    require(ctx->setTensorAddress(in.name.c_str(), dev_in.at(slot * in.bytes)) &&
                ctx->setTensorAddress(out.name.c_str(), dev_out.at(slot * out.bytes)),
            "binding refusée");
  }
  void prepare_aux() {
    if (!handles.empty()) ctx->setAuxStreams(handles.data(), static_cast<int>(handles.size()));
  }
  void enqueue() {
    prepare_aux();
    require(ctx->enqueueV3(main), "enqueueV3 refusé");
  }
};

bool logical_equal(const char* a, const char* b, const Port& p) {
  for (std::size_t i = 0; i < p.rows; ++i)
    if (std::memcmp(a + i * p.stride, b + i * p.stride, p.logical) != 0) return false;
  return true;
}

bool finite(const std::vector<char>& data, const Port& p) {
  for (std::size_t i = 0; i < p.rows; ++i) {
    for (std::size_t j = 0; j < p.logical; j += 2) {
      std::uint16_t value = 0;
      std::memcpy(&value, data.data() + i * p.stride + j, sizeof(value));
      if ((value & 0x7c00U) == 0x7c00U) return false;
    }
  }
  return true;
}

using Clock = std::chrono::steady_clock;

double micros(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

int integer(const char* arg, int lo, int hi) {
  std::size_t consumed = 0;
  const int n = std::stoi(arg, &consumed);
  require(consumed == std::strlen(arg) && n >= lo && n <= hi, "argument numérique hors limite");
  return n;
}

struct Limit final : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct MemoryBudget {
  std::size_t reserve;
  std::size_t limit;
  std::size_t base = 0;

  std::size_t free() const {
    std::size_t available = 0, total = 0;
    check(cudaMemGetInfo(&available, &total));
    return available;
  }

  void before_allocation(std::size_t known_bytes = 0) const {
    const auto available = free();
    if (available < reserve || known_bytes > available - reserve)
      throw Limit("VRAM insuffisante avant allocation");
    if (base > available && base - available >= limit)
      throw Limit("budget additionnel déjà atteint avant allocation");
  }

  void sample(const char* phase, std::size_t index = 0, double host_us = 0, bool baseline = false,
              bool enforce = true) {
    std::size_t available = 0, total = 0;
    check(cudaMemGetInfo(&available, &total));
    if (baseline) base = available;
    const auto delta = base == 0 ? 0 : static_cast<std::int64_t>(base) - static_cast<std::int64_t>(available);
    std::cout << "mem\t" << phase << '\t' << index << '\t' << host_us << '\t' << available << '\t' << total
              << '\t' << delta << '\t' << (base != 0) << std::endl;
    if (enforce && (available < reserve || (base > available && base - available > limit)))
      throw Limit(std::string("borne VRAM observée : ") + phase);
  }
};

struct Drain {
  cudaStream_t stream;
  ~Drain() { static_cast<void>(cudaStreamSynchronize(stream)); }
};

void distribution(const char* phase, std::vector<double>& samples) {
  require(!samples.empty(), "aucun échantillon");
  std::sort(samples.begin(), samples.end());
  const auto quantile = [&](std::size_t percentile) {
    return samples[(samples.size() * percentile + 99) / 100 - 1];
  };
  std::cout << "time\t" << phase << '\t' << samples.size() << '\t' << quantile(50) << '\t' << quantile(95)
            << '\t' << quantile(99) << '\t' << samples.back() << '\n';
}

int cost(nvinfer1::ICudaEngine& engine, const Device& arena, Context& direct, const Port& in, const Port& out,
         const std::vector<char>& host, std::size_t count, int rounds, MemoryBudget& budget) {
  const cudaStream_t stream = direct.main;
  const auto slots = count + 1;  // un slot réservé au contexte direct, inclus dans la référence VRAM
  require(out.bytes <= std::numeric_limits<std::size_t>::max() / slots &&
              in.bytes <= std::numeric_limits<std::size_t>::max() / slots - out.bytes,
          "E/S trop grandes");
  const auto io_bytes = slots * (in.bytes + out.bytes);
  budget.before_allocation(io_bytes);
  Device input(slots * in.bytes), output(slots * out.bytes);
  std::array<std::vector<char>, 2> expected;
  std::vector<char> observed(output.size);
  // Sur refus aussi, attendre les travaux et copies avant de détruire graphes, contextes et tampons.
  std::vector<std::unique_ptr<Context>> contexts;
  std::vector<Graph> graphs;
  contexts.reserve(count);
  graphs.reserve(count);
  const Drain drain{stream};
  budget.sample("allocated_io");
  const auto upload = [&](bool swap) {
    for (std::size_t s = 0; s < slots; ++s) {
      const auto src = (s % 2) ^ static_cast<std::size_t>(swap);
      check(cudaMemcpyAsync(input.at(s * in.bytes), host.data() + src * in.bytes, in.bytes,
                            cudaMemcpyHostToDevice, stream));
    }
  };
  // Toucher toutes les E/S avant la référence : pas de résidence différée imputée aux contextes.
  upload(false);
  check(cudaMemsetAsync(output.data, 0xa5, output.size, stream));
  check(cudaStreamSynchronize(stream));
  budget.before_allocation();
  direct.bind(in, out, input, output, count);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    check(cudaMemcpyAsync(input.at(count * in.bytes), host.data() + i * in.bytes, in.bytes,
                          cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(output.at(count * out.bytes), 0x5a, out.bytes, stream));
    direct.enqueue();
    expected[i].resize(out.bytes);
    check(cudaMemcpyAsync(expected[i].data(), output.at(count * out.bytes), out.bytes, cudaMemcpyDeviceToHost,
                          stream));
    check(cudaStreamSynchronize(stream));
    require(finite(expected[i], out), "sortie directe non finie");
  }
  require(!logical_equal(expected[0].data(), expected[1].data(), out), "A et B non discriminantes");
  std::cout << "meta\tcontextes=" << count << "\ttours=" << rounds << "\tarène=" << arena.size
            << "\tio=" << io_bytes << "\tentrée_slot=" << in.bytes << "\tsortie_slot=" << out.bytes
            << "\taux=" << engine.getNbAuxStreams() << "\tréserve=" << budget.reserve
            << "\tbudget=" << budget.limit << '\n';
  budget.sample("base_direct_chaud", 0, 0, true);

  for (std::size_t s = 0; s < count; ++s) {
    budget.before_allocation();
    auto start = Clock::now();
    contexts.push_back(std::make_unique<Context>(engine, arena, stream));
    budget.sample("create", s + 1, micros(start));
    Context& context = *contexts.back();
    start = Clock::now();
    context.bind(in, out, input, output, s);
    budget.sample("binding", s + 1, micros(start));
    budget.before_allocation();
    start = Clock::now();
    context.enqueue();
    check(cudaStreamSynchronize(stream));
    budget.sample("warm", s + 1, micros(start));
    budget.before_allocation();
    start = Clock::now();
    graphs.emplace_back(capture(stream, [&] { context.enqueue(); }));
    budget.sample("capture_instantiate", s + 1, micros(start));
    budget.before_allocation();
    start = Clock::now();
    graphs.back().launch(stream);
    check(cudaStreamSynchronize(stream));
    budget.sample("first_launch_wait", s + 1, micros(start));
  }

  const auto download = [&] {
    check(cudaMemcpyAsync(observed.data(), output.data, output.size, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
  };
  const auto is_poison = [&](std::size_t s, unsigned char poison) {
    const char* start = observed.data() + s * out.bytes;
    return std::all_of(start, start + out.bytes,
                       [&](char v) { return static_cast<unsigned char>(v) == poison; });
  };
  // Chaque graphe seul doit viser SON slot, y compris lorsque d'autres slots ont la même entrée A ou B.
  upload(false);
  for (std::size_t i = 0; i < count; ++i) {
    check(cudaMemsetAsync(output.data, 0x3c, output.size, stream));
    graphs[i].launch(stream);
    download();
    for (std::size_t s = 0; s < slots; ++s)
      require(s == i ? logical_equal(observed.data() + s * out.bytes, expected[s % 2].data(), out)
                     : is_poison(s, 0x3c),
              "graphe " + std::to_string(i) + ": résultat ou slot étranger " + std::to_string(s));
  }
  const auto verify = [&](bool swap, unsigned char poison) {
    upload(swap);
    check(cudaMemsetAsync(output.data, poison, output.size, stream));
    for (const auto& graph : graphs) graph.launch(stream);
    download();
    for (std::size_t s = 0; s < count; ++s)
      require(logical_equal(observed.data() + s * out.bytes,
                            expected[(s % 2) ^ static_cast<std::size_t>(swap)].data(), out),
              "divergence logique au slot " + std::to_string(s));
    require(is_poison(count, poison), "écriture dans slot du contexte direct");
  };
  verify(false, 0xa5);
  verify(true, 0x5a);  // autres valeurs, adresses immuables
  budget.sample("all_verified", count);

  // Chaud, sérialisé sur une seule file ; aucun meminfo/copie/attente par inférence.
  std::vector<double> submit, batch;
  submit.reserve(count * static_cast<std::size_t>(rounds));
  batch.reserve(static_cast<std::size_t>(rounds));
  for (int i = 0; i < rounds; ++i) {
    const auto start_batch = Clock::now();
    for (const auto& graph : graphs) {
      const auto start = Clock::now();
      graph.launch(stream);
      submit.push_back(micros(start));
    }
    check(cudaStreamSynchronize(stream));
    batch.push_back(micros(start_batch));
  }
  budget.sample("all_replayed", count);
  verify(false, 0xd2);
  std::cout << "time_header\tphase\tn\tp50_us\tp95_us\tp99_us\tmax_us\n";
  distribution("submit_host", submit);
  distribution("batch_host_wait", batch);
  const auto start_retire = Clock::now();
  graphs.clear();
  contexts.clear();
  budget.sample("retired", 0, micros(start_retire), false, false);
  std::cout << "status=ok mode=cost contextes=" << count << " contrôles=" << (count + 3) * slots
            << " parité_logique=exacte\n";
  return 0;
}

struct Step {
  std::array<bool, 3> written{};
  int slot;  // -1 : les deux enqueues du graphe A/B
  unsigned char poison;
};

std::vector<Step> schedule(bool pair) {
  if (pair)
    return {{{false, false, true}, 2, 0xa5},
            {{true, true, false}, -1, 0x5a},
            {{false, false, true}, 2, 0x3c},
            {{true, true, false}, -1, 0xd2}};
  return {{{true, false, false}, 0, 0xa5}, {{false, true, false}, 1, 0x5a}, {{true, false, false}, 0, 0x3c},
          {{false, false, true}, 2, 0xd2}, {{false, true, false}, 1, 0xa5}, {{false, true, false}, 1, 0x5a},
          {{true, false, false}, 0, 0x3c}};
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc >= 5,
            "usage : plan pair.f16 dedicated|shared-unsafe|dedicated-pair|shared-pair-unsafe tours\n"
            "        plan pair.f16 cost {1,2,4,8,16} [tours [réserve_Mio [budget_Mio]]]");
    const std::string mode = argv[3];
    const bool costs = mode == "cost";
    const bool unsafe = mode == "shared-unsafe" || mode == "shared-pair-unsafe";
    const bool pair = mode == "dedicated-pair" || mode == "shared-pair-unsafe";
    require(costs || unsafe || mode == "dedicated" || mode == "dedicated-pair", "mode inconnu");
    require(costs ? argc <= 8 : argc == 5, "nombre d'arguments inattendu");
    const int count = costs ? integer(argv[4], 1, 16) : 0;
    require(!costs || (count & (count - 1)) == 0, "1, 2, 4, 8 ou 16 contextes attendus");
    const int rounds = costs ? (argc >= 6 ? integer(argv[5], 2, 1000) : 100) : integer(argv[4], 2, 1000);
    constexpr std::size_t mib = 1024 * 1024;
    MemoryBudget budget{
        .reserve = mib * static_cast<std::size_t>(argc >= 7 ? integer(argv[6], 256, 65536) : 1024),
        .limit = mib * static_cast<std::size_t>(argc >= 8 ? integer(argv[7], 1, 65536) : 1024)};
    Logger logger;
    Stream stream;
    if (costs) {
      std::cout << "mem_header\tphase\tcontextes\thost_us\tlibre_octets\ttotal_octets\t"
                   "delta_base_octets\tbase_active\n";
      budget.sample("cuda_init");
    }
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    require(runtime != nullptr, "runtime absent");
    const auto blob = read(argv[1]);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(blob.data(), blob.size()));
    require(engine != nullptr && engine->getNbIOTensors() == 2, "un plan à une entrée et une sortie requis");
    const auto bytes = engine->getDeviceMemorySizeV2();
    require(bytes >= 0, "taille activation invalide");
    if (costs) {
      budget.sample("engine");
      budget.before_allocation(static_cast<std::size_t>(bytes));
    }
    Device arena(static_cast<std::size_t>(bytes));
    Context direct(*engine, arena, stream.value);
    if (costs) budget.sample("arena_direct");
    Port in, out;
    for (int i = 0; i < 2; ++i) {
      const char* name = engine->getIOTensorName(i);
      Port& p = engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT ? in : out;
      require(p.name.empty(), "E/S ambiguës");
      p = port(*engine, *direct.ctx, name);
    }
    require(!in.name.empty() && !out.name.empty(), "E/S manquantes");
    const auto host = read(argv[2]);
    require(host.size() == 2 * in.bytes, "deux entrées physiques contiguës attendues");
    if (costs)
      return cost(*engine, arena, direct, in, out, host, static_cast<std::size_t>(count), rounds, budget);
    Device input(3 * in.bytes), output(3 * out.bytes);
    const auto upload = [&](bool swap) {
      for (std::size_t s = 0; s < 3; ++s) {
        const std::size_t src = (s % 2) ^ static_cast<std::size_t>(swap);
        check(cudaMemcpyAsync(input.at(s * in.bytes), host.data() + src * in.bytes, in.bytes,
                              cudaMemcpyHostToDevice, stream.value));
      }
    };
    const auto bind = [&](Context& c, std::size_t slot) { c.bind(in, out, input, output, slot); };
    const auto plain = [&](Context& c, std::size_t slot) {
      bind(c, slot);
      c.enqueue();
    };
    upload(false);
    std::array<std::vector<char>, 2> expected;
    for (std::size_t slot = 0; slot < expected.size(); ++slot) {
      check(cudaMemsetAsync(output.at(slot * out.bytes), 0xa5, out.bytes, stream.value));
      plain(direct, slot);
      expected[slot].resize(out.bytes);
      check(cudaMemcpyAsync(expected[slot].data(), output.at(slot * out.bytes), out.bytes,
                            cudaMemcpyDeviceToHost, stream.value));
      check(cudaStreamSynchronize(stream.value));
      require(finite(expected[slot], out), "sortie directe non finie");
    }
    require(!logical_equal(expected[0].data(), expected[1].data(), out),
            "A et B ne discriminent pas le plan");

    // Contexte direct jamais capturé ; contexte(s) des graphes, même arène puisque le stream les sérialise.
    Context first(*engine, arena, stream.value);
    std::unique_ptr<Context> second;
    if (!unsafe) second = std::make_unique<Context>(*engine, arena, stream.value);
    Context& b = second ? *second : first;
    plain(first, 0);  // warm hors capture
    plain(b, 1);
    check(cudaStreamSynchronize(stream.value));
    const auto queue_a = [&] {
      if (unsafe) bind(first, 0);
      first.enqueue();
    };
    const auto queue_b = [&] {
      if (unsafe) bind(b, 1);
      b.enqueue();
    };
    const auto graph_a = capture(stream.value, [&] {
      queue_a();
      if (pair) queue_b();
    });
    graph_a.launch(stream.value);
    check(cudaStreamSynchronize(stream.value));
    std::unique_ptr<Graph> graph_b;
    if (!pair) graph_b = std::make_unique<Graph>(capture(stream.value, queue_b));

    const auto steps = schedule(pair);
    const std::size_t row_bytes = 3 * out.bytes;
    // Garder tous les résultats des enqueues d'une série, sans attendre entre eux. Un seul download à sa fin.
    Device history(steps.size() * row_bytes);
    std::vector<char> snapshots(history.size);
    std::size_t checked = 0;
    for (int round = 0; round < rounds; ++round) {
      const bool swap = (round % 2) != 0;
      const bool sync_each = round < 2;  // d'abord A/B/A avec attente ; ensuite le même cycle sans attente
      upload(swap);                      // mêmes adresses, autres valeurs pour invalider tout ancien résultat
      for (std::size_t n = 0; n < steps.size(); ++n) {
        const Step& step = steps[n];
        check(cudaMemsetAsync(output.data, step.poison, row_bytes, stream.value));
        if (step.slot == 2) {
          plain(unsafe ? first : direct, 2);  // repli direct étranger entre les rejeux
        } else if (pair) {
          graph_a.launch(stream.value);
        } else {
          if (unsafe) {
            bind(first, static_cast<std::size_t>(step.slot));  // TrtEngine::place avant rejeu
            first.prepare_aux();
          }
          (step.slot == 0 ? graph_a : *graph_b).launch(stream.value);
        }
        check(cudaMemcpyAsync(history.at(n * row_bytes), output.data, row_bytes, cudaMemcpyDeviceToDevice,
                              stream.value));
        if (sync_each) check(cudaStreamSynchronize(stream.value));
      }
      check(cudaMemcpyAsync(snapshots.data(), history.data, history.size, cudaMemcpyDeviceToHost,
                            stream.value));
      check(cudaStreamSynchronize(stream.value));
      for (std::size_t n = 0; n < steps.size(); ++n) {
        for (std::size_t slot = 0; slot < 3; ++slot) {
          const char* actual = snapshots.data() + n * row_bytes + slot * out.bytes;
          const auto& step = steps[n];
          const bool ok =
              step.written[slot]
                  ? logical_equal(actual, expected[(slot % 2) ^ static_cast<std::size_t>(swap)].data(), out)
                  : std::all_of(actual, actual + out.bytes,
                                [&](char v) { return static_cast<unsigned char>(v) == step.poison; });
          require(ok, "divergence logique ou écriture dans un autre slot : tour " + std::to_string(round) +
                          ", étape " + std::to_string(n) + ", slot " + std::to_string(slot));
          ++checked;
        }
      }
    }
    std::cout << "mode=" << mode << " contrôles=" << checked << " tours=" << rounds
              << " activation_partagée_octets=" << arena.size << " aux=" << engine->getNbAuxStreams()
              << " parité_logique=exacte\n";
    return 0;
  } catch (const Limit& error) {
    std::cerr << "status=limit " << error.what() << '\n';
    return 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
