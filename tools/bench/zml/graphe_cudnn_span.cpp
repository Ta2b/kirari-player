// Sonde indépendante du lecteur pour la couche c1 de SPAN. Seule cuDNN fournit les noyaux.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cuda_profiler_api.h>
#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Desc = cudnnBackendDescriptor_t;
using I = std::int64_t;
using Shape = std::array<I, 4>;
using Half = _Float16;
constexpr Shape image{1, 64, 540, 960}, filter{64, 64, 3, 3}, bias{1, 64, 1, 1};
constexpr std::size_t pixels = 540 * 960 * 64;

void check(cudnnStatus_t status, const char* operation) {
  if (status == CUDNN_STATUS_SUCCESS) return;
  char detail[4096]{};
  cudnnGetLastErrorString(detail, sizeof(detail));
  throw std::runtime_error(std::string(operation) + " : " + cudnnGetErrorString(status) + " " + detail);
}
void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + " : " + cudaGetErrorString(status));
}

struct Handle {
  cudnnHandle_t raw{};
  Handle() { check(cudnnCreate(&raw), "cudnnCreate"); }
  ~Handle() { cudnnDestroy(raw); }
};
struct Device {
  void* ptr{};
  explicit Device(std::size_t bytes) {
    if (bytes) check(cudaMalloc(&ptr, bytes), "cudaMalloc");
  }
  ~Device() {
    if (ptr) cudaFree(ptr);
  }
};
struct Event {
  cudaEvent_t raw{};
  Event() { check(cudaEventCreate(&raw), "cudaEventCreate"); }
  ~Event() { cudaEventDestroy(raw); }
};
template <typename T>
void attr(Desc d, cudnnBackendAttributeName_t key, cudnnBackendAttributeType_t type, const T& value) {
  check(cudnnBackendSetAttribute(d, key, type, 1, &value), "cudnnBackendSetAttribute");
}
template <typename T, std::size_t N>
void list(Desc d, cudnnBackendAttributeName_t key, cudnnBackendAttributeType_t type,
          const std::array<T, N>& values) {
  check(cudnnBackendSetAttribute(d, key, type, N, values.data()), "cudnnBackendSetAttribute (tableau)");
}
void finish(Desc d, const char* op) {
  check(cudnnBackendFinalize(d), op);
}

class Graph {
 public:
  Graph(cudnnHandle_t handle, bool fused, cudnnDataType_t compute = CUDNN_DATA_HALF)
      : handle_(handle), fused_(fused), compute_(compute) {}
  ~Graph() {
    for (auto it = descriptors_.rbegin(); it != descriptors_.rend(); ++it) cudnnBackendDestroyDescriptor(*it);
  }
  void build() {
    const auto x = tensor(image, 'x'), w = tensor(filter, 'w'), y = tensor(image, 'y');
    const auto conv_y = fused_ ? tensor(image, 'c', true) : y;
    const auto desc = create(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
    attr(desc, CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, compute_);
    attr(desc, CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, CUDNN_CROSS_CORRELATION);
    attr(desc, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, I{2});
    for (const auto key : {CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,
                           CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_ATTR_CONVOLUTION_DILATIONS})
      list(desc, key, CUDNN_TYPE_INT64, std::array<I, 2>{1, 1});
    finish(desc, "descripteur convolution");
    const auto conv = create(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR);
    attr(conv, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, CUDNN_TYPE_BACKEND_DESCRIPTOR, x);
    attr(conv, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, CUDNN_TYPE_BACKEND_DESCRIPTOR, w);
    attr(conv, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, CUDNN_TYPE_BACKEND_DESCRIPTOR, conv_y);
    attr(conv, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, desc);
    attr(conv, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, CUDNN_TYPE_FLOAT, 1.F);
    attr(conv, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA, CUDNN_TYPE_FLOAT, 0.F);
    finish(conv, "opération convolution");
    std::vector<Desc> ops{conv};
    if (fused_) {
      const auto added = tensor(image, 'a', true);
      ops.push_back(pointwise(CUDNN_POINTWISE_ADD, conv_y, tensor(bias, 'b'), added));
      ops.push_back(pointwise(CUDNN_POINTWISE_RELU_FWD, added, nullptr, y));
    }
    graph_ = create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    attr(graph_, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, handle_);
    check(cudnnBackendSetAttribute(graph_, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                   ops.size(), ops.data()),
          "opérations du graphe");
    finish(graph_, "graphe");
  }
  struct Plan {
    Desc descriptor{};
    I rank{}, bytes{}, engine{-1};
  };
  std::vector<Desc> configurations(cudnnBackendHeurMode_t mode, I limit) {
    const auto tag = mode == CUDNN_HEUR_MODE_B ? "B" : "A";
    const auto heur = create(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
    attr(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, graph_);
    attr(heur, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, mode);
    finish(heur, "heuristique du graphe");
    I available{};
    check(cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 0,
                                   &available, nullptr),
          "nombre de configurations");
    std::cout << "configurations\t" << name() << "\t" << tag << '\t' << available << '\n';
    if (available <= 0) return {};
    std::vector<Desc> configs(std::min(available, limit));
    for (auto& cfg : configs) cfg = create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    I returned{};
    check(cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                   configs.size(), &returned, configs.data()),
          "configurations proposées");
    configs.resize(std::min<I>(returned, configs.size()));
    std::cout << "configurations_fournies\t" << name() << '\t' << tag << '\t' << configs.size() << '\n';
    return configs;
  }
  Plan prepare(Desc config, I rank) {
    auto plan = create(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
    attr(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, handle_);
    attr(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, config);
    finish(plan, "finalisation du plan");
    I count{}, bytes{};
    check(cudnnBackendGetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1,
                                   &count, &bytes),
          "espace temporaire");
    if (count != 1 || bytes < 0) throw std::runtime_error("espace temporaire invalide");
    auto engine = create(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    I id{-1};
    if (cudnnBackendGetAttribute(config, CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                                 &count, &engine) == CUDNN_STATUS_SUCCESS &&
        count == 1) {
      I index{};
      if (cudnnBackendGetAttribute(engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, 1, &count,
                                   &index) == CUDNN_STATUS_SUCCESS &&
          count == 1)
        id = index;
    }
    return {plan, rank, bytes, id};
  }
  void activate(const Plan& plan) {
    workspace_.reset();
    workspace_ = std::make_unique<Device>(plan.bytes);
    plan_ = plan.descriptor;
  }
  void announce(const Plan& plan, const char* tag) const {
    if (plan.engine >= 0) std::cout << "moteur_cudnn\t" << name() << '\t' << plan.engine << '\n';
    std::cout << "plan\t" << name() << '\t' << tag << '\t' << plan.rank << '\t' << plan.bytes << '\n';
  }
  static void save_plan(const Plan& plan, const char* path) {
    if (!path) return;
    I size{};
    const auto json = CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION;
    if (cudnnBackendGetAttribute(plan.descriptor, json, CUDNN_TYPE_CHAR, 0, &size, nullptr) !=
            CUDNN_STATUS_SUCCESS ||
        size <= 0)
      return;  // Certains moteurs ne savent pas sérialiser le plan.
    std::vector<char> data(size);
    I written{};
    if (cudnnBackendGetAttribute(plan.descriptor, json, CUDNN_TYPE_CHAR, size, &written, data.data()) !=
            CUDNN_STATUS_SUCCESS ||
        written <= 0 || written > size)
      return;
    while (written && data[written - 1] == '\0') --written;
    std::ofstream out(path, std::ios::binary);
    out.write(data.data(), written);
    if (!out) throw std::runtime_error("impossible d'écrire le plan cuDNN retenu");
  }
  bool select(cudnnBackendHeurMode_t mode) {
    // Comportement historique de la sonde d'admissibilité : trois propositions, premier plan admis.
    const auto configs = configurations(mode, 3);
    for (std::size_t k = 0; k < configs.size(); ++k) {
      try {
        const auto plan = prepare(configs[k], k);
        activate(plan);
        announce(plan, mode == CUDNN_HEUR_MODE_B ? "B" : "A");
        return true;
      } catch (const std::exception& e) {
        std::cout << "plan_refuse\t" << name() << '\t' << k << '\t' << e.what() << '\n';
      }
    }
    return false;
  }
  void bind(void* x, void* w, void* y, void* b) {
    std::array<I, 4> ids{'x', 'w', 'y', 'b'};
    std::array<void*, 4> buffers{x, w, y, b};
    const int count = fused_ ? 4 : 3;
    pack_ = create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    check(cudnnBackendSetAttribute(pack_, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, count,
                                   ids.data()),
          "identifiants");
    check(cudnnBackendSetAttribute(pack_, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, count,
                                   buffers.data()),
          "tampons");
    attr(pack_, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, workspace_->ptr);
    finish(pack_, "association des tampons");
  }
  void execute() const { check(cudnnBackendExecute(handle_, plan_, pack_), name()); }
  const char* name() const { return fused_ ? "biais_relu" : "convolution"; }

 private:
  Desc create(cudnnBackendDescriptorType_t kind) {
    Desc d{};
    check(cudnnBackendCreateDescriptor(kind, &d), "création du descripteur");
    descriptors_.push_back(d);
    return d;
  }
  Desc tensor(const Shape& dims, I uid, bool intermediate = false) {
    auto t = create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    const auto [n, c, h, w] = dims;
    const Shape strides{c * h * w, 1, c * w, c};
    attr(t, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, CUDNN_DATA_HALF);
    attr(t, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, I{16});
    attr(t, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, uid);
    attr(t, CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, intermediate);
    list(t, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, dims);
    list(t, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, strides);
    finish(t, "tenseur FP16 NHWC");
    return t;
  }
  Desc pointwise(cudnnPointwiseMode_t mode, Desc x, Desc b, Desc y) {
    auto desc = create(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
    attr(desc, CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, mode);
    attr(desc, CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, CUDNN_DATA_FLOAT);
    finish(desc, "descripteur pointwise FP32");
    auto op = create(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
    attr(op, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, CUDNN_TYPE_BACKEND_DESCRIPTOR, desc);
    attr(op, CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, x);
    if (b) attr(op, CUDNN_ATTR_OPERATION_POINTWISE_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, b);
    attr(op, CUDNN_ATTR_OPERATION_POINTWISE_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, y);
    finish(op, "opération pointwise FP32");
    return op;
  }
  cudnnHandle_t handle_;
  bool fused_;
  cudnnDataType_t compute_;
  std::vector<Desc> descriptors_;
  Desc graph_{}, plan_{}, pack_{};
  std::unique_ptr<Device> workspace_;
};

// Xoshiro256++ et float(f32) de la version de Zig du SDK : même entrée que span_layer/main.zig.
std::vector<Half> input() {
  std::uint64_t seed = 0x5350414e;
  std::array<std::uint64_t, 4> s{};
  for (auto& word : s) {
    auto z = (seed += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    word = z ^ (z >> 31);
  }
  const auto next = [&] {
    const auto r = std::rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = std::rotl(s[3], 45);
    return r;
  };
  std::vector<Half> values(pixels);
  for (auto& v : values) {
    const auto bits = next();
    int zeros = std::countl_zero(bits);
    if (zeros >= 41) {
      zeros = 41 + std::countl_zero(next());
      if (zeros == 105) zeros += std::countl_zero(static_cast<std::uint32_t>(next()) | 0x7ffU);
    }
    auto exponent = static_cast<std::uint32_t>(126 - zeros) << 23;
    v = static_cast<Half>(
        (std::bit_cast<float>(exponent | static_cast<std::uint32_t>(bits & 0x7fffff)) - 0.5F) * 2.F);
  }
  return values;
}

std::vector<Half> load(const char* path, std::size_t count) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f || f.tellg() != static_cast<std::streamoff>(count * sizeof(Half)))
    throw std::runtime_error(std::string("taille inattendue : ") + path);
  f.seekg(0);
  std::vector<Half> data(count);
  if (!f.read(reinterpret_cast<char*>(data.data()), count * sizeof(Half)))
    throw std::runtime_error("lecture incomplète");
  return data;
}

bool quality(std::span<const Half> value, std::span<const Half> reference, const char* label) {
  double mse = 0, power = 0, peak = 0, edge_mse = 0, edge_power = 0;
  for (std::size_t i = 0; i < value.size(); ++i) {
    const double r = static_cast<float>(reference[i]), d = static_cast<float>(value[i]) - r;
    if (!std::isfinite(d) || !std::isfinite(r)) return false;
    mse += d * d;
    power += r * r;
    peak = std::max(peak, std::abs(d));
    const auto y = i / (960 * 64), x = (i / 64) % 960;
    if (y == 0 || y == 539 || x == 0 || x == 959) {
      edge_mse += d * d;
      edge_power += r * r;
    }
  }
  const double relative = std::sqrt(mse / power), edges = std::sqrt(edge_mse / edge_power);
  std::cout << "qualite\t" << label << "\t" << relative << "\t" << edges << "\t" << peak << '\n';
  return relative <= 0.02 && edges <= 0.02;
}

std::vector<float> sample(const Graph& graph, int warmup, int count) {
  for (int i = 0; i < warmup; ++i) graph.execute();
  check(cudaDeviceSynchronize(), "chauffe");
  Event start, stop;
  std::vector<float> times;
  for (int i = 0; i < count; ++i) {
    check(cudaEventRecord(start.raw), "départ");
    graph.execute();
    check(cudaEventRecord(stop.raw), "fin");
    check(cudaEventSynchronize(stop.raw), "attente");
    float ms{};
    check(cudaEventElapsedTime(&ms, start.raw, stop.raw), "chronométrage");
    times.push_back(ms);
  }
  return times;
}

float median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  const auto i = values.size() / 2;
  return values.size() % 2 ? values[i] : (values[i - 1] + values[i]) / 2;
}

void capture(const Graph& graph) {
  std::cout.flush();
  check(cudaProfilerStart(), "début de capture");
  graph.execute();
  check(cudaDeviceSynchronize(), "exécution capturée");
  check(cudaProfilerStop(), "fin de capture");
}

struct Trial {
  Graph::Plan plan;
  std::array<float, 2> medians{};
  bool admissible{true};
  float score() const { return std::max(medians[0], medians[1]); }
};

void tune(Graph& graph, const std::array<void*, 4>& io, std::span<const Half> oracle, int per_round,
          int warmup, int confirmation, bool trace, const char* plan_file) {
  std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
  const auto configs = graph.configurations(CUDNN_HEUR_MODE_B, std::numeric_limits<I>::max());
  std::vector<Trial> trials;
  for (std::size_t rank = 0; rank < configs.size(); ++rank) {
    try {
      auto plan = graph.prepare(configs[rank], rank);
      std::cout << "candidat\t" << rank << '\t' << plan.engine << '\t' << plan.bytes << '\n';
      trials.push_back({plan});
    } catch (const std::exception& e) {
      std::cout << "exclu\t" << rank << "\tconstruction\t" << e.what() << '\n';
    }
  }
  const auto use = [&](const Trial& trial) {
    graph.activate(trial.plan);
    graph.bind(io[0], io[1], io[2], io[3]);
  };
  // Deux balayages en sens opposés atténuent la dérive des fréquences avec l'ordre des plans.
  for (int tour = 0; tour < 2; ++tour) {
    std::reverse(trials.begin(), trials.end());
    for (auto& trial : trials) {
      if (!trial.admissible) continue;
      try {
        use(trial);
        auto times = sample(graph, 3, per_round);
        trial.medians[tour] = median(times);
        std::cout << "balayage\t" << trial.plan.rank << '\t' << tour;
        for (auto ms : times) std::cout << '\t' << ms;
        std::cout << '\n';
      } catch (const std::exception& e) {
        trial.admissible = false;
        std::cout << "exclu\t" << trial.plan.rank << "\texecution\t" << e.what() << '\n';
      }
    }
  }
  std::erase_if(trials, [](const Trial& t) { return !t.admissible; });
  std::stable_sort(trials.begin(), trials.end(),
                   [](const Trial& a, const Trial& b) { return a.score() < b.score(); });
  std::vector<Half> observed(pixels);
  for (const auto& trial : trials) {
    use(trial);
    graph.execute();
    check(cudaMemcpy(observed.data(), io[2], pixels * sizeof(Half), cudaMemcpyDeviceToHost),
          "validation du plan");
    if (!quality(observed, oracle, graph.name())) {
      std::cout << "exclu\t" << trial.plan.rank << "\tqualite\técart numérique\n";
      continue;
    }
    graph.announce(trial.plan, "B");
    graph.save_plan(trial.plan, plan_file);
    for (auto ms : sample(graph, warmup, confirmation)) std::cout << "temps_ms\t" << ms << '\n';
    if (trace) capture(graph);
    return;
  }
  throw std::runtime_error("aucun plan de l'heuristique B n'a passé chronométrage et qualité");
}

void run(int argc, char** args) {
  const auto w = load(args[1], 64 * 3 * 3 * 64), b = load(args[2], 64), oracle = load(args[3], pixels);
  int device{};
  cudaDeviceProp properties{};
  check(cudaGetDevice(&device), "cudaGetDevice");
  check(cudaGetDeviceProperties(&properties, device), "GPU");
  std::cout << "gpu\t" << properties.name << "\t" << properties.major << "." << properties.minor
            << "\ncudnn\t" << cudnnGetVersion() << '\n';
  Handle handle;
  Device x(pixels * 2), weights(w.size() * 2), bias_data(b.size() * 2), y(pixels * 2);
  auto host = input();
  check(cudaMemcpy(x.ptr, host.data(), pixels * 2, cudaMemcpyHostToDevice), "entrée");
  check(cudaMemcpy(weights.ptr, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "filtre");
  check(cudaMemcpy(bias_data.ptr, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "biais");
  if (argc >= 9) {
    const std::string mode = args[7];
    if (mode != "fp16" && mode != "fp32") throw std::runtime_error("précision de convolution inconnue");
    Graph graph(handle.raw, true, mode == "fp16" ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT);
    graph.build();
    tune(graph, {x.ptr, weights.ptr, y.ptr, bias_data.ptr}, oracle, std::stoi(args[8]), std::stoi(args[4]),
         std::stoi(args[5]), std::string(args[6]) == "trace", argc == 10 ? args[9] : nullptr);
    return;
  }
  for (const bool fused : {false, true}) {
    Graph graph(handle.raw, fused);
    graph.build();
    bool selected = false;
    for (auto mode : {CUDNN_HEUR_MODE_B, CUDNN_HEUR_MODE_A}) {
      try {
        selected = graph.select(mode);
      } catch (const std::exception& e) {
        std::cout << "heuristique_refusee\t" << graph.name() << '\t' << e.what() << '\n';
      }
      if (selected) break;
    }
    if (!selected)
      throw std::runtime_error(std::string("aucun plan admissible parmi les configurations examinées : ") +
                               graph.name());
    graph.bind(x.ptr, weights.ptr, y.ptr, bias_data.ptr);
    graph.execute();
    std::vector<Half> observed(pixels);
    check(cudaMemcpy(observed.data(), y.ptr, pixels * 2, cudaMemcpyDeviceToHost), "sortie");
    if (!fused) {
      for (std::size_t i = 0; i < pixels; ++i) {
        const auto sum = static_cast<Half>(static_cast<float>(observed[i]) + static_cast<float>(b[i % 64]));
        observed[i] = static_cast<Half>(std::max(static_cast<float>(sum), 0.F));
      }
    }
    if (!quality(observed, oracle, graph.name()))
      throw std::runtime_error("écart relatif > 2 %, valeur non finie ou signal nul face au témoin PJRT");
    if (!fused) continue;
    const int warmup = std::stoi(args[4]), samples = std::stoi(args[5]);
    for (auto ms : sample(graph, warmup, samples)) std::cout << "temps_ms\t" << ms << '\n';
    if (std::string(args[6]) == "trace") capture(graph);
  }
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc != 7 && argc != 9 && argc != 10)
      throw std::runtime_error("filtre biais témoin chauffe échantillons trace|sans-trace");
    run(argc, argv);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "refus\t" << e.what() << '\n';
    return 1;
  }
}
