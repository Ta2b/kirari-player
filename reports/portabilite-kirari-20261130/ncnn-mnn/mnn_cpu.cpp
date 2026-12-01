// Sonde CPU MNN C++ 3.6.2 : entrée FP16 NCHW (lot=1), sortie FP32 indépendante.
// Les messages de MNN sont isolés de la sortie binaire ; Linux seulement.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unistd.h>
#include <vector>

#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>

namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

int integer(const char* text) {
  std::size_t used{};
  const auto value = std::stoi(text, &used);
  require(text[used] == '\0' && value > 0 && value <= 4096, "dimension invalide");
  return value;
}

float lift(std::uint16_t value) {
  const int exponent = (value >> 10) & 31;
  const int fraction = value & 1023;
  require(exponent != 31, "stdin FP16 non finie");
  const auto magnitude = exponent ? std::ldexp(static_cast<float>(1024 + fraction), exponent - 25)
                                  : std::ldexp(static_cast<float>(fraction), -24);
  return value & 0x8000 ? -magnitude : magnitude;
}

std::size_t count(const std::vector<int>& shape) {
  std::uint64_t total = 1;
  for (const int dim : shape) {
    require(dim > 0 && dim <= 4096, "dimension hors contrat");
    total *= static_cast<unsigned>(dim);
    require(total <= 64ULL * 1024 * 1024, "volume hors contrat");
  }
  return static_cast<std::size_t>(total);
}

void check_type(const MNN::Tensor* tensor) {
  const auto type = tensor->getType();
  require(type.code == halide_type_float && type.bits == 32 && type.lanes == 1,
          "tenseur MNN non FP32");
}

struct CloseFile {
  void operator()(std::FILE* file) const noexcept { (void)std::fclose(file); }
};

int run(int argc, char** argv) {
  require((argc == 9 || argc == 10) && std::string_view(argv[1]) == "--require-cpu",
          "usage: mnn_cpu --require-cpu MODEL C H W OUT_C OUT_H OUT_W [WINOGRAD_HINT]");
  static_assert(std::endian::native == std::endian::little);
  const std::vector<int> in_shape{1, integer(argv[3]), integer(argv[4]), integer(argv[5])};
  const std::vector<int> out_shape{1, integer(argv[6]), integer(argv[7]), integer(argv[8])};
  const std::string_view hint = argc == 10 ? argv[9] : "3";
  require(hint == "0" || hint == "3", "hint Winograd invalide");
  const int winograd = hint == "0" ? 0 : 3;
  const auto in_count = count(in_shape), out_count = count(out_shape);
  std::vector<std::uint16_t> half(in_count);
  std::cin.read(reinterpret_cast<char*>(half.data()), static_cast<std::streamsize>(in_count * 2));
  require(static_cast<bool>(std::cin) && std::cin.peek() == std::char_traits<char>::eof(),
          "octets stdin FP16 différents du contrat");

  // MNN peut écrire stdout ; réserver le descripteur originel uniquement aux octets FP32.
  const int binary_fd = dup(STDOUT_FILENO);
  require(binary_fd >= 0 && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0, "isolation sortie échouée");
  std::unique_ptr<std::FILE, CloseFile> binary(fdopen(binary_fd, "wb"));
  require(static_cast<bool>(binary), "flux binaire refusé");

  std::unique_ptr<MNN::Interpreter> net(MNN::Interpreter::createFromFile(argv[2]));
  require(static_cast<bool>(net), "MNN n'a pas ouvert le graphe");
  net->setSessionHint(MNN::Interpreter::WINOGRAD_MEMORY_LEVEL, winograd);
  MNN::BackendConfig backend;
  backend.precision = MNN::BackendConfig::Precision_High;
  MNN::ScheduleConfig schedule;
  schedule.type = MNN_FORWARD_CPU;
  schedule.backupType = MNN_FORWARD_CPU;
  schedule.numThread = 2;
  schedule.backendConfig = &backend;
  auto* session = net->createSession(schedule);
  require(session != nullptr, "création session CPU refusée");
  int main_backends[2] = {-1, -1};
  require(net->getSessionInfo(session, MNN::Interpreter::BACKENDS, main_backends) &&
          main_backends[0] == MNN_FORWARD_CPU, "backend CPU demandé non attesté");
  const auto& input_map = net->getSessionInputAll(session);
  const auto& output_map = net->getSessionOutputAll(session);
  require(input_map.size() == 1 && output_map.size() == 1, "exige 1 entrée / 1 sortie");
  auto* input = input_map.begin()->second;
  auto* output = output_map.begin()->second;
  require(input && output && input->shape() == in_shape && output->shape() == out_shape,
          "forme MNN différente du témoin");
  check_type(input);
  check_type(output);
  std::unique_ptr<MNN::Tensor> in_host(MNN::Tensor::create<float>(in_shape, nullptr, MNN::Tensor::CAFFE));
  std::unique_ptr<MNN::Tensor> out_host(MNN::Tensor::create<float>(out_shape, nullptr, MNN::Tensor::CAFFE));
  require(in_host && out_host && in_host->host<float>() && out_host->host<float>() &&
          static_cast<std::size_t>(in_host->elementSize()) == in_count &&
          static_cast<std::size_t>(out_host->elementSize()) == out_count, "allocation host refusée");
  std::transform(half.begin(), half.end(), in_host->host<float>(), lift);
  require(input->copyFromHostTensor(in_host.get()), "copie entrée MNN refusée");
  require(net->runSession(session) == MNN::NO_ERROR, "exécution MNN échouée");
  require(output->copyToHostTensor(out_host.get()), "copie sortie MNN refusée");
  const auto* values = out_host->host<float>();
  require(std::all_of(values, values + out_count, [](float v) { return std::isfinite(v); }),
          "sortie MNN non finie");
  require(std::fwrite(values, sizeof(float), out_count, binary.get()) == out_count,
          "écriture sortie binaire refusée");
  require(std::fflush(binary.get()) == 0, "flush sortie refusé");
  std::cerr << "KIRARI_MNN_RESULT {\"backend\":\"CPU\",\"version\":\"" << MNN::getVersion()
            << "\",\"main_forward_type\":" << main_backends[0] << ",\"winograd_hint\":" << winograd
            << ",\"output_bytes\":"
            << out_count * sizeof(float) << "}\n";
  require(net->releaseSession(session), "libération session MNN refusée");
  return 0;
}
} // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "ECHEC MNN CPU: " << error.what() << '\n';
    return 2;
  }
}
