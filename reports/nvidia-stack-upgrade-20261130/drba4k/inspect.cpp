// Vérifie les liaisons et la version chargée avant d'imprimer le rapport IEngineInspector contextualisé.
#include <NvInferRuntime.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <string_view>
#include <vector>

namespace {
struct Log final : nvinfer1::ILogger {
  void log(Severity, const char*) noexcept override {}
};
bool shape(const nvinfer1::Dims& dims, int channels) {
  return dims.nbDims == 4 && dims.d[0] == 1 && dims.d[1] == channels &&
         dims.d[2] == 2176 && dims.d[3] == 3840;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || getInferLibVersion() != 110500 || getInferLibBuildVersion() != 63) return 64;
  const std::filesystem::path path = argv[1];
  const auto size = std::filesystem::file_size(path);
  if (size == 0 || size > 24'000'000) return 1;
  Log log;
  std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(log));
  if (!runtime) return 2;
  std::vector<char> bytes(static_cast<std::size_t>(size));
  std::ifstream file(path, std::ios::binary);
  if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) return 3;
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
  if (!engine || engine->getNbIOTensors() != 3 || engine->getNbOptimizationProfiles() != 1) return 4;
  std::set<std::string_view> seen;
  for (int i = 0; i < 3; ++i) {
    const char* name = engine->getIOTensorName(i);
    if (!name || !seen.insert(name).second) return 5;
    const std::string_view role(name);
    const bool input = role == "pair01" || role == "pair12";
    if ((!input && role != "out") || !shape(engine->getTensorShape(name), input ? 7 : 3) ||
        engine->getTensorDataType(name) != nvinfer1::DataType::kHALF ||
        engine->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR ||
        engine->getTensorIOMode(name) != (input ? nvinfer1::TensorIOMode::kINPUT : nvinfer1::TensorIOMode::kOUTPUT))
      return 6;
  }
  std::unique_ptr<nvinfer1::IExecutionContext> context(engine->createExecutionContext());
  std::unique_ptr<nvinfer1::IEngineInspector> inspector(engine->createEngineInspector());
  if (!context || !inspector || !inspector->setExecutionContext(context.get())) return 7;
  const char* report = inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
  if (!report) return 8;
  std::cout << report;
  return std::cout.good() ? 0 : 9;
}
