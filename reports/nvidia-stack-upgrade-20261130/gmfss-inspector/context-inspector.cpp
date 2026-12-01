#include <NvInferRuntime.h>

#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

struct Logger final : nvinfer1::ILogger {
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << message << '\n';
  }
};

int main(int argc, char** argv) {
  if (argc != 2 || getInferLibVersion() != 110500 || getInferLibBuildVersion() != 63) return 64;
  std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
  auto size = file.tellg();
  if (!file || size <= 0 || size > (64 << 20)) return 65;
  std::vector<char> bytes(static_cast<std::size_t>(size));
  file.seekg(0);
  if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) return 65;
  Logger log;
  std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(log));
  if (!runtime) return 66;
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
  if (!engine || engine->getNbIOTensors() != 10) return 66;
  // Même contexte non partagé que TrtEngine::load appelé par le contrôle d'import.
  std::unique_ptr<nvinfer1::IExecutionContext> context(engine->createExecutionContext());
  if (!context) return 66;
  for (int i = 0; i < engine->getNbIOTensors(); ++i) {
    const char* name = engine->getIOTensorName(i);
    const auto dims = context->getTensorShape(name);
    if (engine->getTensorDataType(name) != nvinfer1::DataType::kHALF ||
        engine->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR || dims.nbDims != 4) return 67;
    for (int k = 0; k < dims.nbDims; ++k) if (dims.d[k] <= 0) return 67;
  }
  std::unique_ptr<nvinfer1::IEngineInspector> inspector(engine->createEngineInspector());
  if (!inspector || !inspector->setExecutionContext(context.get())) return 68;
  const char* report = inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
  if (!report || *report == '\0') return 68;
  // Exactement la chaîne que TrtEngine::inspector_sha256() hache, sans newline ajoutée.
  std::cout << report;
  return std::cout ? 0 : 69;
}
