// Adaptateur statique de plans TensorRT existants (un runtime/version par processus).
#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tr = nvinfer1;

namespace {
class Logger final : public tr::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) std::fprintf(stderr, "TensorRT: %s\n", message);
  }
};

void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

struct Plan {
  Logger logger;
  std::unique_ptr<tr::IRuntime> runtime;
  std::unique_ptr<tr::ICudaEngine> engine;
  std::unique_ptr<tr::IExecutionContext> context;
  std::string input, output;
  int input_pitch = -1, output_pitch = -1;
};

int pitch(const Plan& plan, const char* name, int channels) {
  const auto shape = plan.context->getTensorShape(name);
  const auto stride = plan.context->getTensorStrides(name);
  require(shape.nbDims == 4 && shape.d[0] == 6 && shape.d[1] == channels && shape.d[2] == 270 &&
              shape.d[3] == 480 && stride.nbDims == 4 && plan.engine->getTensorDataType(name) == tr::DataType::kHALF,
          "forme FP16 statique inattendue");
  const auto format = plan.engine->getTensorFormat(name);
  if (format == tr::TensorFormat::kLINEAR) {
    require(stride.d[0] == channels * 270 * 480 && stride.d[1] == 270 * 480 && stride.d[2] == 480 &&
                stride.d[3] == 1, "strides NCHW inattendus");
    return 0;
  }
  require(format == tr::TensorFormat::kHWC8, "format externe autre que NCHW/HWC8");
  const int vectors = (channels + 7) / 8;
  require(plan.engine->getTensorVectorizedDim(name) == 1 && plan.engine->getTensorComponentsPerElement(name) == 8 &&
              stride.d[0] == 270 * 480 * vectors && stride.d[1] == 1 && stride.d[2] == 480 * vectors &&
              stride.d[3] == vectors, "strides HWC8 inattendus");
  return 8 * vectors;
}
}  // namespace

extern "C" void* trt_head_create(const char* path, const char* inspection, int* input_pitch, int* output_pitch) {
  try {
    auto plan = std::make_unique<Plan>();
    std::ifstream f(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    require(!bytes.empty(), "plan illisible");
    plan->runtime.reset(tr::createInferRuntime(plan->logger));
    require(plan->runtime != nullptr, "runtime refusé");
    plan->engine.reset(plan->runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
    require(plan->engine != nullptr, "désérialisation refusée");
    plan->context.reset(plan->engine->createExecutionContext());
    require(plan->context != nullptr && plan->engine->getNbIOTensors() == 2, "contexte/I-O inattendus");
    for (int i = 0; i < 2; ++i) {
      const char* name = plan->engine->getIOTensorName(i);
      if (plan->engine->getTensorIOMode(name) == tr::TensorIOMode::kINPUT) {
        plan->input = name;
        plan->input_pitch = pitch(*plan, name, 25);
      } else {
        plan->output = name;
        plan->output_pitch = pitch(*plan, name, 1);
      }
    }
    require(!plan->input.empty() && !plan->output.empty(), "liaisons E/S manquantes");
    *input_pitch = plan->input_pitch;
    *output_pitch = plan->output_pitch;
    std::unique_ptr<tr::IEngineInspector> inspector(plan->engine->createEngineInspector());
    require(inspector != nullptr, "inspecteur absent");
    inspector->setExecutionContext(plan->context.get());
    std::ofstream report(inspection);
    report << inspector->getEngineInformation(tr::LayerInformationFormat::kJSON);
    require(report.good(), "inspection non archivée");
    return plan.release();
  } catch (const std::exception& err) {
    std::fprintf(stderr, "Plan TensorRT : %s\n", err.what());
    return nullptr;
  }
}

extern "C" int trt_head_bind(void* handle, void* x, void* y) {
  auto* plan = static_cast<Plan*>(handle);
  return !(plan->context->setTensorAddress(plan->input.c_str(), x) &&
           plan->context->setTensorAddress(plan->output.c_str(), y));
}

extern "C" int trt_head_run(void* handle, cudaStream_t stream) {
  return !static_cast<Plan*>(handle)->context->enqueueV3(stream);
}

extern "C" void trt_head_destroy(void* handle) { delete static_cast<Plan*>(handle); }
