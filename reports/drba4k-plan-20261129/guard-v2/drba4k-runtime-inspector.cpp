#include <NvInferRuntime.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
struct Log : nvinfer1::ILogger { void log(Severity, const char*) noexcept override {} };
int main(int argc,char** argv) {
  if(argc!=2) return 64;
  Log log;
  std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(log));
  std::ifstream f(argv[1],std::ios::binary|std::ios::ate);
  if(!f) return 1;
  std::vector<char> bytes(static_cast<size_t>(f.tellg())); f.seekg(0); f.read(bytes.data(),static_cast<std::streamsize>(bytes.size()));
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(bytes.data(),bytes.size()));
  if(!engine) return 2;
  std::unique_ptr<nvinfer1::IEngineInspector> inspect(engine->createEngineInspector());
  if(!inspect) return 3;
  std::unique_ptr<nvinfer1::IExecutionContext> context(engine->createExecutionContext());
  if(!context || !inspect->setExecutionContext(context.get())) return 4;
  auto p=inspect->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
  if(!p) return 5;
  std::cout << p;
}
