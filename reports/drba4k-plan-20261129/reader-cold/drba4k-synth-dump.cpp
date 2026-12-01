// Même plan logique, FP16 statique planaire ou HWC8 ; ne compare pas le remplissage physique.
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include "kernels/ref/half.h"
#include "prepare/sha256.h"

namespace {
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
void cuda_ok(cudaError_t ok) { if (ok != cudaSuccess) throw std::runtime_error(cudaGetErrorString(ok)); }
struct Log final : nvinfer1::ILogger {
  void log(Severity level, const char* message) noexcept override {
    if (level <= Severity::kWARNING) std::cerr << message << '\n';
  }
};
struct Buffer {
  void* ptr = nullptr;
  std::size_t count = 0;
  std::size_t storage = 0;
  bool hwc8 = false;
  bool input = false;
  std::string name;
  std::vector<std::int64_t> dims;
  std::size_t offset(std::size_t logical) const {
    if (!hwc8) return logical;
    const auto c = static_cast<std::size_t>(dims[1]);
    const auto plane = static_cast<std::size_t>(dims[2] * dims[3]);
    const auto batch = logical / (c * plane);
    const auto channel = logical / plane % c;
    const auto pixel = logical % plane;
    return (batch * plane + pixel) * ((c + 7) / 8 * 8) + channel;
  }
  ~Buffer() { if (ptr) cudaFree(ptr); }
};
struct Stream {
  cudaStream_t value = nullptr;
  Stream() { cuda_ok(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { if (value) cudaStreamDestroy(value); }
};
struct Proof {
  std::vector<std::int64_t> dims;
  std::string sha;
  std::size_t nonfinite = 0;
  bool operator==(const Proof&) const = default;
};
std::string hash(std::span<const std::uint16_t> data) {
  kirari::prepare::Sha256 sha;
  sha.update(std::as_bytes(data));
  return sha.hex();
}
std::map<std::string, Proof> run(nvinfer1::IRuntime& runtime, const std::filesystem::path& path, int pattern, const std::filesystem::path& dump, bool first) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  check(file.good(), "plan absent");
  std::vector<char> bytes(static_cast<std::size_t>(file.tellg()));
  file.seekg(0);
  file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  check(file.good(), "plan illisible");
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime.deserializeCudaEngine(bytes.data(), bytes.size()));
  check(engine != nullptr, "désérialisation");
  std::unique_ptr<nvinfer1::IExecutionContext> context(engine->createExecutionContext());
  check(context != nullptr, "contexte");
  Stream stream;
  std::vector<std::unique_ptr<Buffer>> buffers;
  std::map<std::string, Proof> proof;
  for (int i = 0; i < engine->getNbIOTensors(); ++i) {
    auto b = std::make_unique<Buffer>();
    b->name = engine->getIOTensorName(i);
    const auto* n = b->name.c_str();
    const auto dims = engine->getTensorShape(n);
    const auto fmt = engine->getTensorFormat(n);
    b->hwc8 = fmt == nvinfer1::TensorFormat::kHWC8;
    check(dims.nbDims == 4 && engine->getTensorDataType(n) == nvinfer1::DataType::kHALF &&
          (fmt == nvinfer1::TensorFormat::kLINEAR || b->hwc8), "contrat FP16 fixe");
    b->count = 1;
    for (int d = 0; d < dims.nbDims; ++d) {
      check(dims.d[d] > 0, "dimension dynamique");
      b->dims.push_back(dims.d[d]);
      b->count *= static_cast<std::size_t>(dims.d[d]);
    }
    b->storage = b->hwc8 ? b->count / static_cast<std::size_t>(dims.d[1]) *
                          static_cast<std::size_t>((dims.d[1] + 7) / 8 * 8) : b->count;
    b->input = engine->getTensorIOMode(n) == nvinfer1::TensorIOMode::kINPUT;
    cuda_ok(cudaMalloc(&b->ptr, b->storage * 2));
    check(context->setTensorAddress(n, b->ptr), "liaison");
    if (b->input) {
      std::vector<std::uint16_t> values(b->count);
      std::uint32_t state = 2166136261U;
      for (unsigned char c : b->name) state = (state ^ c) * 16777619U;
      for (std::size_t j = 0; j < values.size(); ++j) {
        state = state * 1664525U + 1013904223U;
        float v = pattern == 0 ? static_cast<float>(state >> 16U) / 65535.F
                               : static_cast<float>((j + (j / 4096U) * 17U) % 4096U) / 4095.F;
        if (b->name.starts_with("warped")) v = 2.F * v - 1.F;
        if (b->name == "time") v = pattern == 0 ? .5F : .25F;
        values[j] = kirari::kernels::ref::float_to_half(v);
      }
      std::vector<std::uint16_t> physical(b->storage);
      for (std::size_t j = 0; j < values.size(); ++j) physical[b->offset(j)] = values[j];
      cuda_ok(cudaMemcpy(b->ptr, physical.data(), b->storage * 2, cudaMemcpyHostToDevice));
      proof.emplace("input:" + b->name, Proof{b->dims, hash(values), 0});
      if (first) { std::ofstream out(dump / (b->name + ".f16"),std::ios::binary); out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size()*2)); check(out.good(), "écriture entrée"); }
    }
    buffers.push_back(std::move(b));
  }
  check(context->enqueueV3(stream.value), "enqueueV3");
  cuda_ok(cudaStreamSynchronize(stream.value));
  for (const auto& b : buffers) if (!b->input) {
    std::vector<std::uint16_t> values(b->count), physical(b->storage);
    cuda_ok(cudaMemcpy(physical.data(), b->ptr, b->storage * 2, cudaMemcpyDeviceToHost));
    for (std::size_t j = 0; j < values.size(); ++j) values[j] = physical[b->offset(j)];
    const auto bad = static_cast<std::size_t>(std::ranges::count_if(values, [](auto v) { return (v & 0x7c00) == 0x7c00; }));
    proof.emplace("output:" + b->name, Proof{b->dims, hash(values), bad});
    { std::ofstream out(dump / (first ? "baseline.f16" : "candidate.f16"),std::ios::binary); out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size()*2)); check(out.good(), "écriture sortie"); }
  }
  return proof;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  try {
    Log log;
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(log));
    check(runtime != nullptr, "runtime");
    bool same = true;
    for (int pattern = std::stoi(argv[4]); pattern <= std::stoi(argv[4]); ++pattern) {
      const auto a = run(*runtime, argv[1], pattern, argv[3], true);
      const auto b = run(*runtime, argv[2], pattern, argv[3], false);
      check(a.size() == b.size(), "nombre de liaisons");
      for (const auto& [name, x] : a) {
        const auto at = b.find(name);
        const bool exact = at != b.end() && x == at->second && x.nonfinite == 0;
        same &= exact;
        std::cout << pattern << '\t' << name << '\t' << x.sha << '\t'
                  << (at == b.end() ? "absent" : at->second.sha) << '\t' << x.nonfinite << '\t'
                  << (at == b.end() ? -1 : static_cast<int>(at->second.nonfinite)) << '\t' << exact << '\n';
      }
    }
    return 0;  // les différences sont ensuite évaluées contre l’oracle CPU
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 3; }
}
