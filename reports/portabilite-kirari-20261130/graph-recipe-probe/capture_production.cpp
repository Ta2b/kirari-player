// Instrumentation privée pour la topologie des graphes instanciés par le lecteur.
#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

#ifndef KIRARI_GRAPH_TRACE_PATH
#error KIRARI_GRAPH_TRACE_PATH doit désigner un fichier privé de diagnostic
#endif

extern "C" cudaError_t __real_cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, unsigned long long);

namespace {

void print_string(std::FILE* file, const char* text) {
  if (!text) {
    std::fputs("null", file);
    return;
  }
  std::fputc('"', file);
  for (const char* c = text; *c; ++c) {
    const auto byte = static_cast<unsigned char>(*c);
    if (byte == '\\' || byte == '"') std::fputc('\\', file);
    if (byte < 32) {
      std::fprintf(file, "\\u%04x", static_cast<unsigned>(byte));
    } else {
      std::fputc(byte, file);
    }
  }
  std::fputc('"', file);
}

void describe_node(std::FILE* file, cudaGraphNode_t node, std::size_t id) {
  cudaGraphNodeType type{};
  const auto status = cudaGraphNodeGetType(node, &type);
  std::fprintf(file, "{\"id\":%zu,\"type\":", id);
  if (status != cudaSuccess || type != cudaGraphNodeTypeKernel) {
    std::fprintf(file, "\"opaque\",\"cuda_type\":%d,\"query_error\":%d}", static_cast<int>(type),
                 static_cast<int>(status));
    return;
  }
  cudaKernelNodeParams params{};
  const auto result = cudaGraphKernelNodeGetParams(node, &params);
  const char* symbol = nullptr;
  if (result == cudaSuccess && params.func) {
    static_cast<void>(cudaFuncGetName(&symbol, params.func));
  }
  CUresult driver_result = CUDA_SUCCESS;
  const bool attempt_driver = !symbol;
  if (attempt_driver) {
    CUDA_KERNEL_NODE_PARAMS driver{};
    driver_result = cuGraphKernelNodeGetParams(node, &driver);
    if (driver_result == CUDA_SUCCESS) {
      params.gridDim = dim3(driver.gridDimX, driver.gridDimY, driver.gridDimZ);
      params.blockDim = dim3(driver.blockDimX, driver.blockDimY, driver.blockDimZ);
      params.sharedMemBytes = driver.sharedMemBytes;
      if (driver.func) {
        driver_result = cuFuncGetName(&symbol, driver.func);
      } else if (driver.kern) {
        driver_result = cuKernelGetName(&symbol, driver.kern);
      }
    }
  }
  std::fputs("\"kernel\",\"symbol\":", file);
  print_string(file, symbol);
  std::fprintf(
      file,
      ",\"launch\":{\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"shared_bytes\":%u},\"query_error\":%d,"
      "\"driver_query_attempted\":%s,\"driver_query_error\":%d}",
      params.gridDim.x, params.gridDim.y, params.gridDim.z, params.blockDim.x, params.blockDim.y,
      params.blockDim.z, params.sharedMemBytes, static_cast<int>(result), attempt_driver ? "true" : "false",
      static_cast<int>(driver_result));
}

void describe_graph(cudaGraph_t graph, const void* caller) {
  static std::mutex mutex;
  static unsigned written = 0;
  const std::lock_guard lock(mutex);
  if (written == 128) return;

  std::size_t count = 0;
  std::size_t edge_count = 0;
  if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess || count > 32768 ||
      cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edge_count) != cudaSuccess || edge_count > 131072)
    return;
  std::vector<cudaGraphNode_t> nodes(count);
  std::vector<cudaGraphNode_t> parents(edge_count), children(edge_count);
  std::vector<cudaGraphEdgeData> annotations(edge_count);
  if (cudaGraphGetNodes(graph, nodes.data(), &count) != cudaSuccess ||
      cudaGraphGetEdges(graph, parents.data(), children.data(), annotations.data(), &edge_count) !=
          cudaSuccess)
    return;
  std::unordered_map<cudaGraphNode_t, std::size_t> indices;
  indices.reserve(count);
  for (std::size_t i = 0; i < count; ++i) indices.emplace(nodes[i], i);

  std::FILE* file = std::fopen(KIRARI_GRAPH_TRACE_PATH, "a");
  if (!file) return;
  Dl_info info{};
  const auto offset =
      dladdr(caller, &info) && info.dli_fbase
          ? reinterpret_cast<std::uintptr_t>(caller) - reinterpret_cast<std::uintptr_t>(info.dli_fbase)
          : 0;
  std::fprintf(file, "{\"id\":%u,\"caller_offset\":%" PRIuPTR ",\"nodes\":[", written++, offset);
  for (std::size_t i = 0; i < count; ++i) {
    if (i) std::fputc(',', file);
    describe_node(file, nodes[i], i);
  }
  std::fputs("],\"edges\":[", file);
  for (std::size_t i = 0; i < edge_count; ++i) {
    if (i) std::fputc(',', file);
    const auto parent = indices.find(parents[i]);
    const auto child = indices.find(children[i]);
    std::fprintf(file, "[%zu,%zu,%u,%u,%u]", parent == indices.end() ? count : parent->second,
                 child == indices.end() ? count : child->second, static_cast<unsigned>(annotations[i].type),
                 static_cast<unsigned>(annotations[i].from_port),
                 static_cast<unsigned>(annotations[i].to_port));
  }
  std::fputs("]}\n", file);
  std::fclose(file);
}

}  // namespace

extern "C" cudaError_t __wrap_cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph,
                                                   unsigned long long flags) {
  const auto result = __real_cudaGraphInstantiate(exec, graph, flags);
  if (result == cudaSuccess && cudaPeekAtLastError() == cudaSuccess) {
    try {
      describe_graph(graph, __builtin_extract_return_addr(__builtin_return_address(0)));
    } catch (const std::bad_alloc&) {
      // Le diagnostic n'interrompt pas un graphe déjà instancié.
    }
    static_cast<void>(cudaGetLastError());
  }
  return result;
}
