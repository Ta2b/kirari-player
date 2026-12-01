// Vérification des API CUDA locales 13.5 : compilation syntaxique, aucun appel ni lien GPU.
#include <concepts>
#include <cuda.h>
#include <cuda_runtime_api.h>

static_assert(CUDA_VERSION == 13050);
static_assert(std::same_as<decltype(&cudaGraphGetNodes), cudaError_t (*)(cudaGraph_t, cudaGraphNode_t*, size_t*)>);
static_assert(std::same_as<decltype(&cudaGraphGetEdges),
                           cudaError_t (*)(cudaGraph_t, cudaGraphNode_t*, cudaGraphNode_t*, cudaGraphEdgeData*, size_t*)>);
static_assert(std::same_as<decltype(&cudaGraphNodeGetType), cudaError_t (*)(cudaGraphNode_t, cudaGraphNodeType*)>);
static_assert(std::same_as<decltype(&cudaGraphKernelNodeGetParams),
                           cudaError_t (*)(cudaGraphNode_t, cudaKernelNodeParams*)>);
static_assert(std::same_as<decltype(&cudaGraphMemcpyNodeGetParams),
                           cudaError_t (*)(cudaGraphNode_t, cudaMemcpy3DParms*)>);
static_assert(std::same_as<decltype(&cudaGraphMemsetNodeGetParams),
                           cudaError_t (*)(cudaGraphNode_t, cudaMemsetParams*)>);
static_assert(std::same_as<decltype(&cudaGraphChildGraphNodeGetGraph),
                           cudaError_t (*)(cudaGraphNode_t, cudaGraph_t*)>);
static_assert(std::same_as<decltype(&cudaGraphDebugDotPrint), cudaError_t (*)(cudaGraph_t, const char*, unsigned int)>);
static_assert(std::same_as<decltype(&cudaFuncGetName), cudaError_t (*)(const char**, const void*)>);
static_assert(std::same_as<decltype(&cudaFuncGetParamInfo),
                           cudaError_t (*)(const void*, size_t, size_t*, size_t*)>);
static_assert(std::same_as<decltype(&cuFuncGetParamCount), CUresult (*)(CUfunction, size_t*)>);
