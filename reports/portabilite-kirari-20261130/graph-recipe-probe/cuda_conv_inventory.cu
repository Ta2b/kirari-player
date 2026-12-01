// Private C64 conv+bias+ReLU graph recipe benchmark; historical exact FP16 arithmetic.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include <cuda_runtime.h>
#include "gpu/cuda/backend/span_native_conv.cuh"
#include "conv_generated.inc"

namespace {
namespace sn=kirari::gpu::cuda::span_native;
constexpr std::size_t n=std::size_t(kWidth)*kHeight*kChannels;
constexpr std::size_t nw=kChannels*9*kChannels;
void need(bool x,const char* why){if(!x){std::fprintf(stderr,"%s\n",why);std::exit(3);}}
void ck(cudaError_t x){if(x!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(x));std::exit(2);}}
template<class T> void read(std::ifstream& f,std::vector<T>& x){need(bool(f.read(reinterpret_cast<char*>(x.data()),x.size()*sizeof(T))),"fixture incomplete");}
template<class T> struct Device {
 T* p=nullptr;
 explicit Device(std::size_t count){ck(cudaMalloc(&p,count*sizeof(T)));}
 ~Device(){cudaFree(p);}
 void upload(const std::vector<T>& x){ck(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));}
};
void samples(const char* key,const std::vector<double>& x){std::printf(",\n\"%s\":[",key);for(std::size_t i=0;i<x.size();++i)std::printf("%s%.6f",i?",":"",x[i]);std::printf("]");}
}

int main(int argc,char** argv){
 need(argc==5 && std::strcmp(argv[1],"--authorized-owner")==0,"--authorized-owner activation raw-weights oracle");
 static_assert(kCudaThreads==sn::kThreads && kCudaSmem==sn::smem_bytes(kChannels,kChannels,9));
 cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,0));need(std::strcmp(prop.name,"NVIDIA GeForce RTX 4070 Ti")==0 && prop.major==8 && prop.minor==9,"wrong GPU");
 std::vector<__half> image(n),oracle(n),out(n);std::vector<std::uint16_t> krsc(nw);std::vector<float> bias(kChannels);
 std::ifstream a(argv[2],std::ios::binary),w(argv[3],std::ios::binary),o(argv[4],std::ios::binary);
 read(a,image);read(w,krsc);read(w,bias);read(o,oracle);need(a.peek()==EOF && w.peek()==EOF && o.peek()==EOF,"fixture suffix");
 const auto packed=sn::pack(krsc.data(),kChannels,9,kChannels);
 Device<__half> x(n),y(n);Device<std::uint32_t> filt(packed.size());Device<float> b(kChannels);
 x.upload(image);filt.upload(packed);b.upload(bias);
 sn::Params p{};p.in[0]=x.p;p.out=y.p;p.w=reinterpret_cast<const uint4*>(filt.p);p.bias=b.p;p.fh=kHeight;p.fw=kWidth;
 cudaStream_t s{};ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
 cudaGraph_t g{};ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
 sn::conv_kernel<kChannels,kChannels,9,1,sn::Src::kNhwc,sn::Mode::kPlain,true,sn::Acc::kF16>
   <<<dim3(kCudaGridX,kCudaGridY,1),kCudaThreads,kCudaSmem,s>>>(p);
 ck(cudaPeekAtLastError());ck(cudaStreamEndCapture(s,&g));
 std::size_t count=0,edges=0;ck(cudaGraphGetNodes(g,nullptr,&count));ck(cudaGraphGetEdges(g,nullptr,nullptr,nullptr,&edges));
 need(count==1 && edges==0,"unexpected graph shape");cudaGraphNode_t node{};ck(cudaGraphGetNodes(g,&node,&count));
 cudaGraphNodeType type{};ck(cudaGraphNodeGetType(node,&type));need(type==cudaGraphNodeTypeKernel,"opaque node");
 cudaKernelNodeParams params{};ck(cudaGraphKernelNodeGetParams(node,&params));const char* symbol=nullptr;ck(cudaFuncGetName(&symbol,params.func));need(symbol!=nullptr,"missing symbol");
 cudaGraphExec_t exec{};ck(cudaGraphInstantiate(&exec,g,0));
 auto replay=[&]{ck(cudaGraphLaunch(exec,s));ck(cudaStreamSynchronize(s));};
 auto exact=[&]{ck(cudaMemcpy(out.data(),y.p,n*sizeof(__half),cudaMemcpyDeviceToHost));need(std::memcmp(out.data(),oracle.data(),n*sizeof(__half))==0,"historical CUDA C1 oracle mismatch");};
 for(int i=0;i<2;++i){ck(cudaMemsetAsync(y.p,0xff,n*sizeof(__half),s));replay();exact();}
 const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(1);while(std::chrono::steady_clock::now()<until)replay();
 std::vector<double> service,gpu;for(int i=0;i<32;++i){auto t=std::chrono::steady_clock::now();replay();service.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count());}
 cudaEvent_t e0{},e1{};ck(cudaEventCreate(&e0));ck(cudaEventCreate(&e1));
 for(int i=0;i<32;++i){ck(cudaEventRecord(e0,s));ck(cudaGraphLaunch(exec,s));ck(cudaEventRecord(e1,s));ck(cudaEventSynchronize(e1));float ms=0;ck(cudaEventElapsedTime(&ms,e0,e1));gpu.push_back(ms*1000.);}
 exact();
 std::printf("{\"nodes\":[{\"id\":0,\"type\":\"kernel\",\"symbol\":\"%s\",\"launch\":{\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"shared_bytes\":%u}}],\"edges\":[],\"oracle_exact\":true,\"elements\":%zu",symbol,params.gridDim.x,params.gridDim.y,params.gridDim.z,params.blockDim.x,params.blockDim.y,params.blockDim.z,params.sharedMemBytes,n);
 samples("service_us",service);samples("gpu_us",gpu);std::printf("}\n");
 ck(cudaEventDestroy(e0));ck(cudaEventDestroy(e1));ck(cudaGraphExecDestroy(exec));ck(cudaGraphDestroy(g));ck(cudaStreamDestroy(s));
}
