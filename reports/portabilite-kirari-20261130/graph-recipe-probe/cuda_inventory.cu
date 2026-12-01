// Probe privé : inventaire d'une vraie capture CUDA, sans exporter pointeurs/arguments opaques.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "gpu/cuda/backend/warp_kernels.h"

namespace {
using kirari::gpu::cuda::WarpBlendParams;
using kirari::gpu::cuda::launch_warp_blend;
#ifdef KIRARI_GRAPH_PERF
constexpr int W=1920,H=1080,Plane=W*H;
#else
constexpr int W=31,H=17,Plane=W*H;
#endif
void check(cudaError_t e,const char* op) {
  if(e!=cudaSuccess) {std::fprintf(stderr,"%s: %s\n",op,cudaGetErrorString(e));std::exit(2);}
}
void require(bool ok,const char* why) {
  if(!ok) {std::fprintf(stderr,"%s\n",why);std::exit(3);}
}
struct Device {
  __half* p=nullptr;
  explicit Device(std::size_t n) {check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(__half)),"malloc");}
  ~Device() {if(p) cudaFree(p);}
  Device(const Device&)=delete;
  Device& operator=(const Device&)=delete;
};
void upload(Device& d,const std::vector<__half>& host) {
  check(cudaMemcpy(d.p,host.data(),host.size()*sizeof(__half),cudaMemcpyHostToDevice),"upload");
}
// Oracle indépendant : flot entier (+1,0),(-1,0), masque dyadique 0,5, bords clamp.
std::vector<__half> ref(const std::vector<__half>& a,const std::vector<__half>& b) {
  std::vector<__half> out(3*Plane);
  for(int c=0;c<3;++c) for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
    const auto va=__half2float(a[c*Plane+y*W+std::min(x+1,W-1)]);
    const auto vb=__half2float(b[c*Plane+y*W+std::max(x-1,0)]);
    out[c*Plane+y*W+x]=__float2half_rn((va+vb)*0.5F);
  }
  return out;
}
int index(const std::vector<cudaGraphNode_t>& nodes,cudaGraphNode_t node) {
  const auto it=std::find(nodes.begin(),nodes.end(),node);
  require(it!=nodes.end(),"edge node not in graph");
  return static_cast<int>(it-nodes.begin());
}
struct Kernel {
  const char* symbol=nullptr;
  cudaKernelNodeParams params{};
};
}  // namespace

int main() {
  std::vector<__half> a(3*Plane),b(3*Plane),flow(4*Plane),mask(Plane,__float2half_rn(0.5F));
  for(int c=0;c<3;++c) for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
    const int i=c*Plane+y*W+x;
    a[i]=__float2half_rn(static_cast<float>((x+3*y+5*c)%32)/32.0F);
    b[i]=__float2half_rn(static_cast<float>((3*x+y+7*c)%32)/32.0F);
  }
  for(int i=0;i<Plane;++i) {
    flow[i]=__float2half_rn(1.0F);flow[Plane+i]=__float2half_rn(0.0F);
    flow[2*Plane+i]=__float2half_rn(-1.0F);flow[3*Plane+i]=__float2half_rn(0.0F);
  }
  const auto mid_ref=ref(a,b);const auto out_ref=ref(mid_ref,b);
  Device da(a.size()),db(b.size()),df(flow.size()),dm(mask.size()),tmp(a.size()),out(a.size());
  upload(da,a);upload(db,b);upload(df,flow);upload(dm,mask);
  WarpBlendParams params{};params.a=da.p;params.b=db.p;params.width=W;params.height=H;
  params.flow=df.p;params.mask=dm.p;params.plane_width=W;params.plane_height=H;
  params.window_width=W;params.window_height=H;params.time=0.5F;params.out=tmp.p;
  auto next=params;next.a=tmp.p;next.out=out.p;
  cudaStream_t stream{};check(cudaStreamCreate(&stream),"stream");
  // Warm direct avant capture, pour éviter les allocations à la première exécution.
  check(launch_warp_blend(params,stream),"warm first");check(launch_warp_blend(next,stream),"warm second");
  check(cudaStreamSynchronize(stream),"warm sync");
  cudaGraph_t graph{};check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"begin");
  check(launch_warp_blend(params,stream),"capture first");check(launch_warp_blend(next,stream),"capture second");
  check(cudaStreamEndCapture(stream,&graph),"end");
  std::size_t n=0;check(cudaGraphGetNodes(graph,nullptr,&n),"count nodes");require(n==2,"not two nodes");
  std::vector<cudaGraphNode_t> nodes(n);check(cudaGraphGetNodes(graph,nodes.data(),&n),"nodes");
  std::vector<Kernel> kernels(n);
  for(std::size_t i=0;i<n;++i) {
    cudaGraphNodeType type{};check(cudaGraphNodeGetType(nodes[i],&type),"type");
    require(type==cudaGraphNodeTypeKernel,"opaque node not mapped");
    check(cudaGraphKernelNodeGetParams(nodes[i],&kernels[i].params),"kernel params");
    check(cudaFuncGetName(&kernels[i].symbol,kernels[i].params.func),"kernel symbol");
    require(kernels[i].symbol!=nullptr,"unknown symbol");
  }
  std::size_t edges=0;check(cudaGraphGetEdges(graph,nullptr,nullptr,nullptr,&edges),"count edges");
  require(edges==1,"not one dependency");
  std::vector<cudaGraphNode_t> from(edges),to(edges);std::vector<cudaGraphEdgeData> annotation(edges);
  check(cudaGraphGetEdges(graph,from.data(),to.data(),annotation.data(),&edges),"edges");
  for(const auto& e:annotation)require(e.type==cudaGraphDependencyTypeDefault && e.from_port==0 && e.to_port==0,
                                      "non-default dependency not mapped");
  cudaGraphExec_t exec{};check(cudaGraphInstantiate(&exec,graph,0),"instantiate");
  check(cudaMemsetAsync(tmp.p,0xff,a.size()*sizeof(__half),stream),"poison tmp");
  check(cudaMemsetAsync(out.p,0xff,a.size()*sizeof(__half),stream),"poison out");
  check(cudaGraphLaunch(exec,stream),"replay");check(cudaStreamSynchronize(stream),"replay sync");
  std::vector<__half> mid(a.size()),result(a.size());
  check(cudaMemcpy(mid.data(),tmp.p,mid.size()*sizeof(__half),cudaMemcpyDeviceToHost),"download tmp");
  check(cudaMemcpy(result.data(),out.p,result.size()*sizeof(__half),cudaMemcpyDeviceToHost),"download out");
  require(std::memcmp(mid.data(),mid_ref.data(),mid.size()*sizeof(__half))==0,"oracle tmp differs");
  require(std::memcmp(result.data(),out_ref.data(),result.size()*sizeof(__half))==0,"oracle out differs");
#ifdef KIRARI_GRAPH_PERF
  constexpr int samples=32;
  const auto warm_until=std::chrono::steady_clock::now()+std::chrono::seconds(1);
  while(std::chrono::steady_clock::now()<warm_until){check(cudaGraphLaunch(exec,stream),"prewarm");check(cudaStreamSynchronize(stream),"sync");}
  std::vector<double> service,gpu;
  for(int i=0;i<samples;++i){
    const auto start=std::chrono::steady_clock::now();
    check(cudaGraphLaunch(exec,stream),"service replay");check(cudaStreamSynchronize(stream),"service sync");
    service.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());
  }
  cudaEvent_t ev0{},ev1{};check(cudaEventCreate(&ev0),"event0");check(cudaEventCreate(&ev1),"event1");
  for(int i=0;i<samples;++i){
    check(cudaEventRecord(ev0,stream),"start event");check(cudaGraphLaunch(exec,stream),"timed replay");
    check(cudaEventRecord(ev1,stream),"end event");check(cudaEventSynchronize(ev1),"event sync");
    float ms=0;check(cudaEventElapsedTime(&ms,ev0,ev1),"elapsed");gpu.push_back(ms*1000.0);
  }
  check(cudaEventDestroy(ev0),"event destroy");check(cudaEventDestroy(ev1),"event destroy");
#endif
  std::printf("{\n  \"nodes\": [\n");
  for(std::size_t i=0;i<n;++i) {
    const auto& k=kernels[i];const auto& p=k.params;
    std::printf("    {\"id\":%zu,\"type\":\"kernel\",\"symbol\":\"%s\",\"launch\":{\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"shared_bytes\":%u}}%s\n",
                i,k.symbol,p.gridDim.x,p.gridDim.y,p.gridDim.z,p.blockDim.x,p.blockDim.y,p.blockDim.z,
                p.sharedMemBytes,i+1==n?"":",");
  }
  std::printf("  ],\n  \"edges\": [[%d,%d]],\n  \"oracle_exact\":true,\n  \"elements\":%zu",
              index(nodes,from[0]),index(nodes,to[0]),result.size());
#ifdef KIRARI_GRAPH_PERF
  auto print_samples=[](const char* key,const std::vector<double>& data){
    std::printf(",\n  \"%s\":[",key);
    for(std::size_t i=0;i<data.size();++i)std::printf("%s%.6f",i?",":"",data[i]);
    std::printf("]");
  };
  print_samples("service_us",service);print_samples("gpu_us",gpu);
#endif
  std::printf("\n}\n");
  check(cudaGraphExecDestroy(exec),"destroy exec");check(cudaGraphDestroy(graph),"destroy graph");
  check(cudaStreamDestroy(stream),"destroy stream");return 0;
}
