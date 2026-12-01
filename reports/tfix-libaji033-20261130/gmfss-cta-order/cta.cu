#include <cuda_runtime.h>
#include "rife_native_kernels_remap.cuh"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace rn = kirari::gpu::cuda::rife_native;
static_assert(std::endian::native==std::endian::little && sizeof(int)==4 && sizeof(float)==4 &&
              sizeof(__half)==2 && sizeof(uint4)==16);
static_assert(rn::kTW==32 && rn::kWarps==4 && rn::kThreads==128);
void ck(cudaError_t e) { if(e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> std::vector<T> read(std::size_t n) {
  std::vector<T> a(n);
  if(!std::cin.read(reinterpret_cast<char*>(a.data()),n*sizeof(T))) throw std::runtime_error("oracle tronqué");
  return a;
}
template<class T> struct Device {
  T* p{}; std::size_t n;
  explicit Device(std::size_t count):n(count) { ck(cudaMalloc(&p,n*sizeof(T))); }
  ~Device() { cudaFree(p); }
  void put(const std::vector<T>& v) {
    if(v.size()!=n) throw std::runtime_error("taille oracle");
    ck(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));
  }
  std::vector<T> get() const {
    std::vector<T> a(n); ck(cudaMemcpy(a.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost)); return a;
  }
};

dim3 grid(const rn::Params& p) {
  return dim3((p.ow+rn::kTW-1)/rn::kTW,(p.oh+rn::kWarps-1)/rn::kWarps,1);
}

template<int KC,bool Reverse=false> void launch(rn::Params p,cudaStream_t stream) {
  rn::conv_kernel<KC,64,3,1,1,rn::In::kNhwc,rn::Out::kNhwc,rn::Acc::kF16,false,false,Reverse>
      <<<grid(p),rn::kThreads,rn::smem_bytes(KC,64,3,1,1),stream>>>(p);
  ck(cudaGetLastError());
}

void parity(const std::vector<__half>& a,const std::vector<__half>& b,
            const std::vector<__half>& cpu,std::string_view name) {
  if(a.size()!=b.size() || a.size()!=cpu.size()) throw std::runtime_error("taille sortie");
  if(std::memcmp(a.data(),b.data(),a.size()*sizeof(__half))!=0) throw std::runtime_error("différence bit à bit");
  double err=0,energy=0,maxerr=0;
  for(std::size_t i=0;i<a.size();++i) {
    const double x=__half2float(a[i]),y=__half2float(cpu[i]);
    if(!std::isfinite(x)||!std::isfinite(y)) throw std::runtime_error("non fini");
    err+=(x-y)*(x-y); energy+=y*y; maxerr=std::max(maxerr,std::abs(x-y));
  }
  const double rmse=std::sqrt(err/std::max(energy,1e-20));
  std::cout<<name<<" n="<<a.size()<<" bit_exact=1 rel_rmse_CPU="<<rmse<<" max_abs="<<maxerr<<'\n';
  if(rmse>0.03) throw std::runtime_error("oracle CPU >3% erreur relative");
}

int main(int argc,char** argv) try {
  const std::string_view mode=argc==1?"":argv[1];
  if(argc>2||(mode!=""&&mode!="--bench"&&mode!="--profile=A"&&mode!="--profile=B"))
    throw std::runtime_error("usage: cta [--bench|--profile=A|--profile=B] < oracle");
  const auto dims=read<int>(2); const int h=dims[0],w=dims[1];
  const bool full=h==576&&w==960;
  if(!(full||(h==13&&(w==19||w==35)))) throw std::runtime_error("forme non prévue");
  if(!full&&!mode.empty()) throw std::runtime_error("chronos/profil réservés à 576×960");
  const auto slopes=read<float>(2);
  if(slopes[0]!=0.4111328125F||slopes[1]!=0.17822265625F)
    throw std::runtime_error("pentes inattendues");
  const std::size_t pixels=std::size_t(h)*w;
  Device<std::uint32_t> weights1(64*128*9/2),weights2(64*64*9/2);
  Device<float> bias1(64),bias2(64),slope(64);
  Device<__half> input(pixels*128),intermediate(pixels*64),output(pixels*64);
  weights1.put(read<std::uint32_t>(weights1.n)); bias1.put(read<float>(64));
  weights2.put(read<std::uint32_t>(weights2.n)); bias2.put(read<float>(64));
  slope.put(std::vector<float>(64,slopes[1])); input.put(read<__half>(input.n));
  const auto cpu1=read<__half>(intermediate.n),cpu2=read<__half>(output.n);
  if(std::cin.peek()!=EOF) throw std::runtime_error("oracle excédentaire");
  const rn::Params first{.in=input.p,.in_ld=128,.ih=h,.iw=w,.out=intermediate.p,.out_ld=64,
    .out_ch=64,.oh=h,.ow=w,.w=reinterpret_cast<const uint4*>(weights1.p),
    .bias=bias1.p,.slope=slope.p,.cin=128,.in_slope=slopes[0]};
  const rn::Params second{.in=intermediate.p,.in_ld=64,.ih=h,.iw=w,.out=output.p,.out_ld=64,
    .out_ch=64,.oh=h,.ow=w,.w=reinterpret_cast<const uint4*>(weights2.p),.bias=bias2.p,.cin=64};
  static_assert(std::is_standard_layout_v<rn::Params>);
  const dim3 g=grid(second);
  std::cout<<"abi=1 h="<<h<<" w="<<w<<" grid="<<g.x<<'x'<<g.y<<'x'<<g.z
           <<" threads="<<rn::kThreads<<" NHWC=f16 acc=f16 K=16,32 CT=64 R=1 KH=3 S=1"
           <<" ld="<<first.in_ld<<','<<first.out_ld<<','<<second.out_ld
           <<" smem="<<rn::smem_bytes(16,64,3,1,1)<<','<<rn::smem_bytes(32,64,3,1,1)
           <<" Params="<<sizeof(rn::Params)<<'/'<<alignof(rn::Params)
           <<" offsets(in,out,w,in_slope)="<<offsetof(rn::Params,in)<<','<<offsetof(rn::Params,out)
           <<','<<offsetof(rn::Params,w)<<','<<offsetof(rn::Params,in_slope)
           <<" shared_intermediate="<<(first.out==second.in)<<'\n';
  cudaStream_t stream{}; ck(cudaStreamCreate(&stream));
  const auto run=[&](bool reverse) {
    launch<16>(first,stream);
    if(reverse) launch<32,true>(second,stream); else launch<32>(second,stream);
  };
  // NCU : les deux voies reproduisent un unique appel de la paire avant toute lecture hôte.
  // Ne lancer qu'après validation de parité séparée.
  if(mode=="--profile=A"||mode=="--profile=B") {
    run(mode=="--profile=B"); ck(cudaStreamSynchronize(stream)); ck(cudaStreamDestroy(stream)); return 0;
  }
  const auto poisoned_run=[&](bool reverse) {
    for(auto* dst:{intermediate.p,output.p}) ck(cudaMemsetAsync(dst,0xff,output.n*sizeof(__half),stream));
    run(reverse); ck(cudaStreamSynchronize(stream));
  };
  poisoned_run(false); const auto a1=intermediate.get(),a2=output.get();
  poisoned_run(true); parity(a1,intermediate.get(),cpu1,"head1.1"); parity(a2,output.get(),cpu2,"head1 bloc");
  if(mode=="--bench") {
    cudaEvent_t start{},end{}; ck(cudaEventCreate(&start)); ck(cudaEventCreate(&end));
    for(int n=0;n<100;++n) run(n&1);
    ck(cudaStreamSynchronize(stream));
    const bool order[]{false,true,true,false,true,false,false,true};
    for(int window=0;window<8;++window) {
      const bool cand=order[window];
      for(int n=0;n<8;++n) run(cand);
      ck(cudaStreamSynchronize(stream));
      for(int n=0;n<24;++n) {
        ck(cudaEventRecord(start,stream)); run(cand); ck(cudaEventRecord(end,stream));
        ck(cudaEventSynchronize(end)); float ms=0; ck(cudaEventElapsedTime(&ms,start,end));
        std::cout<<"sample,block,"<<(cand?'B':'A')<<','<<window<<','<<n<<','<<ms<<'\n';
      }
    }
    ck(cudaEventDestroy(start)); ck(cudaEventDestroy(end));
  }
  ck(cudaStreamDestroy(stream)); return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
