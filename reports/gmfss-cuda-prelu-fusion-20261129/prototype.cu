#include <cuda_runtime.h>
#include "gpu/cuda/backend/rife_native_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace rn = kirari::gpu::cuda::rife_native;

// Fuses the global-to-shared load with input-slope application. The ordinary
// path uses cp.async -> barrier -> PReLU in shared -> barrier; here we load one
// aligned uint4 into registers, transform its 8 FP16 values with exactly the
// same FP32 products and FP16 rounding, and store it directly into shared.
template<int KC,int IR,int IC,bool PackedHalf>
__device__ __forceinline__ void load_fused(__half* s, const rn::Params& p, int c0, int y0, int x0) {
  constexpr int chunks=KC/8, lds=KC+8;
  const __half2 half_slope=__float2half2_rn(p.in_slope);
  for(int i=static_cast<int>(threadIdx.x);i<IR*IC*chunks;i+=rn::kThreads) {
    int q=i/chunks, c=i%chunks, y=y0+q/IC, x=x0+q%IC;
    uint4 v=make_uint4(0,0,0,0);
    if(y>=0&&y<p.ih&&x>=0&&x<p.iw) {
      v=__ldg(reinterpret_cast<const uint4*>(p.in+(static_cast<long>(y)*p.iw+x)*p.in_ld+c0+c*8));
      std::uint32_t values[4]={v.x,v.y,v.z,v.w};
      #pragma unroll
      for(int j=0;j<4;++j) {
        __half2 pair; *reinterpret_cast<std::uint32_t*>(&pair)=values[j];
        if constexpr(PackedHalf) {
          // The FP16 inputs and delivered positive FP16 slopes have an exact
          // product representable in FP32 (22 bits), then one RN to FP16.
          // Selecting by sign also preserves negative zero for positive slope.
          __half2 product=__hmul2(pair,half_slope);
          std::uint32_t prod=*reinterpret_cast<std::uint32_t*>(&product);
          std::uint32_t bits=values[j];
          std::uint32_t mask=((0u-((bits>>15)&1u))&0xffffu)|((0u-(bits>>31))&0xffff0000u);
          values[j]=(bits&~mask)|(prod&mask);
        } else {
          float2 f=__half22float2(pair);
          pair=__floats2half2_rn(f.x<0.f?f.x*p.in_slope:f.x,f.y<0.f?f.y*p.in_slope:f.y);
          values[j]=*reinterpret_cast<std::uint32_t*>(&pair);
        }
      }
      v=make_uint4(values[0],values[1],values[2],values[3]);
    }
    *reinterpret_cast<uint4*>(s+q*lds+c*8)=v;
  }
}

template<int KC,int Rows,bool Ahead,int Mode>
__global__ void __launch_bounds__(rn::kThreads,2) fused_preact_conv(rn::Params p) {
  constexpr int CT=64;
  constexpr auto A=rn::Acc::kF16;
  using G=rn::Geometry<3,1,Rows>;
  extern __shared__ __align__(16) unsigned char raw[];
  auto* s=reinterpret_cast<__half*>(raw);
  const int warp=threadIdx.x/32,lane=threadIdx.x%32;
  const int y=blockIdx.y*rn::kWarps*Rows,x=blockIdx.x*rn::kTW,z=blockIdx.z;
  const int kcs=p.cin/16;
  const uint4* w=p.w+static_cast<long>(z)*9*kcs*(CT/16)*32;
  rn::Frag<A> acc[Rows*2][CT/8];
  #pragma unroll
  for(int f=0;f<Rows*2;++f)
    #pragma unroll
    for(int n=0;n<CT/8;++n) acc[f][n].clear();
  if constexpr(Mode==1) {
    // Matched comparator: same fixed ksplit=1 loop, but stock cp.async and PReLU.
    #pragma unroll 1
    for(int q=0;q<p.cin/KC;++q) {
      if(q) __syncthreads();
      rn::load_nhwc<KC,1,G::kIR,G::kIC>(s,p,q*KC,y-1,x-1);
      rn::cp_async_wait_all();
      __syncthreads();
      rn::prelu_tile<KC,G::kIR*G::kIC>(s,p.in_slope);
      __syncthreads();
      rn::accumulate<KC,CT,3,1,Rows,A,Ahead>(acc,s,w,q,kcs,0,9,warp,lane);
    }
  } else {
    #pragma unroll 1
    for(int q=0;q<p.cin/KC;++q) {
      if(q) __syncthreads();
      load_fused<KC,G::kIR,G::kIC,Mode==3>(s,p,q*KC,y-1,x-1);
      __syncthreads();
      rn::accumulate<KC,CT,3,1,Rows,A,Ahead>(acc,s,w,q,kcs,0,9,warp,lane);
    }
  }
  __syncthreads();
  rn::stage<CT,Rows,A>(acc,s,p.bias+z*CT,warp,lane);
  __syncthreads();
  rn::store<CT,Rows,rn::Out::kNhwc>(s,p,y,x,0,z*CT);
}

void ck(cudaError_t e) {if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
template<class T> std::vector<T> read(const std::filesystem::path& path,size_t n) {
  std::ifstream f(path,std::ios::binary); std::vector<T> a(n);
  if(!f.read(reinterpret_cast<char*>(a.data()),n*sizeof(T))||f.peek()!=EOF) throw std::runtime_error("bad file "+path.string());
  return a;
}
template<class T> struct Device {
  T* p{}; size_t n;
  explicit Device(size_t count):n(count){ck(cudaMalloc(&p,n*sizeof(T)));}
  ~Device(){cudaFree(p);}
  void put(const std::vector<T>& a){if(a.size()!=n)throw std::runtime_error("size mismatch");ck(cudaMemcpy(p,a.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
  std::vector<T> get() const {std::vector<T>a(n);ck(cudaMemcpy(a.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return a;}
};
template<int KC,int Rows,bool Ahead>
void launch(int mode,rn::Params p,cudaStream_t stream) {
  const dim3 grid((p.ow+31)/32,(p.oh+rn::kWarps*Rows-1)/(rn::kWarps*Rows),p.tiles);
  constexpr int smem=rn::smem_bytes(KC,64,3,1,Rows);
  switch(mode) {
    case 0: rn::conv_kernel<KC,64,3,1,Rows,rn::In::kNhwc,rn::Out::kNhwc,rn::Acc::kF16,Ahead><<<grid,rn::kThreads,smem,stream>>>(p);break;
    case 1: fused_preact_conv<KC,Rows,Ahead,1><<<grid,rn::kThreads,smem,stream>>>(p);break;
    case 2: fused_preact_conv<KC,Rows,Ahead,2><<<grid,rn::kThreads,smem,stream>>>(p);break;
    case 3: fused_preact_conv<KC,Rows,Ahead,3><<<grid,rn::kThreads,smem,stream>>>(p);break;
    default: throw std::runtime_error("bad mode");
  }
  ck(cudaGetLastError());
}
using Launch=void(*)(int,rn::Params,cudaStream_t);
struct Config {const char* name;Launch call;};
constexpr Config configs[]={{"K32R1",launch<32,1,false>},{"K64R1",launch<64,1,false>},
                            {"K32R2",launch<32,2,false>},{"K64R2",launch<64,2,false>},
                            {"K64R2A",launch<64,2,true>}};
void check_reference(const std::vector<__half>& got,const std::vector<__half>& ref) {
  double squared=0,energy=0,maxerr=0;
  for(size_t i=0;i<got.size();++i) {
    double a=__half2float(got[i]), b=__half2float(ref[i]);
    if(!std::isfinite(a)||!std::isfinite(b)) throw std::runtime_error("nonfinite");
    squared+=(a-b)*(a-b);energy+=b*b;maxerr=std::max(maxerr,std::abs(a-b));
  }
  double rel=std::sqrt(squared/std::max(energy,1e-20));
  std::cout<<" rel_RMSE_CPU="<<rel<<" max_CPU="<<maxerr;
  if(rel>0.03) throw std::runtime_error("independent CPU relative RMSE guard >3%");
}
double quantile(std::vector<float> v,double q) {std::sort(v.begin(),v.end());return v[static_cast<size_t>(q*(v.size()-1))];}
void summary(const char* arm,const std::vector<float>& v){std::cout<<" "<<arm<<" p50/p95/p99="<<quantile(v,.5)<<"/"<<quantile(v,.95)<<"/"<<quantile(v,.99);}
void samples(const char* arm,const std::vector<float>& v){std::cout<<" "<<arm<<"_samples_ms=";for(size_t i=0;i<v.size();++i)std::cout<<(i?",":"")<<v[i];}

int main(int argc,char** argv) try {
  if(argc<2) throw std::runtime_error("usage: prototype path/to/layer [--bench]");
  const bool bench=argc==3&&std::string(argv[2])=="--bench";
  const std::filesystem::path dir=argv[1];
  int c,h,w;float si,so;
  std::ifstream meta(dir/"meta.txt"); if(!(meta>>c>>h>>w>>si>>so))throw std::runtime_error("bad meta");
  if((c!=64&&c!=128&&c!=192)||si<=0.f||si==1.f||__half2float(__float2half_rn(si))!=si||h<13||w<19)throw std::runtime_error("unsupported shape/slope");
  Device<std::uint32_t> weights(static_cast<size_t>(c)*c*9/2);weights.put(read<std::uint32_t>(dir/"weights.u32",weights.n));
  Device<float> bias(c),slope(c);bias.put(read<float>(dir/"bias.f32",c));slope.put(read<float>(dir/"slope.f32",c));
  cudaStream_t stream;ck(cudaStreamCreate(&stream));
  cudaEvent_t a,b;ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));
  for(const std::string tag:{"odd","full"}) {
    const int hh=tag=="odd"?13:h,ww=tag=="odd"?19:w;
    size_t n=static_cast<size_t>(c)*hh*ww;
    auto input=read<__half>(dir/(tag+".input.f16"),n),reference=read<__half>(dir/(tag+".ref.f16"),n);
    Device<__half> in(n),outA(n),outB(n);in.put(input);
    rn::Params p{.in=in.p,.in_ld=c,.ih=hh,.iw=ww,.out=outA.p,.out_ld=c,.out_ch=c,.oh=hh,.ow=ww,
                 .w=reinterpret_cast<const uint4*>(weights.p),.bias=bias.p,.slope=slope.p,.cin=c,.tiles=c/64,.in_slope=si};
    for(const Config cfg:configs) {
      p.out=outA.p;cfg.call(0,p,stream);ck(cudaStreamSynchronize(stream));
      auto A=outA.get();
      for(int mode:{1,2,3}) {
        p.out=outB.p;cfg.call(mode,p,stream);ck(cudaStreamSynchronize(stream));auto B=outB.get();
        size_t unequal=0;for(size_t i=0;i<n;++i) unequal+=__half_as_ushort(A[i])!=__half_as_ushort(B[i]);
        std::cout<<dir.filename()<<" "<<tag<<" "<<cfg.name<<" mode="<<mode<<" differing_words="<<unequal<<"/"<<n;
        if(unequal)throw std::runtime_error("A/B bit parity failed");
        check_reference(A,reference);
        if(bench&&tag=="full") {
        std::vector<float> timeA,timeB;
        for(bool f:{false,true,true,false,true,false,false,true}) {
          p.out=f?outB.p:outA.p;
          for(int j=0;j<8;++j)cfg.call(f?mode:0,p,stream);ck(cudaStreamSynchronize(stream));
          auto& samples=f?timeB:timeA;
          for(int j=0;j<20;++j) {
            ck(cudaEventRecord(a,stream));cfg.call(f?mode:0,p,stream);ck(cudaEventRecord(b,stream));ck(cudaEventSynchronize(b));
            float t;ck(cudaEventElapsedTime(&t,a,b));samples.push_back(t);
          }
        }
        summary("A",timeA);summary("B",timeB);
        std::cout<<" gain="<<(1.-quantile(timeB,.5)/quantile(timeA,.5))*100<<"%";
        samples("A",timeA);samples("B",timeB);
      }
        std::cout<<'\n'<<std::flush;
      }
    }
  }
  ck(cudaEventDestroy(a));ck(cudaEventDestroy(b));ck(cudaStreamDestroy(stream));
  return 0;
} catch(const std::exception& e) {std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
