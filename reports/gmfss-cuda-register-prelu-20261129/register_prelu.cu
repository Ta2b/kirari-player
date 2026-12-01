// Reuse *read-only* previous test harness helpers. Its previous entry point is
// not called; no product or previous research source is modified.
#define main prior_experiment_main
#include "/tmp/kirari-gmfss-fusion-proto-YVuTWm/prototype.cu"
#undef main

template<bool Max>
__device__ __forceinline__ std::uint32_t preact_word(std::uint32_t bits,__half2 slope) {
  __half2 v; *reinterpret_cast<std::uint32_t*>(&v)=bits;
  __half2 product=__hmul2(v,slope);
  if constexpr(Max) {
    // For 0<slope<1, sign-dependent PReLU is max(x,x*slope).
    // This requires finite inputs and a positive exactly-FP16 slope.
    __half2 result=__hmax2(v,product);
    return *reinterpret_cast<std::uint32_t*>(&result);
  } else {
    std::uint32_t prod=*reinterpret_cast<std::uint32_t*>(&product);
    std::uint32_t mask=((0u-((bits>>15)&1u))&0xffffu)|((0u-(bits>>31))&0xffff0000u);
    return (bits&~mask)|(prod&mask);
  }
}

// Exhaustive test of actual GPU instructions, both half2 lanes with opposite
// signs. The reference is the existing float conversion/multiply/round.
__global__ void validate_fragments(float slope,unsigned int* diff) {
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=65536u||(i&0x7c00u)==0x7c00u) return;
  unsigned int bits=i|((i^0x8000u)<<16);
  float2 a=rn::half_pair(bits);
  __half2 ref=__floats2half2_rn(a.x<0.f?a.x*slope:a.x,a.y<0.f?a.y*slope:a.y);
  unsigned int r=*reinterpret_cast<unsigned int*>(&ref);
  __half2 h=__float2half2_rn(slope);
  if(preact_word<false>(bits,h)!=r) atomicAdd(diff,1u);
  if(preact_word<true>(bits,h)!=r) atomicAdd(diff+1,1u);
}

template<int Kc,int Rows,bool Ahead,bool Max>
__device__ __forceinline__ void accum_register(rn::Frag<rn::Acc::kF16> (&acc)[Rows*2][8],
    const __half* s,const uint4* w,int q,int kcs,int warp,int lane,__half2 slope) {
  using G=rn::Geometry<3,1,Rows>;
  constexpr int kLds=Kc+8,kSub=Kc/16,kNP=4,kMF=Rows*2;
  // Identical A/B addresses to rife_native::accumulate for 3x3 stride1,
  // CT64. LDMATRIX is a bit-permutation; applying an elementwise activation
  // to its packed half2 words is algebraically identical to doing it in shared.
  const std::uint32_t base=rn::smem_u32(s)+static_cast<std::uint32_t>(((lane&15)*kLds+(lane>>4)*8)*2);
  const uint4* wl=w+lane;
  const auto fetch=[&](uint4 (&b)[kNP],int tap,int sub) {
    const long ks=static_cast<long>(tap)*kcs+q*kSub+sub;
    #pragma unroll
    for(int np=0;np<kNP;++np) b[np]=__ldg(wl+(ks*kNP+np)*32);
  };
  const auto step=[&](const uint4 (&b)[kNP],int dy,int dx,int sub) {
    std::uint32_t a[kMF][4];
    #pragma unroll
    for(int f=0;f<kMF;++f) {
      const int row=warp*Rows+(f>>1)+dy;
      const int col=16*(f&1)+dx;
      rn::ldmatrix4(a[f],base+static_cast<std::uint32_t>(((row*G::kIC+col)*kLds+sub*16)*2));
      #pragma unroll
      for(int j=0;j<4;++j) a[f][j]=preact_word<Max>(a[f][j],slope);
    }
    #pragma unroll
    for(int f=0;f<kMF;++f)
      #pragma unroll
      for(int np=0;np<kNP;++np) {
        acc[f][2*np].mma(a[f],b[np].x,b[np].y);
        acc[f][2*np+1].mma(a[f],b[np].z,b[np].w);
      }
  };
  if constexpr(Ahead) {
    uint4 b[kSub][kNP];
    #pragma unroll
    for(int sub=0;sub<kSub;++sub) fetch(b[sub],0,sub);
    #pragma unroll 1
    for(int tap=0;tap<9;++tap) {
      int dy=tap/3,dx=tap%3;
      uint4 cur[kSub][kNP];
      #pragma unroll
      for(int sub=0;sub<kSub;++sub)
        #pragma unroll
        for(int np=0;np<kNP;++np) cur[sub][np]=b[sub][np];
      if(tap+1<9)
        #pragma unroll
        for(int sub=0;sub<kSub;++sub) fetch(b[sub],tap+1,sub);
      #pragma unroll
      for(int sub=0;sub<kSub;++sub) step(cur[sub],dy,dx,sub);
    }
  } else {
    uint4 b[kNP];fetch(b,0,0);
    #pragma unroll 1
    for(int tap=0;tap<9;++tap) {
      int dy=tap/3,dx=tap%3;
      #pragma unroll
      for(int sub=0;sub<kSub;++sub) {
        uint4 next[kNP];
        #pragma unroll
        for(int np=0;np<kNP;++np) next[np]=b[np];
        if(sub+1<kSub) fetch(next,tap,sub+1);
        else if(tap+1<9) fetch(next,tap+1,0);
        step(b,dy,dx,sub);
        #pragma unroll
        for(int np=0;np<kNP;++np) b[np]=next[np];
      }
    }
  }
}

// Control mode 6: preserve cp.async and shared activation barrier, but replace
// its per-half FP32 arithmetic with two packed operations per half2. It evaluates
// the cheaper activation independently of its position or extra work in registers.
template<int Kc,int Pixels>
__device__ __forceinline__ void preact_shared(__half* s,__half2 slope) {
  constexpr int chunks=Kc/8,lds=Kc+8;
  for(int i=threadIdx.x;i<Pixels*chunks;i+=rn::kThreads) {
    int q=i/chunks,c=i%chunks;
    auto* v=reinterpret_cast<uint4*>(s+q*lds+c*8);
    uint4 a=*v;
    *v=make_uint4(preact_word<true>(a.x,slope),preact_word<true>(a.y,slope),
                 preact_word<true>(a.z,slope),preact_word<true>(a.w,slope));
  }
}

template<int KC,int Rows,bool Ahead,int Mode>
__global__ void __launch_bounds__(rn::kThreads,2) register_preact_conv(rn::Params p) {
  constexpr int CT=64;
  constexpr auto A=rn::Acc::kF16;
  using G=rn::Geometry<3,1,Rows>;
  extern __shared__ __align__(16) unsigned char raw[];
  auto* s=reinterpret_cast<__half*>(raw);
  const int warp=threadIdx.x/32,lane=threadIdx.x%32;
  const int y=blockIdx.y*rn::kWarps*Rows,x=blockIdx.x*rn::kTW,z=blockIdx.z;
  const int kcs=p.cin/16;
  const uint4* w=p.w+static_cast<long>(z)*9*kcs*(CT/16)*32;
  const __half2 slope=__float2half2_rn(p.in_slope);
  rn::Frag<A> acc[Rows*2][CT/8];
  #pragma unroll
  for(int f=0;f<Rows*2;++f)
    #pragma unroll
    for(int n=0;n<CT/8;++n) acc[f][n].clear();
  #pragma unroll 1
  for(int q=0;q<p.cin/KC;++q) {
    if(q) __syncthreads();
    rn::load_nhwc<KC,1,G::kIR,G::kIC>(s,p,q*KC,y-1,x-1);
    rn::cp_async_wait_all();
    __syncthreads();
    if constexpr(Mode==6) {
      preact_shared<KC,G::kIR*G::kIC>(s,slope);
      __syncthreads();
      rn::accumulate<KC,CT,3,1,Rows,A,Ahead>(acc,s,w,q,kcs,0,9,warp,lane);
    } else {
      accum_register<KC,Rows,Ahead,Mode==5>(acc,s,w,q,kcs,warp,lane,slope);
    }
  }
  __syncthreads();
  rn::stage<CT,Rows,A>(acc,s,p.bias+z*CT,warp,lane);
  __syncthreads();
  rn::store<CT,Rows,rn::Out::kNhwc>(s,p,y,x,0,z*CT);
}

template<int KC,int Rows,bool Ahead>
void launch_register(int mode,rn::Params p,cudaStream_t stream) {
  dim3 grid((p.ow+31)/32,(p.oh+rn::kWarps*Rows-1)/(rn::kWarps*Rows),p.tiles);
  constexpr int smem=rn::smem_bytes(KC,64,3,1,Rows);
  switch(mode) {
    case 0: launch<KC,Rows,Ahead>(0,p,stream);return;
    case 1: launch<KC,Rows,Ahead>(1,p,stream);return;
    case 4: register_preact_conv<KC,Rows,Ahead,4><<<grid,rn::kThreads,smem,stream>>>(p);break;
    case 5: register_preact_conv<KC,Rows,Ahead,5><<<grid,rn::kThreads,smem,stream>>>(p);break;
    case 6: register_preact_conv<KC,Rows,Ahead,6><<<grid,rn::kThreads,smem,stream>>>(p);break;
    default: throw std::runtime_error("bad mode");
  }
  ck(cudaGetLastError());
}

constexpr Config register_configs[]={{"K32R1",launch_register<32,1,false>},{"K64R1",launch_register<64,1,false>},
  {"K32R2",launch_register<32,2,false>},{"K64R2",launch_register<64,2,false>},{"K64R2A",launch_register<64,2,true>}};

int main(int argc,char** argv) try {
  if(argc<2||argc>4) throw std::runtime_error("usage: register_prelu path/to/layer [--bench] [shape]");
  const bool bench=argc>=3&&std::string(argv[2])=="--bench";
  const std::string config=argc==4?argv[3]:"";
  const std::filesystem::path dir=argv[1];
  int c,h,w;float si,so;
  std::ifstream meta(dir/"meta.txt"); if(!(meta>>c>>h>>w>>si>>so))throw std::runtime_error("bad meta");
  if((c!=64&&c!=128&&c!=192)||si<=0.f||si>=1.f||__half2float(__float2half_rn(si))!=si||h<13||w<19)
    throw std::runtime_error("unsupported shape/slope");
  {Device<unsigned int> differences(2);differences.put({0u,0u});
    validate_fragments<<<256,256>>>(si,differences.p);ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    auto r=differences.get();std::cout<<"finite_half_words=63488 slope="<<si<<" gpu_bitselect_errors="<<r[0]
       <<" gpu_halfmax_errors="<<r[1]<<'\n';
    if(r[0]||r[1]) throw std::runtime_error("exhaustive GPU activation mismatch");
  }
  Device<std::uint32_t> weights(static_cast<size_t>(c)*c*9/2);weights.put(read<std::uint32_t>(dir/"weights.u32",weights.n));
  Device<float> bias(c),slope(c);bias.put(read<float>(dir/"bias.f32",c));slope.put(read<float>(dir/"slope.f32",c));
  cudaStream_t stream;ck(cudaStreamCreate(&stream));
  cudaEvent_t a,b;ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));
  int count=0;
  for(const std::string tag:{"odd","full"}) {
    const int hh=tag=="odd"?13:h,ww=tag=="odd"?19:w;
    const size_t n=static_cast<size_t>(c)*hh*ww;
    auto input=read<__half>(dir/(tag+".input.f16"),n),reference=read<__half>(dir/(tag+".ref.f16"),n);
    Device<__half> in(n),outA(n),outB(n);in.put(input);
    rn::Params p{.in=in.p,.in_ld=c,.ih=hh,.iw=ww,.out=outA.p,.out_ld=c,.out_ch=c,.oh=hh,.ow=ww,
                 .w=reinterpret_cast<const uint4*>(weights.p),.bias=bias.p,.slope=slope.p,.cin=c,.tiles=c/64,.in_slope=si};
    for(const Config cfg:register_configs) {
      if(!config.empty()&&config!=cfg.name)continue;
      ++count;
      p.out=outA.p;cfg.call(0,p,stream);ck(cudaStreamSynchronize(stream));auto A=outA.get();
      for(int mode:{1,4,5,6}) {
        p.out=outB.p;cfg.call(mode,p,stream);ck(cudaStreamSynchronize(stream));auto B=outB.get();
        size_t unequal=0;for(size_t i=0;i<n;++i) unequal+=__half_as_ushort(A[i])!=__half_as_ushort(B[i]);
        std::cout<<dir.filename()<<" "<<tag<<" "<<cfg.name<<" mode="<<mode<<" different="<<unequal<<"/"<<n;
        if(unequal)throw std::runtime_error("A/B bit parity failed");
        check_reference(B,reference);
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
          summary("A",timeA);summary("B",timeB);std::cout<<" gain="<<(1-quantile(timeB,.5)/quantile(timeA,.5))*100<<"%";
          samples("A",timeA);samples("B",timeB);
        }
        std::cout<<'\n'<<std::flush;
      }
    }
  }
  ck(cudaEventDestroy(a));ck(cudaEventDestroy(b));ck(cudaStreamDestroy(stream));
  if(!count)throw std::runtime_error("shape not found");
  return 0;
} catch(const std::exception& e) {std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
