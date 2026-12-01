// Same RHI session-emitted SPIR-V, direct standalone Vulkan resident pool.
#include <chrono>
#include "gpu/slang/network.h"

using namespace c64;
using namespace c64::balanced;

int main(int argc,char** argv) try {
  if(argc==2&&std::string_view(argv[1])=="--help"){std::cout<<"pool_direct SPV INPUT SHAPE REF OUT quality|bench\n";return 0;}
  require(argc==7,"args");const bool bench=std::string_view(argv[6])=="bench";require(bench||std::string_view(argv[6])=="quality","mode");
  auto x=read(argv[2]),shape=read(argv[3]),ref=read(argv[4]);require(shape.size()==32,"shape bytes");std::array<U,8> dims{};std::memcpy(dims.data(),shape.data(),32);
  auto plane=std::uint64_t(dims[0])*dims[1];require(dims[7]==1&&dims[2]==0&&plane&&plane%2==0&&ref.size()==6*plane&&x.size()>=24*plane,"contract");
  auto groups=static_cast<U>((3*plane/2+127)/128);
  // Exact physical UUID. Keep the existing Kirari executor unchanged.
  constexpr std::array<std::uint8_t,16> gpu_uuid={0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  Device gpu;gpu.open(true,false,false,gpu_uuid,false,false);
  require(std::string_view(gpu.props.deviceName)=="NVIDIA GeForce RTX 4070 Ti","GPU exact");
  std::cout<<"queue\t"<<gpu.family<<"\t0\n";
  Plan p;p.views.emplace("X",View{x.size()});p.views.emplace("Y",View{ref.size()});p.views.emplace("S",View{shape.size(),0,0,argv[3]});
  p.kernels.emplace("pool",Kernel{argv[1],groups,1});p.launches.push_back({"pool",{"X","Y","S"}});
  {
    Network net(gpu,p,32);net.initialize(Endpoints::Host,argv[2]);Bytes actual(ref.size());net.execute_host(x,actual);
    require(!fs::exists(argv[5]),"new output");std::ofstream f(argv[5],std::ios::binary);f.write(reinterpret_cast<const char*>(actual.data()),actual.size());f.close();
    require(f.good()&&actual==ref,"pool oracle mismatch");std::cout<<"QUALITY exact "<<actual.size()/2<<" codes\n";
  }
  if(bench){
    // The existing executor performs two timestamped resident batches; no host service claim.
    auto post=fs::path(std::string(argv[5])+".bench");require(!fs::exists(post),"post output");
    Network net(gpu,p,32);net.execute(argv[2],post);require(read(post)==ref,"post chrono quality");
  }
  return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
