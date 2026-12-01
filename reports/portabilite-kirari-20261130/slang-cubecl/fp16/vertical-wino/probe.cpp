// Harnais résident réutilisant les descripteurs/tampons Vulkan existants de Kirari.
#include "../../../../../src/gpu/slang/network.h"

namespace {
using namespace c64;
using namespace c64::balanced;
void verify(const Bytes& out,const Bytes& ref,bool exact){
  require(out.size()==ref.size(),"taille sortie");std::size_t differing=0;
  for(std::size_t i=0;i<out.size();i+=2){
    std::uint16_t v,h;std::memcpy(&v,out.data()+i,2);std::memcpy(&h,ref.data()+i,2);
    require((v&0x7c00)!=0x7c00,"NaN/Inf/poison");differing+=v!=h;
  }
  std::cout<<"codes\t"<<out.size()/2<<"\tdiffering\t"<<differing<<'\n';
  require(!exact||differing==0,"fixture dyadique hors oracle exact");
}
void shape_guard(const Device& d){
  const auto prop=reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(vkGetInstanceProcAddr(d.instance,"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
  require(prop!=nullptr,"coopmat absentes");U n=0;ck(prop(d.physical,&n,nullptr));
  std::vector<VkCooperativeMatrixPropertiesKHR> v(n,{VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});ck(prop(d.physical,&n,v.data()));
  require(d.subgroup==32&&std::ranges::any_of(v,[](const auto& m){return m.MSize==16&&m.NSize==16&&m.KSize==16&&m.scope==VK_SCOPE_SUBGROUP_KHR&&
    m.AType==VK_COMPONENT_TYPE_FLOAT16_KHR&&m.BType==VK_COMPONENT_TYPE_FLOAT16_KHR&&m.CType==VK_COMPONENT_TYPE_FLOAT32_KHR&&m.ResultType==VK_COMPONENT_TYPE_FLOAT32_KHR&&!m.saturatingAccumulation;}),"tuile 16³ F16/F32 et subgroup32 absents");
}
}
int main(int argc,char** argv)try{
  if(argc==2&&std::string_view(argv[1])=="--help"){
    std::cout<<"probe ARM SHADER FIXTURE OUTPUT W H dyadic|actual\n";return 0;
  }
  require(argc==8,"arguments");const std::string arm=argv[1];const bool direct=arm=="direct";
  require(direct||arm=="vertical-n2"||arm=="vertical-n4","bras inconnu");
  const fs::path shader=argv[2],folder=argv[3],out=argv[4];const U w=dimension(argv[5],960),h=dimension(argv[6],540);
  const auto kind=std::string_view(argv[7]);require(kind=="dyadic"||kind=="actual","fixture inconnue");require((w==17&&h==13)||(w==960&&h==540),"forme inconnue");
  require(!fs::exists(out),"sortie existe");const auto size=std::uint64_t(w)*h*64*2;
  auto x=read(folder/"x.f16"),ref=read(folder/(direct?"direct.ref.f16":"vertical.ref.f16"));require(x.size()==size&&ref.size()==size,"fixture mal dimensionnée");
  Plan p;p.views.emplace("X",View{size});p.views.emplace("Y",View{size});
  p.views.emplace("W",View{std::uint64_t(direct?9:12)*64*64*2,0,0,folder/(direct?"packed-direct.f16":"packed-vertical.f16")});
  p.views.emplace("B",View{64*4,0,0,folder/"bias.f32"});
  const U gx=(w+15)/16*(arm=="vertical-n2"?2u:1u),gy=direct?(h+31)/32:(h+7)/8;
  p.kernels.emplace("conv",Kernel{shader,gx,gy});
  p.launches.push_back(direct?Launch{"conv",{"X","W","B","X","X","Y"}}:Launch{"conv",{"X","W","B","Y"}});
  constexpr std::array<std::uint8_t,16> uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  Device gpu;gpu.open(false,true,false,uuid,true,false);require(std::string_view(gpu.props.deviceName)=="NVIDIA GeForce RTX 4070 Ti","GPU exact");shape_guard(gpu);
  require(gpu.props.limits.maxComputeSharedMemorySize>=49152&&gpu.props.limits.maxComputeWorkGroupInvocations>=256,"limites HALO stock");
  Network net(gpu,p,1,false,{w,h});net.initialize(Endpoints::Host,folder/"x.f16");Bytes actual(size);net.execute_host(x,actual);
  std::ofstream f(out,std::ios::binary);f.write(reinterpret_cast<const char*>(actual.data()),static_cast<std::streamsize>(actual.size()));f.close();require(f.good(),"sortie incomplète");
  verify(actual,ref,kind=="dyadic");return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
