// Harnais C3/porte/concat résident, réutilise Network de Kirari, pas de chrono.
#include "../../../../../src/gpu/slang/network.h"

namespace {
using namespace c64;
using namespace c64::balanced;
void matrix_guard(const Device& d){
 const auto f=reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(vkGetInstanceProcAddr(d.instance,"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
 require(f!=nullptr,"coopmat absentes");U n=0;ck(f(d.physical,&n,nullptr));std::vector<VkCooperativeMatrixPropertiesKHR> a(n,{VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});ck(f(d.physical,&n,a.data()));
 require(d.subgroup==32&&std::ranges::any_of(a,[](const auto& m){return m.MSize==16&&m.NSize==16&&m.KSize==16&&m.scope==VK_SCOPE_SUBGROUP_KHR&&m.AType==VK_COMPONENT_TYPE_FLOAT16_KHR&&m.BType==VK_COMPONENT_TYPE_FLOAT16_KHR&&m.CType==VK_COMPONENT_TYPE_FLOAT32_KHR&&m.ResultType==VK_COMPONENT_TYPE_FLOAT32_KHR&&!m.saturatingAccumulation;}),"coopmat 16³ f16/f32 ou subgroup32 absent");
}
void verify(const Bytes& got,const Bytes& ref,bool exact){require(got.size()==ref.size(),"taille sortie");std::size_t diff=0;
 for(std::size_t i=0;i<got.size();i+=2){std::uint16_t x,y;std::memcpy(&x,got.data()+i,2);std::memcpy(&y,ref.data()+i,2);require((x&0x7c00u)!=0x7c00u,"sortie non-finie/poison");diff+=x!=y;}
 std::cout<<"codes\t"<<got.size()/2<<"\tdifferent\t"<<diff<<'\n';require(!exact||diff==0,"contrôle exact hors oracle");}
}
int main(int argc,char** argv)try{
 if(argc==2&&std::string_view(argv[1])=="--help"){std::cout<<"probe split-gate|split-cat|gate-stock|gate-native-like|gate-cat-stock SHADERS FIXTURE OUTPUT W H control|dyadic|actual\n";return 0;}
 require(argc==8,"arguments");const std::string arm=argv[1];const fs::path shaders=argv[2],folder=argv[3],output=argv[4];
 const U w=dimension(argv[5],960),h=dimension(argv[6],540);const std::string shape=(w==17&&h==13)?"odd":"real";
 require(shape=="odd"||(w==960&&h==540),"shape inconnue");const std::string kind=argv[7];require(kind=="control"||kind=="dyadic"||kind=="actual","kind");
 require(arm=="split-gate"||arm=="split-cat"||arm=="gate-stock"||arm=="gate-native-like"||arm=="gate-cat-stock","arm");require(!fs::exists(output),"sortie existe");
 const bool split=arm.starts_with("split"),cat=arm.ends_with("cat")||arm=="gate-cat-stock";
 const auto n=std::uint64_t(w)*h*64*2;auto x=read(folder/"x.f16"),ref=read(folder/(cat?"cat.ref.f16":arm=="gate-native-like"?"native-like.ref.f16":"gate.ref.f16"));require(x.size()==n&&ref.size()==n,"fixture shape");
 Plan p;p.views.emplace("X",View{n});p.views.emplace("Y",View{n});p.views.emplace("S",View{n,0,0,folder/"skip.f16"});
 if(cat){p.views.emplace("S0",View{n,0,0,folder/"stem.f16"});p.views.emplace("F",View{n,0,0,folder/"first.f16"});p.views.emplace("R",View{n,0,0,folder/"relu1.f16"});}
 if(split){
   p.views.emplace("V",View{n});p.views.emplace("W3",View{9*64*64*2,0,0,folder/"w3.f16"});p.views.emplace("B3",View{64*4,0,0,folder/"b3.f32"});
   p.views.emplace("WG",View{64*64*2,0,0,folder/"wg.f16"});p.views.emplace("BG",View{64*4,0,0,folder/"bg.f32"});
   p.kernels.emplace("c3",Kernel{shaders/("stock-c3-"+shape+".spv"),(w+15)/16,(h+31)/32});
   p.kernels.emplace("gate",Kernel{shaders/("stock-gate-"+shape+".spv"),(w*h+255)/256,1});
   p.launches.push_back({"c3",{"X","W3","B3","X","X","V"}});
   p.launches.push_back({"gate",{"V","WG","BG","X","S",cat?"G":"Y"}});
   if(cat){
     p.views.emplace("G",View{n});p.views.emplace("T",View{4*n});p.views.emplace("WC",View{4*64*64*2,0,0,folder/"wc.f16"});p.views.emplace("BC",View{64*4,0,0,folder/"bc.f32"});
     const U gx=std::min(w*h,32768u);p.kernels.emplace("assemble",Kernel{shaders/"cat-assemble.spv",gx,(w*h+gx-1)/gx});
     p.kernels.emplace("cat",Kernel{shaders/("stock-cat-"+shape+".spv"),(w*h+31)/32,1});
     p.launches.push_back({"assemble",{"S0","G","F","R","T"}});p.launches.push_back({"cat",{"T","WC","BC","T","T","Y"}});
   }
 }else{
   p.views.emplace("W",View{14*64*64*2,0,0,folder/"packed.f16"});p.views.emplace("B",View{3*64*4,0,0,folder/"bias.f32"});
   p.kernels.emplace("fused",Kernel{shaders/(arm+".spv"),(w+15)/16,(h+3)/4});
   p.launches.push_back({"fused",{"X","W","B","S",cat?"S0":"X",cat?"F":"X",cat?"R":"X","Y"}});
 }
 constexpr std::array<std::uint8_t,16> uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
 Device gpu;gpu.open(false,true,false,uuid,true,false);require(std::string_view(gpu.props.deviceName)=="NVIDIA GeForce RTX 4070 Ti","GPU exact");matrix_guard(gpu);
 require(gpu.props.limits.maxComputeWorkGroupInvocations>=512&&gpu.props.limits.maxComputeSharedMemorySize>=49152,"limites stock");
 Network net(gpu,p,1,false,{w,h});net.initialize(Endpoints::Host,folder/"x.f16");Bytes out(n);net.execute_host(x,out);
 std::ofstream f(output,std::ios::binary);f.write(reinterpret_cast<const char*>(out.data()),static_cast<std::streamsize>(out.size()));f.close();require(f.good(),"sortie incomplète");verify(out,ref,kind=="control");return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
