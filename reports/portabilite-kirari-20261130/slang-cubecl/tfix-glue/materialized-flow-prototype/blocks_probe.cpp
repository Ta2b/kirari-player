// Lanceur isolé des trois entrées de bloc TemporalFix, sans modifier le lecteur.
#include "gpu/slang/network.h"
#include "kernels/spec/tfix_fused.h"

namespace {
using namespace c64;
using namespace c64::balanced;
using namespace kirari::kernels;
struct Contract {
  U w,h,stage;
  bool half,native;
  TfixPacked packed;
  TfixLayout layout;
  std::array<U,30> s{};
  Contract(U width,U height,U level,bool half_mode,bool native_mode):w(width),h(height),stage(level),half(half_mode),native(native_mode),
      packed(tfix_packed(h,w,half)),layout(tfix_layout(h,w,half,native)) {
    require(tfix_size_valid(h,w)&&w<=1920&&h<=1080&&stage<3,"forme/stage TFix invalides");
    require(layout.elements<0xffffffffu&&packed.elements*7u<0xffffffffu,"indices FP16 hors borne");
    s[0]=packed.elements;
    for(int l=0;l<3;++l){
      const auto x=tfix_level(l,h,w), y=tfix_block_y(l,h,w);
      s[1+l]=packed.pyramid[l];s[4+l]=layout.x[l];s[7+l]=layout.y[l];
      s[10+l]=x.width;s[13+l]=x.height;s[16+l]=y.width;s[19+l]=y.height;
      s[22+l]=tfix_in_ld(l==0?kTfixX0:kTfixX,native);
    }
    s[25]=tfix_out_ld(kTfixY,native);s[26]=native;s[27]=half;s[28]=stage;s[29]=layout.elements;
  }
  std::size_t packs_bytes() const {return 7*packed.elements*2;}
  std::size_t zone_bytes() const {return layout.elements*2;}
  U output_elements() const {return 6*s[22+stage]*s[10+stage]*s[13+stage];}
  Plan plan(const fs::path& folder,const fs::path& fixture) const {
    Plan p;
    p.views.emplace("X",View{packs_bytes()});p.views.emplace("Y",View{zone_bytes()});
    p.views.emplace("Z",View{zone_bytes(),0,0,fixture/"zone.f16"});
    p.views.emplace("S",View{sizeof(s),0,0,fixture/"shape.u32"});
    const auto add=[&](const char* name,U words,const char* source){
      const auto n=(words+127u)/128u,gx=std::min(n,32768u),gy=(n+gx-1)/gx;
      p.kernels.emplace(name,Kernel{folder/(std::string(name)+".spv"),gx,gy});
      p.launches.push_back({name,{source,"Y","S"}});
    };
    add("tfix_zone_seed",s[29]/2,"Z");
    if(stage!=0) {
      require(s[4+stage]%2u==0u&&s[22+stage]%2u==0u,"paires FP16 du flot désalignées");
      // Network::dispatch insère COMPUTE/SHADER_WRITE → COMPUTE/SHADER_READ|WRITE entre dispatchs.
      add("tfix_flow",6u*s[10+stage]*s[13+stage],"X");
    }
    add(stage==0?"tfix_first":"tfix_glue",output_elements()/2,"X");return p;
  }
};
}

int main(int argc,char** argv) try {
  if(argc==2&&std::string_view(argv[1])=="--help") {
    std::cout<<"blocks_probe --layout W H half|full planar|native STAGE (CPU) ; blocks_probe SHADERS FIXTURE OUTPUT W H half|full planar|native STAGE\n";return 0;
  }
  const bool describe=argc==7&&std::string_view(argv[1])=="--layout";
  require(describe||argc==9,"arguments invalides");
  const auto base=describe?2:4;
  const auto mode=std::string_view(argv[base+2]), abi=std::string_view(argv[base+3]), stage=std::string_view(argv[base+4]);
  require((mode=="half"||mode=="full")&&(abi=="planar"||abi=="native")&&(stage=="0"||stage=="1"||stage=="2"),"mode ABI ou niveau invalide");
  Contract c(dimension(argv[base],1920),dimension(argv[base+1],1080),stage[0]-'0',mode=="half",abi=="native");
  if(describe){for(auto q:c.s)std::cout<<q<<' ';std::cout<<'\n';return 0;}
  const fs::path shaders=argv[1],fixture=argv[2],output=argv[3];require(!fs::exists(output),"sortie existe déjà");
  auto shape=read(fixture/"shape.u32");require(shape.size()==sizeof(c.s)&&std::memcmp(shape.data(),c.s.data(),shape.size())==0,"contrat tfix_layout mismatch");
  const auto input=read(fixture/"packs.f16"),ref=read(fixture/"zone.ref.f16");
  require(input.size()==c.packs_bytes()&&ref.size()==c.zone_bytes()&&fs::file_size(fixture/"zone.f16")==c.zone_bytes(),"taille fixture invalide");
  constexpr std::array<std::uint8_t,16> expected{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  Device gpu;gpu.open(true,false,false,expected,false,false);
  require(std::string_view(gpu.props.deviceName)=="NVIDIA GeForce RTX 4070 Ti","GPU exact");
  auto p=c.plan(shaders,fixture);Network net(gpu,p,1);net.initialize(Endpoints::Host,fixture/"packs.f16");
  Bytes actual(ref.size());net.execute_host(input,actual);
  std::size_t bad=0;for(std::size_t i=0;i<actual.size();i+=2)if(actual[i]!=ref[i]||actual[i+1]!=ref[i+1]) {
    if(bad<16){std::uint16_t got=0,want=0;std::memcpy(&got,actual.data()+i,2);std::memcpy(&want,ref.data()+i,2);std::cout<<"bad_code\t"<<i/2<<"\t"<<want<<"\t"<<got<<'\n';}
    ++bad;
  }
  std::ofstream f(output,std::ios::binary);f.write(reinterpret_cast<const char*>(actual.data()),actual.size());f.close();require(f.good(),"sortie incomplète");
  std::cout<<"exact\t"<<actual.size()/2<<"\tbad_codes\t"<<bad<<'\n';require(!bad,"zone hors oracle exact");return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
