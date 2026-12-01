// Banc hors production : réutilise le petit exécuteur Vulkan résident de Kirari.
#include "../../../../src/gpu/slang/network.h"
#include "../../../../src/kernels/spec/tfix_fused.h"

namespace {
using namespace c64;
using namespace c64::balanced;
using namespace kirari::kernels;
constexpr U groups(U words) { return (words + 127u)/128u; }

struct Contract {
  U w,h;
  bool half;
  TfixPacked packed;
  std::array<U,8> shape;
  Contract(U width,U height,bool half_mode) : w(width),h(height),half(half_mode),
      packed(tfix_packed(static_cast<int>(h),static_cast<int>(w),half)),
      shape{w,h,static_cast<U>(packed.image),static_cast<U>(packed.traits),
            static_cast<U>(packed.pyramid[0]),static_cast<U>(packed.pyramid[1]),
            static_cast<U>(packed.pyramid[2]),half?1u:0u} {
    require(tfix_size_valid(h,w)&&w<=1920&&h<=1080,"dimensions net TFix invalides");
    require(packed.elements<=0xffffffffu&&packed.elements%128u==0,"zone packed hors borne");
  }
  U pairs() const {
    U n=0;
    for(int l=0;l<kTfixLevels;++l) {
      const auto dims=tfix_level(l,h,w);
      n+=static_cast<U>((dims.elements()+1)/2);
    }
    return n;
  }
  std::size_t in_bytes() const {return std::size_t(w)*h*(half?16u:7u)*2;}
  void describe() const {
    for (auto x:shape) std::cout<<x<<' ';
    std::cout<<packed.elements<<' '<<pairs()<<'\n';
  }
  Plan plan(const fs::path& shaders,const fs::path& fixture) const {
    Plan p;
    p.views.emplace("X",View{in_bytes()});
    p.views.emplace("Y",View{packed.elements*2});
    p.views.emplace("S",View{sizeof(shape),0,0,fixture/"shape.u32"});
    const auto add=[&](const char* name,U count){
      p.kernels.emplace(name,Kernel{shaders/(std::string(name)+".spv"),groups(count),1});
      p.launches.push_back({name,{"X","Y","S"}});
    };
    // La copie seed est exclusivement l'étape d'initialisation de la fixture.
    if(half) add("tfix_pool",3*w*h/2);
    add("tfix_seed",2*w*h);
    add("tfix_pyramid",pairs());
    return p;
  }
};
}

int main(int argc,char** argv) try {
  if(argc==2&&std::string_view(argv[1])=="--help") {
    std::cout<<"probe --layout W H half|full (CPU) ; probe SHADERS FIXTURE OUTPUT W H half|full\n";return 0;
  }
  const bool layout=argc==5&&std::string_view(argv[1])=="--layout";
  require(layout||argc==7,"arguments invalides");
  const auto mode=std::string_view(argv[layout?4:6]);
  require(mode=="half"||mode=="full","mode réseau inconnu");
  Contract c(dimension(argv[layout?2:4],1920),dimension(argv[layout?3:5],1080),mode=="half");
  if(layout) {c.describe();return 0;}
  const fs::path shaders=argv[1], fixture=argv[2], output=argv[3];
  require(!fs::exists(output),"sortie existe déjà");
  auto shape=read(fixture/"shape.u32");
  require(shape.size()==sizeof(c.shape)&&std::memcmp(shape.data(),c.shape.data(),shape.size())==0,
          "décalages différents de kernels/spec/tfix_fused.h");
  const auto input=read(fixture/"input.f16"), ref=read(fixture/"packed.ref.f16");
  require(input.size()==c.in_bytes()&&ref.size()==c.packed.elements*2,"taille fixture invalide");
  constexpr std::array<std::uint8_t,16> uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,
                                           0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  Device gpu;
  gpu.open(true,false,false,uuid,false,false);
  require(std::string_view(gpu.props.deviceName)=="NVIDIA GeForce RTX 4070 Ti","GPU exact");
  auto p=c.plan(shaders,fixture);
  Network net(gpu,p,1);
  net.initialize(Endpoints::Host,fixture/"input.f16");
  Bytes actual(ref.size());net.execute_host(input,actual);
  std::size_t bad=0;
  for(std::size_t i=0;i<actual.size();i+=2) bad+=(actual[i]!=ref[i]||actual[i+1]!=ref[i+1]);
  std::ofstream f(output,std::ios::binary);f.write(reinterpret_cast<const char*>(actual.data()),actual.size());
  f.close();require(f.good(),"sortie incomplète");
  std::cout<<"exact\t"<<actual.size()/2<<"\tbad_codes\t"<<bad<<'\n';
  require(!bad,"sortie hors oracle ou padding altéré");return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
