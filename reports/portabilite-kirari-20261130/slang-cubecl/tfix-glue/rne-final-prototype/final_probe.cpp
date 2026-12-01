// Confiance et mélange TemporalFix, prototype hors production.
#include "gpu/slang/network.h"
#include "kernels/spec/tfix_fused.h"

namespace {
using namespace c64;
using namespace c64::balanced;
using namespace kirari::kernels;
struct Contract {
  U w,h;bool half,native,conf;
  TfixPacked packed;TfixLayout layout;std::array<U,41>s{};
  Contract(U width,U height,bool half_mode,bool native_mode,bool confidence):w(width),h(height),half(half_mode),native(native_mode),conf(confidence),
      packed(tfix_packed(h,w,half)),layout(tfix_layout(h,w,half,native)){
    require(tfix_size_valid(h,w)&&w<=1920&&h<=1080,"form TFix invalide");
    s[0]=packed.elements;for(int l=0;l<3;++l){const auto x=tfix_level(l,h,w),y=tfix_block_y(l,h,w);
      s[1+l]=packed.pyramid[l];s[4+l]=layout.x[l];s[7+l]=layout.y[l];s[10+l]=x.width;s[13+l]=x.height;s[16+l]=y.width;s[19+l]=y.height;
      s[22+l]=tfix_in_ld(l==0?kTfixX0:kTfixX,native);}
    s[25]=tfix_out_ld(kTfixY,native);s[26]=native;s[27]=half;s[28]=2;s[29]=layout.elements;
    s[30]=w;s[31]=h;s[32]=layout.conf_in;s[33]=layout.mask_half;s[34]=layout.conf_out;s[35]=layout.net_out;s[36]=layout.elements;
    s[38]=(half?12u:3u)*w*h;s[37]=s[36]+s[38];s[39]=tfix_in_ld(kTfixConf,native);s[40]=tfix_out_ld(1,native);
    require(s[37]>=s[36]&&s[37]%2u==0&&packed.elements*7u<0xffffffffu,"zone hors borne");
  }
  Plan plan(const fs::path& folder,const fs::path& fixture) const{
    Plan p;p.views.emplace("X",View{7*packed.elements*2});p.views.emplace("Y",View{std::uint64_t(s[37])*2});
    p.views.emplace("Z",View{layout.elements*2,0,0,fixture/"zone.f16"});
    p.views.emplace("S",View{sizeof(s),0,0,fixture/"shape.u32"});
    p.views.emplace("R",View{7ull*s[38]*2,0,0,fixture/"rgb.f16"});
    // Scratch FP16 des 6 cellules par appui, uniquement dans la tête de confiance.
    if(conf)p.views.emplace("F",View{36ull*w*h*2});
    const auto add=[&](const char* name,U words,std::vector<std::string> bindings){
      const U n=(words+127u)/128u,gx=std::min(n,32768u),gy=(n+gx-1)/gx;
      p.kernels.emplace(name,Kernel{folder/(std::string(name)+".spv"),gx,gy});p.launches.push_back({name,std::move(bindings)});
    };
    add("tfix_zone_seed",s[29]/2,{"Z","Y","S"});
    const auto bind=[&](){return std::vector<std::string>{"X","Y","S","R",conf?"F":"X"};};
    if(conf){add("tfix_conf_full",36*w*h/2,bind());add("tfix_conf",6*(s[39]+1)*s[12]*s[15]/2,bind());}
    else {add("tfix_blend",3*w*h/2,bind());if(half)add("tfix_half_out",12*w*h/2,bind());}
    return p;
  }
};
std::uint16_t code(const Bytes& b,std::size_t i){std::uint16_t q;std::memcpy(&q,b.data()+2*i,2);return q;}
int rank(std::uint16_t q){return q&0x8000? -int(q&0x7fff):int(q);}
bool finite(std::uint16_t q){return (q&0x7c00)!=0x7c00;}
}
int main(int argc,char** argv) try{
  if(argc==2&&std::string_view(argv[1])=="--help"){
    std::cout<<"final_probe --layout W H half|full planar|native conf|blend (CPU) ; final_probe SHADERS FIXTURE OUTPUT W H half|full planar|native conf|blend held|cut|motion\n";return 0;}
  const bool describe=argc==7&&std::string_view(argv[1])=="--layout";require(describe||argc==10,"arguments invalides");const auto base=describe?2:4;
  auto m=std::string_view(argv[base+2]),a=std::string_view(argv[base+3]),stage=std::string_view(argv[base+4]);
  require((m=="half"||m=="full")&&(a=="planar"||a=="native")&&(stage=="conf"||stage=="blend"),"mode inconnu");
  Contract c(dimension(argv[base],1920),dimension(argv[base+1],1080),m=="half",a=="native",stage=="conf");
  if(describe){for(auto q:c.s)std::cout<<q<<' ';std::cout<<'\n';return 0;}
  const auto test=std::string_view(argv[9]);require(test=="held"||test=="cut"||test=="motion","fixture inconnue");
  const fs::path shaders=argv[1],fixture=argv[2],output=argv[3];require(!fs::exists(output),"sortie existe déjà");
  auto shape=read(fixture/"shape.u32");require(shape.size()==sizeof(c.s)&&std::memcmp(shape.data(),c.s.data(),shape.size())==0,"contrat offset incompatible");
  auto input=read(fixture/"packs.f16"),ref=read(fixture/"final.ref.f16");
  require(input.size()==c.packed.elements*14&&ref.size()==std::uint64_t(c.s[37])*2,"taille fixture invalide");
  constexpr std::array<std::uint8_t,16> uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  Device gpu;gpu.open(true,false,false,uuid,false,false);require(std::string_view(gpu.props.deviceName)=="NVIDIA GeForce RTX 4070 Ti","GPU exact");
  auto p=c.plan(shaders,fixture);Network net(gpu,p,1);net.initialize(Endpoints::Host,fixture/"packs.f16");
  Bytes actual(ref.size());net.execute_host(input,actual);
  std::size_t bad=0,different=0;int max_ulp=0;
  for(std::size_t i=0;i<ref.size()/2;++i){
    const auto want=code(ref,i),got=code(actual,i);if(want==got)continue;
    if(different<16)std::cout<<"different_code\t"<<i<<"\t"<<want<<"\t"<<got<<'\n';
    ++different;
    const bool color=i>=c.s[36]||(c.half&&i>=c.s[35]&&i<c.s[35]+3*c.w*c.h);
    if(c.conf||test!="motion"||!color||!finite(want)||!finite(got)){++bad;continue;}
    const int ulp=std::abs(rank(want)-rank(got));max_ulp=std::max(max_ulp,ulp);if(ulp>1)++bad;
  }
  std::ofstream f(output,std::ios::binary);f.write(reinterpret_cast<const char*>(actual.data()),actual.size());f.close();require(f.good(),"sortie incomplète");
  std::cout<<"codes\t"<<ref.size()/2<<"\tdifferent\t"<<different<<"\tmax_ulp_motion_output\t"<<max_ulp<<"\tbreaches\t"<<bad<<'\n';require(!bad,"sortie hors porte ou zone altérée");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
