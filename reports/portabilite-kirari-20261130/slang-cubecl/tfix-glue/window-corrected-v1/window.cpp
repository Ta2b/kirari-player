// Fenêtre TemporalFix S1 stock demi-1080p sur le backend Vulkan réel : expérience autonome, hors lecteur.
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <vector>

#include "gpu/vulkan/backend/kernel_ops_detail.h"
#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/net_lower.h"
#include "gpu/vulkan/backend/vulkan_backend.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/spec/tfix_fused.h"

namespace fs=std::filesystem;
using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;
using namespace kirari::kernels;
using U=std::uint32_t;
using Bytes=std::vector<std::byte>;
constexpr U W=960,H=540;
constexpr auto packed=tfix_packed(H,W,true);
constexpr auto zone=tfix_layout(H,W,true,false);
constexpr auto l2=tfix_level(2,H,W);
constexpr std::uint64_t pixels=std::uint64_t(W)*H;
constexpr std::uint64_t rgb_elements=12*pixels;
constexpr std::uint64_t total_zone=zone.elements+rgb_elements;
constexpr std::uint64_t packed_bytes=14*packed.elements;
constexpr std::uint64_t rgb_bytes=14*rgb_elements;
constexpr std::uint64_t zone_bytes=2*total_zone;
constexpr std::uint64_t conf_scratch_bytes=72*pixels;
static_assert(total_zone < 0xffffffffu && packed.elements*7 < 0xffffffffu && 36*pixels<0xffffffffu);
constexpr U u(std::uint64_t v){return static_cast<U>(v);}

void need(bool ok,std::string_view why){if(!ok)throw std::runtime_error(std::string(why));}
template<class T> T take(std::expected<T,Refusal> r){if(!r)throw std::runtime_error(r.error().detail);return std::move(*r);}
void ok(std::expected<void,Refusal> r){if(!r)throw std::runtime_error(r.error().detail);}
Bytes read(const fs::path& p,std::size_t size){need(fs::file_size(p)==size,"taille fichier différente");Bytes b(size);std::ifstream i(p,std::ios::binary);need(bool(i.read(reinterpret_cast<char*>(b.data()),static_cast<std::streamsize>(size))),"lecture incomplète");return b;}
void write(const fs::path& p,const Bytes& b){need(!fs::exists(p),"sortie existe");std::ofstream o(p,std::ios::binary);need(bool(o.write(reinterpret_cast<const char*>(b.data()),static_cast<std::streamsize>(b.size()))),"écriture incomplète");}
void finite(const Bytes& b){for(std::size_t i=0;i<b.size();i+=2){std::uint16_t v;std::memcpy(&v,b.data()+i,2);need((v&0x7c00u)!=0x7c00u,"NaN/Inf ou poison");}}
void finish(VulkanBackend& b){ok(b.queue().flush());ok(b.context().wait_on_host(b.queue().last()));}
Shape dims(int batch,TfixDims d){return {{batch,d.channels,d.height,d.width}};}
struct Model {std::string id;fs::path path;std::string sha;Shape in,out;};

std::array<Model,5> models(char** argv){
  const std::array<std::string,5> id{"encode","bloc0","bloc1","bloc2","conf"};
  std::array<Model,5> m;
  for(std::size_t i=0;i<m.size();++i){m[i].id="tfix-stock-s1-half-540x960-"+id[i];m[i].path=argv[i*2];m[i].sha=argv[i*2+1];need(m[i].sha.size()==64,"SHA pièce");}
  m[0].in=dims(1,{3,H,W});m[0].out=dims(1,{4,H,W});
  for(std::size_t b=0;b<3;++b){m[b+1].in=dims(6,tfix_block_x(static_cast<int>(b),H,W));m[b+1].out=dims(6,tfix_block_y(static_cast<int>(b),H,W));}
  m[4].in=dims(6,tfix_level(2,H,W,kTfixConf));m[4].out=dims(6,tfix_level(2,H,W,1));return m;
}
void check_graph(const ir::Graph& g,const Model& m){
  need(g.inputs.size()==1&&g.outputs.size()==1,"graph mono I/O");
  auto check=[&](ir::TensorId id,const Shape& s){const auto& t=g.tensors[id];need(t.type==ir::DataType::F16&&std::ranges::equal(t.dims,s.dims),"contrat stock FP16 NCHW");};
  check(g.inputs[0],m.in);check(g.outputs[0],m.out);
}
void show_program(const net::Program& p,const std::string& id){
  std::cout<<id<<" dispatches="<<p.dispatches.size()<<" scratch_bytes="<<p.scratch_bytes<<'\n';
  for(auto& h:net::shader_hashes(p.dispatches))std::cout<<id<<" shader="<<h.shader<<" sha="<<h.hash<<'\n';
}

static_assert(sizeof(float)==sizeof(U)&&std::numeric_limits<float>::is_iec559&&std::numeric_limits<double>::is_iec559);
constexpr U ratio_bits(U n,U m){return std::bit_cast<U>(static_cast<float>(static_cast<double>(n)/static_cast<double>(m)));}
constexpr std::array<U,14> pack_shape(){
  std::array<U,14> s{W,H,static_cast<U>(packed.image),static_cast<U>(packed.traits),static_cast<U>(packed.pyramid[0]),static_cast<U>(packed.pyramid[1]),static_cast<U>(packed.pyramid[2]),1};
  for(U l=0;l<3;++l){const auto d=tfix_level(static_cast<int>(l),H,W);s[8+2*l]=ratio_bits(W,static_cast<U>(d.width));s[9+2*l]=ratio_bits(H,static_cast<U>(d.height));}
  return s;
}
std::array<U,41> full_shape(U stage){
  std::array<U,41>s{};s[0]=packed.elements;
  for(std::size_t l=0;l<3;++l){const auto x=tfix_level(static_cast<int>(l),H,W),y=tfix_block_y(static_cast<int>(l),H,W);s[1+l]=u(packed.pyramid[l]);s[4+l]=u(zone.x[l]);s[7+l]=u(zone.y[l]);s[10+l]=static_cast<U>(x.width);s[13+l]=static_cast<U>(x.height);s[16+l]=static_cast<U>(y.width);s[19+l]=static_cast<U>(y.height);s[22+l]=static_cast<U>(tfix_in_ld(l==0?kTfixX0:kTfixX,false));}
  s[25]=kTfixY;s[26]=0;s[27]=1;s[28]=stage;s[29]=zone.elements;s[30]=W;s[31]=H;s[32]=zone.conf_in;s[33]=zone.mask_half;s[34]=zone.conf_out;s[35]=zone.net_out;s[36]=zone.elements;s[37]=total_zone;s[38]=rgb_elements;s[39]=kTfixConf;s[40]=1;return s;
}
std::array<U,3> groups(U words,bool linear2d){const U n=(words+127)/128;const U gx=linear2d?std::min(n,32768u):n;return {gx,(n+gx-1)/gx,1};}
struct Shaders {
  VulkanBackend& backend;
  std::map<std::string,std::vector<U>> spv;
  std::unique_ptr<PipelineCache> cache;
  explicit Shaders(VulkanBackend& b):backend(b),cache(take(PipelineCache::create(b.context()))){}
  const Pipeline& get(const fs::path& folder,const std::string& id,U bindings){
    auto i=spv.find(id);if(i==spv.end()){
      auto p=folder/(id+".spv");auto bytes=read(p,fs::file_size(p));need(bytes.size()%4==0,"SPIR-V incomplet");
      std::vector<U> words(bytes.size()/4);std::memcpy(words.data(),bytes.data(),bytes.size());i=spv.emplace(id,std::move(words)).first;
    }
    return *take(cache->get(PipelineDesc{.shader=id,.constants={},.buffers=bindings,.spirv=i->second}));
  }
  template<std::size_t N> std::unique_ptr<Recording> record(const fs::path& folder,const std::string& id,std::vector<BufferView> bindings,const std::array<U,N>& shape,U words,bool linear2d){
    auto r=take(Recorder::begin(backend.context(),backend.memory()));
    need(bindings.size()>=3,"descripteurs colle");bindings[2]=take(r.constants(std::as_bytes(std::span(shape))));
    const auto& p=get(folder,id,static_cast<U>(bindings.size()));
    ok(r.dispatch(p,bindings,{}, {},groups(words,linear2d)));return take(r.finish());
  }
  std::unique_ptr<Recording> record_flow_glue(const fs::path& folder,std::vector<BufferView> bindings,const std::array<U,41>& shape,U flow_words,U glue_words){
    auto r=take(Recorder::begin(backend.context(),backend.memory()));
    need(bindings.size()==3,"descripteurs flot/colle");bindings[2]=take(r.constants(std::as_bytes(std::span(shape))));
    const auto& f=get(folder,"tfix_flow",3);
    const auto& g=get(folder,"tfix_glue",3);
    ok(r.dispatch(f,bindings,{}, {},groups(flow_words,true),DispatchOrder::AfterPrevious));
    ok(r.dispatch(g,bindings,{}, {},groups(glue_words,true),DispatchOrder::AfterPrevious));
    auto result=take(r.finish());
    need(result->barriers()>0,"TemporalFix : barrière flot→colle manquante");
    std::cout<<"PASS flow materialized level="<<shape[28]<<" barrier="<<result->barriers()<<'\n';
    return result;
  }
};
Tensor tensor(Buffer& b,std::uint64_t off,Shape shape){
  const auto n=dense_tensor_bytes(TensorType::F16,shape);need(n>0&&2*off+n<=b.size(),"vue graphe hors tampon");
  return Tensor{.type=TensorType::F16,.shape=shape,.handle=detail::handle_bits(b.handle()),.offset=2*off};
}
std::unique_ptr<Engine> build(VulkanBackend& b,const Model& m){
  Progress progress;auto artifact=take(b.build(ModelSpec{.id=m.id,.onnx_path=m.path,.sha256=m.sha,.precision=TensorType::F16},ShapeSet{.min=m.in,.opt=m.in,.max=m.in},progress));
  auto eng=take(b.load(artifact));auto* real=dynamic_cast<VulkanEngine*>(eng.get());need(real!=nullptr,"moteur Vulkan attendu");
  check_graph(real->net().graph(),m);show_program(real->net().program(),m.id);std::cout<<m.id<<" arena_bytes="<<real->net().arena_bytes()<<" artifact="<<artifact.path<<'\n';return eng;
}
void enqueue(VulkanBackend& b,Engine& engine,Tensor in,Tensor out){std::array<Tensor,1> i{in},o{out};ok(b.enqueue(engine,i,o));}
void preflight(){
  std::cout<<"RGB bytes="<<rgb_bytes<<" packs bytes="<<packed_bytes<<" zone+external bytes="<<zone_bytes<<" conf scratch bytes="<<conf_scratch_bytes<<'\n';
  std::cout<<"layout packed="<<packed.elements<<" zone="<<zone.elements<<" conf_in="<<zone.conf_in<<" mask="<<zone.mask_half<<" conf_out="<<zone.conf_out<<" net_out="<<zone.net_out<<'\n';
  need((packed.image|packed.traits|packed.elements|zone.conf_in|zone.mask_half|zone.conf_out|zone.net_out|zone.elements)%128u==0,"alignement contrat");
  for(std::size_t l=0;l<3;++l)need(zone.x[l]%128u==0&&zone.y[l]%128u==0,"alignement bloc");
  const auto ps=pack_shape();std::cout<<"host_ratio_bits";for(U i=8;i<ps.size();++i)std::cout<<' '<<ps[i];std::cout<<'\n';
  for(U l=1;l<3;++l){const auto s=full_shape(l);const U plane=s[10+l]*s[13+l];
    need(s[22+l]==26&&s[4+l]%2u==0&&24u*plane%2u==0&&26u*plane%2u==0,"ABI flot planar");
    const U tail=s[7+l-1]+6u*s[25]*s[16+l-1]*s[19+l-1];
    need(tail<=s[4+l]&&s[4+l]+6u*s[22+l]*plane<=zone.elements,"alias flot/graph previous");}
}
int main(int argc,char** argv) try{
  if(argc==2&&std::string_view(argv[1])=="--help"){std::cout<<"window plan (MODEL SHA)x5 | run SHADERS CACHE RGB NET_OUT RGB_OUT (MODEL SHA)x5\n";return 0;}
  const auto mode=argc>=2?std::string_view(argv[1]):std::string_view{};need((mode=="plan"&&argc==12)||(mode=="run"&&argc==17),"arguments invalides");
  preflight();const auto m=models(argv+(mode=="plan"?2:7));
  if(mode=="plan"){
    net::Target t{};t.f16_storage=true;t.f16_math=true;t.matrix_units=true;t.matrix_first=true;t.matrix_f16_acc=true;t.subgroup_size=32;t.subgroup_min=32;t.subgroup_max=32;t.max_shared_memory=49152;t.max_workgroup_invocations=1024;
    for(const auto& q:m){net::BuildRequest r{.onnx=q.path,.model_id=q.id,.model_sha256=q.sha,.input_shape=ir::Dims(q.in.dims.begin(),q.in.dims.end()),.fp16=true};auto g=take(net::prepare_graph(r,t));check_graph(g,q);auto c=take(net::default_choices(g,t));auto p=take(net::lower(g,c,t));show_program(p,q.id);}
    std::cout<<"CPU PASS 5 stock graphs, aucun GPU\n";return 0;
  }
  fs::path shader_dir=argv[2],cache=argv[3],source=argv[4],net_out=argv[5],rgb_out=argv[6];need(!fs::exists(net_out)&&!fs::exists(rgb_out),"sorties neuves");
  fs::create_directories(cache);
  BackendInit init{.cache_dir=cache,.log=[](BackendLogLevel,std::string_view message){std::cout<<"backend "<<message<<std::endl;}};
  auto b=take(VulkanBackend::create(init,BackendOptions{.autotune=false}));
  constexpr std::array<std::uint8_t,16> uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  const auto caps=b->capabilities();need(caps.device_name=="NVIDIA GeForce RTX 4070 Ti"&&caps.fp16&&b->context().uuid()==uuid,"RTX/UUID/FP16 exact");
  const auto& dev=b->context().caps();need(dev.max_storage_buffer_range>=std::max({rgb_bytes,packed_bytes,zone_bytes,conf_scratch_bytes})&&dev.min_storage_buffer_alignment>0&&256%dev.min_storage_buffer_alignment==0,"limites de vues zone");
  std::cout<<"device="<<caps.device_name<<" driver="<<caps.driver_version<<" lanes="<<b->queue().lanes()<<" current_file="<<b->queue().current_file()<<'\n';
  // Une seule voie du backend ; toutes les étapes partagent sa timeline et les mêmes buffers.
  b->use_lane(Lane::Upscale);
  auto rgb=take(Buffer::create(b->context(),b->memory(),rgb_bytes,MemoryUse::Device));
  auto packs=take(Buffer::create(b->context(),b->memory(),packed_bytes,MemoryUse::Device));
  auto work=take(Buffer::create(b->context(),b->memory(),zone_bytes,MemoryUse::Device));
  auto conf=take(Buffer::create(b->context(),b->memory(),conf_scratch_bytes,MemoryUse::Device));
  // Allocation/poids et enregistrement de la colle ne sont pas chronométrés.
  std::array<std::unique_ptr<Engine>,5> networks;for(std::size_t i=0;i<m.size();++i)networks[i]=build(*b,m[i]);
  Shaders sh(*b);std::vector<std::unique_ptr<Recording>> recordings;
  const auto dispatch=[&](const std::string& id,std::vector<BufferView> views,const auto& s,U words,bool linear2d){
    recordings.push_back(sh.record(shader_dir,id,std::move(views),s,words,linear2d));ok(b->queue().submit(*recordings.back()));
  };
  {
    auto raw=read(source,rgb_bytes);finite(raw);ok(upload(b->context(),b->memory(),rgb,0,raw));
  }
  // Poison toutes les destinations une seule fois ; ne pas laisser une valeur non écrite passer finie.
  {auto r=take(Recorder::begin(b->context(),b->memory()));ok(r.fill(packs.view(),0x7e007e00u));ok(r.fill(work.view(),0x7e007e00u));ok(r.fill(conf.view(),0x7e007e00u));recordings.push_back(take(r.finish()));ok(b->queue().submit(*recordings.back()));}
  const auto ps=pack_shape();U pp=0;for(int l=0;l<3;++l)pp+=static_cast<U>((tfix_level(l,H,W).elements()+1)/2);
  for(U frame=0;frame<7;++frame){
    auto rv=take(rgb.view(2*frame*rgb_elements,2*rgb_elements));auto pv=take(packs.view(2*frame*packed.elements,2*packed.elements));
    dispatch("tfix_pool",{rv,pv,{}},ps,3*pixels/2,false);
    enqueue(*b,*networks[0],tensor(packs,frame*packed.elements+packed.image,m[0].in),tensor(packs,frame*packed.elements+packed.traits,m[0].out));
    dispatch("tfix_pyramid",{rv,pv,{}},ps,pp,false);
  }
  for(U l=0;l<3;++l){
    const auto s=full_shape(l);const auto n=6u*s[22+l]*s[10+l]*s[13+l];
    if(l==0) dispatch("tfix_first",{packs.view(),work.view(),{}},s,n/2,true);
    else {
      recordings.push_back(sh.record_flow_glue(shader_dir,{packs.view(),work.view(),{}},s,6u*s[10+l]*s[13+l],n/2));
      ok(b->queue().submit(*recordings.back()));
    }
    enqueue(*b,*networks[l+1],tensor(work,zone.x[l],m[l+1].in),tensor(work,zone.y[l],m[l+1].out));
  }
  const auto fs=full_shape(2);const std::vector<BufferView> fv{packs.view(),work.view(),{},rgb.view(),conf.view()};
  dispatch("tfix_conf_full",fv,fs,36*pixels/2,true);
  dispatch("tfix_conf",fv,fs,6*(kTfixConf+1)*l2.plane()/2,true);
  enqueue(*b,*networks[4],tensor(work,zone.conf_in,m[4].in),tensor(work,zone.conf_out,m[4].out));
  dispatch("tfix_blend",fv,fs,3*pixels/2,true);
  dispatch("tfix_half_out",fv,fs,12*pixels/2,true);
  finish(*b);
  // Aucun transfert entre étapes ; D2H des deux sorties après la timeline finale uniquement.
  Bytes n(6*pixels),r(2*rgb_elements);
  ok(download(b->context(),b->memory(),work,2*zone.net_out,n));finite(n);write(net_out,n);
  ok(download(b->context(),b->memory(),work,2*zone.elements,r));finite(r);write(rgb_out,r);
  std::cout<<"PASS fenetre Vulkan S1 stock resident, recordings="<<recordings.size()<<" deux dispatchs flot additionnels, sans transfert inter-stage ni chrono\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
