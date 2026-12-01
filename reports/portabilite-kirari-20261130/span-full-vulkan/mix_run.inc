// Included by a private wrapper around vkgraph-full. Compile only until explicit GPU authorization.
#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/vulkan/backend/net_gate.h"
#include "prepare/sha256.h"

std::string raw_sha(std::span<const std::byte> v) {
  return kirari::prepare::sha256_hex({reinterpret_cast<const char*>(v.data()),v.size()});
}

int main(int argc,char** argv) try {
  // The wrapper/owner holds both external GPU locks. No product cache or tuned choice is edited.
  need(argc==9||argc==10,"mix-vkgraph --authorized-owner ARTIFACT CELL CACHE INPUT OUTPUT REPS [EXPECT]");
  need(std::string_view(argv[1])=="--authorized-owner","autorisation spécifique nécessaire");
  const fs::path artifact_path=argv[2],cache=argv[4],input=argv[5],output=argv[6];
  const std::string_view cell=argv[3];
  need(cell=="base"||cell=="mix4"||cell=="mix8","cellule inconnue");
  // argv[7] is an explicit recipe id to prevent accidental calls with the older vkgraph CLI.
  need(std::string_view(argv[7])=="strict-v1","recette stricte requise");
  const int reps=std::stoi(argv[8]);
  need((reps==0&&argc==9)||(reps==10&&argc==10),"qualité seule ou service après admission");
  need(!fs::exists(output),"sortie neuve");
  const auto scratch=fs::weakly_canonical(output.parent_path().parent_path());
  need(scratch.parent_path()==fs::path("/dev/shm")&&scratch.filename().string().starts_with("kirari-span-mix-")&&
       output.parent_path().filename()==cell&&cache.parent_path()==output.parent_path()&&cache.filename()=="cache",
       "scratch privé de cellule uniquement");
  const auto model=take(net::read_file(artifact_path));
  need(raw_sha(model)=="9964f00d2d35acd6284e26fde171280d9b036911597754f3628ad3dbd6718574",
       "artefact réellement lu différent du témoin");
  auto data=take(net::deserialize(model));
  constexpr auto expected_sha="b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c";
  need(data.model_sha256==expected_sha&&data.fp16,"artefact modèle exact");
  const auto spec=find("span-full-balanced-1080p");
  graph_contract(data.graph,spec);
  fs::create_directories(cache);
  BackendInit init{.cache_dir=cache,.log=[](BackendLogLevel,std::string_view msg){std::cout<<"backend "<<msg<<std::endl;}};
  auto backend=take(VulkanBackend::create(init,BackendOptions{.autotune=false,.strict_precision=true}));
  constexpr std::array<std::uint8_t,16> expected_uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,
                                                     0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  auto caps=backend->capabilities();
  need(caps.device_name=="NVIDIA GeForce RTX 4070 Ti"&&backend->context().uuid()==expected_uuid&&caps.fp16,
       "RTX UUID");
  const auto& profile=backend->profile();
  need(profile.target.matrix_f16_acc&&profile.key==data.device_key,"profil exact et acc16 nécessaire");
  auto original=take(net::verify_artifact(data,profile));
  need(original.dispatches.size()==36,"recette témoin exacte");
  auto selected=data.choices;
  std::size_t changes=0;
  for(std::size_t k=0;k<data.graph.nodes.size();++k){
    const auto& n=data.graph.nodes[k];
    if(n.op!=ir::OpKind::Conv)continue;
    const bool relu12=n.name.find("/c1_r/")!=std::string::npos||n.name.find("/c2_r/")!=std::string::npos;
    const bool b36=n.name.starts_with("/block_3/")||n.name.starts_with("/block_6/");
    const bool c1=n.name.starts_with("/block_")&&n.name.find("/c1_r/")!=std::string::npos;
    if((cell=="mix4"&&b36&&relu12)||(cell=="mix8"&&c1)){
      need(selected[k].variant=="coopmat"&&selected[k].tuning==std::vector<std::uint32_t>{4,8,0,0,1},
           "géométrie différente du témoin");
      auto candidate=selected[k];candidate.variant="coopmat_acc16";
      auto options=take(net::candidates(data.graph,k,profile.target));
      need(std::ranges::find(options,candidate)!=options.end(),"acc16 non proposé par profil réel");
      selected[k]=std::move(candidate);++changes;
      std::cout<<"change "<<k<<' '<<n.name<<" coopmat→coopmat_acc16 même halo\n";
    }
  }
  need(changes==(cell=="base"?0U:cell=="mix4"?4U:8U),"nombre de changements");
  // Dedicated non-persistent pipeline cache, same context/queue and exact gate as product RC11.
  // Do not turn a candidate into player artifact, and do not accept a gate fallback as the candidate.
  auto pipelines=take(PipelineCache::create(backend->context()));
  auto gated=take(net::gate_network(backend->context(),backend->memory(),*pipelines,data.graph,selected,
                                    profile.target,{},true));
  std::cout<<"strict gate floor="<<gated.floor_db<<" candidate="<<gated.db<<" fallback="<<gated.fallback
           <<" against_float="<<gated.against_float<<std::endl;
  need(gated.against_float&&gated.fallback.empty()&&gated.choices==selected,"garde stricte originale refusée");
  auto selected_program=take(net::lower(data.graph,selected,profile.target));
  program(selected_program);
  auto net_engine=take(net::NetEngine::create(backend->context(),backend->memory(),*pipelines,
                                            std::move(data.graph),std::move(selected_program)));
  auto engine=std::make_unique<VulkanEngine>(std::move(net_engine));
  auto in=take(backend->alloc_tensor(TensorType::F16,spec.in));
  auto out=take(backend->alloc_tensor(TensorType::F16,spec.out));
  std::array<Tensor,1> inputs{in->tensor()},outputs{out->tensor()};
  const auto src=read(input,bytes(spec.in));
  need(raw_sha(src)=="8c8b55645d1aec50a10d960b8f278f20fe2bfbbdf3ffc3eeef58cca7c41d137f","image différente");
  upload(*backend,inputs[0],src);
  Payload poison(bytes(spec.out),std::byte{0xff});
  const auto dispatch=[&]{ok(backend->enqueue(*engine,inputs,outputs));finish(*backend);};
  upload(*backend,outputs[0],poison);dispatch();auto first=download(*backend,outputs[0],bytes(spec.out));finite(first);
  upload(*backend,outputs[0],poison);dispatch();auto repeat=download(*backend,outputs[0],bytes(spec.out));finite(repeat);
  need(first==repeat,"rejeu non identique");
  if(reps){
    need(first==read(argv[9],bytes(spec.out)),"sortie différente de la qualité précédente");
    for(int k=0;k<3;++k)dispatch();
    const fs::path timing=output.string()+".times.csv";need(!fs::exists(timing),"temps déjà présents");
    std::ofstream f(timing);f<<"sample,service_ms\n";
    for(int k=0;k<reps;++k){auto before=std::chrono::steady_clock::now();dispatch();
      f<<k<<','<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-before).count()<<'\n';}
    need(bool(f),"temps non écrits");
    repeat=download(*backend,outputs[0],bytes(spec.out));finite(repeat);need(first==repeat,"sortie après temps différente");
  }
  need(download(*backend,inputs[0],bytes(spec.in))==src,"entrée mutée");
  need(engine->net().recordings()==1,"enregistrement non réutilisé");
  write(output,first);finish(*backend);
  std::cout<<"PASS strict gate; exact input/replay; double readback; cell="<<cell<<" reps="<<reps<<std::endl;
  return 0;
}catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
