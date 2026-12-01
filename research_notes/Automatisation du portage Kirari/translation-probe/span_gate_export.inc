// Included in a private TU immediately after authentic net_gate.cpp and vkgraph-full.
// This executable never runs during preparation. Only the owner may reserve the GPU.
#include "gpu/vulkan/backend/net_artifact.h"
#include "prepare/sha256.h"
#include <iomanip>
#include <set>

std::string sha_bytes(std::span<const std::byte> v) {
  return kirari::prepare::sha256_hex({reinterpret_cast<const char*>(v.data()),v.size()});
}

int main(int argc,char** argv) try {
  const bool cpu=argc==3 && std::string_view(argv[1])=="--verify-artifact-cpu";
  need(cpu || (argc==4 && std::string_view(argv[1])=="--authorized-owner"), "gate-export --authorized-owner ARTIFACT DIR ou --verify-artifact-cpu ARTIFACT");
  const fs::path artifact=argv[2];
  const auto raw=take(net::read_file(artifact));
  need(sha_bytes(raw)=="9964f00d2d35acd6284e26fde171280d9b036911597754f3628ad3dbd6718574","cache exact");
  auto data=take(net::deserialize(raw));
  need(data.model_sha256=="b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c" && data.fp16,"modèle exact");
  graph_contract(data.graph,find("span-full-balanced-1080p"));
  if(cpu){
    // Inferred synthetic target only: actual driver/profile and UUID are required again on GPU.
    DeviceProfile p{};p.key=data.device_key;
    auto& t=p.target;t.f16_storage=true;t.f16_math=true;t.matrix_units=true;t.matrix_first=true;t.matrix_f16_acc=true;
    t.subgroup_size=32;t.subgroup_min=32;t.subgroup_max=32;t.max_shared_memory=49152;t.max_workgroup_invocations=1024;t.max_push_constants=256;
    const std::set<std::string> admissible{"net_conv","net_conv_f16","net_conv_coopmat_f16","net_depth_space","net_depth_space_f16"};
    std::size_t verified=0;
    for(auto alignment:{4u,8u,16u,32u,64u,128u,256u}){
      t.storage_alignment=alignment;
      auto original=net::verify_artifact(data,p);
      if(!original)continue;
      need(original->dispatches.size()==36,"programme exact");
      auto twin=net::float_twin(data.graph);
      auto ref=take(net::reference_choices(data.graph,t));
      auto tref=take(net::reference_choices(twin,t));
      auto base=take(net::lower(data.graph,data.choices,t));
      auto ref_p=take(net::lower(data.graph,ref,t));
      auto twin_p=take(net::lower(twin,tref,t));
      for(const auto* program:{&base,&ref_p,&twin_p})for(const auto& d:program->dispatches)
        need(admissible.contains(std::string(d.shader)),"closure shader inattendue");
      ++verified;
      std::cout<<"PASS verify_artifact CPU align="<<alignment<<" exact 36 dispatchs, gate closure validated\n";
    }
    need(verified==6,"alignments synthétiques historiques 4–128");
    return 0;
  }
  const fs::path out=argv[3];
  need(!fs::exists(out), "scratch neuf");
  fs::create_directories(out/"cache");
  BackendInit init{.cache_dir=out/"cache",.log=[](BackendLogLevel,std::string_view m){std::cout<<m<<std::endl;}};
  auto backend=take(VulkanBackend::create(init,BackendOptions{.autotune=false,.strict_precision=true}));
  constexpr std::array<std::uint8_t,16> uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  auto caps=backend->capabilities();
  need(caps.device_name=="NVIDIA GeForce RTX 4070 Ti" && backend->context().uuid()==uuid && caps.fp16,"RTX UUID");
  const auto& profile=backend->profile();
  need(profile.key==data.device_key,"profil exact");
  auto original=take(net::verify_artifact(data,profile));
  need(original.dispatches.size()==36,"36 dispatchs témoin");
  auto pipelines=take(PipelineCache::create(backend->context()));
  const auto& graph=data.graph;
  auto twin=net::float_twin(graph);
  auto twin_choices=take(net::reference_choices(twin,profile.target));
  auto input=take(net::upload_inputs(backend->context(),backend->memory(),twin,true));
  auto truth=take(net::run_once(backend->context(),backend->memory(),*pipelines,twin,twin_choices,profile.target,input));
  input.clear();
  auto drawn=net::gate_bytes(graph.tensors[graph.inputs[0]]);
  write(out/"gate-input.f16",drawn);
  auto half_input=take(net::upload_inputs(backend->context(),backend->memory(),graph,true));
  auto ref_choices=take(net::reference_choices(graph,profile.target));
  auto reference=take(net::run_once(backend->context(),backend->memory(),*pipelines,graph,ref_choices,profile.target,half_input));
  auto floor=take(net::fidelity_db(graph,reference,twin,truth));
  auto base=take(net::run_once(backend->context(),backend->memory(),*pipelines,graph,data.choices,profile.target,half_input));
  auto base_db=take(net::fidelity_db(graph,base,twin,truth));
  // Both original gate scores must repeat. Do not manufacture a new, more permissive calibration.
  need(std::abs(floor-75.5711)<0.0001 && std::abs(base_db-75.6937)<0.0001,"scores RC11 historiques différents");
  const auto n=ir::storage_bytes(twin.tensors[twin.outputs[0]]);
  need(n==99532800 && truth.buffers[0].mapped()!=nullptr,"sortie jumeau float");
  const auto* p=truth.buffers[0].mapped();
  write(out/"gate-twin.f32",Payload(p,p+n));
  std::cout<<std::fixed<<std::setprecision(8)<<"PASS exact gate floor="<<floor<<" base="<<base_db<<'\n';
  return 0;
} catch (const std::exception& e) {std::cerr<<"REFUS "<<e.what()<<'\n';return 1;}
