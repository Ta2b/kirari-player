// Inspection CPU seule de la provenance du cache SPAN : aucun appel Vulkan.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/vulkan/backend/net_gate.h"
#include "gpu/vulkan/backend/net_lower.h"
#include "kirari_vk_backend_spirv.h"

namespace net=kirari::gpu::vk::net;
int main(int argc,char** argv) try {
  const bool plan=argc==3&&std::string_view(argv[1])=="--plan";
  if(argc!=2&&!plan)throw std::runtime_error("artifact path required");
  if(std::string_view(argv[1])=="--table"){
    for(const auto& s:net::spirv::shaders())
      std::cout<<s.name<<'\t'<<std::hex<<std::setfill('0')<<std::setw(16)<<net::spirv_hash(s.words)<<std::dec<<'\t'<<s.words.size_bytes()<<'\n';
    return 0;
  }
  std::ifstream f(argv[plan?2:1],std::ios::binary|std::ios::ate);
  const auto size=f.tellg();if(!f||size<=0||size>16*1024*1024)throw std::runtime_error("artifact size");
  std::vector<std::byte> bytes(static_cast<std::size_t>(size));f.seekg(0);
  if(!f.read(reinterpret_cast<char*>(bytes.data()),size))throw std::runtime_error("read artifact");
  auto art=net::deserialize(bytes);if(!art)throw std::runtime_error(art.error().detail);
  if(plan){
    // Même profil CPU synthétique que choice_plan, alignment déduit d'un abaissement exactement égal à l'artefact.
    net::Target t{};t.f16_storage=true;t.f16_math=true;t.matrix_units=true;t.matrix_first=true;t.matrix_f16_acc=true;
    t.subgroup_size=32;t.subgroup_min=32;t.subgroup_max=32;t.max_shared_memory=49152;t.max_workgroup_invocations=1024;t.max_push_constants=256;
    std::vector<std::uint32_t> matches;
    for(auto alignment:{4u,8u,16u,32u,64u,128u,256u}){
      t.storage_alignment=alignment;auto p=net::lower(art->graph,art->choices,t);if(p&&p->dispatches==art->dispatches)matches.push_back(alignment);
    }
    if(matches.empty())throw std::runtime_error("no CPU profile matches artifact");
    for(auto align:matches){
      t.storage_alignment=align;
      auto list=[&](std::string_view label,const auto& graph,const auto& choices){
        auto p=net::lower(graph,choices,t);if(!p)throw std::runtime_error(p.error().detail);
        std::map<std::string,unsigned> counts;for(const auto& d:p->dispatches)++counts[d.shader];
        for(const auto& [shader,n]:counts)std::cout<<align<<'\t'<<label<<'\t'<<shader<<'\t'<<n<<'\n';
      };
      const auto& g=art->graph;auto ref=net::reference_choices(g,t);if(!ref)throw std::runtime_error(ref.error().detail);
      list("reference",g,*ref);list("base",g,art->choices);
      auto twin=net::float_twin(g);auto twin_ref=net::reference_choices(twin,t);if(!twin_ref)throw std::runtime_error(twin_ref.error().detail);
      list("float-twin",twin,*twin_ref);
      for(const auto label:{"mix4","mix8"}){
        auto choices=art->choices;unsigned changed=0;
        for(std::size_t k=0;k<g.nodes.size();++k){const auto& node=g.nodes[k];
          if(node.op!=kirari::gpu::ir::OpKind::Conv)continue;
          const bool relu=node.name.find("/c1_r/")!=std::string::npos||node.name.find("/c2_r/")!=std::string::npos;
          const bool b36=node.name.starts_with("/block_3/")||node.name.starts_with("/block_6/");
          const bool c1=node.name.starts_with("/block_")&&node.name.find("/c1_r/")!=std::string::npos;
          if((std::string_view(label)=="mix4"&&b36&&relu)||(std::string_view(label)=="mix8"&&c1)){
            if(choices[k].variant!="coopmat")throw std::runtime_error("base variant differs");
            choices[k].variant="coopmat_acc16";++changed;
          }
        }
        if(changed!=(std::string_view(label)=="mix4"?4u:8u))throw std::runtime_error("wrong mix size");
        list(label,g,choices);list("full-precision",g,net::full_precision(choices,*ref));
      }
    }
    return 0;
  }
  for(const auto& h:art->shaders){
    const auto words=net::spirv::words(h.shader);const auto hash=net::spirv_hash(words);
    std::cout<<h.shader<<'\t'<<std::hex<<std::setfill('0')<<std::setw(16)<<h.hash<<'\t'<<std::setw(16)<<hash
             <<std::dec<<'\t'<<words.size_bytes()<<'\t'<<(h.hash==hash?"MATCH":"DIFFER")<<'\n';
  }
  return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
