// CPU only: retune only the 24 exact SPAN full-accumulation tile choices, never copy a public artifact.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu/ir/graph.h"
#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/net_lower.h"

namespace net=kirari::gpu::vk::net;
namespace ir=kirari::gpu::ir;
void need(bool x,const char* why){if(!x)throw std::runtime_error(why);}
template<class T>T take(std::expected<T,kirari::Refusal> r){if(!r)throw std::runtime_error(r.error().detail);return std::move(*r);}

int main(int argc,char** argv)try{
  need(argc==4,"local public-origin candidate");
  auto a=take(net::deserialize(take(net::read_file(argv[1]))));const auto p=take(net::deserialize(take(net::read_file(argv[2]))));
  need(a.model_id==p.model_id && a.model_sha256==p.model_sha256 && a.device_key==p.device_key && a.fp16 && p.fp16 && a.lowering==p.lowering,"identity");
  const auto graph_only=[](net::ArtifactData v){v.choices.clear();v.dispatches.clear();v.shaders.clear();v.notice={};return net::serialize(v);};
  need(graph_only(a)==graph_only(p)&&a.choices.size()==37&&p.choices.size()==37,"exact graph/weights and shape");
  net::Target target{};target.f16_storage=true;target.f16_math=true;target.matrix_units=true;target.matrix_first=true;target.matrix_f16_acc=true;
  target.subgroup_size=32;target.subgroup_min=32;target.subgroup_max=32;target.max_shared_memory=49152;target.max_workgroup_invocations=1024;target.max_push_constants=256;
  std::vector<std::uint32_t> matching;
  for(auto align:{4U,8U,16U,32U,64U,128U,256U}){target.storage_alignment=align;auto trial=net::lower(a.graph,a.choices,target);if(trial&&trial->dispatches==a.dispatches)matching.push_back(align);}
  need(!matching.empty(),"local artifact lowering not reproduced");
  auto choices=a.choices;std::size_t changed=0;
  for(std::size_t i=0;i<choices.size();++i){
    const auto& n=a.graph.nodes[i];
    const bool body=n.op==ir::OpKind::Conv && n.name.starts_with("/block_") &&
      (n.name.find("/c1_r/")!=std::string::npos||n.name.find("/c2_r/")!=std::string::npos||n.name.find("/c3_r/")!=std::string::npos);
    if(!body)continue;
    need(choices[i].variant=="coopmat"&&p.choices[i].variant=="coopmat"&&choices[i].tuning==std::vector<std::uint32_t>{4,4,0,0,1}&&p.choices[i].tuning==std::vector<std::uint32_t>{4,8,0,0,1},"body exactly 4x4 to 4x8 full precision");
    choices[i].tuning[1]=8; ++changed;std::cout<<"choice\t"<<i<<'\t'<<n.name<<"\t4,4,0,0,1\t4,8,0,0,1\n";
  }
  need(changed==24,"exactly 24 changes");
  std::vector<net::Dispatch> candidate_dispatches;
  for(auto align:matching){
    target.storage_alignment=align;
    for(std::size_t i=0;i<choices.size();++i){auto options=take(net::candidates(a.graph,i,target));need(std::ranges::find(options,choices[i])!=options.end(),"candidate choice not enumerated");}
    auto candidate=take(net::lower(a.graph,choices,target));need(candidate.dispatches.size()==a.dispatches.size(),"dispatch count");
    if(candidate_dispatches.empty())candidate_dispatches=candidate.dispatches;else need(candidate_dispatches==candidate.dispatches,"candidate differs among matching alignment hypotheses");
  }
  std::cout<<"matching_alignments\t";for(auto align:matching)std::cout<<align<<',';std::cout<<'\n';
  a.choices=std::move(choices);a.dispatches=std::move(candidate_dispatches);a.shaders=net::shader_hashes(a.dispatches);
  need(graph_only(a)==graph_only(p),"candidate graph changed");
  const auto path=std::filesystem::path(argv[3]);need(!std::filesystem::exists(path),"candidate already exists");
  if(auto ok=net::write_file(path,net::serialize(a));!ok)throw std::runtime_error(ok.error().detail);
  std::cout<<"CPU_CANDIDATE\t24\t"<<a.dispatches.size()<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<"REFUS "<<e.what()<<'\n';return 1;}
