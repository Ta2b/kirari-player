// Analyse CPU des choix SPAN du lecteur RC11. Pas de VkContext, aucune fonction GPU.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/ir/graph.h"
#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/vulkan/backend/net_gate.h"
#include "gpu/vulkan/backend/net_lower.h"

namespace ir = kirari::gpu::ir;
namespace net = kirari::gpu::vk::net;

void need(bool ok, std::string_view detail) {
  if (!ok) throw std::runtime_error(std::string(detail));
}
template<class T> T take(std::expected<T, kirari::Refusal> r) {
  if (!r) throw std::runtime_error(r.error().detail);
  return std::move(*r);
}

std::string choice(const net::KernelChoice& c) {
  std::string out = c.variant + ":";
  for (auto n : c.tuning) out += std::to_string(n) + ",";
  return out;
}

std::string dims(const ir::Dims& d) {
  std::string out;
  for (auto x : d) out += (out.empty() ? "" : "x") + std::to_string(x);
  return out;
}

std::uint64_t mul(std::initializer_list<std::int64_t> dims) {
  std::uint64_t n = 1;
  for (auto x : dims) { need(x > 0,"shape"); n *= static_cast<std::uint64_t>(x); }
  return n;
}

int main(int argc, char** argv) try {
  need(argc == 3, "choice_plan ARTIFACT SOURCE_SHA");
  std::ifstream f(argv[1],std::ios::binary|std::ios::ate);
  need(bool(f),"artefact absent");
  const auto size=f.tellg(); need(size>0&&size<16*1024*1024,"taille artefact");
  std::vector<std::byte> bytes(static_cast<std::size_t>(size));f.seekg(0);
  need(bool(f.read(reinterpret_cast<char*>(bytes.data()),size)),"lecture artefact");
  auto a=take(net::deserialize(bytes));
  need(a.model_sha256==argv[2]&&a.fp16&&a.choices.size()==a.graph.nodes.size(),"identité SPAN");
  const auto& g=a.graph;
  net::Target t{};t.f16_storage=true;t.f16_math=true;t.matrix_units=true;t.matrix_first=true;
  t.matrix_f16_acc=true;t.subgroup_size=32;t.subgroup_min=32;t.subgroup_max=32;
  t.max_shared_memory=49152;t.max_workgroup_invocations=1024;t.max_push_constants=256;
  // The actual minStorageBufferOffsetAlignment is not in the human log. Resolve only by reproducing
  // the serialized dispatches CPU-side, never by guessing a physical limit and publishing an artifact.
  std::vector<std::uint32_t> matching_alignment;
  for (auto alignment : {4U,8U,16U,32U,64U,128U,256U}) {
    t.storage_alignment=alignment;
    auto trial=net::lower(g,a.choices,t);
    if (trial&&trial->dispatches==a.dispatches) matching_alignment.push_back(alignment);
  }
  need(!matching_alignment.empty(),"aucun alignement CPU ne reproduit le témoin lecteur");
  t.storage_alignment=matching_alignment.back();
  std::cout<<"MATCH_ALIGN\t";for(auto n:matching_alignment)std::cout<<n<<',';std::cout<<'\n';
  // Same graph, only candidate enumeration without matrix capability exposes the existing scalar Winograd.
  auto scalar=t;scalar.matrix_units=false;scalar.matrix_first=false;scalar.matrix_f16_acc=false;
  auto actual=take(net::lower(g,a.choices,t));
  need(actual.dispatches==a.dispatches,"l'abaissement CPU ne reproduit pas le témoin lecteur");
  std::cout<<"ARTIFACT\t"<<a.model_id<<'\t'<<a.model_sha256<<'\t'<<a.device_key<<'\t'<<a.lowering<<'\n';
  std::cout<<"NODE\tindex\tname\tweight\toutput\tepi_act\tgate\tresidual\tacc16_same\twino_ada\twino_nomatrix\tactual\tmac_direct\toutput_bytes\n";
  auto mix4=a.choices,mix8=a.choices,wino4=a.choices;
  std::uint64_t total=0,m4=0,m8=0,wm4=0,activation_writes=0;
  std::size_t n4=0,n8=0,nw=0,eligible_wino=0,eligible_wino_ada=0;
  for (std::size_t k=0;k<g.nodes.size();++k) {
    const auto& n=g.nodes[k];
    if (n.op!=ir::OpKind::Conv) continue;
    const auto& attrs=std::get<ir::ConvAttrs>(n.attrs);
    const auto& weights=g.tensors[n.inputs[ir::kConvW]];
    const auto& output=g.tensors[n.outputs[0]];
    const auto y=ir::conv_result_dims(output.dims,attrs.epilogue);
    const auto& w=weights.dims;
    need(y.size()==4&&w.size()==4,"conv rang");
    const auto mac=mul({y[0],y[1],y[2],y[3],w[1],w[2],w[3]});total+=mac;
    const auto storage=ir::storage_bytes(output);activation_writes+=storage;
    const auto options=take(net::candidates(g,k,t));
    const auto alternatives=take(net::candidates(g,k,scalar));
    const auto has_wino=[](const auto& list){return std::ranges::any_of(list,[](const auto& c){return c.variant=="winograd";});};
    const bool wa=has_wino(options),wn=has_wino(alternatives);
    eligible_wino+=wn;eligible_wino_ada+=wa;
    auto reduced=a.choices[k];reduced.variant="coopmat_acc16";
    const bool exact_acc16=a.choices[k].variant=="coopmat" && std::ranges::find(options,reduced)!=options.end();
    const bool relu12=n.name.find("/c1_r/")!=std::string::npos||n.name.find("/c2_r/")!=std::string::npos;
    const bool chosen_blocks=n.name.starts_with("/block_3/")||n.name.starts_with("/block_6/");
    const bool c1=n.name.starts_with("/block_")&&n.name.find("/c1_r/")!=std::string::npos;
    // Fixed, predeclared subset: C1/C2 of blocks 3 and 6; challenger only C1 of all eight blocks.
    // Keep all C3/gate/stem/cat/to_pixel at the actually accepted precision/layout/geometry.
    if (chosen_blocks&&relu12) {
      need(exact_acc16,"pas de variante acc16 à géométrie identique pour mix4");
      mix4[k]=reduced;n4++;m4+=mac;
      const net::KernelChoice candidate{.variant="winograd",.tuning={2,64}};
      need(wn&&std::ranges::find(alternatives,candidate)!=alternatives.end(),"pas de Winograd scalaire F32 ciblé");
      wino4[k]=candidate;nw++;wm4+=mac;
    }
    if (c1) {
      need(exact_acc16,"pas de variante acc16 à géométrie identique pour mix8");
      mix8[k]=reduced;n8++;m8+=mac;
    }
    std::cout<<"NODE\t"<<k<<'\t'<<n.name<<'\t'<<dims(w)<<'\t'<<dims(y)<<'\t'
             <<static_cast<int>(attrs.epilogue.act)<<'\t'<<attrs.epilogue.gate<<'\t'<<attrs.epilogue.residual
             <<'\t'<<exact_acc16<<'\t'<<wa<<'\t'<<wn<<'\t'<<choice(a.choices[k])<<'\t'<<mac<<'\t'<<storage<<'\n';
  }
  need(n4==4&&n8==8&&nw==4,"blocs attendus non retrouvés");
  std::cout<<"TOTAL\t"<<g.nodes.size()<<'\t'<<actual.dispatches.size()<<'\t'<<total<<'\t'<<activation_writes
           <<'\t'<<eligible_wino_ada<<'\t'<<eligible_wino<<'\n';
  const auto report=[&](std::string_view id,const std::vector<net::KernelChoice>& choices,std::uint64_t count){
    const auto p=take(net::lower(g,choices,t));
    std::map<std::string,std::size_t> histogram;
    for(const auto& d:p.dispatches)++histogram[d.shader];
    std::cout<<"CELL\t"<<id<<'\t'<<p.dispatches.size()<<'\t'<<p.scratch_bytes<<'\t'<<count;
    for(const auto& [name,num]:histogram)std::cout<<'\t'<<name<<':'<<num;
    std::cout<<'\n';
    for(std::size_t k=0;k<choices.size();++k) if(choices[k]!=a.choices[k])
      std::cout<<"CHANGE\t"<<id<<'\t'<<k<<'\t'<<g.nodes[k].name<<'\t'<<choice(a.choices[k])<<'\t'<<choice(choices[k])<<'\n';
  };
  report("accepted-reader",a.choices,0);
  report("mixed-b3b6-c1c2",mix4,m4);
  report("mixed-c1-all",mix8,m8);
  report("scalar-wino-b3b6-c1c2",wino4,wm4);
  return 0;
} catch(const std::exception& e) {std::cerr<<"REFUS "<<e.what()<<'\n';return 2;}
