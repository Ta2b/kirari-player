// CPU inspection of two serialized RC11 .ajpvk artifacts using the project's exact reader.
#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/ir/graph.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vk=kirari::gpu::vk::net;
namespace ir=kirari::gpu::ir;

vk::ArtifactData read(const char* path){
  std::ifstream f(path,std::ios::binary|std::ios::ate);
  if(!f || f.tellg()<=0)throw std::runtime_error("artifact missing");
  std::vector<std::byte> bytes(static_cast<std::size_t>(f.tellg()));f.seekg(0);
  if(!f.read(reinterpret_cast<char*>(bytes.data()),static_cast<std::streamsize>(bytes.size())))throw std::runtime_error("artifact read");
  auto a=vk::deserialize(bytes);if(!a)throw std::runtime_error(a.error().detail);return std::move(*a);
}

int main(int argc,char** argv){
  if(argc!=3)return 2;
  const auto a=read(argv[1]),b=read(argv[2]);
  if(a.model_id!=b.model_id || a.model_sha256!=b.model_sha256 || a.device_key!=b.device_key || a.fp16!=b.fp16 || a.lowering!=b.lowering)
    throw std::runtime_error("source/device/precision contract changed");
  std::cout<<"identity\t"<<a.model_id<<'\t'<<a.model_sha256<<'\t'<<a.device_key<<'\t'<<std::boolalpha<<a.fp16<<'\t'<<a.lowering<<'\t'<<vk::kArtifactVersion<<'\t'<<ir::format_dims(a.graph.tensors[a.graph.inputs[0]].dims)<<'\n';
  auto graph_only=[](vk::ArtifactData v){v.choices.clear();v.dispatches.clear();v.shaders.clear();v.notice={};return vk::serialize(v);};
  std::cout<<"graph_same\t"<<(graph_only(a)==graph_only(b))<<'\n';
  std::cout<<"choices_same\t"<<(a.choices==b.choices)<<"\t"<<a.choices.size()<<'\t'<<b.choices.size()<<'\n';
  for(std::size_t i=0;i<std::min(a.choices.size(),b.choices.size());++i){
    if(a.choices[i]==b.choices[i])continue;
    std::cout<<"choice\t"<<i<<'\t'<<a.choices[i].variant<<'\t'<<b.choices[i].variant<<'\t';
    for(auto v:a.choices[i].tuning)std::cout<<v<<',';std::cout<<'\t';for(auto v:b.choices[i].tuning)std::cout<<v<<',';std::cout<<'\n';
  }
  std::cout<<"dispatches_same\t"<<(a.dispatches==b.dispatches)<<'\t'<<a.dispatches.size()<<'\t'<<b.dispatches.size()<<'\n';
  for(std::size_t i=0;i<std::min(a.dispatches.size(),b.dispatches.size());++i){const auto& x=a.dispatches[i];const auto& y=b.dispatches[i];
    if(x==y)continue;
    std::cout<<"dispatch\t"<<i<<'\t'<<x.node<<'\t'<<y.node<<'\t'<<x.shader<<'\t'<<y.shader<<'\t';
    for(auto v:x.constants)std::cout<<v<<',';std::cout<<'\t';for(auto v:y.constants)std::cout<<v<<',';std::cout<<'\n';
  }
  std::cout<<"shaders_same\t"<<(a.shaders==b.shaders)<<'\n';
}
