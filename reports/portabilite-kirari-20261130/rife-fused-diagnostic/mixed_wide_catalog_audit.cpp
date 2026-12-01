// CPU only. Exact RC11 container reader and compiled shader catalogue.
#include "gpu/vulkan/backend/net_artifact.h"
#include "kirari_vk_backend_spirv.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <set>
#include <vector>

namespace vk=kirari::gpu::vk::net;

vk::ArtifactData read(const char* path){
  std::ifstream f(path,std::ios::binary|std::ios::ate);
  if(!f || f.tellg()<=0)throw std::runtime_error("artifact missing");
  std::vector<std::byte> bytes(static_cast<std::size_t>(f.tellg()));f.seekg(0);
  if(!f.read(reinterpret_cast<char*>(bytes.data()),static_cast<std::streamsize>(bytes.size())))throw std::runtime_error("artifact read");
  auto a=vk::deserialize(bytes);if(!a)throw std::runtime_error(a.error().detail);return std::move(*a);
}

int main(int argc,char** argv){
  if(argc!=2)return 2;
  const auto a=read(argv[1]);
  std::set<std::string> dispatches,names;
  for(const auto& d:a.dispatches)dispatches.insert(d.shader);
  bool good=true;
  for(const auto& sh:a.shaders){
    auto words=vk::spirv::words(sh.shader);const auto local=vk::spirv_hash(words);
    std::cout<<sh.shader<<'\t'<<std::hex<<sh.hash<<'\t'<<local<<'\t'<<std::dec<<words.size()<<'\n';
    good=good && !words.empty() && local==sh.hash && names.insert(sh.shader).second;
  }
  if(names!=dispatches)good=false;
  std::cout<<"catalogue_exact\t"<<std::boolalpha<<good<<'\t'<<names.size()<<'\t'<<dispatches.size()<<'\n';
  return good?0:3;
}
