// Contrôle de l'archive calcul de la variante liée ; aucun appel Vulkan.
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "kirari_vk_compute_spirv.h"

int main(int argc,char** argv){
  namespace fs=std::filesystem;using namespace kirari::gpu::vk::spirv;
  if(argc!=3)return 1;
  unsigned added=0,stock=0;
  for(const auto& s:shaders()){
    const bool fresh=s.name.starts_with("tfix_vk_");
    const auto f=fs::path(argv[fresh?1:2])/(std::string(s.name)+".spv");
    if(!fs::exists(f)||fs::file_size(f)!=s.words.size_bytes())return 2;
    std::vector<char> raw(s.words.size_bytes());std::ifstream in(f,std::ios::binary);
    if(!in.read(raw.data(),static_cast<std::streamsize>(raw.size()))||std::memcmp(raw.data(),s.words.data(),raw.size())!=0)return 3;
    const auto q=words(s.name);if(q.data()!=s.words.data()||q.size()!=s.words.size())return 4;
    if(fresh)++added;else ++stock;
  }
  if(added!=8||stock==0)return 5;
  std::cout<<"CPU PASS embedded 8 TFix + "<<stock<<" shaders stock byte-exacts\n";
}
