// CPU key-only probe, no VkContext creation and no cache mutation.
#include <iostream>
#include <string>
#include <vector>
#include "gpu/vulkan/backend/rife_fused_engine.h"

namespace vk=kirari::gpu::vk;
int main(int argc,char** argv){
  if(argc!=13)return 2;
  const auto make=[&](bool motion,int begin){vk::RifeFusedKey k{.height=1088,.width=1920,.motion=motion,.warp=kirari::kernels::RifeWarp::Bilinear,.plan={.blocks=5,.reduce={8,8,4,2,1}}};for(int i=0;i<6;++i)k.artifacts.emplace_back(argv[begin+i]);return k;};
  auto image=make(false,1),motion=make(true,7);auto ik=vk::rife_fused_artifact_key(image),mk=vk::rife_fused_artifact_key(motion);
  if(ik==mk || !ik.starts_with("rife-fused-vk-mixed-dual-v1:1088x1920:image:") || !mk.starts_with("rife-fused-vk-mixed-dual-v1:1088x1920:motion:") ||
     vk::rife_fused_artifact_key_parse(ik)!=image || vk::rife_fused_artifact_key_parse(mk)!=motion)return 3;
  for(int i=0;i<6;++i){const auto j=static_cast<std::size_t>(i);if((image.artifacts[j]==motion.artifacts[j])!=(i!=3))return 4;}
  auto old=ik;old.replace(0,std::string("rife-fused-vk-mixed-dual-v1:").size(),"rife-fused-vk-mixed-wide-v1:");if(vk::rife_fused_artifact_key_parse(old))return 5;
  old=mk;old.replace(0,std::string("rife-fused-vk-mixed-dual-v1:").size(),"rife-fused-vk-mixed-motion-b2-v1:");if(vk::rife_fused_artifact_key_parse(old))return 6;
  std::cout<<"image\t"<<ik<<'\n'<<"motion\t"<<mk<<'\n'<<"PASS mode and exact distinct B2 key; five shared paths; old namespaces refused\n";return 0;
}
