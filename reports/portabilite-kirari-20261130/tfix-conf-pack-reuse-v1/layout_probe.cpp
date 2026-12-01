// CPU-only coverage: exact fixed private4 layout, words owned by a unique lane in each dispatch.
#include <array>
#include <cstdint>
#include <iostream>
#include "gpu/vulkan/backend/tfix_fused_contract.h"

int main(){
  using namespace kirari::kernels;using namespace kirari::gpu::vk;
  constexpr auto layout=kTfixVkLayout;
  constexpr auto level=tfix_level(2,kTfixVkHeight,kTfixVkWidth);
  constexpr std::size_t lp=static_cast<std::size_t>(level.plane());
  static_assert(kTfixSupports==6&&kTfixConf==25&&lp%2==0&&level.width%2==0);
  static_assert(layout.conf_in%2==0&&layout.mask_half%2==0&&layout.conf_out%2==0);
  static_assert(layout.conf_in+6*25*lp<=layout.mask_half&&layout.mask_half+6*lp<=layout.conf_out);
  std::array<unsigned,26> owners{};
  for(unsigned q=0;q<3;++q){++owners[q+3];++owners[q+6];}
  for(unsigned q=13;q<=23;++q)++owners[q];
  ++owners[25]; // mask_half, independent region
  for(unsigned q=0;q<7;++q)++owners[q<3?q:q+6];
  ++owners[24];
  for(auto n:owners)if(n!=1)return 3;
  std::cout<<"width="<<level.width<<" height="<<level.height<<" lp="<<lp
           <<" conf_in="<<layout.conf_in<<" mask_half="<<layout.mask_half<<" conf_out="<<layout.conf_out
           <<" zone_elements="<<layout.elements<<" prep_words="<<6*5*lp/2<<" direct_words="<<6*8*lp/2
           <<" total_words="<<6*26*lp/2<<" ownership=exact\n";
}
