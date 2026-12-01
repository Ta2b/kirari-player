#include "gpu/slang/network.h"

#include <array>
#include <cstddef>
#include <fstream>
#include <span>
#include <vector>

int main(int argc,char** argv) try {
  using namespace c64;
  require(argc==5 && std::string_view(argv[1])=="--authorized-owner","span-slang-quality --authorized-owner PACKAGE INPUT OUTPUT");
  require(!fs::exists(argv[4]),"sortie neuve");
  const auto input=read(argv[3]);
  require(input.size()==12'441'600,"entrée FP16 NCHW 1080p");
  auto plan=balanced::load_plan(argv[2],false,"b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c");
  require(plan.launches.size()==28 && plan.views.at("X").bytes==input.size() && plan.views.at("Y").bytes==49'766'400,
          "plan exact 28 dispatchs NCHW 1080p→4K");
  constexpr std::array<std::uint8_t,16> uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  Device gpu;
  gpu.open(false,true,false,uuid,false,false);
  require(std::string_view(gpu.props.deviceName)=="NVIDIA GeForce RTX 4070 Ti"&&gpu.subgroup==32&&gpu.tile_n==16,"RTX/coopmat exact");
  // Separate outputs on the host, no timestamp query submission or measured repeats.
  balanced::Network network(gpu,plan,1);
  network.initialize(balanced::Endpoints::Host,argv[3]);
  std::vector<std::byte> a(49'766'400,std::byte{0xa5}),b(49'766'400,std::byte{0x5a});
  const auto src=std::span<const std::byte>(reinterpret_cast<const std::byte*>(input.data()),input.size());
  network.execute_host(src,a);
  network.execute_host(src,b);
  require(a==b,"répétition exacte obligatoire");
  std::ofstream f(argv[4],std::ios::binary);
  f.write(reinterpret_cast<const char*>(a.data()),static_cast<std::streamsize>(a.size()));
  require(f.good(),"écriture résultat");
  std::cout<<"PASS 28 dispatchs, double replay bit-exact, no timing\n";
  return 0;
} catch (const std::exception& e) {std::cerr<<"REFUS "<<e.what()<<'\n';return 1;}
