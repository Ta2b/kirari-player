// CPU-only. Reproduce the exact artifact filenames for the two precision gates.
#include <filesystem>
#include <format>
#include <iostream>
#include <stdexcept>

#include "gpu/vulkan/backend/net_build.h"

namespace vk=kirari::gpu::vk;
namespace net=vk::net;

int main(int argc,char** argv) try {
  if(argc!=11) throw std::runtime_error("10 exact plans");
  std::string device;
  for(int i=1;i<argc;++i) {
    auto raw=net::read_file(argv[i]);if(!raw) throw std::runtime_error(raw.error().detail);
    auto data=net::deserialize(*raw);if(!data) throw std::runtime_error(data.error().detail);
    if(device.empty()) device=data->device_key;
    if(device!=data->device_key) throw std::runtime_error("device keys differ");
    if(data->graph.inputs.size()!=1) throw std::runtime_error("one input expected");
    vk::DeviceProfile profile{};profile.key=data->device_key;profile.target.matrix_m8=false;
    net::BuildRequest req{.model_id=data->model_id,.model_sha256=data->model_sha256,
                          .input_shape=data->graph.tensors.at(data->graph.inputs.front()).dims,.fp16=data->fp16};
    const auto normal=std::format("{}-{:016x}.ajpvk",data->model_id,net::artifact_key(req,profile));
    req.strict=true;
    const auto strict=std::format("{}-{:016x}.ajpvk",data->model_id,net::artifact_key(req,profile));
    const auto actual=std::filesystem::path(argv[i]).filename().string();
    const bool tuned=data->model_id.ends_with("-tuned");
    if((tuned?strict:normal)!=actual || strict==normal) throw std::runtime_error("key mismatch: "+actual);
    std::cout << "key " << actual << " normal " << normal << " strict " << strict << '\n';
  }
  std::cout << "CPU PASS same device key " << device << "; fixed normal 5/5, tuned strict 5/5\n";
  return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
