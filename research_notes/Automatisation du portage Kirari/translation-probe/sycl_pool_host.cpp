// Host wrapper only. The exact generated SYCLomatic kernel and its launcher are
// included unmodified from POOL_SOURCE. No hand-written device code here.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/info/device.hpp>
#include POOL_SOURCE

namespace fs=std::filesystem;
using Bytes=std::vector<std::byte>;
void need(bool x,const char* why){if(!x)throw std::runtime_error(why);}
Bytes read(const fs::path& p){Bytes b(fs::file_size(p));std::ifstream f(p,std::ios::binary);need(bool(f.read(reinterpret_cast<char*>(b.data()),static_cast<std::streamsize>(b.size()))),"read");return b;}
void write(const fs::path& p,const Bytes& b){need(!fs::exists(p),"new output");std::ofstream f(p,std::ios::binary);f.write(reinterpret_cast<const char*>(b.data()),static_cast<std::streamsize>(b.size()));f.close();need(f.good(),"write");}
struct Usm {
    sycl::queue& q;sycl::half* p;
    Usm(sycl::queue& q_,std::size_t n):q(q_),p(sycl::malloc_device<sycl::half>(n,q)){need(p!=nullptr,"USM allocation");}
    ~Usm(){try{q.wait();sycl::free(p,q);}catch(...) {}}
    Usm(const Usm&)=delete;Usm& operator=(const Usm&)=delete;
};

int main(int argc,char** argv) try {
    if(argc==2&&std::string_view(argv[1])=="--help"){
      std::cout<<"sycl_pool CUDA|level_zero INPUT SHAPE REF OUT quality|bench\n";return 0;
    }
    need(argc==7,"args");const std::string backend=argv[1],mode=argv[6];need((backend=="CUDA"||backend=="level_zero")&&(mode=="quality"||mode=="bench"),"mode");
    const auto wanted=backend=="CUDA"?sycl::backend::ext_oneapi_cuda:sycl::backend::ext_oneapi_level_zero;
    std::vector<sycl::device> devices;for(const auto& d:sycl::device::get_devices(sycl::info::device_type::gpu))if(d.get_backend()==wanted)devices.push_back(d);
    need(devices.size()==1,"exact one requested GPU backend, no fallback");auto device=devices.front();
    const auto name=device.get_info<sycl::info::device::name>();need(device.has(sycl::aspect::fp16)&&device.has(sycl::aspect::usm_device_allocations),"FP16/device USM unavailable");
    if(backend=="CUDA"){
      constexpr std::array<unsigned char,16> expected={0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
      need(name.find("NVIDIA GeForce RTX 4070 Ti")!=std::string::npos&&device.has(sycl::aspect::ext_intel_device_info_uuid),"CUDA RTX exact required");
      const auto uuid=device.get_info<sycl::ext::intel::info::device::uuid>();need(uuid==expected,"CUDA UUID");
    }
    std::cout<<"backend\t"<<backend<<"\ndevice\t"<<name<<'\n';
    auto input=read(argv[2]),shape=read(argv[3]),ref=read(argv[4]);need(shape.size()==32,"shape contract");std::array<std::uint32_t,8> dims{};std::memcpy(dims.data(),shape.data(),32);
    auto plane=std::uint64_t(dims[0])*dims[1];need(dims[7]==1&&dims[2]==0&&plane&&ref.size()==6*plane&&input.size()>=24*plane,"pool contract");
    auto handler=[](sycl::exception_list errors){for(const auto& e:errors)std::rethrow_exception(e);};
    sycl::queue q(device,handler,sycl::property_list{sycl::property::queue::in_order{},sycl::property::queue::enable_profiling{}});
    Usm x(q,input.size()/2),y(q,ref.size()/2);Bytes poison(ref.size(),std::byte{0x7e}),actual(ref.size());
    q.memcpy(x.p,input.data(),input.size()).wait_and_throw();q.memcpy(y.p,poison.data(),poison.size()).wait_and_throw();
    const auto submit=[&](){
      need(static_cast<int>(launch_pool(x.p,y.p,static_cast<int>(dims[1]),static_cast<int>(dims[0]),&q))==0,"translated launcher error");
      auto event=q.ext_oneapi_get_last_event();need(event.has_value(),"generated launch event unavailable");return *event;
    };
    submit().wait_and_throw();q.wait_and_throw();q.memcpy(actual.data(),y.p,actual.size()).wait_and_throw();write(argv[5],actual);need(actual==ref,"oracle exact");
    std::cout<<"QUALITY exact "<<actual.size()/2<<" codes\n";
    if(mode=="bench"){
      for(unsigned pass=1;pass<=2;++pass){
        for(unsigned i=0;i<4;++i)submit().wait_and_throw();std::vector<sycl::event> events;
        for(unsigned i=0;i<32;++i)events.push_back(submit());q.wait_and_throw();
        for(auto& e:events){const auto a=e.get_profiling_info<sycl::info::event_profiling::command_start>();const auto b=e.get_profiling_info<sycl::info::event_profiling::command_end>();need(b>a,"profiling timestamp");std::cout<<"gpu_us_"<<pass<<'\t'<<double(b-a)/1000.0<<'\n';}
      }
      q.memcpy(actual.data(),y.p,actual.size()).wait_and_throw();need(actual==ref,"post chrono quality");
    }
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
