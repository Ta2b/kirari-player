// Host-only CUDA driver harness. Runs an immutable cubin compiled from the
// exact generated SYCLomatic kernel (or native CUDA witness) without SYCL runtime.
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
#include <cuda.h>

namespace fs=std::filesystem;
using Bytes=std::vector<std::byte>;
void need(bool x,const char* why){if(!x)throw std::runtime_error(why);}
void ok(CUresult rc){if(rc!=CUDA_SUCCESS){const char* name=nullptr;cuGetErrorName(rc,&name);throw std::runtime_error(name?name:"CUDA error");}}
Bytes read(const fs::path& p){Bytes b(fs::file_size(p));std::ifstream f(p,std::ios::binary);need(bool(f.read(reinterpret_cast<char*>(b.data()),static_cast<std::streamsize>(b.size()))),"read");return b;}
void write(const fs::path& p,const Bytes& b){need(!fs::exists(p),"new output");std::ofstream f(p,std::ios::binary);f.write(reinterpret_cast<const char*>(b.data()),static_cast<std::streamsize>(b.size()));f.close();need(f.good(),"write");}
struct Context {
    CUdevice device{};CUcontext context{};
    explicit Context(CUdevice dev):device(dev){ok(cuDevicePrimaryCtxRetain(&context,device));ok(cuCtxSetCurrent(context));}
    ~Context(){cuCtxSetCurrent(nullptr);cuDevicePrimaryCtxRelease(device);}
};
struct Module {CUmodule handle{};explicit Module(const char* path){ok(cuModuleLoad(&handle,path));}~Module(){cuModuleUnload(handle);}};
struct Stream {CUstream handle{};Stream(){ok(cuStreamCreate(&handle,CU_STREAM_NON_BLOCKING));}~Stream(){cuStreamDestroy(handle);}};
struct Buffer {CUdeviceptr ptr{};explicit Buffer(std::size_t n){ok(cuMemAlloc(&ptr,n));}~Buffer(){cuMemFree(ptr);}};
struct Event {CUevent handle{};Event(){ok(cuEventCreate(&handle,CU_EVENT_DEFAULT));}~Event(){cuEventDestroy(handle);}};

int main(int argc,char** argv) try {
    if(argc==2&&std::string_view(argv[1])=="--help"){
      std::cout<<"pool_cubin_driver CUBIN SYMBOL INPUT SHAPE REF OUT quality|bench\n";return 0;
    }
    need(argc==8,"args");const auto mode=std::string_view(argv[7]);need(mode=="quality"||mode=="bench","mode");
    auto input=read(argv[3]),shape=read(argv[4]),ref=read(argv[5]);need(shape.size()==32,"shape contract");std::array<std::uint32_t,8> dims{};std::memcpy(dims.data(),shape.data(),32);
    auto plane=std::uint64_t(dims[0])*dims[1];need(dims[7]==1&&dims[2]==0&&plane&&ref.size()==6*plane&&input.size()>=24*plane,"pool contract");
    int width=static_cast<int>(dims[0]),height=static_cast<int>(dims[1]);
    ok(cuInit(0));int count=0;ok(cuDeviceGetCount(&count));need(count==1,"one exact GPU");CUdevice device{};ok(cuDeviceGet(&device,0));
    CUuuid uuid{};ok(cuDeviceGetUuid(&uuid,device));constexpr std::array<unsigned char,16> expected={0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
    need(std::memcmp(uuid.bytes,expected.data(),expected.size())==0,"GPU UUID");char name[128]{};ok(cuDeviceGetName(name,128,device));need(std::string_view(name)=="NVIDIA GeForce RTX 4070 Ti","GPU name");
    Context context(device);Module module(argv[1]);Stream stream;CUfunction function{};ok(cuModuleGetFunction(&function,module.handle,argv[2]));
    int regs=0,local=0,shared=0,binary=0;ok(cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,function));ok(cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,function));ok(cuFuncGetAttribute(&shared,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,function));ok(cuFuncGetAttribute(&binary,CU_FUNC_ATTRIBUTE_BINARY_VERSION,function));
    need(regs==20&&local==0&&shared==0&&binary==89,"compiled kernel resources differ");std::cout<<"device\t"<<name<<"\nresources\t"<<regs<<'\t'<<local<<'\t'<<shared<<'\t'<<binary<<'\n';
    Buffer x(input.size()),y(ref.size());ok(cuMemcpyHtoD(x.ptr,input.data(),input.size()));ok(cuCtxSynchronize());ok(cuMemsetD16Async(y.ptr,0x7e00,ref.size()/2,stream.handle));
    // Both emitted parameter layouts were audited: source pointer, destination,
    // height int32, width int32. CUDA dimensions are the original 16x16 launcher.
    std::array<void*,4> params={&x.ptr,&y.ptr,&height,&width};
    const auto launch=[&](){ok(cuLaunchKernel(function,static_cast<unsigned>((width+15)/16),static_cast<unsigned>((height+15)/16),1,16,16,1,0,stream.handle,params.data(),nullptr));};
    launch();ok(cuStreamSynchronize(stream.handle));Bytes actual(ref.size());ok(cuMemcpyDtoH(actual.data(),y.ptr,actual.size()));write(argv[6],actual);need(actual==ref,"oracle exact");
    std::cout<<"QUALITY exact "<<actual.size()/2<<" codes\n";
    if(mode=="bench"){
      constexpr unsigned n=32;std::array<Event,n> begin,end;
      for(unsigned pass=1;pass<=2;++pass){
        for(unsigned i=0;i<4;++i)launch();
        for(unsigned i=0;i<n;++i){ok(cuEventRecord(begin[i].handle,stream.handle));launch();ok(cuEventRecord(end[i].handle,stream.handle));}
        ok(cuStreamSynchronize(stream.handle));for(unsigned i=0;i<n;++i){float ms=0;ok(cuEventElapsedTime(&ms,begin[i].handle,end[i].handle));need(ms>0,"event timestamp");std::cout<<"gpu_us_"<<pass<<'\t'<<1000.f*ms<<'\n';}
      }
      ok(cuMemcpyDtoH(actual.data(),y.ptr,actual.size()));need(actual==ref,"post chrono quality");
    }
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
