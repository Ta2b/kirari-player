// Private diagnostic: actual RHI graphics queue0, resident pool dispatch; no reader integration.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <slang-rhi.h>
#include <slang-rhi/shader-cursor.h>
#include <vulkan/vulkan.h>

using namespace rhi;
namespace fs=std::filesystem;
using Bytes=std::vector<std::byte>;
void need(bool x,const char* why){if(!x)throw std::runtime_error(why);}
void ok(SlangResult rc,const char* why){need(SLANG_SUCCEEDED(rc),why);}
Bytes read(const fs::path& p){Bytes b(fs::file_size(p));std::ifstream f(p,std::ios::binary);need(bool(f.read(reinterpret_cast<char*>(b.data()),static_cast<std::streamsize>(b.size()))),"read");return b;}
void write(const fs::path& p,const void* bytes,std::size_t n){need(!fs::exists(p),"new output");std::ofstream f(p,std::ios::binary);f.write(static_cast<const char*>(bytes),static_cast<std::streamsize>(n));f.close();need(f.good(),"write");}
void diag(ISlangBlob* d){if(d&&d->getBufferSize())std::cerr.write(static_cast<const char*>(d->getBufferPointer()),static_cast<std::streamsize>(d->getBufferSize()));}

ComPtr<slang::IComponentType> compile(slang::ISession* session,const fs::path& source){
  auto b=read(source);std::string code(reinterpret_cast<const char*>(b.data()),b.size());
  ComPtr<ISlangBlob> diagnostics;
  ComPtr<slang::IModule> module(session->loadModuleFromSourceString("kirari_pool",source.c_str(),code.c_str(),diagnostics.writeRef()));
  diag(diagnostics);need(bool(module),"Slang source module");
  ComPtr<slang::IEntryPoint> entry;ok(module->findEntryPointByName("main",entry.writeRef()),"Slang main");
  std::array<slang::IComponentType*,2> parts={module.get(),entry.get()};ComPtr<slang::IComponentType> combined,linked;
  ok(session->createCompositeComponentType(parts.data(),parts.size(),combined.writeRef(),diagnostics.writeRef()),"Slang composite");diag(diagnostics);
  ok(combined->link(linked.writeRef(),diagnostics.writeRef()),"Slang link");diag(diagnostics);return linked;
}
Bytes spirv(slang::IComponentType* linked){
  ComPtr<ISlangBlob> blob,diagnostics;ok(linked->getEntryPointCode(0,0,blob.writeRef(),diagnostics.writeRef()),"SPIRV emit");diag(diagnostics);
  need(blob&&blob->getBufferSize()%4==0,"SPIRV blob");auto p=static_cast<const std::byte*>(blob->getBufferPointer());return {p,p+blob->getBufferSize()};
}
void cpu_compile(const fs::path& source,const fs::path& output){
  ComPtr<slang::IGlobalSession> global;ok(slang::createGlobalSession(global.writeRef()),"Slang global");
  slang::TargetDesc target{};target.format=SLANG_SPIRV;target.profile=global->findProfile("spirv_1_5");
  slang::SessionDesc desc{};desc.targets=&target;desc.targetCount=1;
  ComPtr<slang::ISession> session;ok(global->createSession(desc,session.writeRef()),"Slang session");
  auto linked=compile(session,source);auto bytes=spirv(linked);write(output,bytes.data(),bytes.size());
  std::cout<<"CPU compiler-only SPIRV "<<bytes.size()<<" bytes\n";
}

struct Native {
  DeviceNativeHandles handles{};
  NativeHandle queue{};
  std::uint32_t family{};
};
Native attest_device(IDevice* dev,ICommandQueue* queue){
  Native n;ok(dev->getNativeDeviceHandles(&n.handles),"device handles");ok(queue->getNativeHandle(&n.queue),"queue handle");
  need(n.handles.handles[0].type==NativeHandleType::VkInstance&&n.handles.handles[1].type==NativeHandleType::VkPhysicalDevice&&
       n.handles.handles[2].type==NativeHandleType::VkDevice&&n.queue.type==NativeHandleType::VkQueue,"Vulkan handles");
  auto physical=reinterpret_cast<VkPhysicalDevice>(n.handles.handles[1].value);auto device=reinterpret_cast<VkDevice>(n.handles.handles[2].value);
  VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&id};
  vkGetPhysicalDeviceProperties2(physical,&props);
  constexpr std::array<std::uint8_t,16> expected={0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  need(std::equal(expected.begin(),expected.end(),id.deviceUUID)&&std::string_view(props.properties.deviceName)=="NVIDIA GeForce RTX 4070 Ti","RTX exact");
  std::uint32_t count=0;vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,nullptr);std::vector<VkQueueFamilyProperties> families(count);vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,families.data());
  auto it=std::find_if(families.begin(),families.end(),[](auto p){return (p.queueFlags&(VK_QUEUE_GRAPHICS_BIT|VK_QUEUE_COMPUTE_BIT))==(VK_QUEUE_GRAPHICS_BIT|VK_QUEUE_COMPUTE_BIT);});
  need(it!=families.end()&&it->timestampValidBits,"graphics+compute timestamp queue");n.family=static_cast<std::uint32_t>(it-families.begin());VkQueue q{};vkGetDeviceQueue(device,n.family,0,&q);
  need(q&&reinterpret_cast<std::uint64_t>(q)==n.queue.value,"RHI queue0 identity");
  std::cout<<"device\t"<<props.properties.deviceName<<"\nqueue\t"<<n.family<<"\t0\n";return n;
}

BufferDesc descriptor(std::size_t bytes,bool output){BufferDesc b{};b.size=bytes;b.elementSize=4;b.usage=BufferUsage::ShaderResource|BufferUsage::CopySource|BufferUsage::CopyDestination;if(output)b.usage=b.usage|BufferUsage::UnorderedAccess;b.defaultState=output?ResourceState::UnorderedAccess:ResourceState::ShaderResource;return b;}
void dispatch(ICommandEncoder* e,IComputePipeline* pipeline,IBuffer* x,IBuffer* y,IBuffer* s,std::uint32_t groups){
  auto* pass=e->beginComputePass();need(pass,"compute pass");auto* root=pass->bindPipeline(pipeline);need(root,"shader root");ShaderCursor c(root);
  ok(c["src"].setBinding(x),"src binding");ok(c["dst"].setBinding(y),"dst binding");ok(c["shape"].setBinding(s),"shape binding");
  pass->dispatchCompute(groups,1,1);pass->end(); e->globalBarrier();
}
void submit(ICommandQueue* queue,ICommandEncoder* e){auto command=e->finish();need(bool(command),"command finish");ok(queue->submit(command),"queue submit");ok(queue->waitOnHost(),"queue wait");}

int main(int argc,char** argv) try {
  if(argc==2&&std::string_view(argv[1])=="--help"){std::cout<<"pool_rhi --compile SOURCE OUT | run SOURCE INPUT SHAPE REF OUT SPV quality|bench|adopt [EXPECTED_SPV]\n";return 0;}
  if(argc==4&&std::string_view(argv[1])=="--compile"){cpu_compile(argv[2],argv[3]);return 0;}
  need((argc==9||argc==10)&&std::string_view(argv[1])=="run","args");
  const std::string mode=argv[8];need(mode=="quality"||mode=="bench"||mode=="adopt","mode");
  auto input=read(argv[3]),shape=read(argv[4]),ref=read(argv[5]);need(shape.size()==32,"shape bytes");std::array<std::uint32_t,8> dims{};std::memcpy(dims.data(),shape.data(),32);
  const auto plane=std::uint64_t(dims[0])*dims[1];need(dims[7]==1&&dims[2]==0&&plane&&plane%2==0&&ref.size()==6*plane&&input.size()>=24*plane,"contract");
  auto groups=static_cast<std::uint32_t>((3*plane/2+127)/128);
  DeviceDesc desc{};desc.deviceType=DeviceType::Vulkan;desc.enableCUDALaunchFromGfx=false;desc.enableRayTracing=false;
  auto owner=getRHI()->createDevice(desc);need(bool(owner),"RHI Vulkan device");auto ownerQueue=owner->getQueue(QueueType::Graphics);need(bool(ownerQueue),"RHI queue");auto native=attest_device(owner,ownerQueue);
  auto xdesc=descriptor(input.size(),false),ydesc=descriptor(ref.size(),true),sdesc=descriptor(shape.size(),false);Bytes poison(ref.size(),std::byte{0x7e});
  auto ownerX=owner->createBuffer(xdesc,input.data()),ownerY=owner->createBuffer(ydesc,poison.data()),ownerS=owner->createBuffer(sdesc,shape.data());need(ownerX&&ownerY&&ownerS,"RHI buffers");
  ComPtr<IDevice> dev=owner;ComPtr<ICommandQueue> queue=ownerQueue;ComPtr<IBuffer> x=ownerX,y=ownerY,s=ownerS;bool adopted=false;
  if(mode=="adopt"){
    ok(ownerQueue->waitOnHost(),"owner idle");desc.existingDeviceHandles=native.handles;dev=getRHI()->createDevice(desc);need(bool(dev),"RHI adopt");queue=dev->getQueue(QueueType::Graphics);auto adoptedNative=attest_device(dev,queue);
    need(adoptedNative.queue.value==native.queue.value&&adoptedNative.handles.handles[2].value==native.handles.handles[2].value,"adopt actual queue/device");
    auto wrap=[&](IBuffer* original,const BufferDesc& d){NativeHandle before{},after{};ok(original->getNativeHandle(&before),"buffer handle");ComPtr<IBuffer> wrapper;ok(dev->createBufferFromNativeHandle(before,d,wrapper.writeRef()),"native buffer wrap");ok(wrapper->getNativeHandle(&after),"wrapped handle");need(before.type==after.type&&before.value==after.value&&wrapper->getDesc().size==d.size,"zero-copy buffer identity");return wrapper;};
    x=wrap(ownerX,xdesc);y=wrap(ownerY,ydesc);s=wrap(ownerS,sdesc);adopted=true;
    std::cout<<"ADOPT native device, queue0, and 3 buffers exact\n";
  }
  auto session=dev->getSlangSession();need(bool(session),"RHI Slang session");auto linked=compile(session,argv[2]);auto blob=spirv(linked);
  if(argc==10)need(blob==read(argv[9]),"same RHI SPIRV required");
  write(argv[7],blob.data(),blob.size());
  ComPtr<ISlangBlob> diagnostics;auto program=dev->createShaderProgram(linked,diagnostics.writeRef());diag(diagnostics);need(bool(program),"shader program");
  ComputePipelineDesc pipelineDesc{};pipelineDesc.program=program;auto pipeline=dev->createComputePipeline(pipelineDesc);need(bool(pipeline),"RHI pipeline");
  auto encoder=queue->createCommandEncoder();need(bool(encoder),"encoder");dispatch(encoder,pipeline,x,y,s,groups);submit(queue,encoder);
  Bytes actual(ref.size());ok(owner->readBuffer(ownerY,0,actual.size(),actual.data()),"read result");write(argv[6],actual.data(),actual.size());need(actual==ref,"pool oracle mismatch");std::cout<<"QUALITY exact "<<actual.size()/2<<" codes\n";
  if(mode=="bench"){
    constexpr std::uint32_t samples=32;
    for(unsigned pass=1;pass<=2;++pass){
      QueryPoolDesc qd{};qd.count=2*samples;ComPtr<IQueryPool> queries;ok(dev->createQueryPool(qd,queries.writeRef()),"timestamp pool");
      auto record=queue->createCommandEncoder();for(std::uint32_t i=0;i<4;++i)dispatch(record,pipeline,x,y,s,groups);
      for(std::uint32_t i=0;i<samples;++i){record->writeTimestamp(queries,2*i);dispatch(record,pipeline,x,y,s,groups);record->writeTimestamp(queries,2*i+1);}
      const auto start=std::chrono::steady_clock::now();submit(queue,record);const double service=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
      std::array<std::uint64_t,2*samples> ticks{};ok(queries->getResult(0,ticks.size(),ticks.data()),"timestamp results");const auto frequency=dev->getInfo().timestampFrequency;need(frequency>0,"timestamp freq");
      for(std::uint32_t i=0;i<samples;++i){need(ticks[2*i+1]>ticks[2*i],"timestamps increasing");std::cout<<"gpu_us_"<<pass<<'\t'<<double(ticks[2*i+1]-ticks[2*i])*1e6/double(frequency)<<'\n';}
      std::cout<<"batch_service_us\t"<<service<<'\n';
    }
    ok(owner->readBuffer(ownerY,0,actual.size(),actual.data()),"post read");need(actual==ref,"post chrono quality");
  }
  if(adopted)std::cout<<"ADOPT exact dispatch; owner readback\n";
  return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
