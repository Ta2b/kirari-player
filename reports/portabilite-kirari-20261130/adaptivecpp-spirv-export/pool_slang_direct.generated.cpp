// Generated CPU-only ABI adapter; exact original Slang SPIR-V, no source modification.
// Private direct execution of the actual unchanged AdaptiveCpp JIT shader.
// Reuses the existing small Vulkan buffer/barrier helpers; only this device and
// its dedicated BDA buffers are new. No SYCL runtime or production changes.
#include "src/gpu/slang/vulkan.h"
#include <chrono>
#include <cstddef>
#include <limits>

using namespace c64;
using Clock=std::chrono::steady_clock;

static constexpr std::array<std::uint8_t,16> expected_uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
static constexpr std::string_view entry="main";
static constexpr std::size_t guard=64;

void open_bda(Device& g,bool native){
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.apiVersion=VK_API_VERSION_1_3;
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ci.pApplicationInfo=&app;ck(vkCreateInstance(&ci,nullptr,&g.instance));
  U count=0;ck(vkEnumeratePhysicalDevices(g.instance,&count,nullptr));std::vector<VkPhysicalDevice> devices(count);ck(vkEnumeratePhysicalDevices(g.instance,&count,devices.data()));
  for(auto pd:devices){
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&id};vkGetPhysicalDeviceProperties2(pd,&p);
    if(std::ranges::equal(expected_uuid,id.deviceUUID)){require(!g.physical,"duplicate UUID");g.physical=pd;g.props=p.properties;}
  }
  require(g.physical&&g.props.apiVersion>=VK_API_VERSION_1_3&&std::string_view(g.props.deviceName)=="NVIDIA GeForce RTX 4070 Ti","RTX UUID and Vulkan1.3");
  U qn=0;vkGetPhysicalDeviceQueueFamilyProperties(g.physical,&qn,nullptr);std::vector<VkQueueFamilyProperties> qp(qn);vkGetPhysicalDeviceQueueFamilyProperties(g.physical,&qn,qp.data());
  bool found=false;for(U i=0;i<qn;++i){if((qp[i].queueFlags&VK_QUEUE_COMPUTE_BIT)&&qp[i].queueCount){g.family=i;g.timestamp_bits=qp[i].timestampValidBits;found=true;break;}}
  require(found,"compute queue");
  VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&v12};vkGetPhysicalDeviceFeatures2(g.physical,&f);
  require(v12.bufferDeviceAddress&&f.features.shaderInt64&&f.features.shaderInt16,"exact shader Int64/Int16/physical addresses unsupported");
  require(!native||v12.shaderFloat16,"native-half shader Float16 unsupported");
  require(g.props.limits.maxPushConstantsSize>=24&&g.props.limits.maxComputeWorkGroupInvocations>=256&&g.props.limits.maxComputeWorkGroupSize[0]>=16&&g.props.limits.maxComputeWorkGroupSize[1]>=16,"shader limits");
  v12={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};v12.bufferDeviceAddress=VK_TRUE;v12.shaderFloat16=native?VK_TRUE:VK_FALSE;
  f={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&v12};f.features.shaderInt64=VK_TRUE;f.features.shaderInt16=VK_TRUE;
  const float priority=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=g.family;qi.queueCount=1;qi.pQueuePriorities=&priority;
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.pNext=&f;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;ck(vkCreateDevice(g.physical,&di,nullptr,&g.device));vkGetDeviceQueue(g.device,g.family,0,&g.queue);
  std::cout<<"DEVICE "<<g.props.deviceName<<" UUID exact BDA+Int64+Int16 enabled, Float16="<<native<<", queue "<<g.family<<":0\n";
}

VkDeviceAddress addressable(const Device& g,Buffer& b,VkDeviceSize bytes){
  VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};info.size=bytes;info.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  ck(vkCreateBuffer(g.device,&info,nullptr,&b.buffer));VkMemoryRequirements req{};vkGetBufferMemoryRequirements(g.device,b.buffer,&req);
  VkPhysicalDeviceMemoryProperties mem{};vkGetPhysicalDeviceMemoryProperties(g.physical,&mem);
  for(b.type=0;b.type<mem.memoryTypeCount;++b.type)if((req.memoryTypeBits&(1u<<b.type))&&(mem.memoryTypes[b.type].propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))break;
  require(b.type<mem.memoryTypeCount,"device local BDA memory");
  VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};flags.flags=VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,&flags};ai.allocationSize=req.size;ai.memoryTypeIndex=b.type;ck(vkAllocateMemory(g.device,&ai,nullptr,&b.memory));ck(vkBindBufferMemory(g.device,b.buffer,b.memory,0));
  VkBufferDeviceAddressInfo addr{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};addr.buffer=b.buffer;const auto value=vkGetBufferDeviceAddress(g.device,&addr);
  require(value&&value%8==0&&value<=std::numeric_limits<VkDeviceAddress>::max()-bytes,"BDA address/alignment");return value;
}

struct Push {
  std::uint64_t source,dest;
  std::uint32_t height,width;
};
static_assert(sizeof(Push)==24&&offsetof(Push,source)==0&&offsetof(Push,dest)==8&&offsetof(Push,height)==16&&offsetof(Push,width)==20);

int main(int argc,char** argv) try {
  if(argc==2&&std::string_view(argv[1])=="--help"){std::cout<<"pool-slang --authorized-owner slang SPV FIXTURE RuntimeRef quality|bench\n";return 0;}
  require(argc==7&&std::string_view(argv[1])=="--authorized-owner","explicit owner authorization");require(std::string_view(argv[2])=="slang","shader variant");const bool native=true; 
  const bool bench=std::string_view(argv[6])=="bench";require(bench||std::string_view(argv[6])=="quality","mode");
  const auto code=read(argv[3]);const auto folder=fs::path(argv[4]);const auto shape=read(folder/"shape.u32");const auto source=read(folder/"input.f16");const auto oracle=read(folder/"pool.ref.f16");const auto sycl=read(argv[5]);
  require(shape.size()==32&&code.size()>=20&&code.size()%4==0&&oracle==sycl,"shape/code/oracle identity");
  std::array<U,8> dims{};std::memcpy(dims.data(),shape.data(),32);const U w=dims[0],h=dims[1];const auto plane=std::size_t(w)*h;const auto elements=3*plane;
  require(((w==16&&h==16)||(w==22&&h==18)||(w==960&&h==540))&&dims[2]==0&&dims[7]==1&&source.size()>=8*elements&&oracle.size()==2*elements&&source.size()%4==0&&oracle.size()%4==0,"fixed pool fixture");
  require(!bench||(w==960&&h==540),"timing real shape only");
  const auto xbytes=source.size()+2*guard,ybytes=oracle.size()+2*guard;
  Device gpu;open_bda(gpu,native);const auto d=gpu.device;
  require(guard%gpu.props.limits.minStorageBufferOffsetAlignment==0,"descriptor guard alignment");
  Buffer x(d),y(d),hs(d),hr(d),hx(d),shape_dev(d),shape_host(d);x.create(gpu,xbytes,false);y.create(gpu,ybytes,false);hs.create(gpu,xbytes,true);hr.create(gpu,ybytes,true);hx.create(gpu,xbytes,true);shape_dev.create(gpu,32,false);shape_host.create(gpu,32,true);
  std::vector<std::byte> source_guarded(xbytes,std::byte{0xa5});std::copy(source.begin(),source.end(),source_guarded.begin()+guard);
  void* mapped{};ck(vkMapMemory(d,hs.memory,0,xbytes,0,&mapped));std::memcpy(mapped,source_guarded.data(),xbytes);vkUnmapMemory(d,hs.memory);ck(vkMapMemory(d,shape_host.memory,0,32,0,&mapped));std::memcpy(mapped,shape.data(),32);vkUnmapMemory(d,shape_host.memory);
  VkShaderModule shader{};VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=code.size();si.pCode=reinterpret_cast<const U*>(code.data());ck(vkCreateShaderModule(d,&si,nullptr,&shader));
  const std::array<VkDescriptorSetLayoutBinding,3> bindings{{{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr}}};
  VkDescriptorSetLayout set_layout{};VkDescriptorSetLayoutCreateInfo si_layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};si_layout.bindingCount=3;si_layout.pBindings=bindings.data();ck(vkCreateDescriptorSetLayout(d,&si_layout,nullptr,&set_layout));
  VkDescriptorPool pool{};VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pi.maxSets=pi.poolSizeCount=1;pi.pPoolSizes=&ps;ck(vkCreateDescriptorPool(d,&pi,nullptr,&pool));
  VkDescriptorSet set{};VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};da.descriptorPool=pool;da.descriptorSetCount=1;da.pSetLayouts=&set_layout;ck(vkAllocateDescriptorSets(d,&da,&set));
  const std::array<VkDescriptorBufferInfo,3> infos{{{x.buffer,guard,source.size()},{y.buffer,guard,oracle.size()},{shape_dev.buffer,0,32}}};
  std::array<VkWriteDescriptorSet,3> writes{};for(U i=0;i<3;++i){writes[i]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};writes[i].dstSet=set;writes[i].dstBinding=i;writes[i].descriptorCount=1;writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[i].pBufferInfo=&infos[i];}vkUpdateDescriptorSets(d,3,writes.data(),0,nullptr);
  VkPipelineLayout layout{};VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};li.setLayoutCount=1;li.pSetLayouts=&set_layout;ck(vkCreatePipelineLayout(d,&li,nullptr,&layout));
  VkPipeline pipeline{};VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};pc.layout=layout;pc.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};pc.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;pc.stage.module=shader;pc.stage.pName=entry.data();ck(vkCreateComputePipelines(d,VK_NULL_HANDLE,1,&pc,nullptr,&pipeline));
  VkCommandPool cmds{};VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};ci.queueFamilyIndex=gpu.family;ck(vkCreateCommandPool(d,&ci,nullptr,&cmds));
  std::array<VkCommandBuffer,5> commands{};VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=cmds;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=static_cast<U>(commands.size());ck(vkAllocateCommandBuffers(d,&ai,commands.data()));
  const auto record=[&](VkCommandBuffer c,const auto& fn){VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};ck(vkBeginCommandBuffer(c,&bi));fn(c);ck(vkEndCommandBuffer(c));};
  const auto submit=[&](VkCommandBuffer c){VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};info.commandBufferCount=1;info.pCommandBuffers=&c;ck(vkQueueSubmit(gpu.queue,1,&info,VK_NULL_HANDLE));ck(vkQueueWaitIdle(gpu.queue));};
  record(commands[0],[&](VkCommandBuffer c){const VkBufferCopy info{0,0,xbytes};vkCmdCopyBuffer(c,hs.buffer,x.buffer,1,&info);const VkBufferCopy shape_copy{0,0,32};vkCmdCopyBuffer(c,shape_host.buffer,shape_dev.buffer,1,&shape_copy);barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);});
  record(commands[1],[&](VkCommandBuffer c){vkCmdFillBuffer(c,y.buffer,0,ybytes,0x7e7e7e7e);barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);});
  const auto dispatch=[&](VkCommandBuffer c){barrier(c,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);vkCmdBindPipeline(c,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);vkCmdBindDescriptorSets(c,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);vkCmdDispatch(c,(static_cast<U>(elements/2)+127)/128,1,1);
    barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT);};
  record(commands[2],dispatch);
  record(commands[3],[&](VkCommandBuffer c){barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);const VkBufferCopy cx{0,0,xbytes},cy{0,0,ybytes};vkCmdCopyBuffer(c,x.buffer,hx.buffer,1,&cx);vkCmdCopyBuffer(c,y.buffer,hr.buffer,1,&cy);barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);});
  const auto verify=[&]{submit(commands[3]);void* ptr{};ck(vkMapMemory(d,hr.memory,0,ybytes,0,&ptr));const auto* bytes=static_cast<const std::byte*>(ptr);bool exact=std::memcmp(bytes+guard,oracle.data(),oracle.size())==0;
    exact=exact&&std::all_of(bytes,bytes+guard,[](auto b){return b==std::byte{0x7e};})&&std::all_of(bytes+guard+oracle.size(),bytes+ybytes,[](auto b){return b==std::byte{0x7e};});vkUnmapMemory(d,hr.memory);
    ck(vkMapMemory(d,hx.memory,0,xbytes,0,&ptr));exact=exact&&std::memcmp(ptr,source_guarded.data(),xbytes)==0;vkUnmapMemory(d,hx.memory);require(exact,"CPU/SYCL oracle or BDA guards differ");};
  submit(commands[0]);for(int i=0;i<2;++i){submit(commands[1]);submit(commands[2]);verify();}std::cout<<"PASS quality "<<elements<<" codes exact x2, both boundaries + source unchanged, UUID RTX\n";
  VkQueryPool queries{};
  if(bench){constexpr U reps=32;require(gpu.timestamp_bits>0,"timestamps");for(int i=0;i<5;++i)submit(commands[2]);
    for(U i=0;i<reps;++i){const auto t=Clock::now();submit(commands[2]);std::cout<<"SERVICE_US "<<std::chrono::duration<double,std::micro>(Clock::now()-t).count()<<'\n';}
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qi.queryType=VK_QUERY_TYPE_TIMESTAMP;qi.queryCount=2*reps;ck(vkCreateQueryPool(d,&qi,nullptr,&queries));
    record(commands[4],[&](VkCommandBuffer c){vkCmdResetQueryPool(c,queries,0,2*reps);for(U i=0;i<reps;++i){vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,queries,2*i);dispatch(c);vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queries,2*i+1);}});submit(commands[4]);
    std::vector<std::uint64_t> t(2*reps);ck(vkGetQueryPoolResults(d,queries,0,2*reps,t.size()*sizeof(t[0]),t.data(),sizeof(t[0]),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
    const auto mask=gpu.timestamp_bits<64?(std::uint64_t{1}<<gpu.timestamp_bits)-1:~std::uint64_t{0};for(U i=0;i<reps;++i)std::cout<<"GPU_US "<<double((t[2*i+1]-t[2*i])&mask)*double(gpu.props.limits.timestampPeriod)/1000.<<'\n';
    verify();std::cout<<"PASS post-service CPU/SYCL exact and guards\n";
  }
  if(queries)vkDestroyQueryPool(d,queries,nullptr);
  vkDestroyCommandPool(d,cmds,nullptr);vkDestroyPipeline(d,pipeline,nullptr);vkDestroyPipelineLayout(d,layout,nullptr);vkDestroyDescriptorPool(d,pool,nullptr);vkDestroyDescriptorSetLayout(d,set_layout,nullptr);vkDestroyShaderModule(d,shader,nullptr);return 0;
}catch(const std::exception& e){std::cerr<<"REFUS "<<e.what()<<'\n';return 1;}
