// Same historical shader used by IREE/direct screen; generated launch from neutral recipe.
#define main original_c64_main
#include "tools/bench/kernel_portable/c64.cpp"
#undef main
#include "conv_generated.inc"
#include <chrono>

using Clock=std::chrono::steady_clock;

int main(int argc,char** argv) try {
  require(argc==6 && std::string_view(argv[1])=="--authorized-owner","--authorized-owner SPV ACTIV PACKED ORACLE");
  const auto truth=read(argv[5]);
  require(truth.size()==kWidth*kHeight*kChannels*2u,"oracle size");
  constexpr std::array<std::uint8_t,16> uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  Device gpu;gpu.open(false,true,false,uuid,false,false);
  require(std::string_view(gpu.props.deviceName)=="NVIDIA GeForce RTX 4070 Ti" && gpu.subgroup==32 && gpu.tile_n==16,"RTX exact, wave32/CMMA16");
  Options o{.activation=argv[3],.weights=argv[4],.w=kWidth,.h=kHeight,.iterations=1,.generic=false,.tile_w=kVkTileX,.tile_h=kVkTileY};
  Run r(gpu);r.init(o,argv[2],kVkThreads);
  const auto device=r.d;
  std::array<VkCommandBuffer,5> commands{};
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool=r.commands;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=static_cast<U>(commands.size());
  ck(vkAllocateCommandBuffers(device,&ai,commands.data()));
  const auto submit=[&](VkCommandBuffer cmd){
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;
    ck(vkQueueSubmit(gpu.queue,1,&si,VK_NULL_HANDLE));ck(vkQueueWaitIdle(gpu.queue));
  };
  const auto record=[&](VkCommandBuffer cmd,const auto& f){
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    ck(vkBeginCommandBuffer(cmd,&bi));f(cmd);ck(vkEndCommandBuffer(cmd));
  };
  record(commands[0],[&](VkCommandBuffer c){
    VkBufferCopy from{0,0,r.offsets[2]+r.sizes[2]};vkCmdCopyBuffer(c,r.staging.buffer,r.data.buffer,1,&from);
    barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);
  });
  record(commands[1],[&](VkCommandBuffer c){
    vkCmdFillBuffer(c,r.data.buffer,r.offsets[3],r.sizes[3],0x7e007e00);
    barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);
  });
  const auto dispatch=[&](VkCommandBuffer c,bool timed){
    barrier(c,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
    vkCmdBindPipeline(c,VK_PIPELINE_BIND_POINT_COMPUTE,r.pipeline);
    vkCmdBindDescriptorSets(c,VK_PIPELINE_BIND_POINT_COMPUTE,r.layout,0,1,&r.set,0,nullptr);
    const std::array<U,2> extent{kWidth,kHeight};vkCmdPushConstants(c,r.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,8,extent.data());
    if(timed){vkCmdResetQueryPool(c,r.queries,0,2);vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,r.queries,0);}
    vkCmdDispatch(c,kVkGridX,kVkGridY,1);
    if(timed)vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,r.queries,1);
    barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT);
  };
  record(commands[2],[&](VkCommandBuffer c){dispatch(c,false);});
  record(commands[3],[&](VkCommandBuffer c){
    barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
    const VkBufferCopy back{r.offsets[3],r.offsets[3],r.sizes[3]};vkCmdCopyBuffer(c,r.data.buffer,r.staging.buffer,1,&back);
    barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
  });
  record(commands[4],[&](VkCommandBuffer c){dispatch(c,true);});
  submit(commands[0]);
  const auto compare=[&]{
    submit(commands[3]);void* mapped=nullptr;ck(vkMapMemory(device,r.staging.memory,0,r.bytes,0,&mapped));
    const auto* p=static_cast<const std::byte*>(mapped)+r.offsets[3];
    const bool exact=std::memcmp(p,truth.data(),truth.size())==0;
    vkUnmapMemory(device,r.staging.memory);require(exact,"raw half output differs from historical CUDA oracle");
  };
  for(int i=0;i<2;++i){submit(commands[1]);submit(commands[2]);compare();}
  const auto begin=Clock::now();do{submit(commands[2]);}while(Clock::now()-begin<std::chrono::seconds(1));
  std::vector<double> service,times;for(U i=0;i<32;++i){const auto t=Clock::now();submit(commands[2]);service.push_back(std::chrono::duration<double,std::micro>(Clock::now()-t).count());}
  uint32_t familyCount=0;vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical,&familyCount,nullptr);
  std::vector<VkQueueFamilyProperties> families(familyCount);vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical,&familyCount,families.data());
  const auto bits=families.at(gpu.family).timestampValidBits;require(bits>0,"no timestamps");
  const auto mask=bits==64?~uint64_t{0}:(uint64_t{1}<<bits)-1;
  for(U i=0;i<32;++i){submit(commands[4]);std::array<uint64_t,2> ts{};ck(vkGetQueryPoolResults(device,r.queries,0,2,sizeof(ts),ts.data(),sizeof(ts[0]),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));times.push_back(((ts[1]-ts[0])&mask)*double(gpu.props.limits.timestampPeriod)/1000.);}
  compare();
  const auto emit=[](const char* key,const auto& v){std::cout<<",\""<<key<<"\":[";for(U i=0;i<v.size();++i)std::cout<<(i?",":"")<<v[i];std::cout<<']';};
  std::cout<<"{\"oracle_exact\":true,\"elements\":"<<truth.size()/2<<",\"dispatch\":["<<kVkGridX<<','<<kVkGridY<<",1]";emit("service_us",service);emit("gpu_us",times);std::cout<<"}\n";
  return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 3;}
