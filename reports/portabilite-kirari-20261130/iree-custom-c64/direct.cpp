// Reuse the exact historical C64 pipeline/descriptor setup; only the host service protocol is new.
#define main original_c64_main
#include "tools/bench/kernel_portable/c64.cpp"
#undef main
#include <chrono>

using Clock=std::chrono::steady_clock;

int main(int argc,char** argv) try {
  require(argc==7 && std::string_view(argv[1])=="--authorized-owner","direct --authorized-owner SPV ACTIV PACKED ORACLE REPS");
  const U reps=std::string_view(argv[6])=="0"?0:dimension(argv[6],32);
  require(reps==0 || reps==32,"quality only or 32 service samples");
  const auto truth=read(argv[5]);
  require(truth.size()==960u*540u*64u*2u,"oracle size");
  constexpr std::array<std::uint8_t,16> uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  Device gpu;gpu.open(false,true,false,uuid,false,false);
  require(std::string_view(gpu.props.deviceName)=="NVIDIA GeForce RTX 4070 Ti" && gpu.subgroup==32 && gpu.tile_n==16,"RTX exact, wave32/CMMA16");
  Options o{.activation=argv[3],.weights=argv[4],.w=960,.h=540,.iterations=1,.generic=false,.tile_w=32,.tile_h=4};
  Run r(gpu);r.init(o,argv[2],128);
  const auto device=r.d;
  std::array<VkCommandBuffer,4> commands{};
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
    VkBufferCopy from{0,0,r.offsets[2]+r.sizes[2]};
    vkCmdCopyBuffer(c,r.staging.buffer,r.data.buffer,1,&from);
    barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);
  });
  record(commands[1],[&](VkCommandBuffer c){
    vkCmdFillBuffer(c,r.data.buffer,r.offsets[3],r.sizes[3],0x7e007e00);
    barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);
  });
  record(commands[2],[&](VkCommandBuffer c){
    barrier(c,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
    vkCmdBindPipeline(c,VK_PIPELINE_BIND_POINT_COMPUTE,r.pipeline);
    vkCmdBindDescriptorSets(c,VK_PIPELINE_BIND_POINT_COMPUTE,r.layout,0,1,&r.set,0,nullptr);
    const std::array<U,2> extent{960,540};
    vkCmdPushConstants(c,r.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,8,extent.data());
    vkCmdDispatch(c,30,135,1);
    barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT);
  });
  record(commands[3],[&](VkCommandBuffer c){
    barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
    const VkBufferCopy back{r.offsets[3],r.offsets[3],r.sizes[3]};vkCmdCopyBuffer(c,r.data.buffer,r.staging.buffer,1,&back);
    barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
  });
  submit(commands[0]);
  const auto compare=[&]{
    submit(commands[3]);void* mapped=nullptr;ck(vkMapMemory(device,r.staging.memory,0,r.bytes,0,&mapped));
    const auto* p=static_cast<const std::byte*>(mapped)+r.offsets[3];
    const bool exact=std::memcmp(p,truth.data(),truth.size())==0;
    vkUnmapMemory(device,r.staging.memory);require(exact,"raw half output differs from historical CUDA oracle");
  };
  for(int i=0;i<2;++i){submit(commands[1]);submit(commands[2]);compare();}
  std::cout<<"PASS quality 33177600 codes exact x2, UUID RTX\n";
  if(reps){
    const auto begin=Clock::now();do{submit(commands[2]);}while(Clock::now()-begin<std::chrono::seconds(1));
    for(U i=0;i<reps;++i){const auto t=Clock::now();submit(commands[2]);
      std::cout<<"SERVICE_US "<<std::chrono::duration<double,std::micro>(Clock::now()-t).count()<<'\n';}
    compare();std::cout<<"PASS post-service exact\n";
  }
  return 0;
} catch(const std::exception& e){std::cerr<<"REFUS "<<e.what()<<'\n';return 1;}
