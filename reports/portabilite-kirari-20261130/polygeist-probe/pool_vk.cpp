// Isolated Vulkan launch of the exact MLIR shader or the previously qualified GLSL pool.
#include "src/gpu/slang/vulkan.h"
#include <chrono>

using namespace c64;
using Clock=std::chrono::steady_clock;

int main(int argc,char** argv) try {
  require(argc==9&&std::string_view(argv[1])=="--authorized-owner","pool-vk --authorized-owner mlir|glsl SPV X ORACLE W H REPS");
  const bool glsl=std::string_view(argv[2])=="glsl";require(glsl||std::string_view(argv[2])=="mlir","kernel identity");
  const U w=dimension(argv[6],960),h=dimension(argv[7],540),reps=std::string_view(argv[8])=="0"?0:dimension(argv[8],32);
  require((w==31&&h==17&&!glsl&&reps==0)||(w==960&&h==540&&(reps==0||reps==32)),"fixed dimensions, GLSL even-only contract");
  const auto source=read(argv[4]),oracle=read(argv[5]),spirv=read(argv[3]);const auto elements=std::size_t(3)*w*h;
  require(source.size()==8*elements&&oracle.size()==2*elements&&spirv.size()%4==0,"shape bytes");
  const auto out_bytes=(oracle.size()+3)&~std::size_t{3};
  constexpr std::array<std::uint8_t,16> uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  Device gpu;gpu.open(true,false,false,uuid,false,false);require(std::string_view(gpu.props.deviceName)=="NVIDIA GeForce RTX 4070 Ti","RTX GPU only");
  const auto d=gpu.device;
  Buffer x(d),y(d),shape(d),hs(d),hr(d),hc(d);x.create(gpu,source.size(),false);y.create(gpu,out_bytes,false);shape.create(gpu,32,false);
  hs.create(gpu,source.size(),true);hr.create(gpu,out_bytes,true);hc.create(gpu,32,true);
  const std::array<U,8> params{w,h,0,0,0,0,0,1};
  const auto upload_host=[&](Buffer& b,const void* bytes,std::size_t n){void* p{};ck(vkMapMemory(d,b.memory,0,n,0,&p));std::memcpy(p,bytes,n);vkUnmapMemory(d,b.memory);};
  upload_host(hs,source.data(),source.size());upload_host(hc,params.data(),sizeof(params));
  VkShaderModule shader{};VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=spirv.size();si.pCode=reinterpret_cast<const U*>(spirv.data());ck(vkCreateShaderModule(d,&si,nullptr,&shader));
  const std::array<VkDescriptorSetLayoutBinding,3> bindings{{{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr}}};
  VkDescriptorSetLayout set_layout{};VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=3;li.pBindings=bindings.data();ck(vkCreateDescriptorSetLayout(d,&li,nullptr,&set_layout));
  VkDescriptorPool pool{};VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pi.maxSets=pi.poolSizeCount=1;pi.pPoolSizes=&ps;ck(vkCreateDescriptorPool(d,&pi,nullptr,&pool));
  VkDescriptorSet set{};VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};da.descriptorPool=pool;da.descriptorSetCount=1;da.pSetLayouts=&set_layout;ck(vkAllocateDescriptorSets(d,&da,&set));
  const std::array<VkDescriptorBufferInfo,3> infos{{{x.buffer,0,source.size()},{y.buffer,0,out_bytes},{shape.buffer,0,32}}};
  std::array<VkWriteDescriptorSet,3> writes{};for(U i=0;i<3;++i){writes[i]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};writes[i].dstSet=set;writes[i].dstBinding=i;writes[i].descriptorCount=1;writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[i].pBufferInfo=&infos[i];}vkUpdateDescriptorSets(d,3,writes.data(),0,nullptr);
  VkPipelineLayout layout{};VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pl.setLayoutCount=1;pl.pSetLayouts=&set_layout;ck(vkCreatePipelineLayout(d,&pl,nullptr,&layout));
  VkPipeline pipeline{};VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};pc.layout=layout;pc.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};pc.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;pc.stage.module=shader;pc.stage.pName=glsl?"main":"pool";ck(vkCreateComputePipelines(d,VK_NULL_HANDLE,1,&pc,nullptr,&pipeline));
  VkCommandPool cmds{};VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};ci.queueFamilyIndex=gpu.family;ck(vkCreateCommandPool(d,&ci,nullptr,&cmds));
  std::array<VkCommandBuffer,5> commands{};VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=cmds;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=static_cast<U>(commands.size());ck(vkAllocateCommandBuffers(d,&ai,commands.data()));
  const auto record=[&](VkCommandBuffer c,const auto& fn){VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};ck(vkBeginCommandBuffer(c,&bi));fn(c);ck(vkEndCommandBuffer(c));};
  const auto submit=[&](VkCommandBuffer c){VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};info.commandBufferCount=1;info.pCommandBuffers=&c;ck(vkQueueSubmit(gpu.queue,1,&info,VK_NULL_HANDLE));ck(vkQueueWaitIdle(gpu.queue));};
  record(commands[0],[&](VkCommandBuffer c){const VkBufferCopy a{0,0,source.size()},b{0,0,32};vkCmdCopyBuffer(c,hs.buffer,x.buffer,1,&a);vkCmdCopyBuffer(c,hc.buffer,shape.buffer,1,&b);barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);});
  record(commands[1],[&](VkCommandBuffer c){vkCmdFillBuffer(c,y.buffer,0,out_bytes,0x7e007e00);barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);});
  const auto dispatch=[&](VkCommandBuffer c){barrier(c,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);vkCmdBindPipeline(c,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);vkCmdBindDescriptorSets(c,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);
    if(glsl)vkCmdDispatch(c,(static_cast<U>(elements/2)+127)/128,1,1);else vkCmdDispatch(c,(w+15)/16,(h+15)/16,1);
    barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT);};
  record(commands[2],dispatch);
  record(commands[3],[&](VkCommandBuffer c){barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);const VkBufferCopy b{0,0,out_bytes};vkCmdCopyBuffer(c,y.buffer,hr.buffer,1,&b);barrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);});
  const auto verify=[&]{submit(commands[3]);void* p{};ck(vkMapMemory(d,hr.memory,0,out_bytes,0,&p));const auto* bytes=static_cast<const std::byte*>(p);bool exact=std::memcmp(bytes,oracle.data(),oracle.size())==0;
    if(oracle.size()!=out_bytes)exact=exact&&bytes[oracle.size()]==std::byte{0}&&bytes[oracle.size()+1]==std::byte{0x7e};
    vkUnmapMemory(d,hr.memory);require(exact,"Vulkan pool differs from CPU oracle or overwrote odd padding");};
  submit(commands[0]);for(int i=0;i<2;++i){submit(commands[1]);submit(commands[2]);verify();}std::cout<<"PASS quality "<<elements<<" codes exact x2, UUID RTX\n";
  VkQueryPool queries{};
  if(reps){require(gpu.timestamp_bits>0,"timestamp bits");const auto start=Clock::now();do{submit(commands[2]);}while(Clock::now()-start<std::chrono::seconds(1));
    for(U i=0;i<reps;++i){const auto t=Clock::now();submit(commands[2]);std::cout<<"SERVICE_US "<<std::chrono::duration<double,std::micro>(Clock::now()-t).count()<<'\n';}
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qi.queryType=VK_QUERY_TYPE_TIMESTAMP;qi.queryCount=2*reps;ck(vkCreateQueryPool(d,&qi,nullptr,&queries));
    record(commands[4],[&](VkCommandBuffer c){vkCmdResetQueryPool(c,queries,0,2*reps);for(U i=0;i<reps;++i){vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,queries,2*i);dispatch(c);vkCmdWriteTimestamp(c,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queries,2*i+1);}});submit(commands[4]);
    std::vector<std::uint64_t> t(2*reps);ck(vkGetQueryPoolResults(d,queries,0,2*reps,t.size()*sizeof(t[0]),t.data(),sizeof(t[0]),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
    const auto mask=gpu.timestamp_bits<64?(std::uint64_t{1}<<gpu.timestamp_bits)-1:~std::uint64_t{0};for(U i=0;i<reps;++i)std::cout<<"GPU_US "<<double((t[2*i+1]-t[2*i])&mask)*double(gpu.props.limits.timestampPeriod)/1000.<<'\n';verify();std::cout<<"PASS post-service exact\n";}
  if(queries)vkDestroyQueryPool(d,queries,nullptr);
  vkDestroyCommandPool(d,cmds,nullptr);vkDestroyPipeline(d,pipeline,nullptr);vkDestroyPipelineLayout(d,layout,nullptr);vkDestroyDescriptorPool(d,pool,nullptr);vkDestroyDescriptorSetLayout(d,set_layout,nullptr);vkDestroyShaderModule(d,shader,nullptr);return 0;
}catch(const std::exception& e){std::cerr<<"REFUS "<<e.what()<<'\n';return 1;}
