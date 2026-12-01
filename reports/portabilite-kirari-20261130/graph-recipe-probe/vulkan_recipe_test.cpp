// Private test: generated dispatches from an explicit neutral recipe, real Kirari Vulkan runner.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <map>
#include <string_view>
#include <catch2/catch_test_macros.hpp>
#include "rig.h"

using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;
namespace k=kirari::kernels;

namespace {
struct WarpOp {std::string_view a,b,flow,mask,out;float time;};
#ifdef KIRARI_GRAPH_PERF
constexpr int W=1920,H=1080;
#include "recipe_generated_perf.inc"
#else
constexpr int W=31,H=17;
#include "recipe_generated.inc"
#endif

k::RgbImage ref(const k::RgbImage& a,const k::RgbImage& b) {
  k::RgbImage out(W,H);
  for(std::size_t c=0;c<3;++c)for(int y=0;y<H;++y)for(int x=0;x<W;++x)
    out.planes[c].at(x,y)=(a.planes[c].at(std::min(x+1,W-1),y)+b.planes[c].at(std::max(x-1,0),y))*0.5F;
  return out;
}
}  // namespace

TEST_CASE("neutral recipe warp dependency and repeated command buffer agree with integer oracle",
          "[.graph_recipe_portability]") {
  auto rig=make_rig();require_f16(rig);
  k::RgbImage a(W,H),b(W,H);
  for(std::size_t c=0;c<3;++c)for(int y=0;y<H;++y)for(int x=0;x<W;++x) {
    const int ci=static_cast<int>(c);
    a.planes[c].at(x,y)=static_cast<float>((x+3*y+5*ci)%32)/32.0F;
    b.planes[c].at(x,y)=static_cast<float>((3*x+y+7*ci)%32)/32.0F;
  }
  const auto mid_ref=ref(a,b);const auto out_ref=ref(mid_ref,b);
  auto da=upload_rgb(rig,a,Precision::F16);auto db=upload_rgb(rig,b,Precision::F16);
  const std::array flow{k::PlaneF(W,H,1.0F),k::PlaneF(W,H),k::PlaneF(W,H,-1.0F),k::PlaneF(W,H)};
  const std::array mask{k::PlaneF(W,H,0.5F)};
  auto df=upload_planes(rig,flow,Precision::F16);auto dm=upload_planes(rig,mask,Precision::F16);
  auto tmp=tensor_target(rig,W,H,3,Precision::F16);auto out=tensor_target(rig,W,H,3,Precision::F16);
  const std::map<std::string_view,TensorView> views{{"a",da.view},{"b",db.view},{"flow",df.view},
      {"mask",dm.view},{"tmp",tmp.view},{"out",out.view}};
  const auto emit=[&](Recorder& recorder) -> Done {
    for(const auto& op:kOps) {
      const MotionView motion{.flow=views.at(op.flow),.mask=views.at(op.mask),.area={0,0,W,H}};
      auto result=rig.kernels().warp_blend(recorder,views.at(op.a),views.at(op.b),motion,op.time,views.at(op.out));
      if(!result)return result;
    }
    return {};
  };
  const auto recording=record(rig,emit);
  REQUIRE(recording->dispatches()==2);
  REQUIRE(recording->barriers()==1);
  // One submission per replay, no host wait or transfer between dependent dispatches.
  for(int pass=0;pass<2;++pass) {
    run(rig,*recording);
    REQUIRE(max_abs_diff(download_rgb(rig,tmp),mid_ref)==0.0F);
    REQUIRE(max_abs_diff(download_rgb(rig,out),out_ref)==0.0F);
  }
  REQUIRE(recording->submitted()==2);
#ifdef KIRARI_GRAPH_PERF
  const auto warm_until=std::chrono::steady_clock::now()+std::chrono::seconds(1);
  while(std::chrono::steady_clock::now()<warm_until)run(rig,*recording);
  std::vector<double> service,gpu;
  for(int pass=0;pass<32;++pass) {
    const auto start=std::chrono::steady_clock::now();run(rig,*recording);
    service.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());
  }
  const auto dev=rig.context->device();const auto phy=rig.context->physical_device();
  const auto& inst=rig.context->instance_functions();
  const auto load=[&](const char* n){return inst.vkGetDeviceProcAddr(dev,n);};
  const auto create=reinterpret_cast<PFN_vkCreateQueryPool>(load("vkCreateQueryPool"));
  const auto destroy=reinterpret_cast<PFN_vkDestroyQueryPool>(load("vkDestroyQueryPool"));
  const auto reset=reinterpret_cast<PFN_vkCmdResetQueryPool>(load("vkCmdResetQueryPool"));
  const auto stamp=reinterpret_cast<PFN_vkCmdWriteTimestamp>(load("vkCmdWriteTimestamp"));
  const auto results=reinterpret_cast<PFN_vkGetQueryPoolResults>(load("vkGetQueryPoolResults"));
  REQUIRE(create);REQUIRE(destroy);REQUIRE(reset);REQUIRE(stamp);REQUIRE(results);
  VkPhysicalDeviceProperties props{};inst.vkGetPhysicalDeviceProperties(phy,&props);
  std::uint32_t count=0;inst.vkGetPhysicalDeviceQueueFamilyProperties(phy,&count,nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  inst.vkGetPhysicalDeviceQueueFamilyProperties(phy,&count,families.data());
  const auto bits=families.at(rig.context->queue_family()).timestampValidBits;
  REQUIRE(bits>0);REQUIRE(bits<=64);
  const auto tick_mask=bits==64?~std::uint64_t{0}:(std::uint64_t{1}<<bits)-1;
  VkQueryPool pool=VK_NULL_HANDLE;
  const VkQueryPoolCreateInfo info{.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType=VK_QUERY_TYPE_TIMESTAMP,.queryCount=2};
  REQUIRE(create(dev,&info,nullptr,&pool)==VK_SUCCESS);
  auto timed=record(rig,[&](Recorder& recorder)->Done {
    auto start=recorder.commands([&](VkCommandBuffer cmd){reset(cmd,pool,0,2);stamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,pool,0);});
    if(!start)return start;
    auto result=emit(recorder);if(!result)return result;
    return recorder.commands([&](VkCommandBuffer cmd){stamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,pool,1);});
  });
  REQUIRE(timed->dispatches()==2);
  for(int pass=0;pass<32;++pass) {
    run(rig,*timed);std::array<std::uint64_t,2> ticks{};
    REQUIRE(results(dev,pool,0,2,sizeof(ticks),ticks.data(),sizeof(ticks[0]),
                    VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT)==VK_SUCCESS);
    gpu.push_back(static_cast<double>((ticks[1]-ticks[0])&tick_mask)*static_cast<double>(props.limits.timestampPeriod)/1000.0);
  }
  timed.reset();destroy(dev,pool,nullptr);
  const auto print=[](const char* key,const std::vector<double>& data){
    std::printf("\"%s\":[",key);
    for(std::size_t i=0;i<data.size();++i)std::printf("%s%.6f",i?",":"",data[i]);
    std::printf("]");
  };
  std::printf("GRAPH_BENCH_JSON {");print("service_us",service);std::printf(",");print("gpu_us",gpu);
  std::printf(",\"oracle_exact\":true,\"dispatches\":2,\"barriers\":1}\n");
#endif
}
