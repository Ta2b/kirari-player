// Diagnostic resident 1x service: fresh pair, real input+engine+same-resolution ring.
#include <chrono>
#include <iomanip>

namespace kirari::gpu::vk::test {
namespace {
struct DualServiceArm {
  VulkanBackend& backend;
  bool motion;
  std::unique_ptr<Engine> engine;
  std::unique_ptr<TensorBuffer> a,b,input,out,mask,middle;
  StorageImage image;
  TimelineSemaphore sem;
  RingSlotDesc slot;
  std::uint64_t signal=1;

  DualServiceArm(VulkanBackend& bk,const Artifact& artifact,bool motion_mode,const std::vector<std::byte>& source,std::uint32_t index)
      :backend(bk),motion(motion_mode),engine(dual_load(bk,artifact,motion_mode)),
       a(rgb_tensor(bk,dw,dsource,TensorType::F16)),b(rgb_tensor(bk,dw,dsource,TensorType::F16)),
       input(require_value(bk.alloc_tensor(TensorType::F16,{.dims={1,11,dh,dw}}))),
       out(rgb_tensor(bk,dw,dh,TensorType::F16,motion_mode?4:3)),
       mask(motion_mode?rgb_tensor(bk,dw,dh,TensorType::F16,1):nullptr),
       middle(motion_mode?nullptr:rgb_tensor(bk,dw,dsource,TensorType::F16)),
       image(require_value(StorageImage::create(bk.context(),bk.memory(),dw,dsource))),
       sem(require_value(TimelineSemaphore::create(bk.context(),0))),
       slot{.index=index,.generation=1,.width=dw,.height=dsource,.image=detail::to_bits(image.image()),.semaphore=detail::to_bits(sem.handle())}{
    stage_upload(bk,a->tensor(),endpoints(source,0));stage_upload(bk,b->tensor(),endpoints(source,3));
  }
  double invoke(){
    auto& fused=dynamic_cast<RifeFusedEngine&>(*engine);const auto encodes=fused.encodes();
    const auto start=std::chrono::steady_clock::now();
    REQUIRE(backend.kernels()->rife_input(a->tensor(),b->tensor(),.5F,input->tensor()));const std::array ins{input->tensor()};
    if(motion){
      std::array outs{out->tensor(),mask->tensor()};REQUIRE(backend.enqueue(fused,ins,outs));
      const Motion m{.flow=out->tensor(),.mask=mask->tensor(),.area={.x=0,.y=dtop,.width=dw,.height=dsource},.warp=kernels::RifeWarp::Bilinear,.pan_lock=false,.at_instant=true};
      REQUIRE(backend.kernels()->warp_blend_ring(a->tensor(),b->tensor(),m,.5F,{.slot=&slot,.sync={.wait_value=signal-1,.signal_value=signal}}));
    }else{
      std::array outs{out->tensor()};REQUIRE(backend.enqueue(fused,ins,outs));REQUIRE(backend.kernels()->rife_crop(out->tensor(),middle->tensor()));
      REQUIRE(backend.kernels()->write_ring(middle->tensor(),slot,{.wait_value=signal-1,.signal_value=signal}));
    }
    REQUIRE(backend.context().wait_on_host(sem.at(signal)));
    const auto finish=std::chrono::steady_clock::now();
    REQUIRE(fused.encodes()==encodes+2);REQUIRE(sem.signal(signal+1));signal+=2;
    return std::chrono::duration<double,std::milli>(finish-start).count();
  }
  void verify(const std::vector<std::byte>& source){
    REQUIRE(static_cast<bool>(stage_readback(backend,input->tensor())==source));
    const auto raw=require_value(read_rgba16(backend.context(),backend.memory(),image));
    const auto ref=motion?old_motion/"425-1080/nia1080/ring1.rgba16":old_image/"425-1080/nia1080/ring.rgba16";
    exact_bytes(ref,std::as_bytes(std::span(raw)));
  }
};
} // namespace

TEST_CASE("Dual RIFE strict resident service 1x ABBA", "[.rife_dual_service_1x]"){
  auto backend=make_backend(dual_root/"cache",{.strict_precision=true,.rife_fused_for_tests=true});REQUIRE(backend->capabilities().rife_fused);
  auto ia=dual_artifact(*backend,"rife_v4.25",prepare::RifeFusedOutput::Image),ma=dual_artifact(*backend,"rife_v4.25",prepare::RifeFusedOutput::Motion);
  const auto source=stage_file(fixture_root/"nia1080.f16",11U*dplane*2U);
  DualServiceArm image(*backend,ia,false,source,0),motion(*backend,ma,true,source,1);
  for(int j=0;j<5;++j){(void)image.invoke();(void)motion.invoke();}
  image.verify(source);motion.verify(source);
  const std::array order{false,true,true,false,true,false,false,true};
  for(std::size_t p=0;p<order.size();++p){
    auto& arm=order[p]?motion:image;
    for(int n=0;n<7;++n){const double ms=arm.invoke();std::cout<<"DUAL_SERVICE "<<p<<" "<<(order[p]?"motion":"image")<<" "<<n<<" "<<std::fixed<<std::setprecision(6)<<ms<<"\n";}
  }
  image.verify(source);motion.verify(source);
  std::cout<<"DUAL_SERVICE_FINAL_RING_EXACT\n";
}
} // namespace kirari::gpu::vk::test
