#include "prepare/builder.h"
#include <iostream>
int main(int argc, char** argv) {
  using namespace kirari;
  if (argc != 2) return 1;
  const gpu::DeviceUuid uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  prepare::TrtexecConfig cfg{.runtime={.major=11,.minor=3,.patch=0,.headers_build=99,.cuda_runtime=13050},
      .device={.name="NVIDIA GeForce RTX 4070 Ti",.sm_major=8,.sm_minor=9,.uuid=uuid},
      .prebuilt_builder_sha256="5dc30d83cddf13cf09d1b3093e1912f2edbed77930bf00a78002f5617f7f49f8",
      .prebuilt_runtime_build=99,.prewarm_cache=true,.classic_prewarm=true};
  const gpu::ModelSpec model{.id="drba4k",.onnx_path=argv[1],.sha256="33943bec3fbaf2624673a7311e2ec52a300f2d5dd6e24c2a8ca0e0cee9764648"};
  const gpu::Shape shape{{1,7,2176,3840}};
  auto source=prepare::read_model(model,"input");
  if(!source) {std::cerr<<source.error().detail;return 2;}
  auto plan=prepare::plan_build(cfg,model,*source,{shape,shape,shape});
  if(!plan) {std::cerr<<plan.error().detail;return 3;}
  std::cout<<plan->engine_file<<'\n'<<plan->prebuilt_file<<'\n'<<prepare::recipe_timing_cache(cfg).filename().string()<<'\n';
}
