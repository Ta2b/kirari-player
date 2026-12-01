// Diagnostic isolé : vrai encodeur/B0/B1 FP32, B2-B4 et sortie FP16. Aucun changement au moteur stock.
#include "mixed_spirv.h"
#include "gpu/vulkan/backend/kernel_ops_detail.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/sync.h"
#include "kernels/ref/color.h"
#include "kernels/ref/rife.h"

namespace kirari::gpu::vk::test {
namespace {
constexpr int mixed_h=384, mixed_w=640;
constexpr std::array<std::uint32_t,5> mixed_scale{8,8,4,2,1};
constexpr std::uint32_t mixed_plane=mixed_h*mixed_w;

BufferView mixed_view(const Tensor& t) {
  return {.buffer=detail::to_buffer(t.handle),.offset=t.offset,.size=dense_tensor_bytes(t.type,t.shape)};
}

Tensor mixed_sub(Tensor t,int channels,int first) {
  REQUIRE(t.type==TensorType::F32);
  REQUIRE(first+channels<=t.shape.dims[1]);
  t.shape.dims[1]=channels;
  t.offset+=static_cast<std::uint64_t>(first)*mixed_plane*4U;
  return t;
}

template <class Push, std::size_t N>
std::unique_ptr<Recording> mixed_record(VulkanBackend& backend,PipelineCache& pipelines,
                                        std::string_view name,std::span<const std::uint32_t> words,
                                        const std::array<Tensor,N>& tensors,const Push& push,
                                        std::array<std::uint32_t,3> groups,
                                        std::span<const std::uint32_t> constants={}) {
  std::array<BufferView,N> buffers{};
  for(std::size_t i=0;i<N;++i)buffers[i]=mixed_view(tensors[i]);
  auto pipeline=pipelines.get({.shader=name,.constants=constants,.buffers=static_cast<std::uint32_t>(N),
                               .push_bytes=sizeof(Push),.spirv=words});
  REQUIRE(pipeline);
  auto recorder=Recorder::begin(backend.context(),backend.memory());
  REQUIRE(recorder);
  REQUIRE(recorder->dispatch(**pipeline,buffers,{},detail::bytes_of(push),groups,DispatchOrder::AfterPrevious));
  return require_value(recorder->finish());
}

void mixed_case(const std::string& scene) {
  const fs::path root="/dev/shm/kirari-rife-mixed-prefix-v1";
  const fs::path dest=root/scene;
  const fs::path archive="/tmp/kirari-vk-real-diagnosis";
  REQUIRE(fs::is_directory(dest));
  auto backend=make_backend(root/"cache",{});
  auto pipelines=require_value(PipelineCache::create(backend->context()));
  REQUIRE(backend->profile().target.f16_storage);
  const Shape input_shape{.dims={1,11,mixed_h,mixed_w}};
  const kernels::RifeFusedPlan plan{.blocks=5,.reduce={8,8,4,2,1}};
  const fs::path input_file=archive/("rife_v4.25-"+scene+(scene=="stress"?"-public-input.f32":"-input.f32"));
  const auto original=stage_file(input_file,11U*mixed_plane*sizeof(float));
  const auto expected=planes_bytes(planes_from(original,mixed_w,mixed_h,11,TensorType::F32),TensorType::F16);
  const auto input=require_value(backend->alloc_tensor(TensorType::F16,input_shape));
  const auto rgb32=require_value(backend->alloc_tensor(TensorType::F32,{.dims={1,6,mixed_h,mixed_w}}));
  const auto encode=require_value(backend->alloc_tensor(TensorType::F32,{.dims={1,8,mixed_h,mixed_w}}));
  std::array<std::unique_ptr<TensorBuffer>,5> x,y;
  std::array<std::unique_ptr<Engine>,6> pieces;
  std::array<Shape,6> in_shapes,out_shapes;
  in_shapes[0]={.dims={1,3,mixed_h,mixed_w}};
  out_shapes[0]={.dims={1,4,mixed_h,mixed_w}};
  for(int k=0;k<5;++k){
    const auto i=static_cast<std::size_t>(k);
    const auto dx=kernels::rife_fused_x(plan,k,mixed_h,mixed_w),dy=kernels::rife_fused_y(plan,k,mixed_h,mixed_w);
    in_shapes[i+1]={.dims={1,dx.channels,dx.height,dx.width}};
    out_shapes[i+1]={.dims={1,dy.channels,dy.height,dy.width}};
    const auto type=k<2?TensorType::F32:TensorType::F16;
    x[i]=require_value(backend->alloc_tensor(type,in_shapes[i+1]));
    y[i]=require_value(backend->alloc_tensor(type,out_shapes[i+1]));
  }
  // Deux types d'artefacts distincts, pas de cast des sorties d'une pièce FP16 en F32.
  const std::string stem="rife_v4.25-fusion3-384x640-de0fb71ae50fe082-";
  const auto source=fs::path(KIRARI_RIFE_MODEL_DIR);  // seul le chemin exact de pièces ci-dessous est employé
  (void)source;
  Progress progress;
  progress.report=[](float fraction,const std::string& what){ INFO(what); (void)fraction; };
  for(std::size_t i=0;i<pieces.size();++i){
    const auto name=stem+(i==0?"encode":"bloc"+std::to_string(i-1))+(i<3?".fp32.onnx":".onnx");
    auto spec=spec_of(root/"models"/name);
    spec.precision=i<3?TensorType::F32:TensorType::F16;
    auto artifact=backend->build(spec,fixed(in_shapes[i]),progress);
    if(!artifact) FAIL(artifact.error().detail);
    pieces[i]=require_value(backend->load(*artifact));
    auto* vk=dynamic_cast<VulkanEngine*>(pieces[i].get()); REQUIRE(vk);
    const auto& graph=vk->net().graph();
    REQUIRE(graph.inputs.size()==1); REQUIRE(graph.outputs.size()==1);
    const auto datatype=i<3?ir::DataType::F32:ir::DataType::F16;
    REQUIRE(graph.tensors[graph.inputs[0]].type==datatype);
    REQUIRE(graph.tensors[graph.outputs[0]].type==datatype);
    if(i<3){
      for(const auto& t:graph.tensors) REQUIRE(t.type!=ir::DataType::F16);
      for(const auto& d:vk->net().program().dispatches){
        REQUIRE(d.shader.find("f16")==std::string::npos);
        REQUIRE(d.shader.find("tf32")==std::string::npos);
        REQUIRE(d.shader.find("fp8")==std::string::npos);
      }
    }
  }
  const auto out=rgb_tensor(*backend,mixed_w,mixed_h,TensorType::F16);
  const auto unused_mask=require_value(backend->alloc_tensor(TensorType::F16,{.dims={1,1,mixed_h,mixed_w}}));
  stage_upload(*backend,input->tensor(),expected);
  REQUIRE(stage_readback(*backend,input->tensor())==expected);
  std::vector<std::byte> sentinel(3U*mixed_plane*2U,std::byte{0xC3});
  stage_upload(*backend,out->tensor(),sentinel);
  std::vector<std::unique_ptr<Recording>> records;
  const auto submit=[&](std::unique_ptr<Recording> r){ REQUIRE(backend->queue().submit(*r)); records.push_back(std::move(r)); };
  const auto run=[&](std::size_t i,const Tensor& in,const Tensor& output){
    const std::array ins{in};std::array outs{output};REQUIRE(backend->enqueue(*pieces[i],ins,outs));
  };
  const auto groups=[](std::uint32_t a,std::uint32_t b,std::uint32_t gx,std::uint32_t gy){return std::array{(a+gx-1)/gx,(b+gy-1)/gy,1U};};
  submit(mixed_record(*backend,*pipelines,"rife_mixed_cast",mixed_spirv::cast,std::array{input->tensor(),rgb32->tensor()},
                       6U*mixed_plane,groups(6U*mixed_plane,1,256,1)));
  run(0,mixed_sub(rgb32->tensor(),3,0),mixed_sub(encode->tensor(),4,0));
  run(0,mixed_sub(rgb32->tensor(),3,3),mixed_sub(encode->tensor(),4,4));
  const std::array<std::uint32_t,5> entry{mixed_h,mixed_w,8,mixed_h/8,mixed_w/8};
  submit(mixed_record(*backend,*pipelines,"rife_mixed_entry",mixed_spirv::entry,
                       std::array{input->tensor(),encode->tensor(),x[0]->tensor()},entry,
                       groups(mixed_w/8,mixed_h/8,16,16)));
  run(1,x[0]->tensor(),y[0]->tensor());
  for(std::size_t k=1;k<5;++k){
    const auto d=mixed_scale[k];
    struct Push{std::uint32_t h,w,d,oh,ow,flows,pad[2];std::array<std::uint32_t,4> yh,yw,scale;};
    Push p{mixed_h,mixed_w,d,mixed_h/d,mixed_w/d,static_cast<std::uint32_t>(k),{}, {},{}, {}};
    for(std::size_t j=0;j<4;++j){p.yh[j]=mixed_h/mixed_scale[j]/2;p.yw[j]=mixed_w/mixed_scale[j]/2;p.scale[j]=mixed_scale[j];}
    // Chaque descriptor respecte son vrai dtype ; Y non encore produit jamais lu (pc.flows).
    const bool early=k==1;
    const std::array ys{input->tensor(),encode->tensor(),x[k]->tensor(),y[0]->tensor(),y[1]->tensor(),
                        early?y[0]->tensor():y[2]->tensor(),early?y[0]->tensor():y[3]->tensor()};
    submit(mixed_record(*backend,*pipelines,early?"rife_mixed_glue_early":"rife_mixed_glue_late",
                         early?std::span<const std::uint32_t>(mixed_spirv::early):std::span<const std::uint32_t>(mixed_spirv::late),
                         ys,p,groups(mixed_w/d,mixed_h/d,16,8)));
    run(k+1,x[k]->tensor(),y[k]->tensor());
  }
  const std::array<std::uint32_t,4> finish{mixed_h,mixed_w,mixed_h/2,mixed_w/2};
  const std::array<std::uint32_t,2> constants{0,0};
  submit(mixed_record(*backend,*pipelines,"rife_mixed_finish",mixed_spirv::finish,
                       std::array{input->tensor(),x[4]->tensor(),y[4]->tensor(),out->tensor(),unused_mask->tensor()},
                       finish,groups(mixed_w,mixed_h,16,16),constants));
  REQUIRE(backend->queue().flush());
  REQUIRE(backend->context().wait_on_host(backend->queue().last()));
  // Aucun transfert/host wait intermédiaire entre cast, encode, cinq CNN et finish.
  const auto actual=stage_readback(*backend,out->tensor());
  REQUIRE(actual!=sentinel); REQUIRE(stage_readback(*backend,input->tensor())==expected);
  stage_save(dest/"input.f16",expected);
  stage_save(dest/"output.f16",actual);
  stage_save(dest/"rgb.f32",stage_readback(*backend,rgb32->tensor()));
  stage_save(dest/"encode.f32",stage_readback(*backend,encode->tensor()));
  for(std::size_t k=0;k<5;++k){
    const auto ext=k<2?".f32":".f16";
    stage_save(dest/("X"+std::to_string(k)+ext),stage_readback(*backend,x[k]->tensor()));
    stage_save(dest/("Y"+std::to_string(k)+ext),stage_readback(*backend,y[k]->tensor()));
  }
}
} // namespace
TEST_CASE("RIFE mixte prefixe FP32 stress unique", "[.rife_mixed_stress]"){mixed_case("stress");}
TEST_CASE("RIFE mixte prefixe FP32 anime", "[.rife_mixed_anime]"){mixed_case("anime");}
TEST_CASE("RIFE mixte prefixe FP32 calibration", "[.rife_mixed_calibration]"){mixed_case("calibration");}
} // namespace kirari::gpu::vk::test
