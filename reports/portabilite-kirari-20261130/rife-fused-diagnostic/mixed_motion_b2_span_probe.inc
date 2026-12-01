// Réel SPAN entier stock local, puis warp 2× avec champs B2 Nia déjà gelés et qualifiés.
void span_motion_case(){
  const fs::path root=KIRARI_PRIVATE_SPAN_MOTION;
  const fs::path source=KIRARI_PRIVATE_SPAN_MODEL;
  const fs::path nia=fs::path(KIRARI_PRIVATE_B2_STAGE)/"425-1080/nia1080";
  const auto padded=stage_file(nia/"input.f16",11U*mplane*2U);
  const auto a_bytes=motion_rgb(padded,0),b_bytes=motion_rgb(padded,3);
  const auto fixed_bytes=stage_file(KIRARI_PRIVATE_SPAN_FIXTURE,3U*msource*2U);
  auto backend=require_value(VulkanBackend::create(BackendInit{.cache_dir=root/"profile/profil/.cache/kirari/engines",
    .log=[](BackendLogLevel,std::string_view message){std::cout<<message<<'\n';}},BackendOptions{.strict_precision=true}));
  REQUIRE(backend->capabilities().ring_targets);
  const Shape shape{.dims={1,3,msh,mw}};Progress progress;
  auto artifact=backend->build(spec_of(source),fixed(shape),progress);if(!artifact)FAIL(artifact.error().detail);
  REQUIRE(artifact->path.filename()=="2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16-b29b2451673ccf33.ajpvk");
  auto loaded=backend->load(*artifact);if(!loaded)FAIL(loaded.error().detail);
  auto input=rgb_tensor(*backend,mw,msh,TensorType::F16);
  auto fixed_out=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16);
  auto a=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16),b=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16);
  const auto span=[&](const std::vector<std::byte>& bytes,const Tensor& out,const std::string& file){
    stage_upload(*backend,input->tensor(),bytes);REQUIRE(static_cast<bool>(stage_readback(*backend,input->tensor())==bytes));
    const std::array ins{input->tensor()};std::array outs{out};REQUIRE(backend->enqueue(**loaded,ins,outs));
    const auto result=stage_readback(*backend,out);REQUIRE(static_cast<bool>(read_tensor(*backend,out,result.size())==result));
    stage_save(root/"captures"/file,result);REQUIRE(static_cast<bool>(stage_readback(*backend,input->tensor())==bytes));
  };
  span(fixed_bytes,fixed_out->tensor(),"span-fixed.f16");span(a_bytes,a->tensor(),"span-A.f16");span(b_bytes,b->tensor(),"span-C.f16");
  auto flow=require_value(backend->alloc_tensor(TensorType::F16,{.dims={1,4,mh,mw}}));
  auto mask=require_value(backend->alloc_tensor(TensorType::F16,{.dims={1,1,mh,mw}}));
  const auto flow_bytes=stage_file(nia/"flow.f16",4U*mplane*2U),mask_bytes=stage_file(nia/"mask.f16",mplane*2U);
  stage_upload(*backend,flow->tensor(),flow_bytes);stage_upload(*backend,mask->tensor(),mask_bytes);
  REQUIRE(static_cast<bool>(stage_readback(*backend,flow->tensor())==flow_bytes));
  REQUIRE(static_cast<bool>(stage_readback(*backend,mask->tensor())==mask_bytes));
  const Motion motion{.flow=flow->tensor(),.mask=mask->tensor(),.area={.x=0,.y=mtop,.width=mw,.height=msh},
                      .warp=kernels::RifeWarp::Bilinear,.pan_lock=false,.at_instant=true};
  auto output=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16);
  auto image=require_value(StorageImage::create(backend->context(),backend->memory(),2U*mw,2U*msh));
  auto sem=require_value(TimelineSemaphore::create(backend->context(),0));
  const RingSlotDesc slot{.index=0,.generation=1,.width=2*mw,.height=2*msh,.image=detail::to_bits(image.image()),.semaphore=detail::to_bits(sem.handle())};
  REQUIRE(backend->kernels()->warp_blend(a->tensor(),b->tensor(),motion,.5F,output->tensor()));
  REQUIRE(backend->kernels()->warp_blend_ring(a->tensor(),b->tensor(),motion,.5F,{.slot=&slot,.sync={.wait_value=0,.signal_value=1}}));
  REQUIRE(backend->context().wait_on_host(sem.at(1)));
  const auto rgb=stage_readback(*backend,output->tensor());const auto ring=require_value(read_rgba16(backend->context(),backend->memory(),image));
  const auto teacher=kernels::ref::to_rgba16(rgb_from(rgb,2*mw,2*msh,TensorType::F16));REQUIRE(teacher);REQUIRE(static_cast<bool>(ring==*teacher));
  stage_save(root/"captures/warp-span.f16",rgb);stage_save(root/"captures/ring-span.rgba16",std::as_bytes(std::span(ring)));
}
} // namespace
TEST_CASE("SPAN stock local cold + B2 motion Nia real consumer 2x", "[.rife_motion_b2_span_nia]"){span_motion_case();}
} // namespace kirari::gpu::vk::test
