void span_retune_service(const std::string& cell,bool candidate){
  const fs::path root=KIRARI_PRIVATE_SPAN_MOTION;
  const fs::path plan=candidate?KIRARI_SPAN_RETUNE_CANDIDATE:KIRARI_SPAN_RETUNE_LOCAL;
  const fs::path folder=root/"service"/cell;REQUIRE(fs::is_directory(folder));
  auto backend=make_backend(folder/"cache",{.autotune=false,.strict_precision=true});
  auto artifact_data=require_value(net::deserialize(require_value(net::read_file(plan))));
  REQUIRE(net::verify_artifact(artifact_data,backend->profile()));
  Artifact artifact{.cache_key="private-full-coopmat-tile-retune-v1",.path=plan};
  auto loaded=backend->load(artifact);if(!loaded)FAIL(loaded.error().detail);
  auto a=rgb_tensor(*backend,mw,msh,TensorType::F16),b=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16);
  const auto src=stage_file(KIRARI_PRIVATE_SPAN_FIXTURE,3U*msource*2U);
  const auto expected=stage_file(candidate?root/"captures/span-fixed.f16":fs::path(KIRARI_SPAN_BASE_QUALITY),12U*msource*2U);
  stage_upload(*backend,a->tensor(),src);
  const std::array ins{a->tensor()};std::array outs{b->tensor()};
  const auto dispatch=[&]{REQUIRE(backend->enqueue(**loaded,ins,outs));REQUIRE(backend->queue().flush());REQUIRE(backend->context().wait_on_host(backend->queue().last()));};
  dispatch();REQUIRE(static_cast<bool>(stage_readback(*backend,b->tensor())==expected));
  for(int i=0;i<3;++i)dispatch();
  const auto csv=folder/"times.csv";REQUIRE_FALSE(fs::exists(csv));std::ofstream f(csv);f<<"sample,service_ms\n";
  for(int i=0;i<10;++i){const auto start=std::chrono::steady_clock::now();dispatch();f<<i<<','<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<'\n';}
  REQUIRE(static_cast<bool>(f));REQUIRE(static_cast<bool>(stage_readback(*backend,b->tensor())==expected));REQUIRE(static_cast<bool>(stage_readback(*backend,a->tensor())==src));
}
} // namespace
TEST_CASE("SPAN full tile retune service A1", "[.span_retune_service_a1]"){span_retune_service("a1",false);}
TEST_CASE("SPAN full tile retune service B1", "[.span_retune_service_b1]"){span_retune_service("b1",true);}
TEST_CASE("SPAN full tile retune service B2", "[.span_retune_service_b2]"){span_retune_service("b2",true);}
TEST_CASE("SPAN full tile retune service A2", "[.span_retune_service_a2]"){span_retune_service("a2",false);}
} // namespace kirari::gpu::vk::test
