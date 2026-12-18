// The Artifact keys of the CUDA backend's fused engines (verdict/keys.h), read back without CUDA: a written
// key reads back identically, a key of another engine, damaged, or one that would leave the cache folder is
// refused.
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "gpu/nvidia/verdict/keys.h"

namespace kirari::gpu::cuda {

TEST_CASE("DistilDRBA fusionné (TensorRT) : la clé d'artefact se relit, une clé abîmée est refusée",
          "[gpu][fused_keys]") {
  const DrbaFusedKey key{
      .height = 1088, .width = 1920, .plan = {.tail = 4}, .engines = {"enc", "b0", "b1", "b2"}};
  const std::string text = drba_fused_artifact_key(key);
  CHECK(text == "drba-fused:1088x1920:4:enc,b0,b1,b2");
  const auto parsed = drba_fused_artifact_key_parse(text);
  REQUIRE(parsed);
  CHECK(parsed->height == 1088);
  CHECK(parsed->width == 1920);
  CHECK(parsed->plan == key.plan);
  CHECK(parsed->engines == key.engines);
  CHECK_FALSE(drba_fused_artifact_key_parse("rife-fused:1088x1920:image:8,4,2,1:a,b,c,d,e"));
  CHECK_FALSE(drba_fused_artifact_key_parse("drba-fused:1088x1920:4:enc,b0,b1"));      // one engine short
  CHECK_FALSE(drba_fused_artifact_key_parse("drba-fused:1088x1920:5:enc,b0,b1,b2"));   // split
  CHECK_FALSE(drba_fused_artifact_key_parse("drba-fused:1080x1920:4:enc,b0,b1,b2"));   // 1080 % 32
  CHECK_FALSE(drba_fused_artifact_key_parse("drba-fused:1088x1920:4:enc,b0,b1,/b2"));  // outside the cache
  CHECK_FALSE(drba_fused_artifact_key_parse("drba-fused:1088x1920:4x:enc,b0,b1,b2"));
}

TEST_CASE("TemporalFix fusionné (TensorRT) : la clé d'artefact se relit, une clé abîmée est refusée",
          "[gpu][fused_keys]") {
  const TfixFusedKey key{
      .window = true, .height = 540, .width = 960, .half = true, .engines = {"b0", "b1", "b2", "c"}};
  const std::string text = tfix_fused_artifact_key(key);
  CHECK(text == "tfix-fused:window:540x960:1:b0,b1,b2,c");
  const auto parsed = tfix_fused_artifact_key_parse(text);
  REQUIRE(parsed);
  CHECK(parsed->window);
  CHECK(parsed->half);
  CHECK(parsed->height == 540);
  CHECK(parsed->engines == key.engines);
  CHECK(tfix_fused_artifact_key_parse("tfix-fused:encoder:1080x1920:0:enc"));
  // The window's engines in HWC8: a last field, absent from older keys.
  const auto hwc8 = tfix_fused_artifact_key_parse("tfix-fused:window:540x960:0:b0,b1,b2,c:hwc8");
  REQUIRE(hwc8);
  CHECK(hwc8->hwc8);
  CHECK(tfix_fused_artifact_key(*hwc8) == "tfix-fused:window:540x960:0:b0,b1,b2,c:hwc8");
  CHECK_FALSE(tfix_fused_artifact_key_parse("tfix-fused:window:540x960:0:b0,b1,b2,c")->hwc8);
  CHECK_FALSE(tfix_fused_artifact_key_parse("tfix-fused:window:540x960:0:b0,b1,b2,c:hwc4"));
  CHECK_FALSE(tfix_fused_artifact_key_parse("tfix-fused:encoder:1080x1920:0:enc,b0"));  // one engine too many
  CHECK_FALSE(tfix_fused_artifact_key_parse("tfix-fused:window:541x960:0:b0,b1,b2,c"));     // impaire
  CHECK_FALSE(tfix_fused_artifact_key_parse("tfix-fused:window:540x960:2:b0,b1,b2,c"));     // demi-taille
  CHECK_FALSE(tfix_fused_artifact_key_parse("tfix-fused:window:540x960:0:b0,b1,b2,../c"));  // off cache
  CHECK_FALSE(tfix_fused_artifact_key_parse("drba-fused:1088x1920:4:enc,b0,b1,b2"));
  // "Always use native CUDA": a single engine, the tag, for the encoder as for the window.
  const TfixFusedKey direct{
      .window = true, .height = 540, .width = 960, .engines = {std::string(kTfixCudaTag)}, .hwc8 = true};
  const auto direct_back = tfix_fused_artifact_key_parse(tfix_fused_artifact_key(direct));
  REQUIRE(direct_back);
  CHECK(direct_back->engines == direct.engines);
  CHECK(direct_back->window);
  CHECK(tfix_fused_artifact_key_parse("tfix-fused:encoder:1080x1920:0:cuda-direct-v1"));
  CHECK_FALSE(
      tfix_fused_artifact_key_parse("tfix-fused:window:540x960:0:enc"));  // a single engine, not the tag
}

TEST_CASE("GMFSS natif (TensorRT) : la clé d'artefact se relit, une clé abîmée est refusée",
          "[gpu][fused_keys]") {
  const GmfssFusedKey key{.height = 384, .width = 640, .engines = {"fusion.engine", "ifnet.engine"}};
  const std::string text = gmfss_fused_artifact_key(key);
  CHECK(text == "gmfss-fused:384x640:fusion.engine,ifnet.engine");
  const auto parsed = gmfss_fused_artifact_key_parse(text);
  REQUIRE(parsed);
  CHECK(parsed->height == 384);
  CHECK(parsed->width == 640);
  CHECK(parsed->engines == key.engines);
  CHECK_FALSE(gmfss_fused_artifact_key_parse("gmfss-fused:384x640:fusion"));           // the IFNet is missing
  CHECK_FALSE(gmfss_fused_artifact_key_parse("gmfss-fused:380x640:fusion,ifnet"));     // not a multiple of 32
  CHECK_FALSE(gmfss_fused_artifact_key_parse("gmfss-fused:384x640:fusion,../ifnet"));  // outside the cache
  CHECK_FALSE(gmfss_fused_artifact_key_parse("tfix-fused:encoder:1080x1920:0:enc"));
}

TEST_CASE("GMFSS natif (TensorRT) : la clé de la paire se relit, et ne se prend pas pour celle de la fusion",
          "[gpu][fused_keys]") {
  const GmfssFusedKey key{.height = 384, .width = 640, .engines = {"pair.engine", "flow.engine"}};
  const std::string text = gmfss_pair_artifact_key(key);
  CHECK(text == "gmfss-pair:384x640:pair.engine,flow.engine");
  const auto parsed = gmfss_pair_artifact_key_parse(text);
  REQUIRE(parsed);
  CHECK(parsed->height == 384);
  CHECK(parsed->width == 640);
  CHECK(parsed->engines == key.engines);
  CHECK_FALSE(gmfss_fused_artifact_key_parse(text));  // the backend loads each key by its prefix
  CHECK_FALSE(gmfss_pair_artifact_key_parse(gmfss_fused_artifact_key(key)));
  CHECK_FALSE(gmfss_pair_artifact_key_parse("gmfss-pair:384x640:pair"));        // the flow is missing
  CHECK_FALSE(gmfss_pair_artifact_key_parse("gmfss-pair:384x630:pair,flow"));   // not a multiple of 32
  CHECK_FALSE(gmfss_pair_artifact_key_parse("gmfss-pair:384x640:pair,/flow"));  // outside the cache
}

}  // namespace kirari::gpu::cuda
