// The Artifact keys of the CUDA backend's fused engines (DistilDRBA, TemporalFix, GMFSS) and what native RIFE
// reads from its manifest: what load() must know, written and read back without CUDA
// (kirari::cuda_fused_keys, tested on every platform).
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "kernels/spec/drba_fused.h"
#include "kernels/spec/rife_fused.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda {

// What native RIFE must know from its manifest (nets/rife/backend.cpp, rife_key): the size, the output, the
// frame's warp and the split of the blocks. The Artifact only carries "rife-cuda:<sha>" and the manifest.
struct RifeFusedKey {
  int height = 0;
  int width = 0;
  bool motion = false;
  kernels::RifeWarp warp = kernels::RifeWarp::Bilinear;  // the frame's warp ("image-cubic" output)
  kernels::RifeFusedPlan plan;
};

// The key of an Artifact of this engine: "drba-fused:<h>x<w>:<t>:<engine0>,<engine1>,<engine2>,<engine3>",
// the engines being the cache files, in the order encoder, blocks 0 to 2. Artifact only carries the key and a
// path: the key says everything load() must know.
struct DrbaFusedKey {
  int height = 0;
  int width = 0;
  kernels::DrbaFusedPlan plan;
  std::vector<std::string> engines;
};
std::string drba_fused_artifact_key(const DrbaFusedKey& key);
// Nothing if the key is that of another engine or unreadable.
std::optional<DrbaFusedKey> drba_fused_artifact_key_parse(std::string_view text);

// The key of a fused TemporalFix Artifact (kernels/spec/tfix_fused.h): "tfix-fused:<encoder|window>:
// <h>x<w>:<half 0|1>:<engine0>,…[:hwc8]", the size being that of the network, the engines the cache files in
// manifest order (encoder; or blocks 0 to 2 and the confidence head). "hwc8": the window's engines have
// per-pixel I/O; an older key, without it, stays readable (engines in planes). A single engine kTfixCudaTag:
// no engine file, the weights read from the manifest into the native kernels ("Always use native CUDA").
inline constexpr std::string_view kTfixCudaTag = "cuda-direct-v1";
struct TfixFusedKey {
  bool window = true;
  int height = 0;
  int width = 0;
  bool half = false;
  std::vector<std::string> engines;
  bool hwc8 = false;
};
std::string tfix_fused_artifact_key(const TfixFusedKey& key);
std::optional<TfixFusedKey> tfix_fused_artifact_key_parse(std::string_view text);

// The key of an Artifact of GMFSS's native fusion (onnx/gmfss_fused.h): "gmfss-fused:<h>x<w>:<fusion>,
// <ifnet>", the size being that of the fusion (half the padded planes, multiples of 32), the engines the
// cache files of the whole fusion then of its IFNet. The GridNet's weights are read back from the ONNX that
// the manifest names, the Artifact's path.
struct GmfssFusedKey {
  int height = 0;
  int width = 0;
  std::vector<std::string> engines;
};
std::string gmfss_fused_artifact_key(const GmfssFusedKey& key);
std::optional<GmfssFusedKey> gmfss_fused_artifact_key_parse(std::string_view text);

// The key of an Artifact of GMFSS's native pair (onnx/gmfss_pair_split.h): "gmfss-pair:<h>x<w>:<pair>,
// <flow>", same fields as the fusion (the size is that of the fusion, the frames at twice that). The split
// and the weights of the FeatureNet and the MetricNet are read back from the manifest, the Artifact's path.
std::string gmfss_pair_artifact_key(const GmfssFusedKey& key);
std::optional<GmfssFusedKey> gmfss_pair_artifact_key_parse(std::string_view text);

}  // namespace kirari::gpu::cuda
