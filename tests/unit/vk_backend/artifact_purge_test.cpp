// The purge of stale artifacts from the Vulkan cache (net/build.h, purge_stale_artifacts): those of another
// format, of another driver version of this card or of another lowering go; those of another card, of a trial
// that changes the key, and everything that is not an artifact stay.
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "gpu/vulkan/backend/net/artifact.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/lower.h"

using namespace kirari::gpu::vk;

namespace {

void write(const std::filesystem::path& path, std::span<const std::byte> bytes) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

std::vector<std::byte> artifact(const std::string& device_key, std::uint32_t lowering) {
  net::ArtifactData data;
  data.lowering = lowering;
  data.model_id = "span";
  data.model_sha256 = "abc";
  data.device_key = device_key;
  return net::serialize(data);
}

}  // namespace

TEST_CASE("Cache Vulkan : purge des artefacts périmés", "[vk_backend][backend]") {
  const kirari::test::ScratchDir dir("purge");
  DeviceProfile profile;
  profile.driver_build = "620.85.02:9b154080";
  profile.stable_key = "10de:2782:NVIDIA";
  profile.key = profile.stable_key + ":" + profile.driver_build;
  const auto at = [&](const char* name) { return dir.path() / name; };
  write(at("actuel.ajpvk"), artifact(profile.key, net::kLoweringVersion));
  write(at("essai.ajpvk"), artifact(profile.key + ":sans-matrices", net::kLoweringVersion));
  write(at("autre-carte.ajpvk"), artifact("1002:744c:radv:25.2.8:1", net::kLoweringVersion));
  write(at("ancien-pilote.ajpvk"), artifact("10de:2782:NVIDIA:620.70.06:9b118180", net::kLoweringVersion));
  write(at("ancien-abaissement.ajpvk"), artifact(profile.key, net::kLoweringVersion - 1));
  std::vector<std::byte> old_format = artifact(profile.key, net::kLoweringVersion);
  old_format[8] =
      static_cast<std::byte>(net::kArtifactVersion - 1);  // the version follows the eight magic bytes
  write(at("ancien-format.ajpvk"), old_format);
  const std::vector<std::byte> junk(64, std::byte{7});
  write(at("autre.ajpvk"), junk);
  write(at("ancien-pilote.bin"), artifact("10de:2782:NVIDIA:620.70.06:9b118180", net::kLoweringVersion));

  const net::Purged purged = net::purge_stale_artifacts(dir.path(), profile);
  CHECK(purged.files == 3);
  CHECK(purged.bytes > 0);
  for (const char* kept :
       {"actuel.ajpvk", "essai.ajpvk", "autre-carte.ajpvk", "autre.ajpvk", "ancien-pilote.bin"})
    CHECK(std::filesystem::exists(at(kept)));
  for (const char* gone : {"ancien-pilote.ajpvk", "ancien-abaissement.ajpvk", "ancien-format.ajpvk"})
    CHECK_FALSE(std::filesystem::exists(at(gone)));
  // The current format is always read back in full after the purge.
  CHECK(net::read_stamp(artifact(profile.key, net::kLoweringVersion))->device_key == profile.key);
}
