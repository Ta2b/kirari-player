// Bounded reserve of subtitle atlases and their read-only sharing (contract: atlas_pool.h).
#include "subs/atlas_pool.h"

namespace kirari::subs {

std::unique_ptr<SubtitleAtlas> AtlasPool::take() {
  if (!free_.empty()) {
    std::unique_ptr<SubtitleAtlas> atlas = std::move(free_.back());
    free_.pop_back();
    return atlas;
  }
  if (created_ == kMaxAtlasesInFlight) return nullptr;
  ++created_;
  return std::make_unique<SubtitleAtlas>();
}

void AtlasPool::give_back(std::unique_ptr<SubtitleAtlas> atlas) {
  // An atlas that does not come from here would exceed the bound: it is destroyed.
  if (atlas == nullptr || free_.size() == created_) return;
  free_.push_back(std::move(atlas));
}

std::shared_ptr<const SubtitleAtlas> AtlasPool::share(std::unique_ptr<SubtitleAtlas> atlas) const {
  // shared_ptr hands the deleter the original, non-const pointer: we take back its ownership to return it.
  // The deleter (copy of the route) exists before the atlas leaves its unique_ptr: nothing leaks if the copy
  // fails.
  auto release = [route = route_](SubtitleAtlas* released) {
    std::unique_ptr<SubtitleAtlas> owned(released);
    if (route) route(std::move(owned));
  };
  return {atlas.release(), std::move(release)};
}

}  // namespace kirari::subs
