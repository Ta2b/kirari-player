// Bounded reserve of atlases: at most kMaxAtlasesInFlight exist. A filled atlas leaves read-only; its last
// reference sends it back through the return route, which pushes it into the subs thread's mailbox
// (AtlasReturned). The reserve itself belongs to the subs thread alone.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "subs/subtitle_frame.h"

namespace kirari::subs {

// Called by the thread that releases an atlas's last reference, from a destructor: it does not block and
// throws nothing. If it does not keep the atlas, it is destroyed.
using AtlasReturn = std::function<void(std::unique_ptr<SubtitleAtlas>)>;

class AtlasPool {
 public:
  explicit AtlasPool(AtlasReturn route) : route_(std::move(route)) {}

  // A free atlas, created if one is missing, or nullptr if all are in flight.
  std::unique_ptr<SubtitleAtlas> take();
  // Puts back a returned atlas, or one unused after take().
  void give_back(std::unique_ptr<SubtitleAtlas> atlas);
  // Shares a filled atlas; the route brings it back when nobody reads it anymore.
  std::shared_ptr<const SubtitleAtlas> share(std::unique_ptr<SubtitleAtlas> atlas) const;

  // Atlases out of the reserve and not yet returned.
  std::size_t in_flight() const { return created_ - free_.size(); }

 private:
  AtlasReturn route_;
  std::vector<std::unique_ptr<SubtitleAtlas>> free_;
  std::size_t created_ = 0;
};

}  // namespace kirari::subs
