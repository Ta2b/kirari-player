// Contrat CPU-only du SDK NCNN 20261020 : métadonnées VkMat, sans aucun appel Vulkan.
// Ne prouve PAS qu'un VkDevice emprunté ou un VkBuffer inter-device soit supporté.
#include <cassert>
#include <cstddef>
#include <iostream>
#include <string_view>
#include <type_traits>

#include <ncnn/allocator.h>
#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <ncnn/mat.h>

namespace {

// Vérification de l'API publique exacte, pas de tentative de contourner les
// membres privés (ni de recréer un objet polymorphe ou un handle Vulkan).
static_assert(std::is_constructible_v<ncnn::VulkanDevice, int>);
static_assert(!std::is_constructible_v<ncnn::VulkanDevice, VkDevice>);
static_assert(!std::is_constructible_v<ncnn::VulkanDevice, VkDevice, VkQueue>);
static_assert(!std::is_constructible_v<ncnn::VkCompute, const ncnn::VulkanDevice*, VkQueue, VkCommandBuffer>);

struct Boundary {
  std::string_view label;
  int c, h, w;
  int pack;
};

// L'allocateur gère exclusivement la métadonnée NCNN : le VkBuffer et sa mémoire
// restent possédés par l'intégrateur. Ne jamais l'utiliser comme allocateur de
// blob/workspace général. nullptr dans cette sonde CPU, jamais avec un dispatch.
class OneBorrowedAllocation final : public ncnn::VkAllocator {
public:
  explicit OneBorrowedAllocation(std::size_t size)
      : ncnn::VkAllocator(nullptr) {
    metadata.offset = 256;
    metadata.capacity = size;
    metadata.access_flags = VK_ACCESS_SHADER_WRITE_BIT;
    metadata.stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  }
  ncnn::VkBufferMemory* fastMalloc(std::size_t size) override {
    if (issued || size != metadata.capacity) return nullptr;
    issued = true;
    return &metadata;
  }
  void fastFree(ncnn::VkBufferMemory* value) override {
    assert(value == &metadata && issued && !released);
    released = true;
    // Ne libère aucune ressource Vulkan (propriétaire externe).
  }
  ncnn::VkImageMemory* fastMalloc(int, int, int, std::size_t, int) override { return nullptr; }
  void fastFree(ncnn::VkImageMemory*) override { assert(false); }

  ncnn::VkBufferMemory metadata{};
  bool issued = false;
  bool released = false;
};

void check(Boundary f, std::size_t scalar) {
  assert(f.c % f.pack == 0);
  const int groups = f.c / f.pack;
  const auto packed_element = scalar * f.pack;
  const auto plane_bytes = static_cast<std::size_t>(f.w) * f.h * packed_element;
  const auto cstep_bytes = (plane_bytes + 15) / 16 * 16;
  const auto capacity = cstep_bytes * groups;
  const auto contiguous = static_cast<std::size_t>(f.c) * f.h * f.w * scalar;
  ncnn::VkBufferMemory plain{};
  plain.offset = 256;
  plain.capacity = capacity;
  plain.refcount = 123; // la vue externe ne l'utilise/ne le modifie pas.
  {
    ncnn::VkMat view(f.w, f.h, groups, &plain, packed_element, f.pack, nullptr);
    ncnn::VkMat copy(view);
    assert(!view.empty() && view.data == &plain && copy.data == &plain);
    assert(view.refcount == nullptr && copy.refcount == nullptr);
    assert(view.cstep * packed_element == cstep_bytes && view.buffer_offset() == plain.offset);
    assert(view.buffer_capacity() == capacity && view.elembits() == int(scalar * 8));
  }
  assert(plain.refcount == 123);

  // Construction NCNN "possédée" mais allocation empruntée : le compteur
  // existe et l'allocateur reprend seulement son propre descripteur. Cela évite
  // le déréférencement nul lightmode/inplace de la vue externe directe.
  OneBorrowedAllocation allocator(capacity);
  {
    ncnn::VkMat owner(f.w, f.h, groups, packed_element, f.pack, &allocator);
    assert(!owner.empty() && owner.refcount != nullptr && *owner.refcount == 1);
    assert(owner.data == &allocator.metadata && owner.buffer_capacity() == capacity);
    {
      ncnn::VkMat extractor_copy(owner);
      assert(*owner.refcount == 2 && !allocator.released);
      assert(extractor_copy.data == owner.data);
    }
    assert(*owner.refcount == 1 && !allocator.released);
  }
  assert(allocator.issued && allocator.released);
  std::cout << f.label << " scalar=" << scalar << " pack=" << f.pack
            << " stride_bytes=" << cstep_bytes << " capacity=" << capacity
            << " raw_nchw_bytes=" << contiguous << " padding=" << capacity - contiguous
            << " raw_view_refcount_null=true borrowed_descriptor_release_once=true"
            << " raw_nchw_layout=" << ((f.pack == 1 && capacity == contiguous) ? "match" : "convert")
            << '\n';
}
} // namespace

int main() {
  constexpr Boundary shapes[] = {
      {"tfix-in", 26, 270, 480, 1}, {"tfix-out", 11, 68, 120, 1},
      {"span-in", 64, 540, 960, 4}, {"span-out", 64, 540, 960, 4},
      {"rife-in", 28, 384, 640, 4}, {"rife-out", 52, 192, 320, 4},
      {"odd-control", 2, 3, 5, 1},
  };
  for (auto shape : shapes) {
    check(shape, 2);
    check(shape, 4);
  }
  std::cout << "CPU_ONLY_NO_VULKAN_CALLS\n";
}
