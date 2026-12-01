#include <cstdio>
#include <ncnn/net.h>
#include <ncnn/layer_type.h>

class TestGrid : public ncnn::Layer {
public:
  TestGrid() {
    one_blob_only = false;
    support_vulkan = true;
    support_vulkan_packing = false;
  }

  int load_param(const ncnn::ParamDict& p) override {
    return p.get(0, -1) == 1 && p.get(1, -1) == 2 && p.get(2, -1) == 1 && p.get(3, -1) == 1
        ? 0 : -1;
  }
};

ncnn::Layer* create(void*) {
  return new TestGrid;
}

void destroy(ncnn::Layer* layer, void*) {
  delete layer;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    return 2;
  }
  ncnn::Net net;
  net.opt.use_vulkan_compute = false;
  if (net.register_custom_layer("GridSample", create, destroy, nullptr) || net.load_param(argv[1])) {
    return 1;
  }
  int count = 0;
  for (const ncnn::Layer* layer : net.layers()) {
    if (layer->typeindex == ncnn::LayerType::GridSample) {
      if (!layer->support_vulkan || layer->support_vulkan_packing || !dynamic_cast<const TestGrid*>(layer)) {
        return 1;
      }
      ++count;
    }
  }
  std::printf("overridden=%d\n", count);
  return count == 8 || count == 10 ? 0 : 1;
}
