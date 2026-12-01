#include <cassert>
#include <limits>

#include "gmfss_tiles_trace.h"

namespace trace = kirari::gpu::cuda::gmfss_tiles_trace;

int main() {
  const struct Layer {
    int piece = 5, kind = 4, ih = 32, iw = 64, oh = 16, ow = 32, cin = 16, cout = 32, in_ld = 24, out_ld = 48,
        skip_ld = 56, phases = 4, activation = 1, blocked8 = 0, skip = 3, from = 1, to = 2;
    float in_slope = 0.5F;
  } layer;
  const struct Config {
    int kc = 16, ct = 32, rows = 2, ksplit = 1, bands = 4;
    bool ahead = true, compact_encoder = false, resident_residual = true;
  } cfg;
  const struct Rows {
    int ih, oh;
  } rows{16, 8};
  struct Timing {
    float ms;
    bool differs;
  };
  trace::run = 1;
  trace::network = "MetricNet";
  const trace::Key search{7, 1, 2};
  const trace::Key twin{8, 2, 2};
  const trace::Key failed{9, 3, 2};
  trace::line("KT1\tidentity\t1\t%s\t60\tabc\n",
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  const Timing unavailable{std::numeric_limits<float>::infinity(), false};
  const Timing winner{0.25F, false};
  const Timing parity{0.125F, true};
  trace::candidate(search, cfg, trace::sample("cache", false, &unavailable, {}));
  trace::candidate(search, cfg, trace::sample("search", false, &parity, {0.125F, 0.25F, 0.25F}));
  trace::Sample selected;
  {
    trace::Capture capture(true);
    assert(trace::destination != nullptr);
    *trace::destination = {1.F, 0.25F, 0.5F};
    {
      trace::Capture disabled(false);
      assert(trace::destination == nullptr);
    }
    assert(trace::destination == &capture.batches);
    selected = trace::sample("search", true, &winner, capture.batches);
  }
  assert(trace::destination == nullptr);
  selected.selected = true;
  trace::candidate(search, cfg, selected);
  trace::shape(search, layer, rows, "search", 2);
  trace::shape(twin, layer, Rows{}, "twin_unmeasured", 0, 7);
  trace::candidate(failed, cfg, trace::sample<Timing>("search", true, nullptr, {}));
  trace::shape(failed, layer, rows, "error", 1);
}
