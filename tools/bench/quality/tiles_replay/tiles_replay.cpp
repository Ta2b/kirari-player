// tiles_replay: SPAN's whole-frame reuse and its moving tiles, replayed outside the player on the processor
// (CMakeLists.txt next to it). Its scene map is the frozen copy in oracle/: the NVOF map, carte_rejeu and
// app/play/scene_map.cpp it names are retired from the player and only live in git history.
//
//   tiles_replay [--divisor D] [--blocks N] [--deband] [--no-reuse] [--no-tiles] [--detail]
//                [--folder FOLDER]
//                [--composed-anchor | --sum-of-pairs | --bounded-sum [--threshold C]] [--masks FOLDER]
//                < tasks
//
// carte_rejeu's tasks, from a single excerpt: one neighbouring pair per line, in playback order, WIDTH HEIGHT
// A.y B.y FLOW (the rest of the line, carte_rejeu's OUTPUT, is ignored). 8-bit lumas and flows from nvof_dump
// --grid 4 --one-way --cost at the player's flow size; D: the divisor from working to flow size
// (scene_flow_divisor), the working size is WIDTH × D by HEIGHT × D. FOLDER: tasks written on another
// machine, each file of which is looked up by its bare name in FOLDER.
//
// For each frame, like the player:
// - the pair measurement and the difference to the anchor (kernels/spec/detect.h): worst block and difference
//   of each block, in 1/256 of a level, on blocks of 16 working pixels (16 / D flow pixels);
// - SpanReuse::decide then, on computed frames, SpanTiles::plan: the player's code, compiled as is, on the
//   native FP16 SPAN grid with N blocks (8 by default: tiles of 64 × 16 working pixels, a halo of one column
//   and four lines, nets/span/native16.cu). --deband: SPAN's input debanded (the debanding radius adds to
//   the halo); --no-reuse: SPAN on every frame; --no-tiles: whole-frame reuse alone;
// - the pair's map (previous, frame), which the player no longer reads for the tiles: kernels::ref, camera
//   fitted then refined, class smoothing, history cleared after a cut (app/play/scene_map.cpp), for the
//   --detail columns and the trial's cuts.
//
// Output: with --detail, one line per frame, "image K KIND TILES SX SY CORE TOTAL FITTED CX CY PAIR": KIND C
// (computed whole), R (reused whole), T (by tiles); TILES 1 if by tiles; SX SY the offset of the previous
// output (always zero); CORE out of TOTAL the recomputed tiles; FITTED 1 if the map has a camera; CX CY its
// displacement at the centre of the image (working pixels); PAIR the pair's worst block (levels); with
// --composed-anchor, the trial's kind and core. Then the two lines of the player's closing log, "SPAN reused:
// …" and "tiled SPAN: …", what SPAN's body computed (its share of a whole frame on every frame), its
// cost (the body, plus 6 % of a whole frame per frame by tiles, measured on the PC), and the trial's line.
//
// --composed-anchor: next to the player, the trial of tile_anchor.h, tiles decided on the difference of the
// pixels to the composed image of what produced the output, without NVOF; C: a block's threshold, hundredths
// of a level (70, the whole-frame reuse's, by default). --sum-of-pairs, --bounded-sum: its variants that
// bound the difference without a composed image, by the sum of the pairs, tightened or not by the difference
// to the last computed frame. --masks: for each frame K, K.core in FOLDER, the tiles the player (the trial
// with --composed-anchor and its variants) computed (one byte per tile, row by row; all for a whole frame,
// none for a reuse), which tiles_check.py replays against a 2× network.
//
// Differences from the player: the pair measurement reads here the flow luma, reduced by a factor D by area
// averaging, and not the working RGB or RIFE's copy: grain averages out in it, a pair looks a bit more held
// (more whole-frame reuses) and the block mesh a bit less jumpy; a real change keeps its mean difference over
// the same area. The map never misses a pair (no late or lost map). The chain is that of a SPAN playback
// before the warp, previous output intact.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "chain/run/upscale_reuse.h"
#include "kernels/ref/deband.h"
#include "kernels/ref/scene_camera.h"
#include "kernels/ref/scene_flow.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/span_tiles.h"
#include "tile_anchor.h"

namespace {

using namespace kirari;
using namespace kirari::kernels;

struct Options {
  int divisor = 1;
  int blocks = 8;  // SPAN blocks (SpanFp8Weights::kBlocks for AnimeJaNai)
  bool debanded = false;
  bool reuse = true;
  bool tiles = true;  // --no-tiles: whole-frame reuse alone
  bool detail = false;
  std::string folder;     // non-empty: each file of a task is looked up there, by its name
  bool composed = false;  // --composed-anchor: the trial of tile_anchor.h, next to the player
  bench::Bound bound = bench::Bound::Composed;  // --sum-of-pairs, --bounded-sum: its variants
  std::string masks;  // --masks: where to write the tiles computed by the trial, frame by frame
  int threshold = static_cast<int>(kHeldThreshold);  // --threshold, hundredths of a level
};

bool read_all(const std::string& path, std::span<std::byte> out) {
  std::ifstream in(path, std::ios::binary);
  in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
  return in.gcount() == static_cast<std::streamsize>(out.size());
}

// The native FP16 SPAN grid (nets/span/native16.cu, tile_grid) at the working size: tiles of 32 × 8
// half-resolution pixels; a reach of one half-resolution pixel per 3×3 of the longest path (conv_1, three per
// block, to_pixel).
SpanTileGrid native_grid(int work_w, int work_h, int blocks) {
  constexpr int kTw = 32, kTh = 8;
  const int reach = 1 + 3 * blocks + 1;
  return SpanTileGrid{.tile_w = 2 * kTw,
                      .tile_h = 2 * kTh,
                      .cols = span_tiles_along(work_w / 2, kTw),
                      .rows = span_tiles_along(work_h / 2, kTh),
                      .reach_cols = span_reach_tiles(reach, kTw),
                      .reach_rows = span_reach_tiles(reach, kTh),
                      .shift_step = 2,
                      .scale = 2};
}

// The pair's map like app/play/scene_map.cpp: camera fitted on the vectors, refined on the lumas, then the
// classes smoothed by the history.
std::optional<SceneMotion> scene_of(const Plane<std::uint8_t>& a, const Plane<std::uint8_t>& b,
                                    const std::string& flow_path, int divisor, ref::SceneHistory& history) {
  const int cw = scene_flow_cells(a.width), ch = scene_flow_cells(a.height);
  Plane<ref::FlowVector> flow(cw, ch);
  Plane<std::uint8_t> cost(cw, ch);
  std::vector<std::byte> raw(flow.area() * sizeof(ref::FlowVector) + cost.area());
  if (!read_all(flow_path, raw)) {
    std::cerr << "tiles_replay: cannot read: " << flow_path << "\n";
    return std::nullopt;
  }
  std::memcpy(flow.data.data(), raw.data(), flow.area() * sizeof(ref::FlowVector));
  std::memcpy(cost.data.data(), raw.data() + flow.area() * sizeof(ref::FlowVector), cost.area());
  const auto tiles = ref::scene_tile_sums(a, b, flow, cost, divisor);
  if (!tiles) {
    std::cerr << "tiles_replay: " << tiles.error().detail << "\n";
    return std::nullopt;
  }
  ref::SceneCamera camera = ref::scene_camera_of(*tiles);
  if (const auto request = ref::scene_camera_request(camera)) {
    const auto refined = ref::scene_camera_refine(a, b, *request);
    if (!refined) {
      std::cerr << "tiles_replay: " << refined.error().detail << "\n";
      return std::nullopt;
    }
    ref::scene_camera_apply(camera, *refined);
  }
  return ref::scene_motion_of(*tiles, history, camera);
}

class Replay {
 public:
  explicit Replay(const Options& options) : options_(options) {
    reuse_.enabled = options.reuse;
    reuse_.tiles.enabled = options.tiles;
    // Like the player: the measurement against the anchor is used from the second reuse of a run.
    reuse_.anchor_measure = true;
  }

  bool pair(int width, int height, const std::string& a_path, const std::string& b_path,
            const std::string& flow_path) {
    Plane<std::uint8_t> a(width, height);
    Plane<std::uint8_t> b(width, height);
    if (!read_all(a_path, std::as_writable_bytes(std::span(a.data))) ||
        !read_all(b_path, std::as_writable_bytes(std::span(b.data)))) {
      std::cerr << "tiles_replay: cannot read: " << a_path << " or " << b_path << "\n";
      return false;
    }
    if (!started_) start(a);
    if (clear_next_) history_.clear();  // the pair following a cut starts again without history
    const std::optional<SceneMotion> scene = scene_of(a, b, flow_path, options_.divisor, history_);
    if (!scene) return false;
    clear_next_ = scene->cut_likely;
    const bench::BlockGap paired = bench::block_gap(a, b, side_);
    reuse_.note_pair(paired.worst);
    app::play::ReuseFacts facts;
    facts.same_epoch = true;
    facts.has_output = true;
    facts.pair_held = is_held(paired.worst);
    facts.tiles_stale = app::play::TileStale::None;
    facts.spread_px = options_.debanded ? kDebandSpread : 0;
    facts.input_key = kInputKey;
    facts.blocks = app::play::PairBlocks{.deviation = paired.deviation,
                                         .cols = static_cast<std::uint32_t>(paired.cols),
                                         .side_px = static_cast<float>(side_ * options_.divisor)};
    if (reuse_.in_row() > 0) {  // the first reuse of a run reads the pair, the following ones the anchor
      bench::BlockGap gap = bench::block_gap(anchor_, b, side_);
      facts.anchor = app::play::AnchorGap{.worst_block = gap.worst,
                                          .blocks = std::move(gap.deviation),
                                          .blocks_x = static_cast<std::uint32_t>(gap.cols),
                                          .side_px = static_cast<float>(side_ * options_.divisor)};
    }
    const app::play::ReuseKind kind = reuse_.decide(facts);
    if (kind != app::play::ReuseKind::Whole) anchor_ = b;
    count(kind);
    const char composed = composed_ ? composed_->next(b, *scene) : ' ';
    if (!options_.masks.empty() && !write_mask(composed_ ? composed_->last_core() : player_core(kind)))
      return false;
    print(kind, *scene, paired.worst, composed);
    ++frame_;
    return true;
  }

  void finish() const {
    if (!started_) return;  // no task
    std::cout << reuse_.summary() << "\n" << reuse_.tiles.summary() << "\n";
    const auto count = static_cast<double>(reuse_.tiles.grid().count());
    if (count > 0.0 && frame_ > 1) {
      const double frames = static_cast<double>(frame_ - 1);
      const double body = 100.0 * static_cast<double>(body_) / (count * frames);
      std::cout << std::format("The player's SPAN body: {:.1f} % of the compute of each whole frame", body)
                << "\n";
      // The PC (60 s of a bench episode): a frame by tiles costs its region, plus 6 % of a whole frame
      // (direct launch of the masked body, outside the graph).
      std::cout << std::format("SPAN cost: {:.1f} % ({} frames by tiles)",
                               body + kTiledOverhead * 100.0 * static_cast<double>(tiled_frames_) / frames,
                               tiled_frames_)
                << "\n";
    }
    if (composed_) std::cout << composed_->summary() << "\n";
  }

 private:
  static constexpr std::uint64_t kInputKey = 1;   // a single recipe for SPAN's input
  static constexpr double kTiledOverhead = 0.06;  // share of a whole frame added per frame by tiles
  // The debanding radius, rounded up like upscale_span.cpp.
  static constexpr int kDebandSpread = static_cast<int>(ref::kDebandRadius + 0.999F);

  // The first frame: the start of playback, computed whole; it becomes the anchor.
  void start(const Plane<std::uint8_t>& first) {
    started_ = true;
    work_w_ = first.width * options_.divisor;
    work_h_ = first.height * options_.divisor;
    side_ = std::max(1, static_cast<int>(std::lround(static_cast<double>(kHeldBlock) / options_.divisor)));
    reuse_.tiles.set_grid(native_grid(work_w_, work_h_, options_.blocks));
    app::play::ReuseFacts facts;  // neither the same epoch nor a previous output
    facts.tiles_stale = app::play::TileStale::None;
    facts.input_key = kInputKey;
    reuse_.decide(facts);
    anchor_ = first;
    frame_ = 1;
    if (options_.composed)
      composed_.emplace(reuse_.tiles.grid(), options_.divisor, side_, facts.spread_px,
                        static_cast<std::uint32_t>(options_.threshold), options_.bound, first);
  }

  // K.core: the tiles the trial computed for frame K, row by row, one byte each.
  bool write_mask(const std::vector<std::uint8_t>& core) const {
    const std::filesystem::path path = std::filesystem::path(options_.masks) / std::format("{}.core", frame_);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(core.data()), static_cast<std::streamsize>(core.size()));
    if (out) return true;
    std::cerr << "tiles_replay: cannot write: " << path.string() << "\n";
    return false;
  }

  // The tiles the player computed: all, none (whole reuse) or the plan's core.
  std::vector<std::uint8_t> player_core(app::play::ReuseKind kind) const {
    if (kind == app::play::ReuseKind::Tiles) return reuse_.tile_plan.core;
    const auto count = static_cast<std::size_t>(reuse_.tiles.grid().count());
    return std::vector<std::uint8_t>(count, kind == app::play::ReuseKind::Compute ? 1 : 0);
  }

  // SPAN's body computes the whole frame, or the region dilated by the halo for a frame by tiles.
  void count(app::play::ReuseKind kind) {
    const SpanTileGrid& g = reuse_.tiles.grid();
    if (kind == app::play::ReuseKind::Compute) body_ += static_cast<std::uint64_t>(g.count());
    if (kind == app::play::ReuseKind::Tiles) ++tiled_frames_;
    if (kind == app::play::ReuseKind::Tiles)
      body_ += static_cast<std::uint64_t>(count_span_tiles(
          dilate_span_tiles(reuse_.tile_plan.core, g.cols, g.rows, g.reach_cols, g.reach_rows)));
  }

  void print(app::play::ReuseKind kind, const SceneMotion& scene, std::uint32_t worst, char composed) const {
    if (!options_.detail) return;
    const auto& c = scene.camera;
    const double x = work_w_ / 2.0, y = work_h_ / 2.0;
    const double cx = c[0] + (c[1] - 1.0) * x + c[2] * y, cy = c[3] + c[4] * x + (c[5] - 1.0) * y;
    const app::play::TilePlan& plan = reuse_.tile_plan;
    const char sort = kind == app::play::ReuseKind::Whole   ? 'R'
                      : kind == app::play::ReuseKind::Tiles ? 'T'
                                                            : 'C';
    const int total = reuse_.tiles.grid().count();
    const int core = plan.tiled ? count_span_tiles(plan.core) : total;
    std::cout << "image " << frame_ << ' ' << sort << ' ' << int{plan.tiled} << ' ' << plan.shift_x << ' '
              << plan.shift_y << ' ' << (kind == app::play::ReuseKind::Whole ? 0 : core) << ' ' << total
              << ' ' << int{scene.camera_fit} << ' ' << cx << ' ' << cy << ' '
              << static_cast<double>(worst) / 256.0;
    if (composed_) std::cout << ' ' << composed << ' ' << count_span_tiles(composed_->last_core());
    std::cout << "\n";
  }

  Options options_;
  app::play::SpanReuse reuse_;
  ref::SceneHistory history_;
  Plane<std::uint8_t> anchor_;
  std::optional<bench::AnchorTiles> composed_;
  std::uint64_t body_ = 0;  // tiles computed by SPAN's body, frames after the first
  std::uint64_t tiled_frames_ = 0;
  bool started_ = false;
  bool clear_next_ = false;
  int work_w_ = 0;
  int work_h_ = 0;
  int side_ = kHeldBlock;
  int frame_ = 0;
};

bool parse_int(std::string_view text, int& value) {
  const auto read = std::from_chars(text.data(), text.data() + text.size(), value);
  return read.ec == std::errc{} && read.ptr == text.data() + text.size();
}

bool parse(int argc, char** argv, Options& options) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const std::string_view value = i + 1 < argc ? argv[i + 1] : "";
    if (arg == "--deband") {
      options.debanded = true;
    } else if (arg == "--no-tiles") {
      options.tiles = false;
    } else if (arg == "--no-reuse") {
      options.reuse = false;
    } else if (arg == "--detail") {
      options.detail = true;
    } else if (arg == "--divisor" && parse_int(value, options.divisor) && options.divisor >= 1) {
      ++i;
    } else if (arg == "--blocks" && parse_int(value, options.blocks) && options.blocks >= 1) {
      ++i;
    } else if (arg == "--composed-anchor") {
      options.composed = true;
    } else if (arg == "--sum-of-pairs") {
      options.composed = true;
      options.bound = bench::Bound::Summed;
    } else if (arg == "--bounded-sum") {
      options.composed = true;
      options.bound = bench::Bound::Anchored;
    } else if (arg == "--threshold" && parse_int(value, options.threshold) && options.threshold >= 0) {
      ++i;
    } else if (arg == "--masks" && !value.empty()) {
      options.masks = value;
      ++i;
    } else if (arg == "--folder" && !value.empty()) {
      options.folder = value;
      ++i;
    } else {
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse(argc, argv, options)) {
    std::cerr << "usage: tiles_replay [--divisor D] [--blocks N] [--deband] [--no-reuse] [--detail] "
                 "[--folder FOLDER] [--composed-anchor | --sum-of-pairs | --bounded-sum [--threshold C]] "
                 "[--masks FOLDER] < tasks\n";
    return 2;
  }
  Replay replay(options);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::istringstream fields(line);
    int width = 0, height = 0;
    std::string a, b, flow;
    if (!(fields >> width >> height >> a >> b >> flow) || width < 1 || height < 1) {
      std::cerr << "tiles_replay: unreadable task: " << line << "\n";
      return 1;
    }
    // Tasks written elsewhere (the PC): their files by their name, in the given folder.
    const auto here = [&options](const std::string& path) {
      return options.folder.empty()
                 ? path
                 : (std::filesystem::path(options.folder) / std::filesystem::path(path).filename()).string();
    };
    if (!replay.pair(width, height, here(a), here(b), here(flow))) return 1;
  }
  replay.finish();
  return 0;
}
