// Essai --marginal-service (core/free_split.h) : le mode Rapide budgète chaque paire sur son coût fixe et le
// coût d'une image. Une chaîne simulée à 19 ms fixes (TemporalFix, SPAN, grade avant le warp) et 4 ms par
// image (RIFE et le warp), ordres de grandeur d'une RTX 4070 Ti (rapport d'enquête, § 2.3 et 4.2), à 165 Hz
// et 23,976 i/s : le GPU fait les images une à une dans l'ordre, le producteur en a au plus huit d'avance
// (les slots du ring), main mesure chaque image comme LiveSettings::auto_written. La source coûte autant
// qu'une image interpolée dans les premiers cas, son écriture seule (0,5 ms) dans ceux de Vulkan.
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <format>
#include <string>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/free_grid.h"
#include "core/free_rate.h"
#include "core/free_split.h"

using namespace kirari::core;

namespace {

constexpr std::int64_t kSourcePeriod = 41'708;  // 23,976 i/s
constexpr std::int64_t kPeriod = 6'061;         // 165 Hz
constexpr std::int64_t kFixedUs = 19'000;
constexpr std::int64_t kImageUs = 4'000;
constexpr std::size_t kSlots = 8;

SourceStamp stamp(std::uint32_t id, std::int64_t pts) {
  return {.id = {id}, .pts_us = pts, .epoch = 0};
}

struct Played {
  int pairs = 0;
  int images = 0;  // images calculées, sources comprises
  int early = 0;   // images écrites après leur pts : planifiées avant que le GPU puisse les livrer
  int late = 0;    // instants laissés en retard sans calcul (Fate::Late)
  std::int64_t span_us = 0;
  double per_pair() const { return pairs > 0 ? static_cast<double>(images) / pairs : 0.0; }
  double mean_step_us() const { return images > 0 ? static_cast<double>(span_us) / images : 0.0; }
};

// Une chaîne simulée, l'hôte à l'heure du contenu (vitesse 1, aucun retard d'affichage).
class Rig {
 public:
  // `fixed_rate` : écran à 165 Hz sans VRR, les instants sur ses vsyncs ; `steady` : cadence Stable (le
  // défaut de play.toml), le pas en périodes entières.
  // `source_us` : le coût de la source (son écriture, sans RIFE) ; négatif, celui d'une image interpolée.
  explicit Rig(bool marginal, std::int64_t image_us = kImageUs, bool fixed_rate = false, bool steady = true,
               std::int64_t fixed_us = kFixedUs, std::int64_t source_us = -1)
      : fixed_us_(fixed_us),
        source_us_(source_us),
        image_us_(image_us),
        vsync_(fixed_rate ? kPeriod : 0),
        steady_(steady) {
    rate_.set_min_gap(kPeriod);
    rate_.set_marginal(marginal);
    rate_.reset(0);
    grid_.push(stamp(1, 0), {});
  }

  FreeRate& rate() { return rate_; }
  std::int64_t now() const { return now_; }
  void set_image_us(std::int64_t us) { image_us_ = us; }

  // Joue jusqu'à la source `until_us` ; ne compte que les paires dont la source droite suit `from_us`.
  Played play(std::int64_t from_us, std::int64_t until_us) {
    Played out;
    std::int64_t first = -1;
    std::int64_t last = 0;
    for (; id_ * kSourcePeriod <= until_us; ++id_) {
      const std::int64_t d = id_ * kSourcePeriod;
      deliver(now_);
      const FreePlan plan = rate_.plan(now_);
      FreeInputs inputs{.ready_us = now_ + std::max(kPeriod, latency()),
                        .min_gap_us = kPeriod,
                        .step_us = plan.step_us,
                        .fixed_us = plan.fixed_us,
                        .vsync_period_us = vsync_,
                        .steady = steady_};
      const CadenceStep step = grid_.push(stamp(static_cast<std::uint32_t>(id_ + 1), d), inputs);
      const bool starved = grid_.starved();
      if (starved) rate_.starved(now_);
      const bool counted = d > from_us;
      Pair pair;
      for (const OutputInstant& at : step.instants()) {
        const std::int64_t pts = *at.pts_us;
        const std::int64_t submitted = std::max(now_, slot_free());
        now_ = submitted;
        if (!at.is_source() && pts < submitted + latency()) {  // jugé en retard juste avant son calcul
          if (counted) ++out.late;
          continue;
        }
        const std::int64_t own = at.is_source() && source_us_ >= 0 ? source_us_ : image_us_;
        const std::int64_t cost = own + (pair.images == 0 ? fixed_us_ : 0);
        const std::int64_t done = std::max(submitted, gpu_free_) + cost;
        gpu_free_ = done;
        // Comme LiveSettings::auto_written : de la soumission, ou de la fin de l'image d'avant, à l'écriture.
        const std::int64_t service = done - std::max(submitted, last_done_);
        last_done_ = done;
        if (pair.images == 0) {
          pair.split.head_us = service;
          pair.split.head_source = at.is_source();
        } else if (!at.is_source()) {
          pair.split.tail_us += service;
          ++pair.split.tail_images;
        }
        pair.busy_us += service;
        ++pair.images;
        pair.interpolated = pair.interpolated || !at.is_source();
        pair.closed_us = done;
        note_latency(done - submitted);
        shown_.push_back(std::max(pts, done));
        if (done > pts) losses_.push_back(done);
        if (counted) {
          ++out.images;
          out.early += done > pts ? 1 : 0;
          if (first < 0) first = pts;
          last = pts;
        }
      }
      // Une paire affamée donne son coût fixe, comme LiveSettings::close_expected.
      pair.starved = starved && pair.images == 1 && !pair.interpolated;
      if (pair.images >= 2 || pair.interpolated || pair.starved) pairs_.push_back(pair);
      if (counted) ++out.pairs;
    }
    out.span_us = last - first;
    return out;
  }

 private:
  struct Pair {
    int images = 0;
    bool interpolated = false;
    bool starved = false;
    std::int64_t busy_us = 0;
    std::int64_t closed_us = 0;
    PairSplit split;
  };

  // Ce que main a vu à `now` : les paires closes, les images perdues.
  void deliver(std::int64_t now) {
    while (!pairs_.empty() && pairs_.front().closed_us <= now) {
      const Pair& p = pairs_.front();
      if (!p.starved) rate_.cost(p.images, p.busy_us, p.closed_us);
      rate_.cost_split(p.split, p.closed_us);
      pairs_.pop_front();
    }
    while (!losses_.empty() && losses_.front() <= now) {
      rate_.missed(losses_.front(), 1);
      losses_.pop_front();
    }
  }
  // Le slot de l'image d'il y a huit images se libère quand elle a paru.
  std::int64_t slot_free() {
    while (shown_.size() > kSlots) shown_.pop_front();
    return shown_.size() < kSlots ? 0 : shown_.front();
  }
  void note_latency(std::int64_t us) {
    latencies_[next_latency_++ % latencies_.size()] = us;
    count_ = std::min(count_ + 1, latencies_.size());
  }
  std::int64_t latency() const {  // médiane des neuf dernières, comme FrameLatency
    if (count_ == 0) return 0;
    std::array<std::int64_t, 9> sorted = latencies_;
    const auto end = sorted.begin() + static_cast<std::ptrdiff_t>(count_);
    std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(count_ / 2), end);
    return sorted[count_ / 2];
  }

  FreeRate rate_;
  FreeGrid grid_;
  std::int64_t fixed_us_;
  std::int64_t source_us_;
  std::int64_t image_us_;
  std::int64_t vsync_;
  bool steady_;
  std::int64_t id_ = 1;
  std::int64_t now_ = 0;
  std::int64_t gpu_free_ = 0;
  std::int64_t last_done_ = 0;
  std::deque<Pair> pairs_;
  std::deque<std::int64_t> losses_;
  std::deque<std::int64_t> shown_;
  std::array<std::int64_t, 9> latencies_{};
  std::size_t next_latency_ = 0;
  std::size_t count_ = 0;
};

std::string text(const Played& p) {
  return std::format(
      "{:.2f} images par paire, pas {:.0f} µs, {} écrites après leur pts, {} laissées en retard",
      p.per_pair(), p.mean_step_us(), p.early, p.late);
}

}  // namespace

TEST_CASE("Coût fixe et coût marginal : la première image porte le coût fixe", "[core][free][marginal]") {
  FreeSplit split;
  for (int i = 0; i < 40; ++i)
    split.observe({.head_us = 23'000, .tail_us = 12'000, .tail_images = 3}, false, 300'000,
                  FreeRate::kRiseCap, false);
  CHECK(split.known());
  CHECK(split.fixed_us() == Catch::Approx(19'000.0));
  CHECK(split.marginal_us(false, 2.0) == Catch::Approx(4'000.0));
  // Une paire d'une image ne mesure que la tête : le coût d'une image vient des paires d'avant.
  split.observe({.head_us = 25'000}, false, 300'000, FreeRate::kRiseCap, false);
  CHECK(split.fixed_us() > 19'000.0);
  CHECK(split.marginal_us(false, 2.0) == Catch::Approx(4'000.0));
  // Mouvement fort jamais mesuré : le coût d'une calme × 2.
  CHECK(split.marginal_us(true, 2.0) == Catch::Approx(8'000.0));
}

// D04-6 (M9) : une tête plus rapide qu'une image de la queue (mesures qui se recouvrent) ne donne pas un coût
// fixe négatif, qui rendrait le budget plus large que l'écart de la paire.
TEST_CASE("Coût fixe et coût marginal : une tête moins chère qu'une image, coût fixe nul",
          "[core][free][marginal]") {
  FreeSplit split;
  split.observe({.head_us = 3'000, .tail_us = 12'000, .tail_images = 3}, false, 300'000, FreeRate::kRiseCap,
                false);
  CHECK(split.fixed_us() == 0.0);
  CHECK(split.marginal_us(false, 2.0) == Catch::Approx(4'000.0));
}

TEST_CASE("Coût fixe et coût marginal : sans l'essai, le plan est le pas moyen", "[core][free][marginal]") {
  FreeRate rate;
  rate.set_min_gap(kPeriod);
  rate.reset(0);
  for (std::int64_t now = 100'000; now < 6'000'000; now += kSourcePeriod) {
    rate.cost(5, 39'000, now);
    rate.cost_split({.head_us = 23'000, .tail_us = 16'000, .tail_images = 4}, now);
  }
  const FreePlan plan = rate.plan(6'000'000);
  CHECK_FALSE(plan.fixed_us.has_value());
  CHECK(plan.step_us == rate.step_us(6'000'000));
  CHECK(rate.info(6'000'000).fixed_us == 0);
  rate.set_marginal(true);
  const FreePlan split = rate.plan(6'000'000);
  REQUIRE(split.fixed_us.has_value());
  CHECK(*split.fixed_us == Catch::Approx(19'000 * FreeRate::kMargin).epsilon(0.01));
  CHECK(split.step_us == Catch::Approx(4'000 * FreeRate::kMargin).epsilon(0.01));
}

TEST_CASE("Coût fixe et coût marginal : la grille loge les images que le GPU fait après le coût fixe",
          "[core][free][marginal]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  const FreeInputs inputs{.min_gap_us = kPeriod, .step_us = 4'400, .fixed_us = 20'900};
  int images = 0;
  for (std::uint32_t k = 1; k <= 240; ++k) {
    images += static_cast<int>(grid.push(stamp(k + 1, k * kSourcePeriod), inputs).instants().size());
  }
  // (41,7 − 20,9) / 4,4 = 4,73 images par paire au plus, phase reportée ; la source ramène à elle l'instant
  // trop proche.
  CHECK(static_cast<double>(images) / 240 > 4.6);
  CHECK(static_cast<double>(images) / 240 <= 4.73);
  // Le coût fixe dépasse l'écart des sources : une image par paire.
  FreeGrid lone;
  lone.push(stamp(1, 0), {});
  const FreeInputs heavy{.min_gap_us = kPeriod, .step_us = 4'400, .fixed_us = 45'000};
  for (std::uint32_t k = 1; k <= 24; ++k)
    CHECK(lone.push(stamp(k + 1, k * kSourcePeriod), heavy).instants().size() == 1);
}

TEST_CASE("Coût fixe et coût marginal : la première image attend le coût fixe", "[core][free][marginal]") {
  FreeGrid grid;
  grid.push(stamp(1, 0), {});
  // L'horloge prédite au début de la paire : sans l'essai, la première image y tombe ; avec, après le coût
  // fixe.
  const FreeInputs mean{.ready_us = 10'000, .min_gap_us = kPeriod, .step_us = 9'000};
  FreeGrid split_grid;
  split_grid.push(stamp(1, 0), {});
  FreeInputs split = mean;
  split.step_us = 4'400;
  split.fixed_us = 20'900;
  const CadenceStep a = grid.push(stamp(2, kSourcePeriod), mean);
  const CadenceStep b = split_grid.push(stamp(2, kSourcePeriod), split);
  CHECK(*a.instants().front().pts_us == 10'000);
  CHECK(*b.instants().front().pts_us == 30'900);
  for (const OutputInstant& at : b.instants()) CHECK(*at.pts_us >= 30'900);
}

TEST_CASE("Coût fixe et coût marginal : plus d'images par paire, aucune avant que le GPU la livre",
          "[core][free][marginal]") {
  // VRR à 165 Hz : le pas moyen se fige vers 4,3 images par paire (sa mesure monte vite et descend lentement,
  // et F/n la tire vers la paire la plus courte) ; le budget en tient (41,7 / 1,1 − 19) / 4 = 4,7.
  Rig mean(false);
  Rig split(true);
  const Played a = mean.play(10'000'000, 60'000'000);
  const Played b = split.play(10'000'000, 60'000'000);
  INFO("pas moyen : " << text(a));
  INFO("essai : " << text(b));
  CHECK(b.per_pair() > 1.05 * a.per_pair());
  CHECK(b.per_pair() <= 4.73);
  CHECK(b.mean_step_us() < a.mean_step_us());
  CHECK(b.mean_step_us() >= kPeriod);
  CHECK(b.early == 0);
  CHECK(b.late == 0);
}

TEST_CASE("Coût fixe et coût marginal : écran à 165 Hz sans VRR", "[core][free][marginal]") {
  SECTION("cadence Stable, 4 ms par image : deux périodes au lieu de trois") {
    // Le pas moyen arrondi à trois périodes ne voit que des paires de 2,3 images, dont le coût moyen le
    // garde à trois périodes ; le budget tient 4,7 images, deux périodes.
    Rig mean(false, kImageUs, true);
    Rig split(true, kImageUs, true);
    const Played a = mean.play(10'000'000, 60'000'000);
    const Played b = split.play(10'000'000, 60'000'000);
    INFO("pas moyen : " << text(a));
    INFO("essai : " << text(b));
    CHECK(b.per_pair() > 1.3 * a.per_pair());
    CHECK(b.mean_step_us() == Catch::Approx(2 * kPeriod).epsilon(0.01));
    CHECK(b.early == 0);
    CHECK(b.late == 0);
  }
  SECTION("cadence Stable, 2,5 ms par image (relevé m4) : l'écran") {
    Rig mean(false, 2'500, true);
    Rig split(true, 2'500, true);
    const Played a = mean.play(10'000'000, 60'000'000);
    const Played b = split.play(10'000'000, 60'000'000);
    INFO("pas moyen : " << text(a));
    INFO("essai : " << text(b));
    CHECK(b.per_pair() > 2.0 * a.per_pair());
    CHECK(b.mean_step_us() == Catch::Approx(kPeriod).epsilon(0.01));
    CHECK(b.early == 0);
    CHECK(b.late == 0);
  }
  SECTION("cadence Maximale, 4 ms par image") {
    Rig mean(false, kImageUs, true, false);
    Rig split(true, kImageUs, true, false);
    const Played a = mean.play(10'000'000, 60'000'000);
    const Played b = split.play(10'000'000, 60'000'000);
    INFO("pas moyen : " << text(a));
    INFO("essai : " << text(b));
    CHECK(b.per_pair() > 1.05 * a.per_pair());
    CHECK(b.early == 0);
    CHECK(b.late == 0);
  }
}

TEST_CASE("Coût fixe et coût marginal : après cinq pertes, la paire retrouve ses images plus vite",
          "[core][free][marginal]") {
  Rig mean(false);
  Rig split(true);
  mean.play(0, 20'000'000);
  split.play(0, 20'000'000);
  // Relevé m4 : cinq pertes « GPU » en une demi-seconde, la contre-pression à × 1,76. Le pas moyen mesure
  // alors des paires d'une ou deux images, F/n le garde haut pendant que la pression se relâche.
  mean.rate().missed(mean.now(), 5);
  split.rate().missed(split.now(), 5);
  const Played a = mean.play(20'000'000, 26'000'000);
  const Played b = split.play(20'000'000, 26'000'000);
  INFO("pas moyen : " << text(a));
  INFO("essai : " << text(b));
  CHECK(b.per_pair() > 1.3 * a.per_pair());
  CHECK(b.early == 0);
  CHECK(b.late == 0);
}

TEST_CASE("Coût fixe et coût marginal : une scène qui double le coût d'une image", "[core][free][marginal]") {
  Rig mean(false);
  Rig split(true);
  mean.play(0, 20'000'000);
  split.play(0, 20'000'000);
  mean.set_image_us(8'000);
  split.set_image_us(8'000);
  const Played a = mean.play(20'000'000, 40'000'000);
  const Played b = split.play(20'000'000, 40'000'000);
  INFO("pas moyen : " << text(a));
  INFO("essai : " << text(b));
  CHECK(b.per_pair() > a.per_pair());
  CHECK(b.per_pair() <= 2.37);  // (41,7 / 1,1 − 19) / 8
  CHECK(b.early == 0);
  CHECK(b.late == 0);
}

// La chaîne de Tatoub sous Vulkan (RTX 4070 Ti, TemporalFix pleine taille, SPAN Balanced en 1080p,
// RIFE 4.25), coûts relevés en lecture : 12 ms de stabilisation et 15,4 ms de SPAN par source, 4,2 ms de RIFE
// et 1,2 ms de warp par image interpolée, la source presque gratuite (son écriture, 0,5 ms). Le budget loge
// (41,7 / 1,1 − 27,4) / 5,4 = 1,95 image par paire.
TEST_CASE("Coût fixe et coût marginal : un coût fixe haut, la chaîne Vulkan presque pleine",
          "[core][free][marginal]") {
  constexpr std::int64_t kVulkanFixed = 27'400;
  constexpr std::int64_t kVulkanImage = 5'400;
  constexpr std::int64_t kVulkanSource = 500;
  SECTION("VRR : le pas moyen garde surtout la source (journal : 30 i/s en combat, le ×2 fixe en tient 48)") {
    Rig mean(false, kVulkanImage, false, false, kVulkanFixed, kVulkanSource);
    Rig split(true, kVulkanImage, false, false, kVulkanFixed, kVulkanSource);
    const Played a = mean.play(10'000'000, 60'000'000);
    const Played b = split.play(10'000'000, 60'000'000);
    INFO("pas moyen : " << text(a));
    INFO("essai : " << text(b));
    CHECK(b.per_pair() > 1.4 * a.per_pair());
    CHECK(b.per_pair() <= 1.95);
    CHECK(b.early == 0);
    CHECK(b.late == 0);
  }
  SECTION("165 Hz sans VRR, cadence Maximale : la source, calée au vsync, paraît plus souvent ; neutre") {
    Rig mean(false, kVulkanImage, true, false, kVulkanFixed, kVulkanSource);
    Rig split(true, kVulkanImage, true, false, kVulkanFixed, kVulkanSource);
    const Played a = mean.play(10'000'000, 60'000'000);
    const Played b = split.play(10'000'000, 60'000'000);
    INFO("pas moyen : " << text(a));
    INFO("essai : " << text(b));
    CHECK(b.per_pair() > 0.95 * a.per_pair());
    CHECK(b.per_pair() <= 1.95);
    CHECK(b.early == 0);
    CHECK(b.late == 0);
  }
}

// Une source et une image ne tiennent plus dans l'écart (38 + 0,5 + 5,4 ms) : le budget ne garde que les
// sources, à l'heure ; la paire réduite à sa source mesure le coût fixe, qui ne redescend pas à l'aveugle
// rouvrir un instant que le GPU livrerait en retard.
TEST_CASE("Coût fixe et coût marginal : saturée, la chaîne montre les sources", "[core][free][marginal]") {
  Rig split(true, 5'400, false, false, 38'000, 500);
  const Played b = split.play(10'000'000, 60'000'000);
  INFO("essai : " << text(b));
  CHECK(b.per_pair() == Catch::Approx(1.0));
  CHECK(b.early == 0);
  CHECK(b.late == 0);
}
