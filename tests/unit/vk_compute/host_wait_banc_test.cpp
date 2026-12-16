// Banc de l'attente hôte sous Vulkan : la lecture Vulkan perd plus que le banc des réseaux, qui n'attend
// qu'une fois pour cent vingt passes (docs/moteurs.md). Un rapport sur le pilote NVIDIA Linux (forum des
// développeurs NVIDIA, sujet 289972, encore vu sur des pilotes récents) décrit un vkWaitSemaphores bloquant
// qui rend la main ~10 ms après la fin du travail, ce que l'interrogation évite. La lecture attend ainsi la
// mesure de chaque paire (VkContext::wait_on_host, après 200 µs d'interrogation) et le veilleur de l'anneau
// chaque image écrite (RingWatcher : WAIT_ANY, 100 ms au plus). Chaque lot de la lecture attend aussi la
// dernière valeur de sa voie, soumise par un lot d'avant (BackendQueue::submit).
//
// Le même travail, alterné passage par passage : la fin par interrogation (la référence), par l'attente des
// relectures, par celle du veilleur, par tranches de 500 µs (l'essai KIRARI_AB_WAIT_SLICE) ; puis deux lots,
// le second sans attente ou attendant le premier par sa timeline. Des temps à lire, sans seuil :
// KIRARI_TEST_VULKAN_VALIDATION=off, carte au repos.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/compute/sync.h"
#include "rig.h"

using namespace kirari;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kRounds = 150;       // passages de chaque manière
constexpr double kTargetMs = 3.0;  // le travail lourd d'un passage, à peu près
constexpr double kLateMs = 2.0;    // au-delà de la médiane de la référence : un réveil en retard

double ms_since(Clock::time_point from) {
  return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}

// --- Les manières d'attendre ---

// L'interrogation : l'heure de la fin à quelques microsecondes près.
void spin_until(const Rig& rig, const TimelinePoint& point) {
  std::uint64_t current = 0;
  while (true) {
    if (rig.context->fn().vkGetSemaphoreCounterValue(rig.context->device(), point.semaphore, &current) !=
        VK_SUCCESS)
      FAIL("vkGetSemaphoreCounterValue refusé");
    if (current >= point.value) return;
  }
}

// Comme le veilleur de l'anneau : WAIT_ANY sur la fin et sur un sémaphore de réveil jamais signalé.
void watch_until(const Rig& rig, const TimelinePoint& point, const TimelineSemaphore& wake) {
  const std::array semaphores{wake.handle(), point.semaphore};
  const std::array values{std::uint64_t{1}, point.value};
  const VkSemaphoreWaitInfo info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                                 .flags = VK_SEMAPHORE_WAIT_ANY_BIT,
                                 .semaphoreCount = static_cast<std::uint32_t>(semaphores.size()),
                                 .pSemaphores = semaphores.data(),
                                 .pValues = values.data()};
  while (true) {
    const VkResult waited = rig.context->fn().vkWaitSemaphores(rig.context->device(), &info, 100'000'000);
    if (waited == VK_SUCCESS) return;
    if (waited != VK_TIMEOUT) FAIL("vkWaitSemaphores refusé : " << static_cast<int>(waited));
  }
}

// L'essai KIRARI_AB_WAIT_SLICE sans la variable : des attentes de 500 µs répétées jusqu'à la fin.
void slices_until(const Rig& rig, const TimelinePoint& point) {
  const VkSemaphoreWaitInfo info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                                 .semaphoreCount = 1,
                                 .pSemaphores = &point.semaphore,
                                 .pValues = &point.value};
  while (true) {
    const VkResult waited = rig.context->fn().vkWaitSemaphores(rig.context->device(), &info, 500'000);
    if (waited == VK_SUCCESS) return;
    if (waited != VK_TIMEOUT) FAIL("vkWaitSemaphores refusé : " << static_cast<int>(waited));
  }
}

// --- Le travail ---

// Des allers-retours PQ sur une image 1080p en float : de la bande passante, sans dépendre d'un réseau.
std::unique_ptr<Recording> heavy(Rig& rig, const TensorBuffer& a, const TensorBuffer& b, int round_trips) {
  return record(rig, [&](Recorder& r) -> Done {
    for (int k = 0; k < round_trips; ++k) {
      if (auto ok = rig.kernels().transfer(r, TransferOp::PqInverseEotf, a.view, b.view); !ok) return ok;
      if (auto ok = rig.kernels().transfer(r, TransferOp::PqEotf, b.view, a.view); !ok) return ok;
    }
    return {};
  });
}

struct Series {
  std::string name;
  std::vector<double> ms;
};

double quantile(std::vector<double> values, double q) {
  std::ranges::sort(values);
  return values[static_cast<std::size_t>(q * static_cast<double>(values.size() - 1))];
}

std::string summary(const Series& s, double reference_ms) {
  const auto late = std::ranges::count_if(s.ms, [&](double v) { return v > reference_ms + kLateMs; });
  return std::format(
      "{:<46} médiane {:7.3f} ms · p95 {:7.3f} · p99 {:7.3f} · max {:7.3f} · {} sur {} au-delà "
      "de la référence + {} ms",
      s.name, quantile(s.ms, 0.5), quantile(s.ms, 0.95), quantile(s.ms, 0.99),
      *std::ranges::max_element(s.ms), late, s.ms.size(), kLateMs);
}

}  // namespace

TEST_CASE("attente hôte : réveil des attentes bloquantes et lots qui s'attendent", "[.attente_hote_banc]") {
  Rig rig = make_rig();
  const kernels::RgbImage image = synthetic_rgb(1920, 1080, 7, 0.0F, 1000.0F);
  const TensorBuffer a = upload_rgb(rig, image, Precision::F32);
  const TensorBuffer b = tensor_target(rig, 1920, 1080, 3, Precision::F32);
  const TensorBuffer small_in = upload_rgb(rig, synthetic_rgb(16, 16, 8, 0.0F, 1000.0F), Precision::F32);
  const TensorBuffer small_out = tensor_target(rig, 16, 16, 3, Precision::F32);
  const TimelineSemaphore wake = require_value(TimelineSemaphore::create(*rig.context, 0));

  // Le travail lourd réglé vers kTargetMs, d'après un aller-retour mesuré à chaud.
  std::unique_ptr<Recording> probe = heavy(rig, a, b, 1);
  double one = 0.0;
  for (int k = 0; k < 4; ++k) {
    const auto start = Clock::now();
    require_ok(rig.context->submit(*probe));
    spin_until(rig, probe->last_run());
    one = ms_since(start);
  }
  const int trips = std::clamp(static_cast<int>(std::ceil(kTargetMs / std::max(one, 1e-3))), 1, 256);
  const int rounds = one > kTargetMs ? 10 : kRounds;  // carte lente (lavapipe) : quelques passages
  std::unique_ptr<Recording> work = heavy(rig, a, b, trips);
  const std::unique_ptr<Recording> light = record(rig, [&](Recorder& r) -> Done {
    return rig.kernels().transfer(r, TransferOp::PqEotf, small_in.view, small_out.view);
  });

  std::vector<Series> series{{.name = "fin par interrogation (référence)", .ms = {}},
                             {.name = "attente des relectures (wait_on_host)", .ms = {}},
                             {.name = "attente du veilleur (WAIT_ANY, 100 ms)", .ms = {}},
                             {.name = "attente par tranches de 500 µs (l'essai)", .ms = {}},
                             {.name = "deux lots, le second sans attente", .ms = {}},
                             {.name = "deux lots, le second attend le premier", .ms = {}}};
  const auto pass = [&](std::size_t way) {
    const auto start = Clock::now();
    require_ok(rig.context->submit(*work));
    const TimelinePoint done = work->last_run();
    if (way == 0) spin_until(rig, done);
    if (way == 1) require_ok(rig.context->wait_on_host(done, std::chrono::seconds(10), kQueryBeforeWait));
    if (way == 2) watch_until(rig, done, wake);
    if (way == 3) slices_until(rig, done);
    if (way >= 4) {
      const std::array waits{done};
      require_ok(way == 5 ? rig.context->submit(*light, waits) : rig.context->submit(*light));
      spin_until(rig, light->last_run());
    }
    return ms_since(start);
  };
  for (int k = 0; k < 20; ++k) (void)pass(0);  // à chaud
  for (int round = 0; round < rounds; ++round) {
    for (std::size_t i = 0; i < series.size(); ++i) {
      const std::size_t way = (i + static_cast<std::size_t>(round)) % series.size();
      series[way].ms.push_back(pass(way));
    }
  }

  const double reference = quantile(series[0].ms, 0.5);
  const double two_lots = quantile(series[4].ms, 0.5);
  std::cout << std::format(
      "\n== Attente hôte : {} allers-retours PQ en 1080p par passage ({:.3f} ms l'un), {} "
      "passages par manière ==\n",
      trips, one, rounds);
  for (std::size_t i = 0; i < series.size(); ++i)
    std::cout << summary(series[i], i == 5 ? two_lots : reference) << '\n';
  CHECK(series[0].ms.size() == static_cast<std::size_t>(rounds));
}
