// Le verdict gardé de l'essai du RIFE natif (rife_native_verdict.h) : le fichier relu tel qu'écrit, un
// fichier abîmé ou d'un autre modèle refusé, un nom par identité.
#include "gpu/cuda/backend/rife_native_verdict.h"

#include <array>
#include <limits>
#include <string>
#include <string_view>

#include <catch2/catch_test_macros.hpp>

#include "gpu/cuda/backend/rife_d1_crd_policy.h"

namespace verdict = kirari::gpu::cuda::rife_verdict;
namespace crd = kirari::gpu::cuda::rife_d1_crd;

TEST_CASE("rife D1 CRD : option de banc limitée aux modèles et formes qualifiés") {
  constexpr std::string_view full = "rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-motion";
  constexpr std::string_view lite = "rife_v4.22_lite-fusion3-1088x1920-8b30b93ef8ab0b3c-motion";
  constexpr std::string_view gpu = "NVIDIA GeForce RTX 4070 Ti";
  const auto enabled = [](std::string_view choice, std::string_view stem) {
    return crd::requested(choice, stem, true, 1088, 1920, 8, 9, 60, true, "NVIDIA GeForce RTX 4070 Ti");
  };
  CHECK(enabled("425", full));
  CHECK(enabled("422", lite));
  CHECK(enabled("", full));
  CHECK_FALSE(enabled("", lite));
  CHECK_FALSE(enabled("0", full));
  CHECK_FALSE(enabled("0", lite));
  CHECK_FALSE(enabled("1", full));
  CHECK_FALSE(enabled("422", full));
  CHECK_FALSE(enabled("425", lite));
  CHECK_FALSE(enabled("425", "rife_v4.26-fusion3-1088x1920-de0fb71ae50fe082-motion"));
  CHECK_FALSE(enabled("425", "rife_v4.25-fusion3-1088x1920-0000000000000000-motion"));
  CHECK_FALSE(crd::requested("425", full, false, 1088, 1920, 8, 9, 60, true, gpu));
  CHECK_FALSE(crd::requested("425", full, true, 720, 1920, 8, 9, 60, true, gpu));
  CHECK_FALSE(crd::requested("425", full, true, 1088, 1920, 8, 6, 60, true, gpu));
  CHECK_FALSE(crd::requested("425", full, true, 1088, 1920, 8, 9, 46, true, gpu));
  CHECK_FALSE(crd::requested("425", full, true, 1088, 1920, 8, 9, 60, false, gpu));
  CHECK_FALSE(crd::requested("425", full, true, 1088, 1920, 8, 9, 60, true, "Autre Ada"));
}

TEST_CASE("rife D1 CRD : seule la recette large native HWC4 déjà retenue est éligible") {
  CHECK(crd::selected_wide(true, true, false, true));
  CHECK_FALSE(crd::selected_wide(false, true, false, true));
  CHECK_FALSE(crd::selected_wide(true, false, false, true));
  CHECK_FALSE(crd::selected_wide(true, true, true, true));
  CHECK_FALSE(crd::selected_wide(true, true, false, false));
}

TEST_CASE("rife D1 CRD : parité exacte et finie avant promotion de la recette fixée") {
  constexpr std::array<float, 3> stock{1.F, -0.F, .5F};
  CHECK(crd::exact_outputs(stock, stock));
  CHECK_FALSE(crd::exact_outputs(stock, std::array{1.F, 0.F, .5F}));
  CHECK_FALSE(crd::exact_outputs(stock, std::array{1.F, -0.F, .5001F}));
  CHECK_FALSE(crd::exact_outputs(stock, std::array{1.F, -0.F}));
  CHECK_FALSE(crd::exact_outputs({}, {}));
  const std::array<float, 3> nan{1.F, -0.F, std::numeric_limits<float>::quiet_NaN()};
  const std::array<float, 3> inf{1.F, -0.F, std::numeric_limits<float>::infinity()};
  CHECK_FALSE(crd::exact_outputs(nan, nan));
  CHECK_FALSE(crd::exact_outputs(inf, inf));
}

TEST_CASE("rife natif, verdict : les choix exacts de calcul sont relus") {
  const std::string text =
      "kirari-rife-natif-verdict 3\noptions 0 1 1\nfused_end 1\n"
      "trt_db 47.600\napart -\nstaged 1\n"
      "tuned 1\n1 0 0 32 16 2 1 0 0 0 0\n";
  const auto saved = verdict::parse(text, 3, 4);
  REQUIRE(saved.has_value());
  CHECK(verdict::text_of(*saved) == text);
  CHECK_FALSE(verdict::parse(text.substr(0, text.find("staged")), 3, 4).has_value());
  const auto replaced = [&](std::string_view from, std::string_view to) {
    auto copy = text;
    copy.replace(copy.find(from), from.size(), to);
    return copy;
  };
  CHECK_FALSE(verdict::parse(replaced("options 0 1 1", "options 0 1 0"), 3, 4).has_value());
  CHECK_FALSE(verdict::parse(replaced("apart -", "apart 1"), 3, 4).has_value());
  CHECK_FALSE(verdict::parse(replaced("32 16 2 1", "31 16 2 1"), 3, 4).has_value());
  CHECK_FALSE(verdict::parse(replaced("32 16 2 1", "32 16 2 0"), 3, 4).has_value());
  CHECK_FALSE(verdict::parse(text + "extra\n", 3, 4).has_value());
  const std::string duplicate =
      "kirari-rife-natif-verdict 3\noptions 0 1 1\nfused_end 1\n"
      "trt_db 47.600\napart -\nstaged 1\ntuned 2\n"
      "1 0 0 32 16 2 1 0 0 0 0\n1 0 0 16 16 2 1 0 0 0 0\n";
  CHECK_FALSE(verdict::parse(duplicate, 3, 4).has_value());
}

TEST_CASE("rife natif, verdict : relu tel qu'écrit") {
  const verdict::Verdict kept{
      .options = {4, 0, 0, 0, 1, 1}, .fused_end = true, .trt_db = 48.512, .apart = {3, 4}};
  const auto read = verdict::parse(verdict::text_of(kept), 6, 4);
  REQUIRE(read.has_value());
  CHECK(read->options == kept.options);
  CHECK(read->fused_end);
  CHECK(read->trt_db == 48.512);
  CHECK(read->apart == kept.apart);
  CHECK_FALSE(verdict::all_trt(*read));

  const verdict::Verdict trt{.options = {0, 0, 0, 0, 0}, .fused_end = false, .trt_db = 0.0};
  const auto back = verdict::parse(verdict::text_of(trt), 5, 4);
  REQUIRE(back.has_value());
  CHECK(verdict::all_trt(*back));
  CHECK_FALSE(back->fused_end);
  CHECK(back->apart.empty());
}

TEST_CASE("rife natif, verdict : un fichier abîmé ou d'un autre modèle ne se lit pas") {
  const std::string good = verdict::text_of({.options = {4, 0, 1}, .fused_end = true, .trt_db = 47.6});
  CHECK_FALSE(verdict::parse(good, 4, 4).has_value());  // un autre nombre de morceaux
  CHECK_FALSE(verdict::parse(good, 3, 3).has_value());  // une option hors de l'échelle
  CHECK_FALSE(verdict::parse(good.substr(0, good.size() / 2), 3, 4).has_value());  // tronqué
  CHECK_FALSE(verdict::parse("", 3, 4).has_value());
  const auto text = [](std::string_view version, std::string_view options, std::string_view fused,
                       std::string_view db, std::string_view apart) {
    return std::string("kirari-rife-natif-verdict ") + std::string(version) + "\noptions " +
           std::string(options) + "\nfused_end " + std::string(fused) + "\ntrt_db " + std::string(db) +
           "\napart " + std::string(apart) + "\nstaged 0\ntuned 0\n";
  };
  CHECK(verdict::parse(text("3", "1 0 1", "1", "47.6", "-"), 3, 4).has_value());
  CHECK(verdict::parse(text("3", "1 0 1", "1", "47.6", "1"), 3, 4).has_value());
  // Le format d'avant (sans les blocs à part) ne se relit pas : l'essai se refait.
  CHECK_FALSE(verdict::parse("kirari-rife-natif-verdict 1\noptions 1 0 1\nfused_end 1\ntrt_db 47.6\n", 3, 4)
                  .has_value());
  CHECK_FALSE(verdict::parse(text("1", "1 0 1", "1", "47.6", "-"), 3, 4).has_value());
  CHECK_FALSE(verdict::parse(text("2", "1 0 1", "1", "47.6", "-"), 3, 4).has_value());
  CHECK_FALSE(verdict::parse(text("3", "1 0 x", "1", "47.6", "-"), 3, 4).has_value());
  CHECK_FALSE(verdict::parse(text("3", "1 0 1", "2", "47.6", "-"), 3, 4).has_value());
  CHECK_FALSE(verdict::parse(text("3", "1 0 1", "1", "nan", "-"), 3, 4).has_value());
  CHECK_FALSE(verdict::parse(text("3", "1  1", "1", "47.6", "-"), 3, 4).has_value());
  CHECK_FALSE(verdict::parse(text("3", "1 0 1", "1", "47.6", ""), 3, 4).has_value());
  CHECK_FALSE(verdict::parse(text("3", "1 0 1", "1", "47.6", "2"), 3, 4).has_value());    // pas de bloc 2
  CHECK_FALSE(verdict::parse(text("3", "1 0 1", "1", "47.6", "0"), 3, 4).has_value());    // bloc 0 : TensorRT
  CHECK_FALSE(verdict::parse(text("3", "1 1 1", "1", "47.6", "1 0"), 3, 4).has_value());  // désordre
  CHECK_FALSE(verdict::parse(text("3", "1 1 1", "1", "47.6", "1 1"), 3, 4).has_value());  // doublon
  CHECK(verdict::parse(text("3", "1 1 1", "1", "47.6", "0 1"), 3, 4).has_value());
}

TEST_CASE("rife natif, verdict : un nom par identité, la chaîne reprise rejugée") {
  const std::string a = verdict::file_name("RTX 4070 Ti|sm8.9|CUDA 13.0|moteurs a|1920x1088|flot");
  const std::string b = verdict::file_name("RTX 4070 Ti|sm8.9|CUDA 13.1|moteurs a|1920x1088|flot");
  CHECK(a != b);
  CHECK(a == verdict::file_name("RTX 4070 Ti|sm8.9|CUDA 13.0|moteurs a|1920x1088|flot"));
  CHECK(a.starts_with("rife-natif-"));
  CHECK(a.ends_with(".verdict"));
  CHECK(a.size() == std::string("rife-natif-").size() + 16 + std::string(".verdict").size());

  const verdict::Verdict kept{.options = {1}, .fused_end = true, .trt_db = 48.5};
  CHECK(verdict::still_holds(kept, 48.5));
  CHECK(verdict::still_holds(kept, 47.6));
  CHECK_FALSE(verdict::still_holds(kept, 47.4));
  CHECK_FALSE(verdict::still_holds(kept, -std::numeric_limits<double>::infinity()));
}
