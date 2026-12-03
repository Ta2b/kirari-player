// Le moteur d'agrandissement que le menu lit d'un modèle de play.toml, et le modèle qu'il en tire.
#include <catch2/catch_test_macros.hpp>

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_upscale_engine.h"
#include "chain/plan/anime4k_choice.h"
#include "chain/plan/model_choice.h"

namespace kirari::app::play {

TEST_CASE("agrandissement : chaque modèle du catalogue a son moteur et sa variante", "[app][menu]") {
  CHECK(upscale_engine(kAnime4kFast) == UpscaleEngine::Anime4k);
  CHECK(upscale_engine(kAnime4kQuality) == UpscaleEngine::Anime4k);
  CHECK(upscale_engine(kLightestSpanModel) == UpscaleEngine::ArtCnn);
  CHECK(upscale_engine(kLightSpanModel) == UpscaleEngine::ArtCnn);
  for (std::size_t i = 0; i < 4; ++i)
    CHECK(upscale_engine(kSpanCatalogue.at(i)) == UpscaleEngine::AnimeJaNai);
  CHECK_FALSE(upscale_engine("un_essai.onnx"));

  CHECK(upscale_engine_model(UpscaleEngine::Anime4k, 1, false) == kAnime4kQuality);
  CHECK(upscale_engine_model(UpscaleEngine::ArtCnn, 0, true) == kLightestSpanModel);
  CHECK(upscale_engine_model(UpscaleEngine::AnimeJaNai, 0, false) == kSpanCatalogue[1]);
  CHECK(upscale_engine_model(UpscaleEngine::AnimeJaNai, 1, true) == kSpanCatalogue[2]);
  CHECK(is_sharp(upscale_engine_model(UpscaleEngine::AnimeJaNai, 0, true)));
}

TEST_CASE("agrandissement : un play.toml d'avant les moteurs garde son modèle", "[app][menu][settings]") {
  // Les niveaux n'écrivaient que `upscale` et `model` : le même fichier se relit, sur le bon moteur.
  const auto read =
      parse_settings("version = 2\n[upscaling]\nenabled = true\nmodel = \"2x_ArtCNN_C4F16_rgb_fp16.onnx\"\n");
  REQUIRE(read);
  CHECK(read->upscale);
  CHECK(upscale_engine(read->model) == UpscaleEngine::ArtCnn);
}

}  // namespace kirari::app::play
