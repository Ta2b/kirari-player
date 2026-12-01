#include <catch2/catch_test_macros.hpp>

#include "app/play/chain/plan/model_choice.h"
#include "app/play/engines/temporal_fix_model.h"
#include "app/play/export/export_job.h"
#include "app/play/player/options.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/visible_error.h"

using namespace kirari::app::play;

TEST_CASE("Une source de taille impaire qui tient sous la moitié de l'UHD ne se réduit pas",
          "[app][options][geometry]") {
  const WorkSize source{1919, 1079};
  CHECK(chain_work_size(true, true, source.width, source.height, 1080) == source);
  CHECK(chain_work_size(true, true, source.width, source.height, 0) == source);
  CHECK(chain_work_size(true, false, source.width, source.height, 1080) == source);
  CHECK(chain_work_size(false, true, source.width, source.height, 1080) == source);
  CHECK(chain_work_size(false, true, source.width, source.height, 0) == source);
  CHECK(chain_work_size(true, true, 1920, 1079, 1080) == WorkSize{1920, 1079});
  // Une réduction demandée ou nécessaire à la limite UHD garde son comportement.
  CHECK(chain_work_size(true, true, 1919, 1079, 1078) == WorkSize{1918, 1078});
  CHECK(chain_work_size(true, true, 1921, 1081, 1080) == WorkSize{1920, 1080});

  PlaySettings settings;
  settings.upscale = true;
  settings.work_height = 1080;
  const ExportSize logical = chain_output(settings, source.width, source.height);
  CHECK(logical == ExportSize{3838, 2158});
  CHECK(export_size(logical, {source.width, source.height}, kExportChainHeight) == logical);
  CHECK_FALSE(export_size_problem(logical));
  // Les graphes AnimeJaNai 2×2 unshuffle sont refusés sans remplissage, pas l'ArtCNN.
  CHECK_FALSE(span_unshuffle_fits(kSpanCatalogue[0], source));
  CHECK(span_unshuffle_fits(kSpanCatalogue[0], {1920, 1080}));
  CHECK(span_unshuffle_fits(kLightSpanModel, source));
  CHECK_FALSE(temporal_fix_fits(source.width, source.height, true));
  CHECK_FALSE(temporal_fix_fits(source.width, source.height, false));
  CHECK(temporal_fix_fits(1920, 1080, true));
}

TEST_CASE("Une taille d'export exacte ne la transforme pas implicitement en taille paire",
          "[app][export][geometry]") {
  const ExportSize odd{1919, 1079};
  CHECK(export_size(odd, odd, kExportChainHeight) == odd);
  CHECK(export_size({3838, 2158}, odd, kExportSourceHeight) == odd);
  CHECK(export_size(odd, odd, 1080) == ExportSize{1920, 1080});
  const auto problem = export_size_problem(odd);
  REQUIRE(problem);
  CHECK(problem->code == kirari::RefusalCode::ShapeInvalid);
  CHECK(problem->key == kExportOddSizeKey);
  CHECK_FALSE(export_size_problem({1920, 1080}));
  CHECK(export_size_problem({0, 1080}));
  // Un fichier de sortie pair ne suffit pas : le décodage recadrerait une source impaire avant export.
  const auto source_problem = export_source_problem(odd);
  REQUIRE(source_problem);
  CHECK(source_problem->key == kExportOddSourceKey);
  CHECK(source_problem->code == kirari::RefusalCode::ShapeInvalid);
  CHECK_FALSE(export_size_problem(export_size(odd, odd, 1080)));
  CHECK(export_source_problem({1919, 1080}));
  CHECK(export_source_problem({1920, 1079}));
  CHECK_FALSE(export_source_problem({1920, 1080}));
}
