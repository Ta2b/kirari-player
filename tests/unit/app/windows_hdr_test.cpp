#include "app/play/screen/windows_hdr.h"

#include <filesystem>
#include <fstream>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

using namespace kirari::app::play;

TEST_CASE("HDR de Windows : allumé pour la lecture, rendu ensuite", "[windows_hdr]") {
  const HdrScreen sdr{.monitor = "A", .supported = true, .active = false};
  const HdrScreen hdr{.monitor = "A", .supported = true, .active = true};
  const HdrScreen plain{.monitor = "B", .supported = false, .active = false};
  const HdrScreen other{.monitor = "C", .supported = true, .active = false};
  // Allumé seulement voulu, sur un écran qui le sait et ne l'a pas.
  CHECK(hdr_move(true, std::nullopt, sdr) == HdrMove::TurnOn);
  CHECK(hdr_move(false, std::nullopt, sdr) == HdrMove::None);
  CHECK(hdr_move(true, std::nullopt, hdr) ==
        HdrMove::None);  // déjà en HDR : il n'est pas à nous de le rendre
  CHECK(hdr_move(true, std::nullopt, plain) == HdrMove::None);
  CHECK(hdr_move(true, std::nullopt, std::nullopt) == HdrMove::None);
  // Allumé par le lecteur : rien tant qu'on reste sur cet écran.
  CHECK(hdr_move(true, std::string("A"), hdr) == HdrMove::None);
  // Option ou sortie HDR coupées : rendu.
  CHECK(hdr_move(false, std::string("A"), hdr) == HdrMove::Restore);
  // La fenêtre change d'écran : l'ancien rendu, le nouveau allumé s'il le sait.
  CHECK(hdr_move(true, std::string("A"), other) == HdrMove::Swap);
  CHECK(hdr_move(true, std::string("A"), plain) == HdrMove::Restore);
  CHECK(hdr_move(true, std::string("A"), std::nullopt) == HdrMove::Restore);
}

TEST_CASE("HDR de Windows : le fichier d'un plantage est retiré au lancement", "[windows_hdr]") {
  const auto dir = kirari::test::scratch_root() / "kirari-windows-hdr-test";
  std::filesystem::create_directories(dir);
  std::ofstream(hdr_marker(dir)) << "\\\\?\\DISPLAY#ABC#1\n";
  restore_left_hdr(dir);
  CHECK_FALSE(std::filesystem::exists(hdr_marker(dir)));
  restore_left_hdr(dir);  // sans fichier : rien
  std::filesystem::remove_all(dir);
}
