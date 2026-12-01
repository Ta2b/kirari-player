#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

#include "gpu/vulkan/backend/tfix_fused_contract.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;

void require(bool ok, std::string_view why) {
  if (!ok) throw std::runtime_error(std::string(why));
}

prepare::TfixFusedManifest read_manifest(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  require(bool(f), "manifest absent");
  const std::string text{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
  auto m = prepare::parse_tfix_manifest(text);
  require(m.has_value(), "manifest invalide");
  for (std::size_t i = 0; i < m->pieces.size(); ++i) {
    const auto p = path.parent_path() / m->pieces[i];
    require(bool(tfix_vk_read(p, kTfixVkSourceCap, m->sizes[i], m->digests[i])),
            "octets du morceau modifiés");
  }
  return std::move(*m);
}

int main(int argc, char** argv) try {
  require(argc == 7, "deux manifestes par niveau requis");
  std::array<prepare::TfixFusedManifest, 3> encoders, windows;
  for (std::size_t level = 0; level < 3; ++level) {
    encoders[level] = read_manifest(argv[1 + 2 * level]);
    windows[level] = read_manifest(argv[2 + 2 * level]);
    require(encoders[level].role == prepare::TfixRole::Encoder &&
                windows[level].role == prepare::TfixRole::Window,
            "rôles différents");
    require(tfix_vk_stock(encoders[level]) && tfix_vk_stock(windows[level]),
            "niveau stock authentique refusé");
#ifdef TEST_STOCK_IDENTITY
    const auto encoder_stem = std::filesystem::path(argv[1 + 2 * level]).stem().string();
    const auto window_stem = std::filesystem::path(argv[2 + 2 * level]).stem().string();
    require(tfix_vk_stock_identity(encoders[level], encoder_stem) &&
                tfix_vk_stock_identity(windows[level], window_stem),
            "identité dérivée réelle refusée");
    auto renamed = windows[level];
    renamed.pieces[0] = "autre-bloc0.onnx";
    require(!tfix_vk_stock_identity(renamed, window_stem), "morceau renommé accepté");
    require(!tfix_vk_stock_identity(windows[level], encoder_stem), "rôle/noms croisés acceptés");
#endif
    auto bad = windows[level];
    bad.half = false;
    require(!tfix_vk_stock(bad), "pleine taille non qualifiée acceptée");
    bad = windows[level];
    bad.width = 962;
    require(!tfix_vk_stock(bad), "forme non qualifiée acceptée");
    bad = windows[level];
    std::swap(bad.digests[0], bad.digests[1]);
    require(!tfix_vk_stock(bad), "ordre différent accepté");
    bad = windows[level];
    bad.sizes[0] = 0;
    require(!tfix_vk_stock(bad), "taille nulle acceptée");
    bad = encoders[level];
    bad.digests[0][0] = bad.digests[0][0] == '0' ? '1' : '0';
    require(!tfix_vk_stock(bad), "digest inconnu accepté");
  }
  for (std::size_t level = 0; level < 3; ++level) {
    for (std::size_t other = 0; other < 3; ++other) {
      if (level == other) continue;
#ifdef TEST_STOCK_IDENTITY
      require(!tfix_vk_stock_identity(encoders[level],
                                      std::filesystem::path(argv[1 + 2 * other]).stem().string()) &&
                  !tfix_vk_stock_identity(windows[level],
                                          std::filesystem::path(argv[2 + 2 * other]).stem().string()),
              "manifeste du mauvais niveau renommé accepté");
#endif
      for (std::size_t piece = 0; piece < 4; ++piece) {
        auto mixed = windows[level];
        mixed.digests[piece] = windows[other].digests[piece];
        mixed.pieces[piece] = windows[other].pieces[piece];
        mixed.sizes[piece] = windows[other].sizes[piece];
        require(!tfix_vk_stock(mixed), "fenêtre de plusieurs niveaux acceptée");
      }
    }
  }
  const std::array<Shape, 5> in{{{{1, 3, 540, 960}},
                                 {{6, 15, 68, 120}},
                                 {{6, 26, 135, 240}},
                                 {{6, 26, 270, 480}},
                                 {{6, 25, 270, 480}}}};
  const std::array<Shape, 5> out{
      {{{1, 4, 540, 960}}, {{6, 11, 17, 30}}, {{6, 11, 34, 60}}, {{6, 11, 68, 120}}, {{6, 1, 270, 480}}}};
  for (std::size_t i = 0; i < 5; ++i) {
    const auto p = tfix_vk_piece_shape(i == 0 ? prepare::TfixRole::Encoder : prepare::TfixRole::Window,
                                       i == 0 ? 0 : i - 1);
    require(p.in == in[i] && p.out == out[i], "forme du contrat modifiée");
  }
  require(kTfixVkPacked.elements == 4820096 && kTfixVkLayout.elements == 49264000, "layout modifié");
  require(tfix_vk_piece_id("stock", false) == "stock-tfix-vk-private3-fixed", "namespace S1 modifié");
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = i + 1; j < 3; ++j) {
      require(
          tfix_vk_piece_id(encoders[i].pieces[0], false) != tfix_vk_piece_id(encoders[j].pieces[0], false),
          "clés encodeurs confondues");
    }
  }
  std::cout << "CPU PASS : 6 manifestes/15 graphes, 24 remplacements de morceau inter-niveaux refusés, "
               "formes et namespace historique intacts\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
