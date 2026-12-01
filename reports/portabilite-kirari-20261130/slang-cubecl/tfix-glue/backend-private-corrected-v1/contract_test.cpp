#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

#include "gpu/vulkan/backend/tfix_fused_contract.h"
#include "gpu/vulkan/backend/tfix_vk_owned_views.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;
void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
prepare::TfixFusedManifest read(const char* path) {
  std::ifstream f(path, std::ios::binary);
  require(bool(f), "manifest absent");
  const std::string text{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
  auto m = prepare::parse_tfix_manifest(text);
  require(m.has_value(), "parse manifest");
  return std::move(*m);
}
int main(int argc, char** argv) try {
  require(argc == 3, "manifest encode + fenêtre");
  const auto e = read(argv[1]), w = read(argv[2]);
  require(e.role == prepare::TfixRole::Encoder && w.role == prepare::TfixRole::Window, "role");
  require(tfix_vk_stock(e) && tfix_vk_stock(w), "S1 stock refusé");
  auto bad = e;
  bad.half = false;
  require(!tfix_vk_stock(bad), "full accepté");
  bad = e;
  bad.width = 962;
  require(!tfix_vk_stock(bad), "forme acceptée");
  bad = e;
  bad.digests[0][0] = '0';
  require(!tfix_vk_stock(bad), "empreinte différente acceptée");
  bad = e;
  bad.sizes.clear();
  require(!tfix_vk_stock(bad), "tailles manquantes");
  bad = w;
  std::swap(bad.digests[0], bad.digests[1]);
  require(!tfix_vk_stock(bad), "ordre de morceaux faux");
  bad = w;
  bad.role = prepare::TfixRole::Encoder;
  require(!tfix_vk_stock(bad), "rôle incohérent");
  require(tfix_vk_image_shape() == Shape{{1, 3, 1080, 1920}}, "entrée image");
  require(tfix_vk_packed_shape() == Shape{{1, 3, 1080, 1920}}, "traits dans 3 plans travail");
  require(kTfixVkPacked.elements == 4820096 && kTfixVkLayout.elements == 49264000, "layout S1 changé");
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
    require(p.in == in[i] && p.out == out[i], "frontière graphe différente");
  }
  require(2 * kTfixVkPacked.elements <= dense_tensor_bytes(TensorType::F16, tfix_vk_packed_shape()),
          "zone gardée trop petite");
  std::array<std::string, 2> a{"piece0", "piece1"}, g{"shader0", "shader1"};
  const auto key = tfix_vk_cache_key("manifest0", "profile0", a, g);
  require(key.starts_with("tfix-fused-vk-private3:") && !key.starts_with("tfix-fused-vk-private2:"),
          "namespace de la variante corrigée");
  require(tfix_vk_piece_id("stock", false) == "stock-tfix-vk-private3-fixed" &&
              tfix_vk_piece_id("stock", true) == "stock-tfix-vk-private3-tuned",
          "cache fixed/tuned v3");
  require(key.starts_with(kTfixVkKeyPrefix) && key == tfix_vk_cache_key("manifest0", "profile0", a, g),
          "clé non déterministe");
  require(key != tfix_vk_cache_key("manifest1", "profile0", a, g), "manifest ignoré");
  require(key != tfix_vk_cache_key("manifest0", "profile1", a, g), "profil ignoré");
  std::swap(a[0], a[1]);
  require(key != tfix_vk_cache_key("manifest0", "profile0", a, g), "ordre artefact ignoré");
  std::swap(a[0], a[1]);
  g[1] = "autre shader";
  require(key != tfix_vk_cache_key("manifest0", "profile0", a, g), "shader ignoré");
  const auto source = std::filesystem::path(argv[1]).parent_path() / e.pieces[0];
  auto bytes = tfix_vk_read(source, e.sizes[0], e.sizes[0], e.digests[0]);
  require(bool(bytes) && tfix_vk_sha(*bytes) == e.digests[0], "source exacte");
  require(!tfix_vk_read(source, e.sizes[0] - 1, e.sizes[0], e.digests[0]), "cap non appliqué");
  require(!tfix_vk_read(source, e.sizes[0], e.sizes[0] - 1, e.digests[0]), "taille non vérifiée");
  auto wrong = e.digests[0];
  wrong[0] = wrong[0] == '0' ? '1' : '0';
  require(!tfix_vk_read(source, e.sizes[0], e.sizes[0], wrong), "SHA non vérifié");
  auto changed = *bytes;
  changed[0] ^= std::byte{1};
  require(tfix_vk_sha(changed) != tfix_vk_sha(*bytes), "identité des octets ignorée");
  std::array<std::string, 2> artifact{"piece", tfix_vk_sha(*bytes)};
  const auto exact = tfix_vk_cache_key("manifest", "profile", artifact, g);
  artifact[1] = tfix_vk_sha(changed);
  require(exact != tfix_vk_cache_key("manifest", "profile", artifact, g), "artefact modifié non détecté");
  require(tfix_vk_piece_id("piece", false) != tfix_vk_piece_id("piece", true), "tuning namespace partagé");
  TfixVkOwnedViews owner, foreign;
  auto f16 = TensorType::F16;
  owner.add(1, 1024, f16);
  owner.add(2, 512, f16);
  owner.add(4, 1024, TensorType::F32);
  require(owner.contains(1, 0, 1024, f16) && owner.contains(1, 256, 512, f16), "vue valide refusée");
  require(!owner.contains(1, 256, 1024, f16) && !owner.contains(1, 1024, 1, f16) &&
              !owner.contains(1, 1, 16, f16),
          "range/alignement accepté");
  require(!owner.contains(1, 0, 0, f16) && !owner.contains(0, 0, 16, f16) && !owner.contains(3, 0, 16, f16),
          "vue invalide acceptée");
  require(!foreign.contains(1, 0, 16, f16) && !owner.contains(4, 0, 16, f16),
          "mauvais propriétaire/type accepté");
  owner.remove(1);
  require(!owner.contains(1, 0, 16, f16), "vue libérée acceptée");
  require(owner.contains(2, 0, 512, f16), "autre vue invalidée");
  std::cout << "CPU PASS : contrats stock, namespaces cache, SHA des octets/cap, propriété/plage/alignement, "
               "négatifs\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
