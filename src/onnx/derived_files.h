// La plomberie commune des dérivations (RIFE, DistilDRBA, TemporalFix, les deux GMFSS) : les lignes
// « piece », « sizes » et « digests » de leurs manifestes, le manifeste déjà écrit, et les morceaux, gardés
// seulement s'ils ont la taille et le SHA-256 rangés au manifeste (C04-06). Un morceau tronqué (disque,
// antivirus, copie partielle d'un dossier de données) n'est plus gardé « parce qu'il existe » : il est
// réécrit, au lieu de faire échouer la construction du moteur à chaque lancement (B04-02). Chaque dérivation
// garde ses propres champs ; un correctif d'ici vaut pour les cinq. Interne à onnx/.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "core/file_sync.h"
#include "core/text.h"
#include "core/text_file.h"
#include "core/types.h"
#include "core/utf8_path.h"
#include "onnx/onnx_scan.h"
#include "onnx/sha256.h"

namespace kirari::onnx {

// Le fichier existe-t-il avec exactement cette taille ?
inline bool file_has_size(const std::filesystem::path& file, std::uintmax_t size) {
  std::error_code error;
  const auto actual = std::filesystem::file_size(file, error);
  return !error && size > 0 && actual == size;
}

// « 123 456 789 » : les tailles d'une ligne « sizes » du manifeste ; nullopt si un mot n'est pas un entier.
inline std::optional<std::vector<std::uint64_t>> parse_sizes(std::string_view rest) {
  std::vector<std::uint64_t> sizes;
  while (!rest.empty()) {
    std::uint64_t value = 0;
    const char* first = rest.data();
    const auto [stop, error] = std::from_chars(first, first + rest.size(), value);
    if (error != std::errc{}) return std::nullopt;
    sizes.push_back(value);
    rest.remove_prefix(static_cast<std::size_t>(stop - first));
    while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
  }
  return sizes;
}

// « <hex> <hex> … » : les SHA-256 d'une ligne « digests » du manifeste ; nullopt si un mot n'en est pas un.
inline std::optional<std::vector<std::string>> parse_digests(std::string_view rest) {
  std::vector<std::string> digests;
  while (!rest.empty()) {
    const std::size_t end = std::min(rest.find(' '), rest.size());
    const std::string_view word = rest.substr(0, end);
    if (!core::is_sha256_hex(word)) return std::nullopt;
    digests.emplace_back(word);
    rest.remove_prefix(std::min(end + 1, rest.size()));
  }
  return digests;
}

// Les octets d'un morceau, lus comme du texte pour le SHA-256.
inline std::string_view byte_text(const std::vector<std::byte>& bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

// Le morceau écrit est-il celui dont on a la taille et l'empreinte ? La taille ne suffit pas : une corruption
// à taille constante (secteur défectueux, restauration partielle d'un dossier de données) n'a pas à rester
// (C04-06).
inline bool file_matches(const std::filesystem::path& file, std::uintmax_t size, const std::string& digest) {
  if (!file_has_size(file, size)) return false;
  const auto actual = sha256_file_known(file);
  return actual && *actual == digest;
}

// Tous les morceaux d'un manifeste sont-ils là avec la taille et le SHA-256 qu'il a rangés ? Un manifeste
// sans tailles ni empreintes (d'avant) ne se croit pas : il est refait, et les morceaux justes sont gardés.
template <class Manifest>
bool pieces_intact(const std::filesystem::path& dir, const Manifest& manifest) {
  if (manifest.sizes.empty() || manifest.sizes.size() != manifest.pieces.size()) return false;
  if (manifest.digests.size() != manifest.pieces.size()) return false;
  for (std::size_t i = 0; i < manifest.pieces.size(); ++i) {
    if (!file_matches(dir / core::path_from_utf8(manifest.pieces[i]), manifest.sizes[i], manifest.digests[i]))
      return false;
  }
  return true;
}

// La ligne « digests … » d'un manifeste, ou rien quand il n'y en a pas.
inline std::string format_digests(const std::vector<std::string>& digests) {
  if (digests.empty()) return {};
  std::string text = "digests";
  for (const std::string& digest : digests) text += ' ' + digest;
  return text + '\n';
}

// La ligne « sizes … » d'un manifeste, ou rien quand il n'y en a pas.
inline std::string format_sizes(const std::vector<std::uint64_t>& sizes) {
  if (sizes.empty()) return {};
  std::string text = "sizes";
  for (const std::uint64_t size : sizes) text += ' ' + std::to_string(size);
  return text + '\n';
}

// --- Lignes communes des manifestes ---

// Une ligne « clé reste » d'un manifeste.
struct ManifestLine {
  std::string_view key;
  std::string_view rest;
};

// La ligne non vide suivante de text, retirée de text ; rien à la fin.
inline std::optional<ManifestLine> next_manifest_line(std::string_view& text) {
  while (!text.empty()) {
    const std::size_t end = text.find('\n');
    const std::string_view line = text.substr(0, end);
    text = end == std::string_view::npos ? std::string_view() : text.substr(end + 1);
    if (line.empty()) continue;
    const std::size_t space = line.find(' ');
    return ManifestLine{
        .key = line.substr(0, space),
        .rest = space == std::string_view::npos ? std::string_view() : line.substr(space + 1)};
  }
  return std::nullopt;
}

// Le nombre en tête de rest, retiré avec les espaces qui le suivent ; rien s'il ne se lit pas.
inline std::optional<int> next_number(std::string_view& rest) {
  int value = 0;
  const char* first = rest.data();
  const auto [stop, error] = std::from_chars(first, first + rest.size(), value);
  if (error != std::errc{}) return std::nullopt;
  rest.remove_prefix(static_cast<std::size_t>(stop - first));
  while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
  return value;
}

// « hauteur largeur », rien d'autre ; rien : lue.
inline std::optional<std::string> read_size(std::string_view rest, int& height, int& width) {
  const std::size_t gap = rest.find(' ');
  const std::string_view hs = rest.substr(0, gap);
  const std::string_view ws = gap == std::string_view::npos ? std::string_view() : rest.substr(gap + 1);
  const auto h = std::from_chars(hs.data(), hs.data() + hs.size(), height);
  const auto w = std::from_chars(ws.data(), ws.data() + ws.size(), width);
  if (h.ec != std::errc{} || w.ec != std::errc{} || h.ptr != hs.data() + hs.size() ||
      w.ptr != ws.data() + ws.size())
    return "taille illisible";
  return std::nullopt;
}

// Une ligne « piece », « sizes » ou « digests » : vrai si elle est lue, faux si la clé en est une autre, le
// problème si elle est refusée. Un morceau est un nom de fichier seul : jamais de dossier, de « . », de « ..
// », de « : » ni de nom que Windows lit autrement (is_piece_file_name).
template <class Manifest>
std::expected<bool, std::string> read_piece_line(std::string_view key, std::string_view rest,
                                                 Manifest& manifest) {
  if (key == "piece") {
    if (!is_piece_file_name(rest)) return std::unexpected("morceau « " + std::string(rest) + " »");
    manifest.pieces.emplace_back(rest);
  } else if (key == "sizes") {
    auto sizes = parse_sizes(rest);
    if (!sizes) return std::unexpected(std::string("tailles illisibles"));
    manifest.sizes = std::move(*sizes);
  } else if (key == "digests") {
    auto digests = parse_digests(rest);
    if (!digests) return std::unexpected(std::string("empreintes illisibles"));
    manifest.digests = std::move(*digests);
  } else {
    return false;
  }
  return true;
}

// Autant de tailles et d'empreintes que de morceaux, quand il y en a (un manifeste d'avant n'en a pas).
template <class Manifest>
std::optional<std::string> piece_count_problem(const Manifest& manifest) {
  if (!manifest.sizes.empty() && manifest.sizes.size() != manifest.pieces.size())
    return "autant de tailles que de morceaux attendu";
  if (!manifest.digests.empty() && manifest.digests.size() != manifest.pieces.size())
    return "autant d'empreintes que de morceaux attendu";
  return std::nullopt;
}

// Un manifeste lu sous path puis analysé par parse ; refus FileUnreadable, nommé par what, s'il ne se lit
// pas.
template <class Parse>
auto load_manifest(const std::filesystem::path& path, std::string_view what, Parse parse)
    -> decltype(parse(std::string_view())) {
  auto text = core::read_text_file(path);
  if (!text)
    return refuse(RefusalCode::FileUnreadable, std::format("{} : {} illisible", what, core::to_utf8(path)));
  return parse(*text);
}

// --- Écriture d'une dérivation ---

// Le texte d'un manifeste déjà écrit ; rien s'il n'y en a pas, et la dérivation le refait.
inline std::optional<std::string> read_manifest(const std::filesystem::path& path) {
  std::ifstream known(path);
  if (!known) return std::nullopt;
  return std::string{std::istreambuf_iterator<char>(known), std::istreambuf_iterator<char>()};
}

// Un morceau sous dir/file : réécrit sauf s'il y est déjà avec sa taille et son empreinte ; son nom, sa
// taille et son empreinte vont au manifeste. write_atomic crée le dossier, et son refus dit pourquoi il
// manque.
template <class Manifest>
std::expected<void, Refusal> keep_piece(const std::filesystem::path& dir, std::string file,
                                        const std::vector<std::byte>& model, Manifest& manifest) {
  const std::string digest = sha256_hex(byte_text(model));
  const std::filesystem::path path = dir / core::path_from_utf8(file);
  if (!file_matches(path, model.size(), digest)) {
    if (auto written = core::write_atomic(path, model); !written)
      return std::unexpected(std::move(written.error()));
  }
  manifest.pieces.push_back(std::move(file));
  manifest.sizes.push_back(model.size());
  manifest.digests.push_back(digest);
  return {};
}

// Le manifeste, écrit en dernier : sa présence dit que les morceaux y sont.
inline std::expected<void, Refusal> write_manifest(const std::filesystem::path& path, std::string_view text) {
  const auto* raw = reinterpret_cast<const std::byte*>(text.data());
  return core::write_atomic(path, std::span(raw, text.size()));
}

}  // namespace kirari::onnx
