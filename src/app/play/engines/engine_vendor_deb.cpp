// trtexec tiré du .deb de NVIDIA (Linux, engine_vendor.h) : l'archive ar, déjà authentifiée par son SHA-256,
// donne data.tar.xz, décompressé en mémoire sous une borne ; seul le membre régulier ./usr/bin/trtexec en
// sort, vérifié puis écrit. Aucun autre chemin ni script de l'archive n'est extrait ni exécuté.
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <lzma.h>
#include <optional>
#include <string>
#include <string_view>

#include "app/play/engines/engine_vendor.h"
#include "app/play/i18n/i18n.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

constexpr std::string_view kMember = "./usr/bin/trtexec";
constexpr std::size_t kLimit = static_cast<std::size_t>(core::kDebTrtexecMaxBytes);
constexpr std::size_t kTarBlock = 512;
constexpr std::uint64_t kDecoderMemory = 64ULL << 20;

std::unexpected<Refusal> bad_archive(std::string_view detail) {
  return refuse(RefusalCode::DecodeFailed, i18n::tr_format("trtexec (.deb): {}", detail));
}

bool zeroes(std::string_view bytes) {
  return std::ranges::all_of(bytes, [](char c) { return c == '\0'; });
}

// Les champs ar sont décimaux ; les champs tar octaux avec bourrage blanc/NUL. Pas d'extension binaire.
std::optional<std::size_t> number(std::string_view field, int base, bool tar = false) {
  while (!field.empty() && field.front() == ' ') field.remove_prefix(1);
  while (!field.empty() && (field.back() == ' ' || (tar && field.back() == '\0'))) field.remove_suffix(1);
  if (field.empty()) return std::nullopt;
  std::size_t value = 0;
  const auto [end, error] = std::from_chars(field.data(), field.data() + field.size(), value, base);
  if (error != std::errc{} || end != field.data() + field.size()) return std::nullopt;
  return value;
}

// --- Archive ar ---

// Le format Debian de ce paquet seulement : trois membres ordonnés, et la signature facultative.
// L'archive ar entière est déjà authentifiée ; aucun nom ni script n'est exécuté ou extrait.
std::expected<std::string_view, Refusal> data_xz(std::string_view archive) {
  if (!archive.starts_with("!<arch>\n")) return bad_archive(i18n::tr("invalid ar header"));
  archive.remove_prefix(8);
  constexpr std::array<std::string_view, 4> names{"debian-binary", "control.tar.xz", "data.tar.xz",
                                                  "_gpgbuilder"};
  std::size_t next = 0;
  std::string_view data;
  while (!archive.empty()) {
    if (archive.size() < 60 || next == names.size())
      return bad_archive(i18n::tr("unexpected or truncated ar member"));
    const auto header = archive.substr(0, 60);
    archive.remove_prefix(60);
    auto name = header.substr(0, 16);
    while (!name.empty() && name.back() == ' ') name.remove_suffix(1);
    if (name.ends_with('/')) name.remove_suffix(1);
    if (name != names[next] || header.substr(58) != "`\n")
      return bad_archive(i18n::tr("unexpected ar member"));
    const auto size = number(header.substr(48, 10), 10);
    if (!size || *size == 0 || *size > archive.size()) return bad_archive(i18n::tr("invalid ar member size"));
    const auto body = archive.substr(0, *size);
    archive.remove_prefix(*size);
    if (*size % 2 != 0) {
      if (archive.empty() || archive.front() != '\n') return bad_archive(i18n::tr("invalid ar padding"));
      archive.remove_prefix(1);
    }
    if (next == 0 && body != "2.0\n") return bad_archive(i18n::tr("invalid Debian format version"));
    if (next == 2) data = body;
    ++next;
  }
  if (next < 3 || data.empty()) return bad_archive(i18n::tr("missing data.tar.xz"));
  return data;
}

// --- Flux xz ---

std::expected<std::string, Refusal> inflate_xz(std::string_view compressed, const std::stop_token& stop) {
  struct Decoder {
    lzma_stream stream = LZMA_STREAM_INIT;
    ~Decoder() { lzma_end(&stream); }
  } decoder;
  auto& stream = decoder.stream;
  const auto initialized =
      lzma_stream_decoder(&stream, kDecoderMemory, LZMA_TELL_NO_CHECK | LZMA_TELL_UNSUPPORTED_CHECK);
  if (initialized != LZMA_OK) return bad_archive(i18n::tr("xz decoder initialization failed"));
  stream.next_in = reinterpret_cast<const std::uint8_t*>(compressed.data());
  stream.avail_in = compressed.size();
  std::string tar;
  tar.reserve(kLimit);
  std::array<std::uint8_t, 1U << 16> chunk{};
  for (;;) {
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "trtexec");
    stream.next_out = chunk.data();
    stream.avail_out = chunk.size();
    const auto before = stream.avail_in;
    const auto status = lzma_code(&stream, LZMA_FINISH);
    const auto produced = chunk.size() - stream.avail_out;
    if (produced > kLimit - tar.size()) return bad_archive(i18n::tr("decompressed data.tar.xz is too large"));
    tar.append(reinterpret_cast<const char*>(chunk.data()), produced);
    if (status == LZMA_STREAM_END) {
      if (stream.avail_in != 0) return bad_archive(i18n::tr("bytes after the xz stream"));
      return tar;
    }
    if (status != LZMA_OK || (produced == 0 && stream.avail_in == before))
      return bad_archive(i18n::tr("invalid xz stream or excessive decoder memory"));
  }
}

// --- Archive tar ---

bool tar_checksum(std::string_view header) {
  const auto stored = number(header.substr(148, 8), 8, true);
  if (!stored) return false;
  std::size_t sum = 0;
  for (std::size_t i = 0; i < header.size(); ++i)
    sum += i >= 148 && i < 156 ? 32U : static_cast<unsigned char>(header[i]);
  return sum == *stored;
}

std::optional<std::string_view> tar_name(std::string_view field) {
  const auto nul = field.find('\0');
  if (nul == std::string_view::npos) return field;
  if (!zeroes(field.substr(nul)) || nul == 0) return std::nullopt;
  return field.substr(0, nul);
}

bool valid_tar_header(std::string_view header) {
  const auto magic = header.substr(257, 8);
  constexpr std::string_view posix_magic(
      "ustar\0"
      "00",
      8);
  const bool posix = magic == posix_magic;
  const bool gnu = magic == std::string_view("ustar  \0", 8);
  return (posix || gnu) && (!posix || zeroes(header.substr(345, 155))) && tar_checksum(header);
}

// Seuls les en-têtes ustar simples (POSIX ou GNU du fournisseur) sont nécessaires. Aucun chemin
// d'archive ne devient un chemin local ; liens, préfixes et extensions de nom ne sont pas acceptés.
std::expected<std::string_view, Refusal> tar_member(std::string_view tar, std::uint64_t expected_size,
                                                    const std::stop_token& stop) {
  std::optional<std::string_view> member;
  if (tar.size() % kTarBlock != 0) return bad_archive(i18n::tr("invalid tar size"));
  while (tar.size() >= kTarBlock) {
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "trtexec");
    const auto header = tar.substr(0, kTarBlock);
    if (zeroes(header)) {
      if (tar.size() < 2 * kTarBlock || !zeroes(tar)) return bad_archive(i18n::tr("invalid tar terminator"));
      if (!member) return bad_archive(i18n::tr("trtexec member missing"));
      return *member;
    }
    tar.remove_prefix(kTarBlock);
    if (!valid_tar_header(header)) return bad_archive(i18n::tr("invalid tar header"));
    const auto name = tar_name(header.substr(0, 100));
    const auto size = number(header.substr(124, 12), 8, true);
    const auto mode = number(header.substr(100, 8), 8, true);
    const char type = header[156];
    const bool regular = type == '0' || type == '\0';
    if (!name || !size || !mode || *size > tar.size() || (!regular && (type != '5' || *size != 0)))
      return bad_archive(i18n::tr("invalid or non-regular tar member"));
    const auto padded = ((*size + kTarBlock - 1) / kTarBlock) * kTarBlock;
    if (padded > tar.size() || !zeroes(tar.substr(*size, padded - *size)))
      return bad_archive(i18n::tr("truncated tar member or invalid padding"));
    if (*name == kMember) {
      if (member || !regular || *size != expected_size || (*mode & 0100) == 0)
        return bad_archive(i18n::tr("duplicate trtexec member, or invalid size or mode"));
      member = tar.substr(0, *size);
    }
    tar.remove_prefix(padded);
  }
  return bad_archive(i18n::tr("missing tar terminator"));
}

// --- Écriture de trtexec ---

std::expected<void, Refusal> write_member(const core::VendorFile& file, std::string_view member,
                                          const std::filesystem::path& partial, const std::stop_token& stop) {
  namespace fs = std::filesystem;
  std::error_code error;
  const auto discard = [&] {
    std::error_code ignored;
    fs::remove(partial, ignored);
  };
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, file.name);
  fs::remove(partial, error);
  if (error) return refuse(RefusalCode::FileUnwritable, core::to_utf8(partial));
  std::ofstream out(partial, std::ios::binary | std::ios::trunc);
  out.write(member.data(), static_cast<std::streamsize>(member.size()));
  out.close();
  if (!out) {
    discard();
    return refuse(RefusalCode::FileUnwritable, core::to_utf8(partial));
  }
  // Droits du fichier privé avant publication, jamais sur un fichier repris par lien dur.
  using enum fs::perms;
  fs::permissions(partial,
                  owner_read | owner_write | owner_exec | group_read | group_exec | others_read | others_exec,
                  fs::perm_options::replace, error);
  if (error || !vendor_file_usable(file, partial, error)) {
    discard();
    return refuse(RefusalCode::FileUnwritable, core::to_utf8(partial));
  }
  if (stop.stop_requested()) {
    discard();
    return refuse(RefusalCode::Cancelled, file.name);
  }
  return {};
}

}  // namespace

std::expected<void, Refusal> unpack_deb_trtexec(const core::VendorFile& file,
                                                const std::filesystem::path& archive,
                                                const std::filesystem::path& partial,
                                                const std::stop_token& stop) {
  if (!core::valid_deb_trtexec(file)) return refuse(RefusalCode::FieldOutOfRange, "deb-trtexec");
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, file.name);
  // L'empreinte porte sur les octets mêmes que le décodeur reçoit ; aucune seconde lecture du fichier.
  std::string bytes(static_cast<std::size_t>(file.packed_size), '\0');
  std::ifstream in(archive, std::ios::binary);
  in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!in || in.peek() != std::char_traits<char>::eof() || core::sha256_hex(bytes) != file.archive_sha256)
    return refuse(RefusalCode::HashMismatch, i18n::tr("trtexec (.deb): invalid archive size or SHA-256"));
  const auto compressed = data_xz(bytes);
  if (!compressed) return std::unexpected(compressed.error());
  const auto tar = inflate_xz(*compressed, stop);
  if (!tar) return std::unexpected(tar.error());
  const auto member = tar_member(*tar, file.size, stop);
  if (!member) return std::unexpected(member.error());
  if (core::sha256_hex(*member) != file.sha256)
    return refuse(RefusalCode::HashMismatch, i18n::tr("trtexec (.deb): invalid member SHA-256"));
  return write_member(file, *member, partial, stop);
}

}  // namespace kirari::app::play
