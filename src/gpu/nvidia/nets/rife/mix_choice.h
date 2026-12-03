// La justesse de la chaîne du RIFE natif (nets/rife/native.cpp, docs/moteurs.md), en C++ pur : testée sans
// CUDA (tests/unit/gpu/rife_mix_choice_test.cpp). Le mélange (TensorRT ou un réseau natif pour chaque
// morceau, l'encodeur puis chaque bloc) est fixé, sans chrono (ADR 0017 §10.4) ; sa chaîne se juge une fois
// contre TensorRT, groupe par groupe (l'image ; ou le flot et le masque).
#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace kirari::gpu::cuda::rife_mix {

// L'option de chaque morceau : 0 TensorRT, 1 + n le réseau natif n.
using Options = std::vector<int>;
// Une valeur par morceau et par option : [morceau][option].
using Grid = std::vector<std::vector<double>>;

// « encodeur » pour le morceau 0, « bloc k » pour le morceau 1 + k.
std::string piece_name(int piece);

// Les groupes de plans jugés à part, en plans de taille plane : l'image (3 plans), ou le flot (4 plans) et le
// masque (1 plan).
std::vector<std::pair<std::size_t, std::size_t>> groups_of(bool motion);
// Le pic de chaque groupe de want : max(1, |want| le plus grand du groupe) ; l'image va de 0 à 1, le flot en
// pixels peut dépasser 1.
std::vector<double> group_peak(const std::vector<float>& want, std::size_t plane, bool motion);
// L'erreur quadratique moyenne de got contre want, groupe par groupe ; infinie sur une valeur non finie
// d'un côté ou de l'autre (une référence fautive ne laisse rien passer).
std::vector<double> group_mse(const std::vector<float>& want, const std::vector<float>& got,
                              std::size_t plane, bool motion);
// Le PSNR d'un groupe : 200 dB sans erreur, moins l'infini sur une erreur non finie.
double db_of(double peak, double mse);
// Le PSNR du groupe le plus bas.
double worst_db(const std::vector<double>& peak, const std::vector<double>& mse);
// Le PSNR de chaque groupe de got contre want.
std::vector<double> group_db(const std::vector<float>& want, const std::vector<float>& got, std::size_t plane,
                             bool motion);
double worst_psnr(const std::vector<float>& want, const std::vector<float>& got, std::size_t plane,
                  bool motion);

// Le mélange de TensorRT seul (toutes les options à 0).
bool all_trt(const Options& options);

}  // namespace kirari::gpu::cuda::rife_mix
