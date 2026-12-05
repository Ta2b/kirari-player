// Profil des dispatchs d'un réseau : temps GPU et nombre de dispatchs par nom de shader.
//
// Option de débogage (--profile-dispatches du lecteur par BackendInit::profile_dispatches,
// BackendOptions::profile_dispatches) : le moteur écrit une estampille avant et après chaque dispatch de
// l'enregistrement, lit les résultats une fois l'exécution finie, et journalise à sa destruction un tableau
// par shader, puis un par nœud de l'IR dans l'ordre du programme (où le temps va, couche par couche).
// Désactivée, aucun pool n'est créé et l'enregistrement est celui de toujours. Chaque dispatch est encadré de
// deux estampilles de fin de pipeline, la barrière qui le précède comprise : un intervalle compte le noyau,
// sa barrière et son lancement, pas le noyau seul (ProfileReport::span_ms pour la durée d'ensemble).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// Une exécution mesurée : durée de chaque dispatch (ms, dans l'ordre du programme) et durée de la
// première estampille à la dernière.
struct ProfileRun {
  std::vector<double> dispatch_ms;
  double span_ms = 0.0;
};

struct ShaderTime {
  std::string shader;
  std::uint32_t dispatches = 0;
  double ms = 0.0;     // médiane, sur les exécutions, de la somme de ses dispatchs
  double share = 0.0;  // part de la somme des médianes par shader
};

struct ProfileReport {
  std::vector<ShaderTime> shaders;  // par temps décroissant
  double total_ms = 0.0;            // médiane de la somme des dispatchs
  double span_ms = 0.0;             // médiane de la durée entre la première et la dernière estampille
  std::size_t runs = 0;
};

// Le rapport des exécutions : médianes par shader. Vide sans exécution.
ProfileReport summarize_profile(std::span<const Dispatch> dispatches, std::span<const ProfileRun> runs);

// Le tableau pour le journal : une ligne par shader, puis le total.
std::string format_profile(const ProfileReport& report);

// Le temps d'un nœud de l'IR : ses dispatchs (shaders distincts, dans l'ordre), sa sortie et la médiane, sur
// les exécutions, de la somme de ses dispatchs.
struct NodeTime {
  std::uint32_t node = 0;
  std::string op;       // « Conv », « Concat »…
  std::string output;   // nom de la première sortie
  lower::Dims dims;     // sa forme
  std::string shaders;  // « net_conv_coopmat_f16 », plusieurs séparés par « + »
  std::uint32_t dispatches = 0;
  double ms = 0.0;
  double share = 0.0;  // part de la somme des médianes par nœud
};

// Par nœud, dans l'ordre du programme. Vide sans exécution.
std::vector<NodeTime> summarize_nodes(const lower::Graph& graph, std::span<const Dispatch> dispatches,
                                      std::span<const ProfileRun> runs);

// Le tableau pour le journal : une ligne par nœud (rang, opérateur, forme, shaders, ms, part).
std::string format_node_profile(std::span<const NodeTime> nodes);

// Ce que le programme lance, avant toute exécution : par shader, le nombre de dispatchs et les
// octets lus et écrits estimés par les formes (un tenseur lié compte en entier ; sortie du nœud :
// écrit, sinon lu ; un blob : lu).
struct ShaderCount {
  std::string shader;
  std::uint32_t dispatches = 0;
  std::uint64_t read_bytes = 0;
  std::uint64_t written_bytes = 0;
};

// Par nombre de dispatchs décroissant.
std::vector<ShaderCount> static_count(const lower::Graph& graph, const Program& program);

}  // namespace kirari::gpu::vk::net
