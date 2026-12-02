// Les réglages de la chaîne (ADR 0017, src/chain) : ce que play.toml et la ligne de commande demandent à
// l'agrandissement, à TemporalFix, à l'interpolation et à la sortie HDR, sans rien de l'interface. Le plan
// (chain/plan) ne lit que ceci ; PlaySettings (app/play/settings/settings.h) en hérite et y ajoute le son,
// les langues, le grade, l'interface et les mises à jour. Les noms et libellés de ces choix restent dans
// settings.h, à côté de play.toml et du menu.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "chain/plan/factor.h"
#include "chain/plan/precision.h"
#include "chain/plan/work_size.h"
#include "chain/run/temporal_fix.h"
#include "core/profile.h"

namespace kirari::app::play {

// --- Choix ---

// Filtre de la réduction avant SPAN (fusionnée à l'ingestion, en codes de la source) : celui des
// profils (core/profile.h), mêmes noms dans play.toml et user.toml.
using Downscale = core::DownscaleFilter;

// Ce qui fait les images intermédiaires : RIFE (réseau, 4.25 ou 4.22 lite, avec ou sans garder les poses),
// DistilDRBA (kernels/spec/distil_drba.h : un RIFE à trois images entraîné à imiter DRBA, les poses gardées
// par le réseau lui-même, une image de retard) ou GMFSS Fortuna Union seul (upscale_gmfss.cpp, TensorRT
// seulement ; RIFE le remplace ailleurs ou sans ses graphes, pour toute la séance). Les noms de l'ancien
// GMFSS (0.10.0) : « gmfss » se lit en RIFE, « gmfss_union » en GMFSS seul. La valeur numérique n'est
// écrite nulle part : play.toml porte le nom.
enum class MotionEngine : std::uint8_t { Rife, DistilDrba, Apple, Gmfss };
inline constexpr int kMotionEngineCount = 4;
// Apple n'est conservé que pour relire les anciens play.toml (interp_retired.h).
constexpr bool offered(MotionEngine engine) {
  return engine != MotionEngine::Apple;
}

// Les modèles d'interpolation que montre le menu (docs/interpolation.md), par leur nom : DistilDRBA v2
// lite, RIFE 4.22 lite, RIFE 4.25 et GMFSS Fortuna Union seul.
enum class InterpLevel : std::uint8_t { DistilDrba, Rife422Lite, Rife425, GmfssUnion };
inline constexpr std::string_view kRife422LiteFile = "rife_v4.22_lite.onnx";
inline constexpr std::string_view kRife425File = "rife_v4.25.onnx";
struct InterpChoice {
  InterpLevel level;
  MotionEngine engine;
  std::string_view rife_model;  // vide hors RIFE
};
inline constexpr std::array<InterpChoice, 4> kInterpLevels{{
    {.level = InterpLevel::DistilDrba, .engine = MotionEngine::DistilDrba, .rife_model = {}},
    {.level = InterpLevel::Rife422Lite, .engine = MotionEngine::Rife, .rife_model = kRife422LiteFile},
    {.level = InterpLevel::Rife425, .engine = MotionEngine::Rife, .rife_model = kRife425File},
    {.level = InterpLevel::GmfssUnion, .engine = MotionEngine::Gmfss, .rife_model = {}},
}};
// Le choix d'un moteur et du modèle RIFE qu'il charge (le nom vide de play.toml déjà résolu) ; nullopt pour
// un autre modèle RIFE seul, ou un moteur débranché.
std::optional<InterpLevel> interp_level(MotionEngine engine, std::string_view rife_model);

// Le warp de l'interpolation par rapport à SPAN (variante mouvement de RIFE ou de DistilDRBA, avec SPAN).
// Avant : SPAN agrandit chaque sortie, intermédiaires compris (×3 : trois passes par image source),
// et nettoie les défauts du warp. Après : SPAN agrandit chaque image source une fois, le warp
// déforme les images agrandies à la taille de sortie. Auto : après dès que la sortie dépasse
// kWarpAfterSpanAbove lignes, où SPAN coûte le plus (1080p → 4K : 14,7 ms par passe en FP16 sur une
// RTX 4070 Ti, docs/span-fp8-cutlass.md, contre 0,4 ms pour le warp), ou dès que le facteur atteint ×3 (D5 :
// deux images créées par paire, deux passes de SPAN de plus contre deux warps) : choisi à la main, ou en Auto
// le plus haut que l'écran lui laisse (order_factor, chain_shape.h). Qualité des deux ordres mesurée au banc
// (tools/bench/qualite/ordre.py, docs/banc-qualite.md, C09-02) : aussi proches de la vraie image l'un que
// l'autre (0,1 dB), l'image créée après SPAN 0,5 à 1,3 % moins nette et moins « SPAN » (2 à 3 dB d'écart de
// plus à SPAN de la vraie image) ; gain : une passe de SPAN par source au lieu d'une par image montrée.
enum class SpanOrder : std::uint8_t { Auto, Before, After };
inline constexpr int kSpanOrderCount = 3;
inline constexpr int kWarpAfterSpanAbove = 1080;

inline constexpr int kWarpAfterSpanFactor = 3;
// Le warp passe-t-il après SPAN pour une sortie de output_height lignes, au plus haut facteur de la chaîne
// (max_factor, arrondi au-dessous, order_factor ; 0 : inconnu) ?
constexpr bool warp_after_span(SpanOrder order, int output_height, int max_factor = 0) {
  return order == SpanOrder::After || (order == SpanOrder::Auto && (output_height > kWarpAfterSpanAbove ||
                                                                    max_factor >= kWarpAfterSpanFactor));
}

// La sortie HDR (Vidéo > Général) : Auto suit le système (HDR10 dès que l'écran en reçoit assez,
// chain/plan/hdr_output.h : system_hdr), Activé la prend dès que le système est en HDR, même sous le seuil de
// luminosité, Désactivé garde le SDR gradé, comme --sdr. Section [hdr] output de play.toml.
enum class HdrMode : std::uint8_t { Auto, On, Off };

// Le préréglage de la chaîne (auto_config.h) : Auto prend la tranche de la machine, Personnalisé laisse les
// réglages faits à la main. Priorité : ce que l'automatique préfère quand la machine ne tient pas tout.
enum class Preset : std::uint8_t { Auto, Economy, Fast, Normal, Quality, Ultra, Custom };
inline constexpr int kPresetCount = 7;
enum class Priority : std::uint8_t { Fluidity, Balance, Image };
inline constexpr int kPriorityCount = 3;

// Les bornes de auto_cap (i/s) : de quoi couper à 24 i/s ou laisser 480 i/s ; 0 prend l'écran.
inline constexpr int kAutoCapMin = 24;
inline constexpr int kAutoCapMax = 480;

// Les essais de la section [experimental] ; une option de la ligne de commande en allume un pour une
// lecture seulement (settings_options.cpp).
struct ExperimentalSettings {
  bool sharp1_winograd = true;
  bool rife_cuda_direct = false;
  bool drba_native_tail = true;
  bool gmfss_folded_tail = true;
  bool gmflow_fast = false;
  bool gmfss_direct_splats = false;
  bool packed_warp = false;
  // Instant des poses au flot (gpu::kTrialPoseField) : le défaut ; false (play.toml, --no-pose-field) le
  // coupe.
  bool pose_field = true;
  bool effect_glow = true;
  bool operator==(const ExperimentalSettings&) const = default;
};

namespace limits {
// Le bas de la plage est le seuil du HDR (kMinHdrPeakNits, chain/plan/hdr_output.h, P3.66 ; tenu par un
// static_assert de hdr_output.cpp) : un pic réglable fait toujours une sortie HDR. Le haut suit les
// téléviseurs HDR de 3000 à 4000 nits (B37-09) ; le grade accepte jusqu'à 10 000
// (render::grade_limits::kPeakNits).
inline constexpr core::Range<int> kTrueHdrPeak{350, 4000};  // ou 0 : automatique
}  // namespace limits

// --- ChainSettings ---

struct ChainSettings {
  ExperimentalSettings experimental;
  // Auto-configuration : Auto par défaut, y compris au premier double-clic sur une vidéo (l'assistant ne
  // s'ouvre pas) et après « Tout réinitialiser ». Un play.toml d'avant la section [auto] se lit en
  // Personnalisé : ses réglages ne bougent pas. Hors Personnalisé, la chaîne est refaite à chaque vidéo.
  Preset preset = Preset::Auto;
  Priority priority = Priority::Balance;
  bool upscale = true;
  // « Restaurer les traits » (P3.19) : une source plus haute que work_height est réduite puis réagrandie par
  // SPAN, qui corrige le flou des traits pour quatre fois moins de calcul. Coupé : une telle source garde
  // tout son détail et SPAN ne la touche pas.
  bool restore_lines = true;
  std::string model;  // fichier ONNX de SPAN (nom seul) ; vide : celui du lecteur actuel
  // La stabilisation temporelle avant SPAN (temporal_fix.h) ; éteinte par défaut. L'Auto n'y touche pas.
  // Recharge la chaîne.
  TemporalFix temporal_fix = TemporalFix::Off;
  bool temporal_fix_full = false;  // à pleine taille de travail ; sinon à demi-taille, le détail gardé
  int work_height = 720;
  Downscale downscale = Downscale::Hermite;
  int rife_factor = kDefaultRifeFactor;  // 0 : aucune interpolation
  int rife_factor_den = 1;               // 2 : ×rife_factor / 2 (×1,5 : 3 et 2)
  // Mode auto : chaque image est calculée pour l'instant où elle sera vue (core/free_grid.h), au rythme que
  // le GPU tient ; en direct. rife_factor ne plafonne rien : le facteur suit la cadence de l'écran
  // (top_factor, chain_shape.cpp) et seul auto_cap le borne (A22-10). L'Auto est le défaut ; un
  // multiplicateur fixe (ligne de commande, export) le coupe.
  bool rife_auto = true;
  // Plafond de la cadence de sortie du mode auto, en i/s (60, 120…) ; 0 : celle de l'écran, le maximum.
  int auto_cap = 0;
  // « Couper l'interpolation si la carte ne suit pas » (motion_cut.h) : en Rapide, RIFE qui ne produit plus
  // une image interpolée par paire de la source pendant une dizaine de secondes est coupé pour la vidéo en
  // cours, et la carte rendue à SPAN. Décoché : RIFE continue quoi qu'il arrive. En direct.
  bool auto_off = true;
  MotionEngine motion_engine = MotionEngine::Rife;
  std::string rife_model;  // fichier ONNX de RIFE (nom seul) ; vide : le défaut de la carte
  // Garder les poses (DRBA, kernels/spec/poses.h) : un personnage animé en deux garde son rythme
  // pendant que le fond s'interpole ; en direct.
  bool keep_poses = true;
  // Cadence du mode Instantané sur écran à fréquence fixe (core/free_grid.h, FreeInputs::steady) : Stable, un
  // nombre entier de périodes entre deux images quand la carte ne tient pas chaque rafraîchissement ; faux :
  // Maximale, le plus haut débit, au prix d'une cadence irrégulière. En direct ; sans effet en VRR.
  bool steady_pacing = true;
  // « Lisser les dessins tenus » (upscale_smooth.cpp) : un dessin tenu de deux à six images, suivi d'un
  // dessin nouveau, se fond en un seul mouvement au lieu de rester figé puis de sauter ; une tenue plus
  // longue garde la copie, une coupe reste une coupe. RIFE seulement ; prend le pas sur keep_poses
  // (poses_kept), dont il est l'inverse. Éteint par défaut ; recharge la chaîne (l'étage lit cinq
  // images en avance).
  bool smooth_drawings = false;
  // Échelle par paire (upscale_half.cpp) : une paire qui bouge fort, où RIFE passe à chaque instant, l'estime
  // sur une image deux fois plus petite que celle de RIFE, par un second moteur ; les autres paires ne
  // changent pas. Moins cher seulement, jamais plus grand. RIFE mouvement seulement. Essai, éteint par défaut
  // : la mesure image par image ne voit pas de perte, mais elle se voit en lecture (docs/interpolation.md) ;
  // recharge la chaîne (le second moteur se construit la première fois pour cette taille).
  bool pair_scale = false;
  // Moins de passes RIFE sur les paires qui bougent fort (rife_plan.h, middle_reaches) : les instants proches
  // du milieu s'en déduisent comme sur une paire calme, RIFE ne repasse qu'aux instants que le milieu
  // prolongé ne sert plus. Avec les poses (le défaut) ; en direct. Essai, éteint par défaut : à juger à l'œil
  // (docs/interpolation.md, Instants déduits sur les paires fortes).
  bool strong_middle = false;
  // RIFE mouvement estimé en 720p : au-delà de 720 lignes de travail, le flot s'estime sur une copie réduite
  // à kRifeMotionHeight, plus rapide. Éteint par défaut : le flot s'estime à la taille de travail, car sur un
  // panoramique de moins d'un pixel par image la copie 720p fait coller le milieu de 4.25 lite à la source et
  // le panoramique ondule (docs/interpolation.md). Recharge la chaîne.
  bool motion_720p = false;
  // La paire de GMFSS au demi-flot (gmfss_model.h, kGmfssHalfPairFile) : GMFlow sur les images réduites de
  // moitié, environ trois fois moins cher, un peu moins juste sur les petits mouvements.
  // Recharge la chaîne (la paire a son propre moteur). Sans ce graphe, la paire au flot entier. Pris par
  // défaut : c'est lui qui fait tenir la cadence, pour une perte mineure.
  bool gmfss_half_flow = true;
  // RIFE fusionné (kernels/spec/rife_fused.h) : le réseau coupé en six petits moteurs TensorRT reliés par des
  // noyaux CUDA, à la place du moteur RIFE entier (2,2 ms au lieu de 6,5 ms par passe à 768×1280 sur une RTX
  // 4070 Ti) ; seulement sous TensorRT et pour un RIFE dont la structure est reconnue (4.25, 4.22 lite), le
  // RIFE entier reprenant sinon, ou si un des six moteurs échoue. Recharge la chaîne.
  bool rife_fused = true;
  // Le warp final de l'interpolation en Catmull-Rom (kernels::RifeWarp : 4 × 4 points, a = −0,5) au lieu du
  // bilinéaire du réseau : des traits fins plus nets dans les images intermédiaires, pour un peu plus de
  // lectures. RIFE seulement (la fin de RIFE fusionné, et le warp de la variante mouvement). Allumé par
  // défaut ; recharge la chaîne.
  bool cubic_warp = true;
  // Mouvement d'ensemble (kernels/spec/warp_pan.h) : au warp de la variante mouvement de RIFE, la translation
  // de la paire, mesurée au centième de pixel, remplace le flot là où il est petit et proche d'elle, et le
  // mélange glisse vers un fondu sous un demi-pixel : moins d'ondulation et de saccade sur les panoramiques
  // lents (docs/interpolation.md, « Mouvement d'ensemble »). RIFE seulement, hors garder les poses. Éteint
  // par défaut ; recharge la chaîne.
  bool pan_lock = false;
  // DistilDRBA fusionné (kernels/spec/drba_fused.h) : le réseau coupé en quatre petits moteurs TensorRT
  // reliés par des noyaux CUDA, à la place du moteur DistilDRBA entier (0,92 ms au lieu de 2,10 ms par passe
  // à 1088×1920 sur une RTX 4070 Ti) ; seulement sous TensorRT, au cran Équilibre et pour un DistilDRBA v2
  // lite dont la structure est reconnue, le moteur entier reprenant sinon, ou si un des quatre moteurs
  // échoue. Recharge la chaîne.
  bool drba_fused = true;
  // Les crans de précision (precision.h). SPAN : Performance prend la variante FP8 du modèle, Qualité sa
  // variante FP32 (span_int8.h), Équilibre le FP16 tel que livré. Recharge la chaîne.
  PrecisionTier span_precision = PrecisionTier::Balanced;
  // RIFE et DistilDRBA : Performance charge le graphe « _fp8 » à côté du modèle (rife_v4.25_fp8.onnx),
  // Qualité le « _fp32 ». Recharge la chaîne.
  PrecisionTier motion_precision = PrecisionTier::Balanced;
  // Le warp avant ou après SPAN (SpanOrder) ; Auto par défaut. Recharge la chaîne.
  SpanOrder span_order = SpanOrder::Auto;
  // Smooth Motion du pilote NVIDIA (RTX 40 et 50, pilote ≥ 580) : sa couche Vulkan double les
  // images présentées, au-dessus de RIFE (×3 puis ×2 : 72 → 144 images par seconde). Posé au
  // lancement, avant l'instance Vulkan : le changer relance le lecteur (change_between : Restart).
  bool smooth_motion = false;
  // Le pic visé par le grade HDR, en nits (section hdr de play.toml) ; 0 : la crête que l'écran annonce.
  int true_hdr_peak = 0;
  // La sortie HDR voulue (HdrMode) ; hdr_native en découle à chaque ouverture et suit le système en Auto et
  // Activé. En direct.
  HdrMode hdr_mode = HdrMode::Auto;
  // La sortie en cours : HDR (le SDR passe en PQ par libplacebo, puis le grade anime guidé) ou SDR gradée.
  // Pas un réglage : décidée à chaque ouverture selon hdr_mode et le système (chain/plan/hdr_output.h,
  // hdr_wanted), suivie si le HDR est allumé ou coupé pendant la lecture, jamais écrite dans play.toml.
  bool hdr_native = false;
  friend bool operator==(const ChainSettings&, const ChainSettings&) = default;
};

// --- Lectures dérivées ---

// Le choix reste enregistré quand un autre moteur est sélectionné.
inline bool smooth_drawings_requested(const ChainSettings& s) {
  return s.motion_engine == MotionEngine::Rife && s.smooth_drawings;
}

inline bool poses_kept(const ChainSettings& s) {
  return s.keep_poses && !smooth_drawings_requested(s);
}

// Le facteur d'interpolation des réglages.
inline Factor factor_of(const ChainSettings& s) {
  return {.num = s.rife_factor, .den = s.rife_factor_den};
}

inline bool smooth_motion_rife(const ChainSettings& s) {
  const Factor factor = factor_of(s);
  return s.motion_engine == MotionEngine::Rife && factor.num >= 2 * factor.den;
}

// SPAN tourne-t-il, et à quelle taille la chaîne travaille-t-elle, pour une source de cette taille ? Les
// deux seules lectures de work_height pour la chaîne (A08-15) : chain_setup, l'anneau, l'étage et l'export.
inline bool span_runs(const ChainSettings& s, int source_height) {
  return span_runs(s.upscale, s.restore_lines, source_height, s.work_height);
}
inline WorkSize chain_work_size(const ChainSettings& s, int width, int height) {
  return chain_work_size(s.upscale, s.restore_lines, width, height, s.work_height);
}
// Hauteur où RIFE estime le mouvement quand la chaîne travaille plus haut (sortie 4K) : chain_setup et la
// note du panneau lisent la même (C23-04).
inline constexpr int kRifeMotionHeight = 720;
inline bool rife_motion_reduced(const WorkSize& work, bool at_720p) {
  return at_720p && work.height > kRifeMotionHeight;
}

}  // namespace kirari::app::play
