// Réglages de « kirari play » que le menu des paramètres change, gardés dans play.toml (dossier de
// données du lecteur) d'une lecture à l'autre ; une option donnée sur la ligne de commande les
// remplace pour cette lecture seulement.
//
// Chaque réglage a sa plage ; une valeur hors plage est refusée en la nommant, jamais corrigée.
// Un changement s'applique en direct (réglages du HDR, facteur RIFE, réduction, son,
// statistiques), demande de rouvrir la chaîne à la même position (modèle, hauteur de travail,
// RIFE sans moteur chargé) ou de relancer le lecteur (carte, moteurs) : le menu le dit avant d'appliquer.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/i18n/system_language.h"
#include "app/play/screen/final_scaler.h"
#include "app/play/system/update_choice.h"
#include "chain/plan/chain_settings.h"
#include "core/profile.h"
#include "core/settings.h"
#include "core/types.h"
#include "media/selection.h"
#include "render/grade_params.h"

namespace kirari::app::play {

// --- Choix et leurs noms ---

inline constexpr int kDownscaleCount = 7;
std::string_view name(Downscale filter);  // « area », la clé de play.toml
// Libellé lisible d'un modèle AnimeJaNai : « HD V3.1 Sharp1 Performance ».
std::string model_label(const std::string& file);
std::string_view label(Downscale filter);  // « Area », pour le menu
// Libellé lisible d'un modèle RIFE : « rife_v4.22_lite.onnx » devient « RIFE 4.22 lite ».
std::string rife_label(const std::string& file);

std::string_view name(MotionEngine engine);   // « rife », la clé de play.toml
std::string_view label(MotionEngine engine);  // « RIFE », pour le menu

// Les repères des listes (docs/ARCHITECTURE.md, 3) : une pastille à côté du choix, le détail en infobulle.
enum class Badge : std::uint8_t { Recommended, Fastest, Finest, Experimental };
std::string_view badge_text(
    Badge badge);  // « Recommandé », « Le plus rapide », « Le plus fin », « Expérimental »
std::optional<Badge> badge_of(Downscale filter);
// « 720p » ; la hauteur d'image en français courant, jamais « lignes ».
std::string resolution_text(int height);

std::string_view name(SpanOrder order);   // « auto », la clé de play.toml
std::string_view label(SpanOrder order);  // « Auto (après SPAN au-dessus de 1080p ou dès ×3) », pour le menu

inline constexpr int kHdrModeCount = 3;
std::string_view name(HdrMode mode);   // « auto », la clé de play.toml
std::string_view label(HdrMode mode);  // « Auto (suit le système) », pour le menu

// La couleur d'accent de l'interface (theme.h) : le cyan du logo par défaut, ou une autre teinte de même
// clarté. Ni vert (le recommandé), ni ambre (les avertissements), ni rouge (la marque, une erreur).
enum class AccentColor : std::uint8_t { Cyan, Blue, Violet, Sakura };
inline constexpr int kAccentColorCount = 4;
std::string_view name(AccentColor color);   // « cyan », la clé de play.toml
std::string_view label(AccentColor color);  // « Cyan », pour le menu

enum class OledBlack : std::uint8_t { Auto, On, Off };
inline constexpr int kOledBlackCount = 3;
std::string_view name(OledBlack mode);   // « auto », la clé de play.toml
std::string_view label(OledBlack mode);  // « Auto », pour le menu

// Statistiques à l'écran : toutes (Tab), ou mesure par mesure.
struct StatsSettings {
  bool all = false;
  bool fps = false;       // la cadence montrée seule, en haut à gauche (Vidéo > Général)
  bool chain = false;     // modèles, tailles, moteur
  bool frames = false;    // temps par image, σ, composition, images sautées
  bool rife = false;      // paires interpolées, dessins tenus, coupes
  bool tracks = false;    // pistes vidéo, audio, sous-titres
  bool output = false;    // sortie HDR10 ou SDR
  bool position = false;  // position à la milliseconde
  bool memory = false;    // mémoire vidéo
  // Débogage : chaque paire jugée tenue ou coupée teinte l'écran et va au journal (pair_marks.h). Le temps de
  // la session seulement : ni play.toml ni any() ne le connaissent.
  bool pairs = false;
  bool any() const { return all || fps || chain || frames || rife || tracks || output || position || memory; }
  friend bool operator==(const StatsSettings&, const StatsSettings&) = default;
};

// --- Défauts, rythme d'écriture et essais ---

// Les réglages par défaut du grade et du look : la configuration de référence, réglée à l'œil sur
// des épisodes.
inline render::GradeSettings default_grade_values() {
  render::GradeSettings g;
  g.highlights_rtx = 1.0;
  g.area_rtx = 0.10;
  g.shadows = 0.50;  // le maximum des noirs profonds dynamiques
  return g;
}

// Une LUT de la pile du look au-delà de la première : son nom (comme PlaySettings::look) et son intensité de
// 0 à 1.
struct LookLayer {
  std::string key;
  double mix = 1.0;
  friend bool operator==(const LookLayer&, const LookLayer&) = default;
};

// play.toml se réécrit au plus une fois par seconde pendant qu'on règle (accueil et lecture).
inline constexpr std::int64_t kSettingsSaveEveryUs = 1'000'000;
// Après une écriture refusée de play.toml : le nouvel essai, plus lent pour ne pas remplir le journal
// (B36-01).
inline constexpr std::int64_t kSettingsRetryUs = 10'000'000;

// --- PlaySettings ---

struct PlaySettings : ChainSettings {
  // Composition finale de libplacebo (toutes les routes) : filtre qui étire la chaîne vers la
  // fenêtre, et débandage des aplats et dégradés, sans effet sur l'export ; en direct.
  FinalScaler final_scaler = FinalScaler::Default;
  bool deband = false;
  // Netteté après SPAN (render/sharpen.h), de 0 à 100 % ; 0 : l'image n'est pas touchée. En direct,
  // [picture] sharpness de play.toml.
  int sharpness = 0;
  // Le grain AV1 des sources (docs/grain-av1.md), de 0 à 100 %. Il est toujours retiré au décodage, la
  // chaîne travaille sur l'image propre ; l'écran le remet à cette intensité (render/film_grain.h). 0 : aucun
  // grain ; 100 : celui de l'encodeur, le défaut. [picture] grain de play.toml, en direct.
  int grain = 100;
  // Mises à jour du lecteur (updater.h) : une notification, « notify » (Me prévenir, le défaut) ou
  // « never » ; la fréquence « launch », « daily », « weekly ».
  UpdateMode update_mode = UpdateMode::Notify;
  UpdateFrequency update_frequency = UpdateFrequency::Daily;
  // Langue de l'interface : « system » (le défaut, celle du système si l'interface l'a, l'anglais sinon :
  // interface_language), « en » ou « fr » ; prise en direct, à l'accueil comme en lecture
  // (app/play/i18n/i18n.h).
  std::string language = std::string(kSystemInterfaceLanguage);
  // Taille de l'interface en pour cent (kUiScalePercent, ui_scale.h) ; 0 : automatique, l'échelle du bureau,
  // plus grande sur un grand écran que Linux laisse à 100 %. Prise en direct.
  int ui_scale = 0;
  AccentColor accent = AccentColor::Cyan;  // en direct
  bool system_hdr = false;  // le HDR du système allumé le temps de la lecture (Windows seul : windows_hdr.h)
  bool reduce_motion = false;  // « Réduire les animations » : fondus et glissements instantanés (motion.h)
  // La carte graphique de la lecture (P3.16, portables à deux cartes) : son nom Vulkan ; vide, le choix de
  // libplacebo (la carte dédiée d'abord). Le changer relance le lecteur.
  std::string gpu;
  // « Vitesse avant précision » (Vidéo > Général) : le moteur Vulkan garde ses sommes en float16 quand la
  // perte ne se voit pas (au-dessus de 60 dB contre le calcul en float, gpu/vulkan/backend/tune/gate.h), au
  // lieu de la règle stricte des 0,5 dB qui rend SPAN deux fois plus lent sur une GeForce Ada. Décochée : la
  // règle stricte (gpu::kStrictPrecision). Le changer relance le lecteur ; les moteurs se reconstruisent.
  bool fast_precision = true;
  // « Vérifier les noyaux » à la première ouverture d'un modèle et d'une taille : sous CUDA, le verdict des
  // noyaux natifs (live/chain_verdict.h) ; sous Vulkan, chaque couche contre son noyau direct et la porte de
  // bout en bout (gpu::BackendInit::kernel_check). Décoché (Vidéo > Général > Avancé), comme
  // --no-kernel-check, les noyaux servent sans être jugés, et Vulkan ne garde que des sommes en float.
  bool kernel_check = true;
  // À la fin de la vidéo, lire la suivante du dossier (ordre naturel des noms) ; vaut au prochain
  // fichier. Sans effet depuis l'accueil, qui ramène à la liste.
  bool autoplay_next = true;    // l'épisode suivant du dossier à la fin, comme le README le promet (P3.84)
  bool seek_previews = false;   // vignettes au survol de la barre (seek_previews.h) : un décodeur de plus
  bool remaining_time = false;  // le temps de la barre en temps restant (« −22:08 ») : clic sur la durée
  // « Passer l'opening » / « Passer l'ending » pendant un générique ; sans chapitres, les génériques se
  // cherchent alors en comparant les épisodes (theme_finder.h). L'ancienne clé general.theme_search est
  // ignorée.
  bool skip_button = true;
  bool auto_skip = false;      // le générique passé seul, auto_skip_delay_s après son début
  int auto_skip_delay_s = 3;   // limits::kAutoSkipDelayS ; 0 : dès le début
  bool online_themes = false;  // ce qui manque demandé à AniSkip (aniskip.h) : le titre part sur le réseau
  bool animethemes = false;    // puis retrouvé avec l'audio d'AnimeThemes (animethemes.h)
  std::string screenshot_dir;  // le dossier des captures (UTF-8, absolu) ; vide : Images/Kirari
  bool discord = false;        // l'épisode regardé montré sur Discord (discord_presence.h), lot 9
  bool anilist_list = false;   // la liste AniList avancée à chaque épisode vu (list_tracker.h)
  bool mal_list = false;       // la liste MyAnimeList, de même
  int audio_delay_ms = 0;
  // Décalage des sous-titres (P3.72), de séance : z et x, ou le menu ; jamais écrit dans play.toml.
  int subtitle_delay_ms = 0;
  // L'appareil de sortie audio (vide : celui du système, suivi quand il change).
  std::string audio_device;
  bool audio_night = false;  // mode nuit : voix plus fortes, éclats plus bas (audio/shaper.h)
  // Le délai de chaque autre appareil, repris quand on y revient (P2.7) : un casque Bluetooth garde le sien,
  // que SDL ne mesure pas. Clé vide : la sortie du système. Celui de audio_device est audio_delay_ms.
  std::map<std::string, int> audio_device_delays_ms;
  // Synchro sur l'écran (SessionConfig::display_sync), en direct ; délai d'affichage de la vidéo
  // en ms, 0 : estimé (SessionConfig::video_latency_us).
  bool display_sync = true;
  int video_latency_ms = 0;
  float volume = 1.0F;
  float subtitle_scale = 1.0F;  // taille des sous-titres
  bool subtitle_box = false;    // sous-titres texte sur un bandeau plutôt que contournés (subs/srt.h)
  // Langues voulues à l'ouverture d'un fichier, de la plus voulue à la moins voulue (balises
  // ISO 639 : « jpn », « fre ») ; vide : les drapeaux du fichier. Une piste sans balise suit son
  // titre (« VOSTFR », « Japanese »). Valent au prochain fichier ; la barre change la piste en cours.
  // Audio et sous-titres voulus ensemble, du préréglage préféré au suivant : le premier dont l'audio
  // et les sous-titres existent dans le fichier est pris (media/selection.h). Audio vide : « selon le
  // fichier » ; sous-titres vides : aucun.
  std::vector<media::LanguagePreset> language_presets = default_language_presets();
  // Le choix simple qui a donné ces préférences (language_presets_for) : la langue de l'utilisateur et la
  // version ; Custom quand elles ont été réglées une à une dans Avancé.
  std::string own_language = std::string(system_language());
  LanguageVersion language_version = LanguageVersion::Original;
  // Grade HDR sur la sortie PQ (render/grade_params.h), sur les deux routes ; en direct.
  bool grade = true;
  render::GradeSettings grade_values = default_grade_values();
  // Le look de la méthode HDR anime (ADR 0012) : la LUT de base et « skin fix », fixes, et deux
  // curseurs de -100 à 100 sur les LUT de contraste et d'éclats ; 0 : la pile de référence (contraste ×7,
  // éclats ×1,5), le défaut. -100 : la LUT retirée ; 100 : son intensité doublée. Les clés look, look_mix,
  // looks et looks_mix d'un ancien play.toml sont ignorées.
  int look_contrast = 0;
  int look_highlight = 0;
  // Le blanc des surfaces en HDR, en % de celui que la pile porte (100 : vers 70 % du pic de l'écran, 690
  // nits sur 1 000), ou 0 : Auto, le défaut, un diaphragme au-dessus du blanc SDR que le système dit (2 × ce
  // blanc : 406 nits au blanc de référence de BT.2408, à l'écran sous KDE, le curseur de Windows ailleurs).
  // Les surfaces suivent ainsi le bureau, et restent un diaphragme sous les éclats sur un écran de 1 000
  // nits. À 100 %, les surfaces n'étaient qu'à 0,3 diaphragme des éclats, et les grands aplats clairs
  // passaient sous le limiteur de luminance moyenne des OLED. Le haut de la pile baisse d'autant, corne et
  // halo compris : ce sont des blancs de la pile, pas des émetteurs repérés. Clé surface_level de play.toml ;
  // l'ancienne clé surface_white (60 % par défaut, avant Auto) est ignorée.
  int surface_white = 0;
  // Limiteur de flashs (P3.51) : une suite de flashs rapides (UIT-R BT.1702) plafonne le grade HDR vers
  // 250 nits pendant une seconde. Coupé, les flashs gardent toute leur lumière.
  bool flash_guard = true;
  // Peau des visages (docs/hdr-anime.md) : la pré-analyse cherche les visages (cascade lbpcascade_animeface)
  // et le grade resserre sa plage de peau sur leurs teintes, pour rendre leur lumière aux lampes chaudes.
  // Éteinte par défaut, à juger à l'œil ; prise à la vidéo suivante (l'analyse des plans recommence).
  bool face_skin = false;
  // Vrai noir OLED (dernière passe du grade) : selon l'écran détecté (display_edid.h), forcé ou
  // coupé ; le pied finit `oled_black_steps` pas de code au-dessus du noir de la source.
  OledBlack oled_black = OledBlack::Auto;
  double oled_black_steps = 8.0;
  // Soins OLED, sur un écran détecté OLED (ou un vrai noir forcé) : en pause, la barre s'efface
  // après 20 s sans activité. Cadence fixe : l'image est représentée à chaque période de l'écran,
  // pour un VRR à fréquence constante (sans scintillement des scènes sombres), au prix d'une
  // composition par période.
  bool oled_care = true;
  bool steady_cadence = false;
  StatsSettings stats;
  friend bool operator==(const PlaySettings&, const PlaySettings&) = default;
};

// --- Plages et lectures dérivées ---

// Les réglages s, la part de la chaîne remplacée par chain (apply_preset, auto_config.h).
inline PlaySettings with_chain(PlaySettings s, const ChainSettings& chain) {
  static_cast<ChainSettings&>(s) = chain;
  return s;
}

// Le curseur « Blanc des surfaces », en % (PlaySettings::surface_white) ; 0 hors de cette plage : Auto.
inline constexpr core::Range<int> kSurfaceWhite{30, 100};
// Auto : les surfaces à ce multiple du blanc SDR du système.
inline constexpr double kSurfaceOverSystemWhite = 2.0;

// La longueur d'un chemin de dossier (captures) que le menu et play.toml acceptent (A22-09).
inline constexpr std::size_t kMaxFolderBytes = 4096;

namespace limits {
inline constexpr core::Range<int> kAudioDelayMs{-5000, 5000};
// Le curseur du délai audio va moins loin que la saisie au clavier (Ctrl+clic), qui va jusqu'à kAudioDelayMs.
inline constexpr core::Range<int> kAudioDelaySlider{-1000, 1000};
inline constexpr core::Range<int> kSubtitleDelaySlider{-5000, 5000};
inline constexpr core::Range<int> kVideoLatencyMs{0, 250};
inline constexpr core::Range<float> kVolume{0.0F, 1.5F};
inline constexpr core::Range<float> kSubtitleScale{0.5F, 2.0F};
inline constexpr std::size_t kLanguagePresets = 5;  // préréglages de langue
inline constexpr core::Range<int> kSubtitleDelayMs{-30'000, 30'000};
inline constexpr core::Range<int> kSharpness{0, 100};
inline constexpr core::Range<int> kGrain{0, 100};
inline constexpr core::Range<int> kAutoSkipDelayS{0, 10};
}  // namespace limits

// --- Validation, play.toml et options ---

// Refuse (FieldOutOfRange) le premier réglage hors plage, en le nommant.
std::expected<PlaySettings, Refusal> validate(const PlaySettings& settings);

// play.toml : une clé absente garde sa valeur par défaut, une clé inconnue est ignorée ; un type
// faux (FieldType) ou une valeur hors plage (FieldOutOfRange) est refusé, TOML invalide
// (ProfileUnreadable) aussi.
std::expected<PlaySettings, Refusal> parse_settings(std::string_view toml_text);
// Comme parse_settings, mais une valeur fautive n'invalide que sa clé : elle est écartée (le défaut la
// remplace), dite dans `dropped` (« section.clé : raison »), et le reste du fichier reste en vigueur. TOML
// invalide : refusé.
std::expected<PlaySettings, Refusal> parse_settings_lenient(std::string_view toml_text,
                                                            std::vector<std::string>* dropped = nullptr);
std::string format_settings(const PlaySettings& settings);
// Les réglages qui diffèrent du défaut, par section, une ligne « clé = valeur » chacun : ce que le rapport
// « Signaler un problème » joint (une option à l'essai allumée s'y voit). « (aucun) » si tout est au défaut.
std::string settings_changes_text(const PlaySettings& settings);
// Pose pour le rapport les faits « Préréglage » et « Réglages changés ».
void note_preset_facts(const PlaySettings& settings);

// Fichier absent : les réglages par défaut. Un fichier qui existe sans se lire (verrou passager réessayé,
// droits, dossier) est refusé (FileUnreadable), et ce processus ne le réécrit plus (B22-02). ignored reçoit
// les valeurs fautives écartées (« section.clé (raison) »), le défaut les remplace : l'appelant les dit
// (B22-05).
std::expected<PlaySettings, Refusal> load_settings(const std::filesystem::path& path,
                                                   std::vector<std::string>* ignored = nullptr);
// Comme load_settings, sans rien journaliser ni toucher à la base de fusion de save_settings : pour un fil
// qui relit un réglage sans reprendre les autres (B36-02, le fil des mises à jour). Une édition du fichier
// faite pendant que le lecteur tourne reste ainsi protégée.
std::expected<PlaySettings, Refusal> peek_settings(const std::filesystem::path& path);
// settings.toml (les moteurs choisis et installés) lu comme play.toml : un verrou passager (antivirus sous
// Windows) se réessaie avant de refuser, pour que l'assistant ne s'ouvre pas sur des défauts (C22-03).
std::expected<core::Settings, Refusal> load_engine_settings(const std::filesystem::path& path,
                                                            std::vector<std::string>* skipped = nullptr);
// Écrit à côté puis remplace (FileUnwritable si impossible) : jamais un fichier à moitié écrit. Un fichier
// existant qui ne se lit pas n'est pas écrasé (FileUnreadable) ; un TOML invalide est gardé en copie d'abord.
std::expected<void, Refusal> save_settings(const std::filesystem::path& path, const PlaySettings& settings);
// Le numéro d'un instantané, pris quand l'écriture est décidée (au post d'une écriture différée) : une
// écriture qui arrive après une plus récente du même fichier est sautée (C30-03).
std::uint64_t settings_ticket();
std::expected<void, Refusal> save_settings(const std::filesystem::path& path, const PlaySettings& settings,
                                           std::uint64_t ticket);

// L'avis des valeurs fautives que load_settings a écartées : les clés (« work_height, peak »), pour
// l'accueil. Vide s'il n'y en a pas (B22-05).
std::string ignored_values_note(const std::vector<std::string>& ignored);

// --- Coût d'un changement ---

// Ce qu'un changement de réglages demande : rien, en direct, rouvrir la vidéo au même endroit, ou relancer le
// lecteur sur la vidéo au même endroit (la carte, le dossier ou la précision des moteurs :
// posés au lancement). Le panneau le dit de la même manière pour tous, avant d'appliquer.
enum class ChangeCost : std::uint8_t { None, Live, Reopen, Restart };
struct Change {
  ChangeCost cost = ChangeCost::None;
  std::string
      reason;  // pour Reopen et Restart : ce qui sera reconstruit ou rechargé, affiché avant d'appliquer
};
struct OpenedChain;  // chain_shape.h
// rife_loaded : un moteur RIFE est chargé (passer de 0 à ×N se fait alors en direct).
// opened : la chaîne ouverte ; un facteur, Auto, Rapide ou plafond qui demandent un anneau plus profond ou un
// autre ordre du warp la rouvrent (A08-03). nullptr : aucune chaîne ouverte, rien à comparer.
Change change_between(const PlaySettings& running, const PlaySettings& wanted, bool rife_loaded,
                      const OpenedChain* opened = nullptr);
// Sans vidéo ouverte (l'accueil) : rien à recharger, tout wanted passe, sauf ce que seul un nouveau lancement
// prend (la carte graphique, la précision des moteurs Vulkan : restart_reasons).
PlaySettings idle_part(const PlaySettings& running, const PlaySettings& wanted);
// La part de wanted qui s'applique en direct : running, avec les réglages directs de wanted. Avec opened, le
// facteur, Auto, Rapide et le plafond de wanted ne passent que si la chaîne ouverte leur convient.
PlaySettings live_part(const PlaySettings& running, const PlaySettings& wanted, bool rife_loaded,
                       const OpenedChain* opened = nullptr);
// Le brouillon du panneau quand running a changé ailleurs (seen : running vu avant) : il prend les réglages
// directs de running, sans perdre un choix qui attend « Appliquer » (×8 choisi sans RIFE chargé, un moteur du
// mouvement changé sans interpolation) : un tel réglage ne suit running que si running l'a lui-même changé.
PlaySettings follow_running(const PlaySettings& draft, const PlaySettings& seen, const PlaySettings& running,
                            bool rife_loaded);

// Le délai que la sortie du système reprend quand l'appareil choisi disparaît (A16-02) : celui mémorisé pour
// elle, 0 sans mémoire. Rien quand on suit déjà le système : son délai est celui de la séance.
std::optional<std::int64_t> audio_fallback_delay_us(const PlaySettings& settings);

}  // namespace kirari::app::play
