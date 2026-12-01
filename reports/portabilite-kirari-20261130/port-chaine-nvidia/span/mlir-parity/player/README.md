# Stem MLIR dans le lecteur Vulkan privé

Le remplacement cible la convolution `/conv_1/conv_1.1/eval_conv/Conv` de SPAN AnimeJaNai Balanced à 1080p. Le vrai artefact RC11 retune4x8 confirme une entrée logique de 12 canaux au pas physique 16, puis une sortie de 64 canaux dans la tranche de tête de la concaténation de 256 canaux. L’indexation reprend les deux pas Nhwc16 directement et écrit seulement les canaux 0 à 63. L’accumulation et le biais sont en FP32, avec conversion FP16 et saturation comme dans l’épilogue stock. Pas de nouvelle copie ou de réorganisation entre les dispatchs.

L’injection intervient dans `NetEngine::create` après l’abaissement. Elle authentifie les constantes FP16 au bit près, vérifie les formes, le type, les vues mémoire, le pas du parent et la variante stock à accumulation FP32. Sur un écart de contrat du stem ciblé, elle rend un refus. Le vrai recorder reçoit le dispatch remplacé et les deux blobs d’origine. L’injection est limitée à ce réseau et à cette résolution. Le prévol rejoue six alignements admissibles du plan stock. Tous conservent les alias, les autres dispatchs et les blobs existants. Un mauvais pas de sortie est rejeté.

Le module B2 motion est relinké avec la commande, l’objet d’entrée et les archives du témoin authentique. Seul `net_engine.cpp` est recompilé. Les cinq SPIR-V de RIFE B2 sont retrouvés à l’identique dans le plugin candidat. Les deux modules gardent l’ABI 66 et la même empreinte d’interface. L’expérience est opt-in par choix du module dans un stage privé. Le plan SPAN et les options du produit restent ceux du témoin. [Injection](stem_inject.h) · [Prévol de programme](preflight.cpp) · [Compilation ciblée](prepare_injection.py)

## Paire de lecture ×4/HDR

Le prévol CPU a préparé les deux stages en reprenant `run_reader_fixed_x4.py`. Ils utilisent le même exécutable, RIFE 4.25 B2 mouvement ×4, le SPAN ×2 Balanced, le grade HDR10 et Show FPS sur 220–226 s. La grille de référence contient 1 149 positions. Chaque bras dispose de huit fichiers de cache moteur identiques et de onze modèles dérivés authentifiés, clonés en reflink. Les répertoires de poids source et de LUT sont liés au stage existant. Les seuls octets exécutables différents sont ceux du module Vulkan. Le chemin préparé est `build/chantier-nvidia/upgrade-11.5-20261130/span-vertical-port/mlir-parity/player/reader-fixed-x4-pair-v1/`.

La lecture contrôle le marqueur du stem, la voie B2, la sortie 3840 × 2160 HDR10, le profil Show FPS, les replis et les reconstructions, les SHA des binaires et les caches avant et après. Les quarts ×4 sont vérifiés dans la grille des PTS et dans les présentations Wayland confirmées. Chaque bras conserve ses journaux, ses mesures et sa raison d’échec éventuelle. La paire peut donc montrer une baisse de couverture sans la confondre avec une absence d’injection ou une reconstruction du cache. [Harnais](run_pair.py)

Depuis la racine du dépôt, la première commande construit le module si le dossier `injection-motion-v1` est absent. La seconde prépare une nouvelle paire.

```bash
set -eu
d=reports/portabilite-kirari-20261130/port-chaine-nvidia/span/mlir-parity/player
s=build/chantier-nvidia/upgrade-11.5-20261130/span-vertical-port/mlir-parity/player
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/prepare_injection.py" --motion \
  --out "$s/injection-motion-v1"
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/run_pair.py" prepare \
  --work "$s/reader-fixed-x4-pair-v2"
```

Le coordinateur exécute la paire déjà préparée sous les verrous GPU habituels.

```bash
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/run_pair.py" run
```
## Qualification sur la RTX

Le premier prévol a isolé un processus Vesktop sans utilisation GPU observée. Le contrôle a ensuite authentifié son exécutable et son rôle de processus graphique. Le second prévol a vérifié les compteurs d'inactivité avant chaque bras. Les deux lectures du passage demandé ont confirmé RIFE 4.25 ×4, SPAN 1080p vers 4K, grade HDR10 et « Afficher les FPS ». Le témoin relève zéro remplacement. Le candidat journalise exactement un stem MLIR, conserve les mêmes empreintes de cache et ne déclenche aucun repli SPAN. [Résultat des deux lectures](../../../../../../build/chantier-nvidia/upgrade-11.5-20261130/span-vertical-port/mlir-parity/player/reader-fixed-x4-pair-v2/summary.json).

| Vulkan | Médiane SPAN | Médiane RIFE | Présentations par seconde | Dernier PTS confirmé |
|---|---:|---:|---:|---:|
| Témoin | 31,756 ms | 28,616 ms | 26,73 | 225,976 s |
| Stem MLIR | 39,584 ms | 26,978 ms | 24,80 | 225,892 s |

Les deux bras commencent au même PTS. La différence de 84 ms sur le dernier PTS dépasse la fenêtre appariée de 42 ms. Sur la fenêtre fixe [220 s, 226 s[, les présentations confirmées couvrent **157/576** instants avec le témoin et **146/576** avec le stem MLIR. Le dénominateur commun inclut les pertes aux extrémités. Cette paire valide le raccordement et fournit une mesure diagnostique de couverture. Elle ne qualifie pas la fidélité visuelle et ne justifie pas une décision de cadence à elle seule. Le shader scalaire reste dans le module privé.
