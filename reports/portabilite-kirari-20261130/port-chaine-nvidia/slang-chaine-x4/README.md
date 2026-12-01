# SPAN et RIFE ×4 en Slang dans le lecteur privé

Le module porte les deux réseaux qui travaillent dans la lecture 1080p vers 4K. Il part du lecteur RC11 avec SPAN Balanced ×2, RIFE 4.25 B2 mouvement ×4, le grade HDR10 et l’affichage des FPS. Les sept artefacts authentifiés suffisent à la voie fixe du témoin sur 220–226 s. Le module réutilise leur ordonnancement, leurs poids, leurs alias d’arène, leurs liaisons et le transport Vulkan du lecteur.

| Étape | Dispatchs de calcul réseau | Dont matrices coopératives Slang |
|---|---:|---:|
| SPAN Balanced | 36 | 35 |
| RIFE encodeur | 4 | 0 |
| RIFE B0 | 31 | 0 |
| RIFE B1 | 23 | 0 |
| RIFE B2 | 19 | 0 |
| RIFE B3 | 19 | 13 |
| RIFE B4 | 19 | 13 |
| Total | 151 | 61 |

Les 61 dispatchs matriciels partagent 23 modules Slang spécialisés. Ils utilisent les tuiles KHR 16×16×16 à opérandes FP16 et accumulateur FP32. Le port conserve la tuile, la grille, le pack de poids, l’ordre des produits, le double tampon, les portes et la précision de la voie RC11. Il charge le halo par éléments FP16 et passe par l’épilogue partagé pour les tuiles à biais préchargé. Ces deux choix diffèrent de l’implémentation GLSL et peuvent modifier le coût GPU. [Port matriciel](matrix.slang)

Les sept autres modules du graphe, les cinq modules de colle RIFE B2 et le warp physique RGBA16 écrivant dans l’anneau sont générés par le frontend GLSL et le backend SPIR-V direct de Slang 2026.18.2. La compilation explicite le placement `std430` des push constants. La normalisation SPIR-V conserve le groupe de travail spécialisé sous la forme Vulkan 1.2 et l’image de couleur RGBA16 du warp. Le prévol compare les types et pas des ressources, les offsets des push constants, les identifiants de spécialisation et les tailles de groupe. Décodage, ordonnanceur, grade et présentation suivent le chemin commun du lecteur. [Construction privée](prepare.py)

Au chargement, seules les sept empreintes de cache attendues sont acceptées. Chaque dispatch doit trouver son module Slang avant l’initialisation du graphe, et le module refuse une route inconnue. Le prévol CPU vérifie cette fermeture à partir des vrais fichiers du lecteur et compare tous les champs de chaque dispatch après le remappage. L’ABI du module et l’objet d’entrée du témoin B2 sont authentifiés. Une ligne `SPAN et RIFE Slang ×4 : programme intégral actif` apparaît après préparation réussie de chaque graphe et doit être concordante avec les sept noms attendus dans `arm.json`. [Raccordement](route.h) · [Contrôle CPU](preflight.cpp)

```bash
d=reports/portabilite-kirari-20261130/port-chaine-nvidia/slang-chaine-x4
s=build/chantier-nvidia/upgrade-11.5-20261130/slang-chaine-x4
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/prepare.py" --out "$s/build-nouveau"
```

Le paquet historique Slang Winograd de SPAN est distinct et reste sous sa garde de fidélité actuelle.

## Lecture sur la RTX 4070 Ti

L’ABBA de 220 à 226 s a comparé Vulkan optimisé et le module Slang `a6c9b897…ce2e` sur le même lecteur. Les quatre passages ont validé la fenêtre appariée, les quarts ×4, le HDR10 et les caches. Les deux passages Slang ont chacun chargé les sept programmes attendus. La couverture comptabilise les PTS confirmés par Wayland sur les 576 positions de la fenêtre fixe. [Résumé et mesures brutes](../../../../build/chantier-nvidia/upgrade-11.5-20261130/slang-chaine-x4/reader-abba-v1/summary.json) · [Reçu du module](../../../../build/chantier-nvidia/upgrade-11.5-20261130/slang-chaine-x4/build-v5/arm.json)

| Passage | SPAN médiane GPU | RIFE médiane GPU | Images visibles/s | PTS confirmés |
|---|---:|---:|---:|---:|
| Vulkan optimisé A1 | 28,399 ms | 25,864 ms | 30,35 | 178/576 |
| Slang B1 | 51,035 ms | 29,613 ms | 15,90 | 94/576 |
| Slang B2 | 51,154 ms | 29,632 ms | 16,21 | 95/576 |
| Vulkan optimisé A2 | 28,423 ms | 25,655 ms | 30,38 | 179/576 |

Sur cette voie et cet extrait, Slang présente 47 % d’images en moins dans la fenêtre. La hausse de latence GPU accompagne surtout SPAN. La mesure porte sur cette implémentation Slang, dont les chargements et l’épilogue diffèrent, et ne distingue pas leur coût de celui du code généré.

## Contrôles numériques

- **SPAN**. L’image 4K issue du vrai plan est identique bit à bit au Vulkan 4×8 qualifié face à ONNX Runtime FP32, sur les 24 883 200 canaux FP16 lus deux fois. 33 assertions GPU réussies. [Comparaison SPAN](../../../../build/chantier-nvidia/upgrade-11.5-20261130/slang-chaine-x4/span-quality-v2/comparison.json)
- **RIFE**. La paire réelle Nia a passé les 122 assertions du banc B2. Le flot présente une erreur RMS de 0,0000572 pixel et le masque de 0,0005224 face à la capture Vulkan optimisée. Après le warp physique ×2, 24 701 670 des 24 883 200 codes RGB FP16 sont identiques, avec un écart maximal de 0,0004883 et un RMS de 0,0000102. Le ring RGBA16 présente au plus 32 codes d’écart, RMS 0,5602. Les six artefacts RIFE et le fichier de réglage gardent leurs SHA. Le seul fichier créé est le cache de pipelines Vulkan du pilote, authentifié par son en-tête et sa somme. La comparaison RIFE couvre cette paire, avec la sortie Vulkan optimisée qualifiée comme référence. [Comparaison RIFE](../../../../build/chantier-nvidia/upgrade-11.5-20261130/slang-chaine-x4/rife-quality-v1/comparison.json)

```bash
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/smoke.py" prepare \
  --work "$s/reader-nouveau" --receipt "$s/build-v5/arm.json" --order abba
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/smoke.py" run --work "$s/reader-nouveau"
```

### Localisation du ralentissement SPAN

Le profil GPU apparié par nœud retrouve les mêmes 36 opérations SPAN, dont 35 convolutions. Le total des dispatchs passe de 28,540 ms en GLSL à 51,205 ms en Slang. Les 20 convolutions des variantes matricielles 13 et 12 passent ensemble de 15,691 à 26,797 ms dans les médianes par nœud. La convolution du nœud 35 passe de 1,443 à 6,146 ms. Ces 21 nœuds expliquent environ 70 % de la hausse du temps des dispatchs. Le profil établit où investiguer dans les shaders SPAN. Il laisse ouverte la cause microarchitecturale. Les deux passages profilés ont abouti avec des fenêtres de présentation distinctes. Les i/s comparables restent ceux du banc ABBA sans profilage. [Témoin profilé](../../../../build/chantier-nvidia/upgrade-11.5-20261130/slang-chaine-x4/reader-dispatch-profile-v1/1-control/reader.log) · [Slang profilé](../../../../build/chantier-nvidia/upgrade-11.5-20261130/slang-chaine-x4/reader-dispatch-profile-v1/2-slang/reader.log)
