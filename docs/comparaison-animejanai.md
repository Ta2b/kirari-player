# Kirari contre mpv-AnimeJaNai

La comparaison finale de la refonte (ADR 0017). Elle a été faite le 2 décembre 2026 sur le PC de référence
(RTX 4070 Ti, Linux, TensorRT 11.5), avec un bureau qui occupe ~17 % du GPU au repos. mpv-AnimeJaNai enchaîne
les mêmes réseaux sous vs-mlrt (TensorRT). Ici, ses moteurs sont reconstruits par trtexec à partir des mêmes
ONNX. Kirari est mesuré par son propre profil (`gpu.tsv`). Kirari avait alors encore TensorRT, sorti depuis
([ADR 0018](adr/0018-sortie-de-tensorrt.md)) : ses chiffres sont d'avant les noyaux natifs seuls, à refaire.

## Agrandissement

Même modèle des deux côtés : 2x_AnimeJaNai_HD_V3.1 Balanced (SPAN b8f64), 1080p vers 4K.

| | Temps GPU par image |
|---|---|
| TensorRT (trtexec, ONNX FP16, graphe CUDA) | 16,0 ms (médiane) |
| Kirari, SPAN natif FP16 (Winograd vertical) | 8,3 ms (médiane en lecture) |

Le SPAN natif rendait l'image de TensorRT à 54,8 dB (parité alors vérifiée au chargement ; le verdict le compare
aujourd'hui à Vulkan). La qualité est donc la même et le coût est divisé par deux.

## Interpolation

### Qualité contre la vraie image

Clip d'action de Re:Zero (`rezero-mouvement`) dont une image sur deux est retirée. Chaque image retirée est
recalculée, puis comparée à la vraie. On garde les 182 paires qui bougent, sans coupe.

| | PSNR médian | PSNR moyen |
|---|---|---|
| RIFE 4.26 seul, une passe par instant (l'interpolation de mpv-AnimeJaNai, ONNX Runtime) | 22,37 dB | 24,64 dB |
| Kirari : RIFE 4.25 en variante mouvement, warp et mélange (export ×2) | 22,48 dB | 24,46 dB |
| Simple fondu des deux images | 24,12 dB | |

Par amplitude du mouvement (écart moyen de la paire, en niveaux sur 255) :

| Écart de la paire | RIFE 4.26 | Kirari |
|---|---|---|
| 1 à 3 niveaux | 41,44 dB | 40,46 dB |
| 3 à 8 niveaux | 28,49 dB | 28,15 dB |
| 8 à 30 niveaux | 20,99 dB | 21,09 dB |

Les deux font jeu égal : quelques dixièmes de dB d'un côté ou de l'autre selon l'amplitude. Kirari fait mieux
sur 37 % des paires. Le simple fondu passe devant les deux : en anime, une image retirée tombe souvent sur un
dessin tenu de l'une ou l'autre de ses voisines. Cette mesure compare deux méthodes entre elles ; elle ne note pas
une méthode dans l'absolu.

### Coût par instant interpolé

| | Temps GPU |
|---|---|
| RIFE 4.26, TensorRT (trtexec, 1920 × 1088) | 27,9 ms |
| RIFE 4.25, TensorRT (trtexec, 1920 × 1088) | 31,6 ms |
| Kirari, RIFE 4.25 fusionné (natif et TensorRT mêlés, variante mouvement) | 3,2 ms par passe (médiane en lecture), plus 0,84 ms de warp |

À qualité égale, une passe de Kirari coûte environ neuf fois moins. Le mode Rapide l'emploie à multiplier les
instants (85 i/s en mouvement sur ce clip) au lieu d'un facteur fixe.

## Ce que Kirari ajoute sans équivalent dans mpv-AnimeJaNai

- TemporalFix avant SPAN, sauté sur les dessins tenus repris (#1092) ;
- SPAN repris sur les dessins tenus, et par tuiles hors TemporalFix ;
- cadence calée sur les vsyncs (mode Rapide) au lieu d'un facteur fixe ;
- grade HDR anime ;
- GMFSS natif ;
- grain AV1 rendu après la chaîne (#1105).

## Réserves

- Les moteurs de mpv-AnimeJaNai n'ont pas été construits par vs-mlrt lui-même : sa recette de construction
  (profils, niveau d'optimisation, version de TensorRT 10) peut les rendre plus rapides que ces chiffres. La
  prochaine vérification passe par vs-mlrt.
- Mesures prises sur un seul GPU et un seul clip d'action ; l'interpolation a aussi été jugée en 1080p sans SPAN.
- Les outils : `~/kirari-reports/refonte/comparaison` sur le PC (script de comparaison, journaux de trtexec).
