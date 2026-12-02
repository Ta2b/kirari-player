# 0007 — SPAN basse précision par défaut

## Contexte
SPAN coûte la plus grosse part d'une image en lecture. Le paquet FP8 des noyaux CUTLASS (`span-fp8-cutlass.md`)
le calcule 34 à 37 % plus vite que TensorRT FP16 sur une RTX 4070 Ti, avec une puissance moitié moindre à 24 i/s,
mais il n'était pris qu'au cran Performance choisi à la main, pour le seul b8f64, à quelques tailles, avec une
porte jugée sur la moyenne d'images réelles et un reçu qui ne disait ni la carte ni la version des noyaux.

## Décision
Les préréglages posent SPAN au cran Performance, au sens de « la plus basse précision qui passe la porte » :
1. le paquet CUTLASS FP8, si un reçu v2 de cette architecture, de cette version des noyaux et de cette taille de
   travail passe la porte durcie (99,9e centile de l'erreur, pixels sombres, neuf cas durs synthétiques, images
   ramenées à la taille de travail par le filtre de réduction de la chaîne) ;
2. sinon l'INT8 qui passe sa porte ;
3. sinon le SPAN tel que livré en FP16.

Le FP8 par Q/DQ (seuils lâches) et un reçu v1 ne servent pas l'Auto. La préparation du paquet se fait en
silence, sans rouvrir la chaîne, sur un flux CUDA à la priorité la plus basse, refusée si la VRAM libre est sous
1,5 × le besoin ; le paquet sert à l'ouverture suivante. Une taille nouvelle ne demande qu'une validation seule.

## Conséquences
- Aucun nouveau réglage ; le préréglage Personnalisé garde le choix et l'ordre d'avant.
- Le b5f48 et toute taille paire sont pris (étapes 3.1, 3.2) ; le corps du réseau part en graphe CUDA (3.3) ;
  DepthToSpace et l'écriture de l'anneau sont fondus à `to_pixel` (3.4).
- Un paquet d'une carte ne sert pas sur une autre sans revalidation ; changer les noyaux demande d'augmenter
  `SpanFp8Net::kKernelsVersion`.
- `kBackendAbi` est monté à chaque étape (21 à 25) : les backends installés se réinstallent.
- Chantier 10 : les mêmes noyaux FP8 servent les RTX 50 (sm 12.0, étape 10.2), les poids FP8 prennent une
  échelle par canal (10.3, `kKernelsVersion` 2). Sur Ampere et Turing, l'INT8 de TensorRT (déjà dans l'ordre des
  variantes) est mesuré d'abord (10.1) ; les noyaux INT8 CUTLASS (10.5, 10.6) et leur référence (10.4) ne se font
  que s'il manque sa cible (≤ 0,75 × FP16 sur Ampere, ≤ 0,80 × sur Turing). NVFP4 reste hors plan.
- À mesurer sur la RTX avant de tenir la décision pour acquise : seuils de la porte ramenés à 1,25 × ceux du
  b8f64 accepté, b5f48 FP8 ≤ 0,72 × FP16 en 720p et ≤ 0,70 en 1080p, 1 graphe et ≤ 2 lancements par SPAN,
  memcheck à 0 de 480p à 1080p, SPAN −30 % et J par image −25 % à 24 i/s. Si l'un manque, l'Auto repasse à
  Équilibre par `auto_config.cpp` et cette page est remplacée.

## Statut (novembre 2026)
**Reprise le 12 novembre 2026, à la demande de Tatoub** (deuxième passe des pertes TensorRT, piste N2) : l'Auto et la calibration posent de nouveau SPAN au cran Performance. La porte du reçu v2 décide seule si le paquet FP8 sert ; le ΔE_ITP après le grade reste à mesurer sur la RTX. Sous Windows, les noyaux CUTLASS restent éteints : nvcc 13.4 s'arrête sous MSVC sur `nets/span/ref.cu` (« Internal Compiler Error (codegen): unexpected expression with aggregate type! ») ; le cran Performance y prend l'INT8 ou le FP16. Si l'un manque, revenir à l'Équilibre dans `auto_config.cpp` et `machine_calibration.cpp`.

Ce qui suit est le statut d'avant la reprise.

**Suspendue.** L'Auto pose aujourd'hui SPAN en FP16 (Équilibre, `auto_config.cpp`) : le FP8 se choisit à la
main dans la liste des modèles (« … · FP8 ») tant que la porte ci-dessus n'est pas mesurée sur la RTX. L'audit
de novembre (constat F6) relevait l'écart entre cette page et le défaut. Pour reprendre la décision : calibrer
les échelles sur un corpus fixe d'anime plutôt que sur la vidéo ouverte, et juger la porte en ΔE_ITP après le
grade (≤ 1 au p99,9 sur `tools/grade/shots30.tsv`).

L'Auto calibré posait encore le FP8 (b8f64 au cran Performance) dès que la calibration l'avait vu tourner,
contre ce statut (audit A49-03). Depuis le chantier C04 des audits, la calibration joue les modèles du niveau
de la carte en FP16 (`machine_calibration.h`) et l'Auto calibré ne pose plus que l'Équilibre. Le FP8 reviendra
dans la calibration quand la porte sera rejugée, et seulement s'il fait tenir un palier que le FP16 ne tient
pas ; jamais sur RTX 50 sans mesure (décision 14 de `docs/audits/SYNTHESE.md`).
