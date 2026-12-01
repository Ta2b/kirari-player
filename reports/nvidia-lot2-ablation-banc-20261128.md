# Banc d'ablation NVIDIA Lot 2 — même recette, un seul facteur

`tools/bench/nvidia_ablation_e2e.py` est un pilote autonome versionné ; il ne change pas le pilote
`build/chantier-nvidia/lecture-combinee.py` ni les campagnes antérieures. Lancer uniquement sous le verrou
GPU commun, avec le lecteur Release actuel (celui qui contient le nouveau journal de diagnostic), écran
déverrouillé au mode physique attendu, et un profil de moteurs/cache isolé déjà chaud. Le pilote ne
change pas le mode écran et interdit toute construction (`--trt-cache-only`).

Exemple sur le plan RIFE du banc formel :

```sh
python tools/bench/nvidia_ablation_e2e.py \
  --kirari build/chantier-nvidia/release-nvidia/src/app/kirari \
  --models build/lecteur-zml/src/app/models --video EPISODE.mkv \
  --profile-from DOSSIER_DE_CACHE_CHAUD \
  --out build/chantier-nvidia/lot2-ablation-graphs \
  --ablation no-fused-graphs --motion rife425 --hz 165 --start 220 --seconds 45
```

Le dossier `--profile-from` doit contenir `profil/` des bancs précédents. Chaque exécution crée un nouveau
dossier de réglages, mais réutilise le même profil de cache explicite. Deux chauffes non comptées (A/B),
puis ABBA mesuré. `--rounds 3` donne six passages de chaque côté (au moins cinq, règle de `banc_resume.py`).
Les commandes, réglages, SHA du binaire et des modèles/media, TOML, logs, TSV et réponses du compositeur sont
archivés. Le programme s'arrête au premier passage invalide et ne produit pas de synthèse de succès.

## Périmètre de chaque comparaison

Recette commune : CUDA hybride, SPAN Balanced FP16 natif, warp après SPAN, facteur fixe (60 Hz 2,5×,
120 Hz 5×, 165 Hz 7×), sortie SDR, grade hors défaut, carte NVOF coupée pour isoler le chantier NVIDIA.
`--grade`, `--system-hdr`, `--scene-map` permettent une expérience séparée sur cette même recette des deux
côtés, jamais au milieu d'un ABBA. TemporalFix Light demi-taille est actif par défaut. `--motion` accepte
RIFE 4.25, 4.22 Lite ou DistilDRBA. Une seule valeur `--ablation` est autorisée.

| Ablation B | Témoin réel A requis | Preuve B requise |
|---|---|---|
| `no-fused-graphs` | chaque moteur fusionné concerné a captures et rejeux >0 | mode backend + activation par moteur, directs >0, captures/rejeux/refus/débordements après qualification à 0 |
| `rife-encode-all` | annonces de réemploi de paire ou nouvelle B >0 | mode actif, annonces de réemploi et de B seule/intervalle à 0, passages à froid >0 |
| `no-span-reuse` | au moins un SPAN entier repris | mode inactif et 0 reprise entière sur des sources effectivement traitées ; réemploi de tuiles non ablaté |
| `rife-at-slot` | passes RIFE fortes lancées avant slot | mode actif et compteur explicite de passes/paires en avance à 0 ; RIFE tourne réellement |
| `span-b-ahead` | mode inactif | mode actif, au moins un SPAN B lancé puis soumis, avance hôte positive |

Les trois options liées à RIFE (`rife-encode-all`, `rife-at-slot`, `span-b-ahead`) ne se mesurent
pas sur DistilDRBA. **SPAN B en avance est refusé par le code quand TemporalFix est actif** ainsi qu'en
Smooth, Auto/Steady ou GMFSS : le pilote exige `--temporal-fix off` pour cette comparaison, sur A **et** B.
Cela qualifie uniquement la recette RIFE+SPAN sans TemporalFix ; pas de conclusion sur la chaîne cumulée.
Il faut réellement rencontrer une attente avant le premier slot de la paire ; un extrait sans attente
est rejeté comme inapplicable, pas déclaré plus rapide ou neutre.

Les compteurs RIFE d'encodage de l'étage sont les **annonces** de réemploi envoyées au backend, pas une
mesure des encodages effectivement économisés : le backend peut invalider une annonce si son arène a changé.
L'option force le chemin sans annonce, ce que les compteurs et le mode réel vérifient. Pour attribuer une
économie exacte d'encodages au réemploi, relever aussi `RifeFusedEngine::encode_counts()` après les essais
de chargement ou profiler séparément les appels d'encodeur ; le banc de cadence n'invente pas ce chiffre.

## Garde avant tout chronométrage qualifié

Le journal réel de création de l'étage indique les quatre modes de réemploi/ordonnancement en 0/1 ; toute
différence autre que le facteur choisi ou absence de la ligne invalide le passage. Le banc exige la recette
CUDA/SPAN FP16 natif et le choix précis de la route RIFE ou du bloc DistilDRBA, la variante TemporalFix,
le facteur de cadence, sortie/grade, carte NVOF, GPU/pilote et noms d'étages GPU. Un repli ou choix natif
différent entre deux passages est un facteur de confusion, jamais un résultat de l'ablation.

Les PTS ne sont pas déduits de `--seconds` : on lit les nouvelles soumissions horodatées, puis on rattache
chaque identifiant à son **vrai** retour dans `.screen.tsv` (sans utiliser le simple retour embarqué dans
le TSV de chronométrage). Le niveau Wayland, PTS strictement croissants, fréquence du compositeur et du
sidecar, couverture de retours confirmés ≥90 %, début à ±100 ms et durée média à ±250 ms sont obligatoires.
Entre passages mesurés, limites à ±100 ms et intersection exacte des PTS confirmés ≥90 % du plus petit jeu.
Si une régression est assez lourde pour manquer cette fenêtre, le log brut est conservé et l'essai déclaré
non comparable pour le débit/fidélité, pas comme une optimisation neutre.

Critère de gain à retenir : au moins trois ABBA (six passages par côté), même sens d'écart d'un ABBA à
l'autre, médiane A/B dépassant deux fois la plus grande étendue des deux variantes et aucune dégradation
incompatible de p95/p99, pertes, VRAM ou cadence réellement visible. Reporter séparément les durées d'étages
GPU, les intervalles de soumission, et les intervalles réellement confirmés. Capturer température/horloges/W
et VRAM sous verrou avec la télémétrie habituelle du chantier ; un microbanc de liaison directe doit rester
distinct. Le pilote n'effectue pas un oracle vidéo : exiger ensuite une comparaison bit à bit ou à seuils
Kirari justifiés au même PTS et une mesure de chaîne complète avant toute promotion (aucun résultat n'est
qualifié pour la qualité automatiquement).

## Vérifications CPU

`python -m unittest discover -s tools/bench -p test_nvidia_ablation_e2e.py` (10 tests verts) couvre les arguments/refus de
combinaisons, deux chauffes/ABBA, la différence d'une seule option, tous les compteurs, une option ignorée,
un changement de recette/PTS, un faux feedback sans retour positif du compositeur et l'assess complet.
Les anciens relevés réels RIFE 165 Hz et DRBA 120 Hz ont **volontairement échoué** sur l'absence du nouveau
journal des modes, alors que leurs PTS et retours étaient correctement relus. Aucune lecture GPU ni
reconstruction du lecteur Release dans ce sous-lot CPU.

## 28/11 — ablation des graphes, 3×ABBA effectivement présentés

Nouveau Release après correctif HDR source (`bcd524864caa3f76e3db5fe5d074bd747cc8881ff0cb6fdf2f034e86606122b1`, module TensorRT inchangé). Dossier `build/chantier-nvidia/lot2-ablation-graphs-rife425-165-reprise-20261128`, télémétrie fichier frère `...-gpu.csv`. Même clip Shingeki HEVC 1080p à 220 s, 20 s, fenêtre 1280×720, 165 Hz Wayland, SPAN Balanced + TFix Light fusionné + RIFE 4.25 ×7, SDR sans grade/NVOF pour isoler le facteur. Cache seul. Deux chauffes puis 12 passages conformes, 66 contrôles de PTS entre passages ; couverture des retours 99,760–99,899 %. L'ancienne campagne interrompue reste sans verdict.

| Médiane des quantiles par passage | Graphes actifs | Graphes coupés |
|---|---:|---:|
| Images visibles/s | 147,9014 | 147,8532 |
| Intervalle visible p95 / p99 (ms) | 6,076 / 42,422 | 6,076 / 42,422 |
| Manques/écartés (somme) | 101 | 107 |
| RIFE GPU p50 / p95 (ms) | 2,193 / 2,755 | 2,291 / 2,961 |
| TFix fenêtre p50 / p95 (ms) | 2,582 / 3,183 | 2,510 / 3,136 |
| SPAN p50 / p95 (ms) | 9,790 / 10,830 | 9,746 / 10,885 |

Le p50/p95 RIFE se dégrade localement sans graphes, mais la différence sur les vrais retours de lecture est dans le bruit selon la règle préalable (écart visible médian -0,048 i/s, étendue max 2,422 i/s). TFix et SPAN ne montrent pas de gain robuste attribuable à la désactivation. **Aucun motif pour supprimer les graphes par défaut**, ni preuve que davantage de captures augmenterait déjà le débit de cette recette. Le microbanc composite isole un avantage d'enfilage saturé sans garantir un gain en chaîne. Compléter par un témoin HDR avec grade actif : la mesure SDR ne représente pas toutes les conditions d'usage du propriétaire. Qualité indépendante non mesurée par cette campagne.

## Même campagne avec grade HDR actif et carte NVOF

`lot2-ablation-graphs-rife425-165-hdr-20261128`, même SHA binaire/module et clip/PTS 220 s, ×7, TFix Light et SPAN Balanced natif, 165 Hz physique. Les seules conditions communes nouvelles sont `--grade --system-hdr --scene-map`; la carte optique est réelle, le guidage dynamique des lueurs reste opt-in et n'est pas demandé par cette campagne. Journal HDR10 PQ BT.2020 grade confirmé ; 471–472 sources effectivement gradées avant le warp par passage, moyenne GPU du grade 1,5465 ms avec et 1,5445 ms sans graphes (médiane des moyennes). Les 12 passages et 66 appariements de PTS sont validés, couverture réelle 99,649–99,884 %. Télémétrie fichier frère.

| Médiane des quantiles par passage | Graphes actifs | Graphes coupés |
|---|---:|---:|
| Images visibles/s | 127,8394 | 127,1301 |
| Intervalle visible p95/p99 (ms) | 18,180 / 42,418 | 18,181 / 42,417 |
| Manques/écartés (somme) | 902 | 934 |
| RIFE GPU p50/p95 (ms) | 2,801 / 3,607 | 2,805 / 3,614 |
| TFix fenêtre p50/p95 (ms) | 2,833 / 3,239 | 2,914 / 3,360 |
| SPAN GPU p50/p95 (ms) | 8,775 / 10,050 | 8,813 / 10,045 |
| NVOFA p50/p95 (ms) | 0,329 / 0,683 | 0,329 / 0,704 |

Toutes les métriques de présentation sont dans le bruit selon le critère initial. Les graphes restent activés. La baisse de débit apparent de 148 vers ~128 i/s entre les recettes SDR/HDR+NVOF n'est pas une mesure isolée du coût du grade : deux facteurs ont changé, et les coupes/poses/NVOF influencent aussi le travail effectivement synthétisé. La recette HDR n'atteint pas un affichage ×7 sans pertes sur ce segment à 165 Hz. C'est un fait à traiter sur son chemin critique, non une raison de désactiver le grade ni de prétendre que le microbanc seul suffit. Aucun réglage personnel modifié.
