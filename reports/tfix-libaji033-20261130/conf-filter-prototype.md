# TemporalFix : filtre de confiance séparable à tuiles — prototype indépendant

## Mise à jour 30/11 03:49 — fenêtre plus rapide sur deux séries réelles

**84871 exit 0**, `[A B B A]` puis `[B A A B]` (45 s chacun), RTX 4070 Ti, TensorRT 11.5 b63, 1080p→4K, Wayland 165 Hz, grade désactivé, TFix Light + SPAN natif + RIFE 4.25 ×7. Même binaire et 11 plans, seul le membre CUDA du filtre change. Comparabilité thermique/horaire validée, recouvrement PTS confirmés **95,01/95,03 %**. Médianes des deux passages de chaque bras :

| Série | p50 stock → séparé | p95 stock → séparé | i/s visibles stock → séparé |
|---|---:|---:|---:|
| ABBA | 2,336 → 2,185 ms (−6,47 %) | 2,988 → 2,850 ms (−4,59 %) | 157,00 → 157,03 |
| BAAB | 2,330 → 2,186 ms (−6,15 %) | 3,064 → 2,944 ms (−3,91 %) | 156,99 → 157,02 |

Gain de **fenêtre**, pas de gain établi de cadence bout en bout. Pas de p99 GPU déduit de ce binaire, qui ne l'émet pas. `conf-reader-abba-20261130/report.json` SHA `608a79135ed4da43788a9f0bb8abf274d05859822f6d64daa2cfeacd86b74683` et 8 journaux de lecture. Diagnostic Nsight séparé commencé après ce résultat ; il doit attribuer le gain au filtre et n'est pas un substitut à cette lecture non profilée. Qualité HDR/seek/coupes sur un corpus élargi et finalisation du module produit restent à qualifier avant tout déploiement.

**99655, diagnostic Nsight séparé exit 0** : `run_conf_reader_nsys.py` a vérifié l'ABBA précédente puis capturé 4×8 s, 197/197/200/197 fenêtres complètes et même nombre de nœuds. `conf_prepare` p50 **424,128→282,424 µs**, p95 **454,697→300,782 µs**, p99 **476,653→312,824 µs** ; B franchit le seuil de 5 % dans chacun des deux passages (gains encadrés 33,50/33,33 %). Fenêtre profilée p50 **2,345→2,188 ms**, p95 **3,036→2,851 ms**, mais **p99 3,298→3,459 ms** (+4,89 %). Le procédé attribue le gain au filtre, pas le p99 d'une lecture non profilée ; **ne pas promouvoir** avant d'investiguer cette queue avec une sortie de mesure non profilée. Preuves `conf-reader-nsys-20261130/report.json` et fichiers Nsight/SQLite ciblés. Aucun changement du module livré.

## Mise à jour 30/11 03:37 — sonde et filtre intégré vérifiés sur la RTX

**95955 exit 0** : sorties GPU du filtre isolé bit-identiques à la sonde CPU FP32, borne indépendante FP64 passée sur 34×62 et 540×960 (six appuis), zéro erreur memcheck/racecheck/synccheck/initcheck. Binaire de sonde SHA `c9b355c5…`; ptxas SM89, 46 registres, 29 376 o shared, zéro pile/spill. Preuves `conf-probe-ready-20261130/gpu/{exit-codes.tsv,results.sha256}` et logs indépendants.

**72270 exit 0** : le cas historique complet `[.tfix_fused]` du module intégré privé SHA `5ad3145e…` exécute effectivement TemporalFix Strong, fenêtres et adresses rotatives, en 126,579 s, **1 cas passé, 0 échec, 0 saut**, seuil historique ≥52 dB inchangé. Huit bibliothèques NVIDIA, poids et exécutables réauthentifiés avant/après. Preuves `conf-product-candidate/qualification-run/{hardware.xml,hardware.log,stage-before.log,stage-after.log}`. Cela ferme la parité fonctionnelle de ce périmètre ; ne prouve pas un gain de latence, de stabilité large ni une promotion produit. A/B lecteur apparié en préparation, grade OFF.

## Mise à jour 30/11 02:13 — compilation intégrée, sans GPU supplémentaire

Le candidat privé `conf-product-candidate/src/gpu/cuda/backend/` applique uniquement la séparation du filtre au vrai `conf_kernel` (les étapes productrices, sortie et mélange restent stock). `nvcc 13.5.37`, mêmes flags Release SM89 que le compile database 11.5 exact, session 54349 exit0. Ptxas stock→candidat : 62→60 registres, 24→0 octets stack, 35 904→34 176 octets shared, zéro spill dans les deux. Les autres noyaux de ce TU restent à 64/38 registres et mêmes ressources. Commandes et diagnostics stock/candidat conservés dans `conf-product-candidate/`.

`link_conf_candidate.py` a relié un module **strictement expérimental** (`5ad3145e…`, archive d'origine et module stock `bf9eff90…` inchangés, 37 autres membres de l'archive CUDA bit-identiques). Il ne régénère pas les digests de configuration produit : aucune diffusion. `prepare_conf_candidate.py` a créé un stage exact wheel et un binaire privé ne contenant que le groupe historique `[.tfix_fused]` (catalogue identique, cache neuf). Les deux scripts CPU exit0. Le groupe original est déjà vert sur stock 11.5 (110,59s) ; ne relancer que le groupe affecté pour la variante. Les tests indépendants du filtre, sanitizer puis ABBA restent à exécuter après la session GPU 37760. Aucun gain de latence revendiqué.

Base lue : stable `6a7fe551`, `tfix_fused_kernels.cu`, `tfix_blend_kernels.cu`, `tfix_fused.cuh`,
`kernels/spec/tfix_fused.h` et `tools/temporalfix/fused_reference.py`. Aucun code d'AnimeJaNai/libaji/TFDAT
n'a été consulté ou repris pour cette réalisation ; l'idée de séparation est appliquée à l'équation déjà
documentée et implémentée dans Kirari. Aucun fichier produit modifié. Pas de compilation NVCC ni de GPU
pendant la campagne matérielle 11.5 en cours.

## Choix

Le `pyramid_kernel` stock applique déjà horizontal puis vertical localement, pour trois niveaux d'une
image encodée une seule fois, ensuite partagée entre sept fenêtres. Un cache spatial supplémentaire est
possible mais son gain par fenêtre est amorti. En revanche le `conf_kernel` stock, après warp et Resize
des appuis, fait une convolution directe 36 taps sur chacun des six canaux, six appuis par fenêtre.
`reports/temporalfix-opt-20261129.md` mesure 428,7 µs p50 pour la préparation de confiance à demi-taille
(sur une fenêtre 2 344,8 µs p50) ; ce n'est pas la durée isolée du filtre. C'est la cible choisie.

De la définition du graphe : flou 5×5 binomial `(1,4,6,4,1)/16` à zéro hors image, suivi de Resize
bilinéaire demi-pixel exactement ×0,5. Si H,W pairs, l'opérateur équivaut mathématiquement à l'outer
product de `k=(1,5,10,10,5,1)/32` autour du point pleine taille `(2*x-2,2*y-2)`.
L'ordre actuel est la somme FP32 ligne-major des 36 produits. Le candidat calcule d'abord les six taps
horizontaux en FP32, puis les six verticaux en FP32, FMA explicite `__fmaf_rn` dans l'ordre croissant des
taps. **Aucun arrondi FP16 entre les passes.** L'ordre différent n'est pas bit-identique au témoin.

Le `FilterTile` de `conf_filter_tile.cuh` conserve la géométrie stock 16×16, halo pleine taille 36×36.
Les six valeurs de chaque cellule sont déjà arrondies à FP16 et retransformées en float par `warp::rounded`
dans le producteur stock ; leurs octets peuvent donc être stockés en FP16 en mémoire partagée sans
changer aucune valeur finie. Le passage horizontal consomme les colonnes `2*x+tap`, 36 lignes ×16 sorties,
et le passage vertical les lignes `2*y+tap`. L'index global est `(appui*6+c)*H*W + y*W+x` ; l'extérieur
est zéro, seules les sorties valides sont écrites. H,W pairs ≥16 sont le contrat produit ; aucune
extension aux tailles impaires. Tous les 256 threads chargent et traversent les deux barrières, y compris
les tuiles de bord partielles. Le passage horizontal garde 3456 résultats FP32 partagés, un écrivain
par position. Un fil produit les six sommes `down[6]` de son unique point valide.

Sur tuile entière, bornes analytiques (pas des mesures) :

| | Stock | Séparable proposé |
|---|---:|---:|
| FMA filtre 6 canaux × 16² | 55 296 | 20 736 + 9 216 = 29 952 |
| Cellules pleine taille partagées | 31 104 B FP32 | 15 552 B FP16 |
| Horizontal partagé | 0 | 13 824 B FP32 |
| Low partagé inchangé | 4 800 B | 4 800 B |
| Total partagé | 35 904 B | 34 176 B |
| Lectures/écritures logiques du seul filtre | 221 184 B | 92 160 B |

Hypothèse : −45,8 % de FMA filtre et −58,3 % de trafic partagé logique, avec une barrière CTA en plus.
Les accès SoA et les demi-mots changent les transactions/bancs ; ni répartition réelle des stalls, ni
registre/occupation, ni temps ne sont déduits de ces chiffres. La phase warp/low demeure identique et
peut être le coût dominant. La barrière et les conversions half partagées sont le meilleur contre-argument.

## Oracle CPU indépendant (exécuté)

`test_conf_filter_cpu.py` calcule directement la convolution **5×5 pleine taille** puis sa moyenne
bilinéaire 2×2 en FP32, ainsi qu'un second oracle FP64 exact pour les fixtures. Il émule séparément
l'ordre des 36 FMA du témoin et celui du candidat tuilé ; pas de référence au code libaji. Les entrées
sont six plans FP16 post-warp synthétiques (2 flots, masque, 3 RGB), tailles paires dont 16×16 minimale,
juste avant/après limites de tuile, 540×960 demi, bords, impulsions, annulations, max FP16, subnormaux,
constantes et zéro. NaN, +Inf, −Inf et mélanges d'infinis : classement IEEE séparé.

```bash
python3 -B reports/tfix-libaji033-20261130/test_conf_filter_cpu.py \
  --report reports/tfix-libaji033-20261130/conf-filter-cpu.json
```

RED observé avant implémentation CPU : stub zéro, 11 échecs dont la constante (bord 0,66015625 attendu
contre 0). GREEN : quatre tests, douze cas finis, 810 522 résultats de filtre. La borne absolue prudente
avant arrondi est `8*eps32*max_abs_canal`, déduite des deux séries de six FMA ; la comparaison FP16
contrôle aussi la borne d'arrondi autour de la vraie valeur. Ce n'est pas une nouvelle tolérance vidéo.

Sur le cas synthétique 540×960 (777 600 résultats de filtre, un appui) :

- 11 mots FP16 différents du témoin sur 777 600 (0,001415 %), dont 8 mots de flot encore différents
  après la division par 2 arrondie du produit ; p99 des écarts FP16 = 0 dans les six canaux.
- Max d'écart FP16 : flottant x `1,5259e-5`, y `0,001953125` pixels avant division par 2,
  masque `9,5367e-7`, RGB `[0,00048828125; 0; 0,000244140625]`.
- Erreur FP32 avant arrondi contre oracle FP64 ≤ `5,9605e-7` pour le flot, `9,6858e-8` pour RGB.
  32 mots FP16 du candidat vs 37 du témoin différents de l'arrondi idéal FP64 : l'association séparée
  n'a pas montré de dégradation agrégée ici, mais aucune image finale réelle n'a été calculée.

Le codec de fixture multi-appuis et la vérification CLI ont aussi été testés **sur sortie CPU seulement**.
Le contrôle a été rejoué pour les deux formes retenues : 18 972 et 4 665 600 valeurs FP32, six appuis
chacune. L'erreur absolue maximale contre l'oracle FP64 est de `2,98e-7` et `5,96e-7` respectivement.
Les rapports de cette répétition sont dans `conf-probe-cpu-check-20261130/`. Ils ne démontrent ni parité
GPU, ni sûreté mémoire GPU, ni performance.

## Prochaine qualification, avec verrou explicite seulement

Le probe autonome lit `[appui][6][H][W]` FP16 et écrit `[appui][6][H/2][W/2]` FP32, sans warp ni tête.
Le pilote préserve la compilation Release SM89, vérifie que le filtre du probe et celui du module
expérimental sont bit-identiques, puis fige les entrées et le binaire. La préparation ne lance pas
CUDA ; la qualification doit attendre un créneau GPU dédié :

```bash
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
scripts="$root/reports/tfix-libaji033-20261130"
out="$scripts/conf-probe-ready-20261130"
# Une fois le créneau libéré, avec ce dossier déjà préparé :
bash "$scripts/run-conf-probe-under-lock.sh" --local-authorized "$out"
```

Préparation réussie : `nvcc 13.5.37`, `sm_89`, 46 registres par fil, 29 376 octets partagés,
376 octets constants, aucune pile ni spill pour le **probe**, sans exécution GPU. Les SHA-256 de
`prepared.sha256` ont été revérifiés ; les deux entrées sont identiques aux fixtures du contrôle CPU.
Pour reconstruire, appeler le pilote avec `prepare` et un nouveau dossier `conf-probe-*` sous ce rapport.

Lanceur borné par étape (total des délais ~7 min, aucun constructeur TensorRT) ; il refuse le GPU
si un verrou est occupé, ne remplace aucun résultat et s'arrête au premier échec. Dans `gpu/`, il
archive commandes, retours, rapports de parité et journaux. Les quatre sanitizers tournent seulement
sur `34×62` : memcheck avec garde d'allocation, racecheck à partir d'info, synccheck et initcheck
global + partagé. Une sortie sous sanitizer doit être identique au passage GPU non instrumenté.

Avant intégration, comparer ce probe aux mots FMA de l'émulation et à l'oracle indépendant ; si un
écart GPU/CPU est observé, examiner les arrondis et les adresses, ne pas relâcher les assertions. Le
probe n'est pas un microbanc de gain : son chargement global ne représente pas le warp producteur.

## Intégration privée expérimentale et règle de décision

Dans une copie autorisée du backend : remplacer uniquement `__shared__ float full[36][36][6]` par
`FilterTile`, écrire les cellules zéro et les six valeurs **déjà arrondies** en `tile.full[ch][row][col]`,
garder `low`, `last_at`, Resize, warp et ses arrondis identiques. Après la barrière du remplissage,
appeler `filter_horizontal(tile,tid,threads)` pour tous les fils, puis une barrière supplémentaire ;
après le contrôle des coordonnées valides, `filter_vertical(tile, lx, ly, down)`. Le reste de la
concaténation, y compris les arrondis `0.5*rounded(down[0/1])`, reste **strictement inchangé** ; les
traits warpés, le masque, les coupes/réutilisations et la tête ne sont pas déplacés. Ne pas modifier le
contrat de layout CHW/HWC8 ni la variante native, sauf pour qualifier chacune séparément.

Comparer stock et variante dans le vrai `conf_kernel` avec mêmes options, SM, compilateur, plans TRT
et corpus, ptxas -v comparatif (registres, stack, spills, mémoire), sanitizer de la chaîne, oracle
intermédiaire et test historique `[.tfix_fused]` **≥52 dB inchangé**, comparatif indépendant ORT FP32,
SDR/HDR et fenêtres/seek/coupes réels. Puis ABBA répété tête + glue + mélange et chaîne à cadence
réelle, même conditions. Règle proposée avant mesure : retenir seulement si ≥5 % de gain reproductible
sur préparation de confiance et aucun recul mesurable de la fenêtre/qualité (pas de nouveau seuil de
fidélité). Si barrière/transactions dominent, refuser cette variante, ou essayer ensuite une tuile 32×8
pour les warps complets (coût halo +4,9 %, expérience distincte). Pas de promotion sans résultats GPU.

## Reprise : A/B du filtre dans le vrai lecteur

La sonde GPU a passé la parité bit à bit et les quatre sanitizers (`conf-probe-ready-20261130/gpu/`).
Le module intégré a passé le test Strong historique `[.tfix_fused]` avec la porte ≥52 dB inchangée :
un cas, 4 183 assertions, 126,579 s, zéro échec/saut, preuve dans `conf-product-candidate/qualification-run/`.
Ce ne sont pas des mesures de gain en lecture ni une qualification complète des contenus réels HDR/SDR.

Le pilote `run_conf_reader_abba.py` compare le même binaire joueur et les mêmes fichiers de runtime
11.5, vérifiés par empreinte. A charge le module stock ; B la reliaison privée d'un unique membre CUDA,
les 37 autres membres de l'archive ayant été vérifiés bit-identiques. Il reprend la lecture warm
authentifiée `combined-11.5` : SNK à 220 s, même vidéo et plage de 45 s, 1080p, TemporalFix Light demi,
SPAN FP16 natif, RIFE 4.25 ×7, SDR sans grade, Wayland 165 Hz. Aucun changement de mode écran,
construction de plan, nouveaux poids ou export vidéo. Un seul cache isolé par reflink, les 11 plans
vérifiés avant/après chaque passage ; même cache shader de départ. Les deux verrous GPU restent pris.

```bash
repo=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
lab="$repo/reports/tfix-libaji033-20261130"
# Précontrôle CPU seul ; n'exécute ni le lecteur ni nvidia-smi.
python3 -E -B "$lab/run_conf_reader_abba.py"
python3 -E -B "$lab/test_conf_reader_abba.py"
# GPU sur créneau explicite, Wayland 165 Hz déjà actif ; utiliser un dossier résultat neuf.
python3 -E -B "$lab/run_conf_reader_abba.py" \
  --local-authorized "$lab/conf-reader-abba-20261130" --diagnostic-nsys
```

Les séries **ABBA, BAAB** non profilées rapportent par passage la médiane et le p95 de la fenêtre
CUDA (le binaire figé ne publie pas son p99), la cadence et p50/p95/p99 des intervalles vraiment
présentés, et les pertes, manques et PTS confirmés. Les PTS demandés sont identiques, les PTS
effectivement vus peuvent diverger à cause des pertes : intersection rapportée, porte d'au moins
90 % par cycle, ensemble identique signalé séparément. Les températures, fréquences, puissance et
VRAM sont relevées par seconde ; une différence des médianes de bras de plus de 3 °C ou 5 % de
fréquence graphique invalide le cycle. Ne pas comparer des fréquences écran différentes.

`--diagnostic-nsys` ajoute un ABBA de **8 s** par passage, à part : p50/p95/p99 de la durée GPU
par graphe complet, et attribution au `conf_kernel` stock ou séparable. Ce p99 **profilé** ne
remplace pas le p99 non disponible du binaire de lecture. Si le diagnostic manque, le seuil de gain
sur le filtre n'est pas évalué ; s'il est vert, revérifier les fenêtres et la cadence non profilées
avant d'envisager quoi que ce soit. La borne d'espace du pilote est de 256 Mio libres au démarrage ;
il n'écrit aucune vidéo ni plan. Les chronos exacts A/B restent à obtenir.

### Ajouter uniquement les traces après une ABBA terminée

Si la série non profilée est déjà archivée, **ne pas la rejouer**. Avec `report.json` final et les huit
passages comparables, les mêmes stages 11.5, les deux portes de parité et le même cache, utiliser :

```bash
repo=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
lab="$repo/reports/tfix-libaji033-20261130"
previous="$lab/conf-reader-abba-20261130"
python3 -E -B "$lab/run_conf_reader_nsys.py" "$previous"   # vérification légère, CPU seul
# Créneau GPU dédié ; Wayland 165 Hz déjà actif, Nsight Systems installé, ≥256 Mio libres.
python3 -E -B "$lab/run_conf_reader_nsys.py" "$previous" \
  --local-authorized "$lab/conf-reader-nsys-20261130"
```

Le second lanceur ne modifie pas le premier ni son archive : il vérifie commandes, sorties et cycles,
réauthentifie le cache et le recrée par reflink dans un rapport neuf. Il ne lance que quatre passages
Nsight de huit secondes (220–228 s, même recette source), sous les deux verrous, jamais un constructeur
TensorRT. Chaque passage requiert au moins 100 graphes complets, l'ancre du bras et une topologie
identique entre les bras. Le rapport distingue p50/p95/p99 de la fenêtre et de `conf_prepare` **tracés**
du p50/p95 de la fenêtre **non tracée**. Le gain p50 de préparation doit atteindre **5 % dans chacun
des deux passages B**, contre le témoin interpolé entre les deux A ; un échec de seuil sort 2 et garde
les traces. Ni ce diagnostic ni la comparaison de cadence ne suffisent à qualifier la fidélité HDR/SDR
ou à décider une promotion.

### p99 de la fenêtre sans Nsight : instrumentation privée

Le diagnostic Nsight a mesuré `conf_prepare` p50 **424→282 µs** et p99 **477→313 µs** ; le p99
de la fenêtre entière profilée a changé de **3,298 à 3,459 ms**. Ne pas assimiler cette hausse à
la queue du lecteur non profilé. Le p99 des intervalles Wayland n'est pas non plus celui de la fenêtre CUDA.

Le clone Release exact mesure déjà la fenêtre dans `GpuTiming` par événements CUDA. Les durées de
`cudaEventElapsedTime` sont en **millisecondes** ; `summary()` trie déjà, à la fermeture, le réservoir
de 262 144 entrées au plus. Le patch privé n'ajoute que `[tfix-p99] p99_ms=… seen=… kept=…` à cette
ligne pour les fenêtres TemporalFix. Aucun nouvel événement, attente, instrumentation chaude, champ
TSV/TOML, changement d'ABI ou modification de l'arbre produit. Centile linéaire de rang `(n−1)×0,99`
comme le diagnostic ; le p95 historique du backend garde son propre rang entier. Le lanceur refuse
un compte gardé inférieur au compte vu (filtrage ou réservoir échantillonné) et vérifie que le journal
final ne dépasse le relevé de profil antérieur que d'au plus 16 événements encore en vol.

```bash
repo=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
lab="$repo/reports/tfix-libaji033-20261130"
# CPU léger : plan des commandes exactes, patch sec, aucun build, GPU ou artefact.
python3 -E -B "$lab/run_conf_window_p99.py"
python3 -E -B "$lab/test_conf_window_p99.py"
# À une séance ultérieure dédiée : aucun processus GPU/NVCC/Nsight actif, Wayland 165 Hz,
# Linux /proc + memfd avec exécution autorisée, et ≥256 Mio libres pour préparer le poste.
python3 -E -B "$lab/run_conf_window_p99.py" \
  --local-authorized "$lab/conf-window-p99-tri"
```

La seconde commande d'expérience vérifie d'abord l'ABBA existante, compile **un seul objet C++**
`gpu_timing.cpp.o` avec la commande Release historique et le relie dans les deux modules privés,
avec leurs archives CUDA A/B authentifiées inchangées. Deux ELF volatils scellés demandent environ
125 Mio de RAM, aucun plan/poids/module écrit au disque. Les exemplaires du joueur et le cache sont
des reflinks et les preuves hors reflinks sont contrôlées à 20 Mio. Les alias de modules dans le rapport
ne sont valables que dans le processus qui hérite de leur descripteur, et ne sont pas distribuables.
Le plan sec et les tests CPU (interpolation, lecture du log, lien `memfd` miniature) ont été vérifiés.
Le lanceur démarre désormais par **4 × 8 s** ; `--seconds 15` ou `--seconds 45` et `--cycles 2` sont réservés à un résultat ambigu et utile. Un tri court ne suffit pas à établir la stabilité d'une queue rare.

**Résultat non profilé (RTX 4070 Ti, grade OFF, 30/11) :** une série ABBA complète de quatre passages de 45 s conservée dans `conf-window-p99-reprise`. Les quatre bras sont exit0, 1 088 événements CUDA chacun, 95,03 % de PTS confirmés communs et thermiques comparables. p50 −3,66 %, p95 −8,37 %, p99 **3,528→3,401 ms** (−3,60 %) ; cadence confirmée **156,59→156,97 i/s**, pas de gain d'affichage établi. Le second cycle a été interrompu à la demande du propriétaire. La hausse observée sous Nsight ne se reproduit pas sur cet unique cycle non profilé ; pas de généralisation ni activation par défaut.
