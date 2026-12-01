# Integration expérimentale D1 CRD FP16 — patch non appliqué

Patch `rife-d1-crd16-experiment.patch` vérifié par `git apply --check` dans le worktree `b4549681` ; aucun changement produit ni compilation d'intégration. Le microbanc 4.25 et Lite HWC4 a franchi les portes (deux instants et crop exacts, oracle, ABBA : environ 31–35 µs par noyau). Le produit doit encore confirmer le gain de chaîne, non supposé.

## Contrat et consommateurs

- Opt-in interne explicite `KIRARI_AB_RIFE_D1_CRD=425` ou `422`, aucun réglage UI. L'absence, la valeur inconnue, tout autre manifeste (nom et empreinte source de la dérivation), image au lieu de mouvement, résolution ou GPU différent laissent le chemin produit inchangé.
- Le booléen n'est propagé que de `settle_rife_native` vers les quatre réseaux candidats du mélange RIFE (`try_native`/`try_cached`). `load_rife_cuda` FP32, `create_ifnet` GMFSS et l'encodeur hybride ne changent pas. La clé des plans TRT et la configuration du lecteur restent inchangées.
- Les verdicts A/B sont distincts : le suffixe ne s'applique qu'à l'identité du verdict natif, déjà fondée sur l'empreinte des sources. L'activation est immuable pendant la vie du réseau. Les captures/rejeux, tampons Y HWC56, flot compact, consommateurs D1/fin native/warp RGB et durée de vie du ring n'ont pas de nouvelle dépendance.
- Seul le lanceur D1 large `Layer.glue` (32×4, FP16) est candidat. Le lanceur hérité vérifie les échelles, les dimensions, le pitch de Y, HWC4 et flot compact ; la nouvelle entrée vérifie aussi les paramètres Conv et la grille. Si un contrat ne passe pas, exécuter `glue_one` stock. La voie D1 étroite 16×4, le choix colle à part et refus TensorRT préexistants restent intacts. Pas de variante CRD CHW.
- Le choix large/étroit reste automatique dans l'essai natif. Si la trace B ne montre pas la vraie CRD large, le banc est non informatif : ne pas forcer la géométrie pour promettre un gain produit. Pour Lite, HWC4 peut être décidé après la sélection du mélange quand le préfixe du cache est importé ; il faut donc vérifier l'encodeur réellement retenu et la chaîne entière, pas seulement la ligne de verdict. Un A étroit et B large évaluent l'impact réel de l'optimisation et constituent un test de sélection différent du microbanc stock large contre CRD large. Signaler clairement ce changement de géométrie.

## RED/GREEN et qualification compilation

Sur un arbre d'essai et un build Release explicitement autorisés, appliquer le patch. Le test Catch CPU `rife D1 CRD : option de banc limitée aux modèles et formes qualifiés` couvre les deux identités, mauvaises valeurs, modèles/empreintes, image, dimensions, SM et nombre de SM, ainsi que la séparation du verdict. RED de comportement : dans la copie d'essai seulement, faire retourner `false` à `requested` et exécuter le test (les deux checks positifs doivent échouer). RED négatif utile : retirer le garde SM/digest, les checks de refus échouent. GREEN : rétablir le patch exact, recompiler le test et le lancer. Aucun test CUDA prétendu exécuté par le patch.

```sh
# Ces chemins doivent être ceux d'un arbre/build d'essai, jamais la release active.
git -C "$experiment_tree" apply --check "$patch"
git -C "$experiment_tree" apply "$patch"
cmake --build "$experiment_build" --target kirari_gpu_tests kirari_backend_tensorrt -j 2
ctest --test-dir "$experiment_build" -R 'rife D1 CRD' --output-on-failure
```

Le changement du prototype est le même que celui de production, mais relever à nouveau les `-Xptxas=-v` et SASS du build Release réel SM89 (12/13.x et flags réellement employés) ; vérifier `128→124` registres HWC4, pas de spill/stack, MMA FP16 et mémoire partagée identique. Qualifier le module complet, archive SHA et nouveau fingerprint. Ne pas reconstruire de plan TensorRT pour le seul changement de colle ; garder les Inspectors des plans actuels réutilisés. `check-no-getenv.sh` accepte les seuls A/B marqués `// env: banc` ; format `clang-format-20` vérifié sur la copie. Le test de chaîne doit aussi montrer l'absence de CRD sur une taille différente et sans HWC4.

## Chaîne réelle, même binaire A/B, PTS confirmés

`chain_abba.py` ne copie **aucun** moteur. Il réutilise le **cache privé de banc existant** explicitement désigné (jamais `~/.cache/kirari`), vérifie SHA de tous les plans avant et après chaque passage, et sépare le verdict A/B dans ce même cache via le patch. La configuration utilise la clé de banc `cuda-natif` qui sélectionne le moteur `tensorrt`. Verrou `essai_exclusif` puis verrou physique RTX ; `pgrep -x kirari|trtexec|nvcc` doit confirmer le repos avant/après chaque bras. Ne pas l'imbriquer sous un autre verrou. Le script prend les statistiques PTS Wayland réelles et compare leurs bornes/couverture ≥90% entre tous les passages mesurés. Deux chauffes, puis deux ABBA ; les deux cycles doivent franchir ≥1% sur p50 ou p95 GPU RIFE, l'autre percentile non dégradé, aucune dégradation des médianes de pertes/manques/retours rejetés. Les traces sont une passe distincte et jamais utilisées comme chrono : collecte courte de 3 s à partir de 12 s, `--kill=none` pour laisser finir les 20 s de lecture et les PTS. Seuls les noyaux des graphes CUDA après l'ancre de production `upscale.produce` sont comptés ; sans ancre, schéma compatible ou assez de noyaux, la capture est non concluante. Vérifier que le binaire et le mélange retenu correspondent aux passages non profilés.

Exemple 4.25 sur écran **physiquement réglé à 165 Hz**, extrait HEVC combiné authentique déjà employé (20 s, à 220 s, SDR). Le cache privé et le binaire doivent appartenir au chantier courant ; utiliser leurs chemins vérifiés par le parent. Le seed historique qualifié contient cinq plans TFix + les six plans 4.25.

```sh
cd /home/ta2b/Documents/Ultimate-Anime-VideoPlayer
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
script=reports/rife-d1-crd-fp16-20261129/integration/chain_abba.py
models=build/lecteur-zml/src/app/models
video='/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv'
private_cache=/tmp/kirari-rife-verdict-v3-rife425-seed-20261129/profil/.cache/kirari
base=(--kirari "$candidate_bin" --models "$models" --video "$video" --private-cache "$private_cache" \
      --model 425 --hz 165 --seconds 20 --start 220)
"$py" "$script" "${base[@]}" --out build/chantier-nvidia/rife-crd425-chain-abba
# Verdict chaud A/B obligatoire. Le script exporte SQLite Nsight, compte les véritables noms manglés
# D1 CRD FP16 32×4 sur B (>=30 noyaux de lecture et aucune D1 stock reconnue), A (>=30 D1 stock, zéro CRD).
"$py" "$script" "${base[@]}" --trace --out build/chantier-nvidia/rife-crd425-chain-trace
```

Lite : remplacer `--model 425` par `--model 422` et le cache privé par `/tmp/kirari-rife-prewarm-20261129/runs/rife-body-signed/profil/.cache/kirari`, dont le préfixe hybride a été sélectionné lors de la qualification précédente. Refaire ensuite avec fréquence physique 60 et 120 Hz (`--hz` adapte le facteur 2,5/5), et HDR grade actif `--grade --system-hdr --require-hdr`; ne pas modifier la fréquence système sans accord. Le programme vérifie explicitement la fréquence retournée par Wayland. Parité vidéo indépendante entière, mêmes PTS et pixels/flot/masque, sur autre paire/coupe/seek/EOF et cache/repli : encore nécessaire avant promotion. Ne pas laisser la variable de banc dans l'environnement utilisateur. Si le gain est absent ou si la stabilité souffre, arrêter sans intégrer.

## Premier passage intégré 22:34–22:39 — non admissible, confondants identifiés

Compilation Release du scratch exact eb0e41a2 + patch expérimentale, 59 étapes succès ; test policy 14 assertions. `build/chantier-nvidia/rife-d1-crd-integration-20261129/build.log` contient ptxas réel SM89 : les deux noyaux CRD K3/K4 124 registres vs stock128, 0 stack/spill. Le SASS des quatre fonctions réelles contient 8 HMMA.16816.F16 chacun. Banc lecteur 4.25 SDR grade OFF 165 Hz, 10 passages avec PTS/retours, `build/chantier-nvidia/rife-crd425-chain-abba/resultats.json`. La porte temps est verte, mais la porte pertes échoue : 1er ABBA p50 2,65048→2,35242 ms, p95 4,21866→3,85792 ; retours frais écartés 0,5→103. Deuxième p50 2,74391→2,43603, p95 4,28390→3,92181 ; retours frais écartés 20,5→45. Session exit1. Le propriétaire a signalé qu'un stream Twitch était ouvert en arrière-plan puis l'a fermé ; les chiffres ne sont donc pas retenus comme preuve rigoureuse de performance.

Surtout, les deux verdicts natifs ne décrivent pas la même recette : A `options 4 0 0 0 2 2`, `staged 0` (large) ; B `4 0 0 0 1 2`, `staged 1` (D1 étroit 16×4, donc probablement sans CRD 32×4). Aucun gain de CRD isolable et aucune promotion. Les deux verdicts sont sauvegardés dans `verdict-backup/` du dossier intégration. Le contrôle suivant remplace temporairement B par les octets identiques d'A dans ce cache privé seulement (SHA `36d15eae…`), sous double verrou. `try_cached` garde ses revalidations habituelles. Trace de 3 s A/B d'abord, vérification même recette/SHA, A stock large et B CRD réelle avant possibilité d'un nouvel ABBA ; restaurer B original après la campagne. Le premier passage reste archivé, non recyclé en résultat vert.

## Trace contrôlée à recette identique, stream fermé

Les deux premières tentatives A de trace avaient rendu la main depuis Nsight avant la fermeture du lecteur (PID transitoire, disparu sans intervention) ; aucun test de performance ne leur est attribué. Le rapport A v2 était complet et a été validé hors GPU (`A-validation.json`, 165 Hz, 2961 images fraîches, PTS/grade conformes). Le script attend désormais jusqu'à `max(30 s, durée+15 s)` **après** Nsight, sans tuer de processus et avec refus immédiat avant chaque banc ; `--trace-arm` permet d'obtenir seulement le bras diagnostique manquant.

Trace A v2 : 105 noyaux stock D1 large HWC4 après ancre playback (moyenne profilée 415,221 µs), zéro CRD. Trace B séparée exit0 (`rife-crd425-chain-trace-same-recipe-B/resultats.json`) : 109 vrais CRD large HWC4 après ancre, zéro stock D1, étroit ou CHW, moyenne profilée 389,344 µs. Identité des 11 plans TensorRT utilisés vérifiée, deux verdicts SHA identiques toujours `36d15eae…`, les deux reprennent 171 formes/colle large, même précision bloc3 et4 f16 tête f32 et qualité de garde 48,6 dB. **La différence de trace est réelle mais ne vaut pas encore un chrono de chaîne** ; un nouvel ABBA non profilé à recette identique est en cours. Aucun verdict utilisateur n'a été modifié.

## Verdict final de cet essai, 22:50

L'ABBA non profilé à recette identique, sans stream, a terminé les dix passages (`rife-crd425-chain-abba-same-recipe/resultats.json`, session94747 exit1). Les deux cycles franchissent le gain attendu, mais pas tous la garde de présentation :

| ABBA | p50 A→B (ms) | p95 A→B (ms) | Manques/20 s A→B | Frais écartés A→B | Porte |
|---|---:|---:|---:|---:|---|
| 1 | 2,27469→2,23891 | 2,99829→2,84096 | 49,5→51 | 0→0 | temps vert, pertes rouge |
| 2 | 2,30432→2,15098 | 3,17861→2,93370 | 50,5→49,5 | 0,5→0 | vert |

Le résultat local démontre que la CRD est réellement exécutée et que le temps de la phase RIFE peut baisser, mais il ne franchit pas la porte préenregistrée des **deux** ABBA sans augmentation de pertes. La différence de 1,5 échéance sur 20 s n'est pas une preuve d'une régression répétée ; elle empêche néanmoins la promotion selon ce protocole strict. Pas de troisième essai ni de modification rétroactive du seuil. Le candidat reste archivé pour recherche, pas intégré au lecteur stable, et la qualification Lite/HDR/60/120 Hz n'est pas prétendue. Les verdicts privés A et B ont été restaurés avec leurs SHA originaux `36d15eae…` et `50d0a5cd…` ; le patch RIFE a été inversé dans le scratch et le code source comparé bit à bit au commit stable eb0e41a2 avant l'expérience distribution. Aucun cache utilisateur modifié.

**Changement explicite de contrainte produit après ce résultat :** le propriétaire considère 51 vs 49,5 manques sur 20 s comme stable. Son appréciation est compatible avec les mesures (écart 0,075 image/s isolé, deuxième ABBA favorable, aucun frais écarté supplémentaire). Le verdict strict historique reste rouge mais le candidat est remis en qualification, sans promettre sa stabilité sur d'autres parcours. Pour les nouvelles campagnes, `--loss-jitter-per20s 2` fixe avant les mesures une tolérance de fluctuations pour les échéances/manques, proportionnelle à la durée, tandis que les retours frais écartés restent stricts ; timing, PTS, qualité, cache et sécurité gardent leurs portes. Cette tolérance n'autorise pas une hausse reproductible hors de cette marge ni une chute visuelle. À terminer : qualification Lite et HDR/qualité chaîne, et stratégie de promotion qui ne force pas une géométrie ou ne confond pas la CRD avec un autre choix du tuner.
