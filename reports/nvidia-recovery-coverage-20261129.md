# Reprise NVIDIA après redémarrage — couverture locale restante

Audit statique, 29/11, HEAD `198ac94cc23f990f4ae01fbea207ec763e7d5450`. Aucun GPU lancé dans cette tranche. La matrice de reprise et les rapports du binaire mesuré restent les preuves ; cette note n'en attribue pas les résultats au prochain Release. Pas de nouvelle validation Nia sans perception et accord visuels.

## Entrées retrouvées

- Épisode HEVC 1080p original retrouvé (`/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv`), source historique 220 s ; `clip-960.mkv` 8,008 s retrouvé dans `ajp-work/rendus-pause`.
- Les deux sources FFV1 de coupe `build/chantier-nvidia/lot2-combine-export-20261128/source-{cut,odd-cut}.mkv` existent (24 images, coupe 501 ms), ainsi que les anciens résultats export des trois mouvements. Le manifeste local garde leurs SHA. L'ancien export pair 3840×2160/47 images n'est pas une preuve de dimensions impaires.
- Profil isolé persistant `build/chantier-nvidia/lot2-drba-reprise-20261128/profil/.cache/kirari`, 13 fichiers `.engine`, avec dérivés. Le profil GMFSS de `/tmp` a disparu ; `lot4-gmfss-sdr-paths-incomplet-20261128/plan.json` et résultats négatifs persistent. Les quatre moteurs GMFSS exacts existent encore dans `/home/ta2b/.cache/kirari/engines` ; lire et copier uniquement les fichiers voulus avec vérifications de SHA, pas de modification du cache personnel.
- Les modèles Sharp1 C64, Performance C48, Sharp1 C48 FP16 existent dans `build/lecteur-zml/src/app/models/onnx`. Les archives du précédent duel SPAN 720p, le binaire de banc `kirari_span_fp8_run` et `trtexec` scellé permettent de régénérer les oracles et plans sans retéléchargement. Ne pas confondre la variante de poids Performance C48 et la précision FP8.
- Le disque persistant n'offrait plus que 2,6 Gio, /tmp 24 Gio au contrôle ; gros plans, exports et sorties de qualification dans `/tmp`, archive persistante **sélective** des manifestes/commandes, preuves numériques, Inspector et temps bruts. Vérifier la place avant chaque campagne ; aucune suppression de données utilisateur.

## Lots 2 et 4 — commandes après rebuild cohérent et sous verrou

Variables depuis la racine du dépôt (le Python est celui de la campagne, avec ses dépendances présentes) :

```bash
b=build/chantier-nvidia
r=$b/release-nvidia
k=$r/src/app/kirari
m=build/lecteur-zml/src/app/models
p=$b/lot2-drba-reprise-20261128
v='/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv'
c=/home/ta2b/ajp-work/rendus-pause/clip-960.mkv
```

**RIFE 4.22 long 165 Hz**, deux chauffes et ABBA x7, même modèle et caches, `rife-trt-blocks` ne change pas SPAN/TFix. Après contrôle des SHA et du mode de l'écran :

```bash
flock -x "$b/rtx.lock" python "$b/lecture-combinee.py" \
 --kirari "$k" --models "$m" --video "$v" --profile-from "$p" \
 --out "$b/lot2-rife422-long-165-reboot" --start 220 --seconds 45 \
 --hz 165 --motion rife422 --ablation rife-trt-blocks --window 1280x720 \
 --present wayland --cache-only --warmup --strict-pts --stop-on-invalid
```

HDR grade séparément avec `--grade --system-hdr --require-hdr` et autre `--out`, pas mélange A/B. Si échec de cache, préparer les plans en dehors de la mesure ; si l'écran ne confirme pas, ne pas déclarer débit visible. Capturer télémétrie (nvidia-smi, horloge, température, VRAM) en parallèle du seul banc. Qualifier les sorties et seeks/EOF du nouveau binaire si modifié, ne pas refaire les anciens duels inchangés par simple oubli du `/tmp`.

**Cache/slots** : les ablations restantes proposées par le pilote existent (`rife-encode-all`, `no-span-reuse`, `rife-at-slot`, `span-b-ahead`). Exécuter une à la fois sur même corpus 220 s, 20 s puis répéter si gain, strict feedback Wayland, mêmes options de grade et NVOF dans les deux bras. Le pilote n'a pas de choix direct de réutilisation trio DRBA ou saturation du ring : leur admissibilité exige témoin contrôlé/compteurs, seek/profil et interactions réelles ; les anciennes captures ne prouvent pas cela. Graphes/composite/binding déjà jugés sur leurs binaires historiques, ne refaire que les chemins changés par les capsules.

```bash
for ablation in rife-encode-all no-span-reuse rife-at-slot span-b-ahead; do
 flock -x "$b/rtx.lock" python tools/bench/nvidia_ablation_e2e.py \
  --kirari "$k" --models "$m" --video "$v" --profile-from "$p" \
  --out "$b/lot2-ablation-$ablation-reboot" --motion rife425 --hz 165 \
  --start 220 --seconds 20 --window 1280x720 --rounds 2 \
  --ablation "$ablation" || break
done
```

**GMFSS HDR** : refaire manifeste schema2 sur le binaire/module courants, le script refuse de réinterpréter l'ancien. La copie requiert les plans exacts du cache ci-dessus ; aucune construction pendant lecture. Le script `run` prend aussi son verrou `essai_exclusif`, distinct de `rtx.lock`.

```bash
g=/tmp/kirari-gmfss-lot4-hdr-reboot
python tools/bench/nvidia_gmfss_compare.py prepare \
 --kirari "$k" --models "$m" --video "$c" \
 --gmfss-cache /home/ta2b/.cache/kirari \
 --baseline-cache "$p/profil/.cache/kirari" --out "$g" \
 --start 0 --seconds 6 --window 1280x720 --present wayland \
 --grade --system-hdr --scene-map
flock -x "$b/rtx.lock" python tools/bench/nvidia_gmfss_compare.py run \
 --out "$g" --phase paths --telemetry
```

L'ancien SDR échoue le budget ×2 et la garde PTS 84,18 % : pas d'ABBA comparable ni d'autorisation `reuse` sur ce manifeste. HDR est un diagnostic distinct, pas une solution pour le débit. Si nouveau SDR/HDR ne passe toujours pas 90 % PTS communs et 98 % du débit cible sans manque/perte, garder le refus ; diagnostiquer la cadence d'abord, ne pas extrapoler ×5/×7. Le microbanc même route déjà archivé est une preuve d'aliasing exacte, pas la cadence. Un export GMFSS SDR de même quantité de travail existe déjà ; une nouvelle qualification après capsule doit rebâtir son profil sans les trois options HDR/NVOF avant de lancer l'exporteur.

**Odd export** : source persistante, le script calcule sortie attendue 3838×2158 à partir de la source. D'abord test avec cache seul ; `--allow-build` uniquement en passe de préparation distincte si les plans 1919×1079 rembourrés/manquants sont exigés. Le log doit prouver dimensions source, dimensions de travail, padding/crop et la recette réelle ; ne pas masquer un redimensionnement de 1079 à 1080.

```bash
flock -x "$b/rtx.lock" python "$b/qualifier-export-combine.py" \
 --kirari "$k" --models "$m" --profile-from "$p" --motion rife422 \
 --source "$b/lot2-combine-export-20261128/source-odd-cut.mkv" \
 --out /tmp/kirari-lot2-odd-rife422-reboot
```

Répéter RIFE425 et DRBA, et GMFSS seulement sous profil préparé adapté (le pilote GMFSS initial limité au 1920×1080/24000:1001 n'atteste pas la forme impaire). Contrôler 47 PTS, demi-tick, coupe répétée, EOF, PSNR relatif et oracle indépendant par modèle/traits/bords. Exports pair précédents ne remplacent pas ces contrôles.

**Sharp1/C48 (1080p)** : première porte isolée FP32 (seuil historique 55 dB) et trois voies CUDA, deux routes TRT, Engine Inspector et ABBA. Faire chaque poids séparément, pas de chronos simultanés. Exemple Sharp1 Balanced :

```bash
flock -x "$b/rtx.lock" python tools/bench/span_native/qualify_trt.py \
 --native "$r/src/gpu/cuda/backend/kirari_span_fp8_run" \
 --trtexec "$r/src/app/trtexec" --video "$c" --height 1080 --width 1920 \
 --model "$m/onnx/2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx" \
 --out /tmp/kirari-sharp1-balanced-1080-reboot
```

Puis modèles `2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx` et `2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx`, et 720p/tailles prioritaires selon l'inventaire produit. Le même pilote refuse les dimensions impaires : ne pas le « corriger » en retirant la garde ; celles-ci relèvent du banc lecteur/export à padding explicite. Le script utilise plusieurs sorties 4K FP32 et plans ; vérifier /tmp avant chaque campagne, archiver preuves décisives et garder le reste jusqu'à décision. Ensuite comparaison combinée avec SPAN de mêmes poids (le pilote `lecture-combinee.py` est codé pour Balanced C64 : il nécessite une extension de banc ou commandes directes équivalentes avant cette comparaison, pas de verdict à partir du microbanc).

## Lot 5 / matériel réellement manquant

Le protocole et son validateur (`reports/nvidia-lot5-portabilite-20261128.md`, `tools/bench/nvidia_portable_evidence.py`) sont présents, pas de mesures Ampere ni Blackwell ni Windows. Il faut un poste RTX 30 SM86, RTX 50 SM120 et une vraie session Windows (plus les classes annoncées), chacun avec le module Release et le constructeur authentifiés, cache signé local à la classe, refus autre OS/classe, véritable repli Vulkan sans build, export/cadence/seek et retours écran. Un cloud CPU ou la RTX 4070 Ti Ada/Linux locale ne permet pas de marquer ces cases qualifiées. Rien ne justifie une publication ou distribution de plans de test.

La frontière C IPluginV3 neutre et la recette D monolithe conditionnelle restent une décision négative, pas un besoin de reconstruire une recette artificielle : D ne se déclenche que si une autre frontière C apporte un gain reproductible de queue/VRAM au-delà de la capture composite. Aucun assouplissement des gardes, aucune reprise Slang ou Nia automatique. Le bilan final doit distinguer ces refus justifiés, les obligations locales encore non mesurées et le matériel externe indisponible.
