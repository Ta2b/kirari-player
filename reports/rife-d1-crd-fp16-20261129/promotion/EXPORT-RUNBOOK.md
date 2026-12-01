# Export A/B strict RIFE D1 CRD — SDR puis HDR

`export_ab.py` réutilise `lecture-combinee.py` pour la recette TemporalFix Light + SPAN Balanced, `lecture.py` pour l'environnement/lecture/FFprobe, et `qualifier-export-combine.py` pour le contrôle indépendant de cadence au tick. **Aucune ablation hybride ↔ TRT** : seule CRD change. Aucune copie de plans/caches ni création de nouveaux plans. Ce pilote est préparé, pas encore exécuté sur GPU.

## Préconditions et preuves

- Le binaire doit être celui réellement qualifié en lecture. Pour historique 4.25 : module SHA `e45306a55e0b925d397016e0de16596d3dc79744965dbfe1d4a43c2798439682`, preuve B `build/chantier-nvidia/rife-crd425-chain-trace-same-recipe-B/resultats.json`. Le script exige les SHA app/module/modèles/plans et le verdict de cette trace ; une version distribution ne peut l'usurper. Pour post-route, fournir la nouvelle preuve B du même module, avec nœuds CRD de production HWC4 (ni stock large, ni étroit, ni CHW).
- Historique : deux fichiers de verdict A/B du cache privé, **exactement égaux octet pour octet**, établis sous les deux verrous par le parent (sauvegarde B, contrôle SHA, copie atomique A→B comme lors du banc précédent). Post-route : un seul nom de verdict stock commun ; A env `0`, B env modèle. Les fichiers doivent exister et être déjà revalidés, pas de retune ni migration par ce pilote. D1 large natif FP16 et non à part obligatoire ; Lite doit également confirmer son préfixe hybride réel si l'encodeur n'est pas natif. Ne pas forcer la recette étroite pour faire un export CRD.
- Réutiliser un cache de banc privé existant et explicitement autorisé (`/tmp/.../profil/.cache/kirari` ou dossier des bancs), jamais le cache utilisateur. Verrou `essai_exclusif` puis `build/chantier-nvidia/rtx.lock`, pgrep `kirari|trtexec|nvcc` avant/après chaque bras, aucun nouveau plan/constructeur, SHA de tous les plans et verdicts inchangés durant les quatre exports. Le pilote **ne se charge pas de copier ou restaurer un verdict**.
- Source déjà archivée `build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv` SHA `00fc7e6e…`, 24 images 1920×1080 10 bits, coupe authentique à 501 ms entre sources 11 et 12. On attend 47 images FFV1 3840×2160 YUV420P10LE à ×2. Tous les PTS, demi-tick, répétition exacte à la coupe (image 23 = 22 ou 24) et EOF (959 ms) contrôlés. L'export confirme des passes RIFE réellement calculées, pas seulement les répétitions.
- Pour chaque paire, les appuis/voies preview et export doivent relire **la même** signature native/fin/colle/171 (ou 139) réglages et dB du verdict. A ne doit pas autoriser CRD ; B historique doit l'autoriser au preview et à l'export, B post-route doit aussi journaliser sa garde de parité exacte acceptée. La trace de lecture préalable garantit que cette configuration exécute CRD large, le journal d'export en confirme le même modèle/mouvement/encodeur HWC4. L'export n'est pas un banc de chronos.
- SDR : tags `bt709/bt709/bt709`, pas de grade export. HDR : `[export] export : grade HDR anime, sortie HDR10`, FFprobe `bt2020nc/smpte2084/bt2020`, range TV ; pas de simple supposition fondée sur l'écran. Aucune garde de qualité abaissée. A/B doivent être bit-identiques **sur les images entièrement décodées** : hashes `framemd5` et lignes avec timestamps, métadonnées/PTS et nombre de passes. Une divergence annule la paire et conserve les fichiers, sans tolérance PSNR (le changement est exact).

## Commande historique 4.25

Adapter `candidate_bin` au binaire expérimental restauré et vérifier le SHA avant toute exécution. Les fichiers A/B ci-dessous sont ceux observés à 22:33/22:34 ; B doit déjà être une copie contrôlée du verdict A wide (A SHA `36d15eaead631e2efe6f35f4f23fe39d36ba3ecb2f14a95410a3db698b7afbd5`). Les valeurs originales B ne seront pas modifiées par ce script.

```sh
cd /home/ta2b/Documents/Ultimate-Anime-VideoPlayer
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
driver=reports/rife-d1-crd-fp16-20261129/promotion/export_ab.py
candidate_bin=/tmp/kirari-rife-verdict-v3.9Xrwaa/build/src/app/kirari
models=build/lecteur-zml/src/app/models
source=build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv
cache=/tmp/kirari-rife-verdict-v3-rife425-seed-20261129/profil/.cache/kirari
base=(--kirari "$candidate_bin" --models "$models" --source "$source" --private-cache "$cache" \
      --model 425 --mode historical \
      --verdict-a "$cache/engines/rife-natif-c463857e0db2df9d.verdict" \
      --verdict-b "$cache/engines/rife-natif-ad908aef831ed9ab.verdict" \
      --trace-proof build/chantier-nvidia/rife-crd425-chain-trace-same-recipe-B/resultats.json \
      --out build/chantier-nvidia/rife-crd425-export-exact)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
"$py" "$driver" "${base[@]}" --validate-only  # aucun GPU, aucune écriture
"$py" "$driver" "${base[@]}"                  # SDR A/B puis HDR A/B ; prend ses propres verrous
```

Le binaire historique pourrait avoir été remplacé par la distribution ; le préflight refusera exactement ce cas. `--validate-only` n'effectue aucun GPU ni écriture, seulement des lectures SHA et FFprobe de la source. Si le disque est limité, `--discard-verified` est un choix explicite : après chaque paire **verte** le pilote conserve rapport, FFprobe, framemd5, SHA, logs et supprime seulement les deux nouveaux exports du dossier neuf ; tout contre-exemple est conservé. Préflight 500 Mio libres normalement, 250 Mio avec ce choix. Quatre exports historiques ≈400 Mio, aucun cache dupliqué. Le rétablissement éventuel du verdict B historique se fait hors script sous les verrous habituels après la campagne.

## Post-route / Lite

Post-route : `--mode post-route`, `--verdict-a` désigne l'unique fichier stock (omettre B), `--trace-proof` celui du nouveau module `promotion/chain_abba.py`, et `candidate_bin` celui de ce module. A env0, B env425/422, même clé stock SHA. Lite : `--model 422` et cache privé signé `/tmp/kirari-rife-prewarm-20261129/runs/rife-body-signed/profil/.cache/kirari` ; obtenir d'abord un véritable verdict large HWC4 naturellement retenu et sa trace. Si Lite sélectionne le 16×4, arrêter ce levier, aucun export forcé en large.

La réussite est `rapport.json` avec `pairs.sdr.bit_exact=true` et `pairs.hdr.bit_exact=true`, et les deux preuves de grade. Si un cache est périmé, ne pas autoriser le constructeur : préparer la qualification en dehors du banc ou s'arrêter. Si un pixel diffère, conserver les fichiers et le contre-exemple ; ne pas promouvoir. Ce pilote complète, ne remplace pas, l'oracle ONNX des noyaux déjà vert et la preuve de cadence/présentation HDR réelle.
