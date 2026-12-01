# Rejeu RIFE 4.25 des verdicts ABBA sur Stress et Nia

La sonde appelle le module privé RC11 shortlist-v2 par l’interface du lecteur. Elle rejoue chacun des quatre verdicts sauvegardés puis le contrôle tout-TensorRT HWC8 avec les mêmes six plans, le même manifeste, les mêmes poids dérivés et l’entrée FP16 1920×1088 à `t=0,5`. Les entrées Stress et Nia viennent du banc 1080p existant. Elles sont distinctes de la paire synthétique interne sur laquelle le tuner choisit sa route.

A1 et A2 utilisent le corps FP16 et la tête FP32 au bloc 3. B1 et B2 gardent le bloc 3 entièrement FP16. A1 a aussi `staged=0` et les trois autres verdicts `staged=1`. Les configurations de tuiles demeurent celles de chaque verdict archivé. A2–B2 conserve donc le choix staged, mais le banc compare les verdicts complets. Le contrôle tout-TensorRT partage la colle du module et donne un repère de calcul distinct pour les CNN, avec des tactiques et une précision TensorRT déjà qualifiées pour la recette. Ce contrôle ne constitue pas un oracle FP32 du réseau d’origine.

Chaque sortie contient quatre plans de flot en pixels et le masque de mélange après sigmoïde. Le diagnostic calcule les écarts FP16, la RMSE, le PSNR, les erreurs p99 et p99,9, les coordonnées du maximum et les franchissements de 0,5 pour le masque. Il compare B1–A1, B2–A2, A2–A1, B2–B1 et chacun des quatre verdicts au contrôle. Les sorties brutes restent temporaires et seuls leurs SHA, les journaux et les statistiques sont conservés. Le banc qualifie ces entrées au niveau flot/masque. Un export ou une séquence de lecture serait nécessaire pour juger la stabilité temporelle et la fidélité du rendu final.

## Prévol CPU

Le binaire Release de 171 152 octets lit l’ABI 66 et l’empreinte `b7be1118b57903de` sans créer de contexte CUDA. Le [reçu](preflight.json) authentifie quatre verdicts, six plans et attestations, six morceaux et les deux entrées à `t=0,5`.

Depuis la racine du dépôt :

```bash
d=reports/tfix-libaji033-20261130/rife-tile-telemetry/verdict-check
python3 -B "$d/replay.py"
```

Reconstruction du seul consommateur hôte, si nécessaire :

```bash
base=build/chantier-nvidia/upgrade-11.5-20261130/rc115-stack-only-candidate
c++ -std=c++23 -O3 -DNDEBUG -Wall -Wextra -Wconversion -Wsign-conversion -Werror \
  -DKIRARI_BOUNDARY_HASH=0xf0c8ed2b280f0543ULL -isystem "$base/src" -isystem /opt/cuda/include \
  "$d/probe.cpp" -L /opt/cuda/lib64 -Wl,-rpath,/opt/cuda/lib64 -ldl -lcudart -o "$d/probe"
```

## Créneau GPU

```bash
python3 -B "$d/replay.py" --gpu "$d/gpu-verdict-v1"
```

`--scene stress1080` ou `--scene nia1080` limite le rejeu à une paire. Le lanceur prend les deux verrous, vérifie l’appareil et refuse un contexte de calcul concurrent. Il prend une copie reflink des seuls plans et attestations existants, puis vérifie leurs SHA après le passage. Il exige le chargement exact des plans et de la route archivée, le retour de la garde de reprise du verdict, l’absence d’un nouveau réglage et des sorties complètes et finies. Aucun nouveau seuil de fidélité ni changement de route produit.
## Rejeu RTX

Le deuxième passage a conservé les dates des fichiers copiés, ainsi que les octets des six plans et de leurs attestations. Il a rejoué les quatre verdicts et le témoin tout-TensorRT sur les deux paires, sans réglage supplémentaire. Le premier passage a été arrêté par la vérification des attestations, car le clonage sans préservation des dates avait déclenché leur réestampillage.

À `t=0,5`, A2 et B2 conservent le même réglage `staged`. Le masque B2 s'écarte au maximum de **0,0503** sur Stress et **0,0225** sur Nia, avec **468** et **2 125** franchissements de 0,5. Les quatre composantes du flot et le masque restent finis. Ces chiffres décrivent la différence entre les verdicts complets. La fidélité après le warp et la stabilité entre instants restent à vérifier. [Stress](gpu-verdict-v2/stress1080.json) · [Nia](gpu-verdict-v2/nia1080.json)

## Comparaison d’image 1× contre ONNX entier FP32

[`physical_oracle.py`](physical_oracle.py) réutilise `whole_outputs`, `physical_warp`, les métriques et `psnr55` du [banc CPU de mouvement](../../../portabilite-kirari-20261130/rife-fused-diagnostic/mixed_motion_cpu.py). Il exécute le modèle RIFE 4.25 d’origine, promu en FP32, avec ONNX Runtime CPU sur les mêmes fixtures. Le flot et le masque de référence alimentent le même warp bilinéaire physique que ceux des verdicts. Le warp applique le recadrage `[4,1084[` du passage 1920×1088 et calcule une image 1920×1080. La sortie du warp des verdicts est arrondie en FP16 comme dans le banc historique. Le repère historique de 55 dB est calculé par capture, à pic RGB unitaire, dans le rapport. Il ne modifie aucun seuil du lecteur.

La référence et les métadonnées des deux scènes occupent 128 Mio dans `/tmp/kirari-rife-shortlist-fp32-v1`. Le [prévol physique](preflight-physical.json) authentifie modèle, fixtures et sorties FP32 avant la prise des verrous. Le traitement ORT reste hors du créneau GPU. Nia compare aussi chaque reconstruction à l’image B attestée, PTS 792 entre A à 751 et C à 834. L’instant de calcul reste 0,5. Cette comparaison au milieu observé est descriptive, tandis que le diagnostic 55 dB utilise les champs ORT de la même paire et du même instant.

L’[autocontrôle CPU](physical-test-cpu.json) a exécuté le calcul complet sur Stress et Nia en injectant les champs ORT arrondis en FP16 à la place des captures. Les écarts dus à cet arrondi donnent 79,41 et 86,42 dB RGB. Pour Nia, le warp des champs FP32 donne 56,31 dB face à B. Ces valeurs vérifient le raccordement des métriques et de l’image témoin. Les scores des verdicts nécessitent leurs captures GPU.

```bash
d=reports/tfix-libaji033-20261130/rife-tile-telemetry/verdict-check
bash "$d/run-physical-local.sh"
# Créneau GPU réservé
bash "$d/run-physical-local.sh" --gpu "$d/gpu-physical-v1"
# Si les références temporaires ont disparu
bash "$d/run-physical-local.sh" --prepare /tmp/kirari-rife-shortlist-fp32-v1
```

Le lanceur local réutilise les bibliothèques ONNX et ORT déjà présentes. Avec un autre environnement Python, lancer `physical_oracle.py` puis `replay.py --oracle <dossier>` directement. Les rapports `*-physical.json` indiquent le diagnostic de chaque verdict et du témoin tout-TensorRT, les comparaisons entre captures et, pour Nia, les écarts à B.
