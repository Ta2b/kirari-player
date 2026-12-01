# Pilote court d’activation RIFE D1 CRD (4.25 seulement)

Pilote préparé et vérifié **sur CPU** ; aucune lecture candidate ni commande GPU/NVCC lancée. Il répond à une seule question : avec la recette 1080p naturellement retenue et inchangée, le noyau D1 large CRD est-il réellement exécuté sur les images de lecture ? Il ne mesure ni gain, ni parité visuelle indépendante, ni qualification de distribution.

```sh
p=reports/nvidia-stack-upgrade-20261130
python -B "$p/test-rife-crd-activation.py" -v
python -B "$p/run-rife-crd-activation.py" --validate-only
# Seulement après autorisation et restitution du GPU :
u="$PWD/build/chantier-nvidia/upgrade-11.5-20261130"
python -B "$p/run-rife-crd-activation.py" --local-authorized --out "$u/crd-activation-425-pilot"
```

Le précontrôle est en lecture seule. Les 11 plans exacts consommés par `combined-11.5/warm` (six RIFE 4.25 et cinq TemporalFix Light) ont tous un SHA et reçu concordants, leur clé/consommateur est présente au log de lecture, et leur log de construction indique `trtexec` brut épinglé, TensorRT 11.5.0 b63, typage fort, SM 8.9/60 SM et UUID du GPU installé. Le stage stock et le stage CRD partagent octet pour octet l’app, Vulkan, les poids et les huit membres du runtime Ada ; le code de clé/dérivation et de construction est inchangé dans la fermeture CRD. CPP, fournisseur, réglages et plan de lecture sont ainsi contrôlés **avant** toute copie. La compatibilité effective doit encore être confirmée au lancement par les 11 mêmes clés recalculées et réellement chargées depuis le cache privé. Si un seul élément manque/diffère, arrêt ; aucun mode de construction automatique.

Le pilote prend les deux verrous usuels puis exige l’absence de lecteur, compileur ou profileur actif. Il vérifie le stage CRD et le SHA vidéo/poids, réserve 2,5 Gio + le budget du pilote, crée un dossier neuf et clone **uniquement** les 11 `.engine` et leurs `.sha256` par reflink obligatoire, en conservant leurs dates. Aucun verdict, tuning cache, ONNX, bibliothèque ou profil historique n’est cloné, supprimé ou modifié. Les petits dérivés de modèle sont régénérés dans le profil privé, pas les plans TensorRT. Les fichiers et logs créés sont bornés (192 Mio apparents, 48 Mio par fichier ; surveillance périodique) ; cinq secondes média par bras, capture Nsight max 18 s et délais par processus. Source commune à `run-combined-11.5.py`, départ 220 s, RTX 4070 Ti, SPAN FP16 natif, TFix Light et RIFE 4.25 mouvement, travail 1080p, grade désactivé, SDR, Wayland ; pas de changement d’écran.

1. **A0**, non profilé, `KIRARI_AB_RIFE_D1_CRD=0`, `--trt-cache-only` : aucun verdict préexistant ; un verdict RIFE natif doit réellement naître. `staged 1` (colle étroite stock 16×4) ou `fused_end 0` → `non-eligible-stock` et fin, sans trace ni lancement B. Le témoin chaud historique avait `staged 1` et `colle 16 × 4` ; ce n’est pas une mesure de l’A0 sur ce nouveau profil.
2. Si A0 est naturellement large/fin fondue, trace **A** env0 avec le même verdict SHA ; exiger au moins 30 nœuds du `glue_conv_kernel` D1 HWC4 stock large en grille **30×136×1**, liés à un graphe de lecture après NVTX `upscale.produce`. Exclure D2, réglage natif et lancements hors graphe ; refuser CRD, étroit, CHW, grille inattendue ou symbole D1 inconnu. Le nom `glue_staged` D1 et grille **60×136×1** identifient la route étroite, jamais une preuve large.
3. Seulement alors, trace **B** env425, même plan et même verdict. `activation-prouvee` exige le message de parité flot/masque **et** au moins 30 nœuds D1 HWC4 CRD larges, sans aucun D1 stock/étroit/CHW/inconnu après l’ancre. La colle stock seule avec garde/refus attesté donne `stock-conserve` ; le message de parité sans noyau attendu, un mélange ou une trace incomplète ne prouvent rien. Ni force de route, ni réglage accéléré, ni réécriture de verdict, même si B est refusé.

Conserver `seed-proof.json`, commandes, `*.result.json`, journaux, `.nsys-rep`/SQLite s’il y en a et `result.json` (ou `refusal.json`). Le plan et le stage sont réauthentifiés par leurs SHA ; dates, tailles et SHA des plans sont comparés avant/après et les entrées sont surveillées entre les bras. Les tests CPU couvrent le refus staged dès A0, l’exclusion des verdicts du clone, l’ancre de lecture, le mélange et le faux positif « parité log sans activation ». Deux SQLite historiques ont aussi vérifié le parseur, sans être admis comme preuve pour ce stage. Les portes GPU indépendantes restent celles de [la qualification CRD](RIFE-D1-CRD-QUALIFICATION.md).

## Repli diagnostique A0 seul, sans trace

Le premier lancement du pilote complet a conservé un clone valide et s'est arrêté **avant le lecteur** sur la réserve disque nécessaire aux traces. Ce garde-fou reste inchangé. La commande distincte ci-dessous exige exactement le dossier initial intact (`crd-activation-425-pilot`), le refus disque original, les onze SHA/reçus/dates inchangés et **aucun verdict**. Elle ne clone ni ne retire rien ; elle ajoute uniquement les fichiers `A0-stock-seul.*`, ses réglages et le verdict natif neuf du profil privé. Elle utilise les mêmes verrous, 5 secondes média, le cache seul, env0, le plancher de **2,5 Gio** et un budget de **64 Mio apparents supplémentaires**, 32 Mio au plus par fichier, surveillé pendant le lecteur. Aucune trace ni B possible.

```sh
p=reports/nvidia-stack-upgrade-20261130
python -B "$p/test-rife-crd-stock-a0.py" -q
python -B "$p/run-rife-crd-stock-a0.py" --validate-only
# Uniquement après autorisation et restitution du GPU :
python -B "$p/run-rife-crd-stock-a0.py" --local-authorized
```

Le récapitulatif est `A0-stock-seul.summary.json`. `non-eligible-stock` signifie que le nouveau verdict a retenu `staged=1` ou une fin non fondue : ce témoin est conservé tel quel. `stock-large-declare-sans-trace` ne prouve ni la géométrie réellement lancée ni l'activation CRD ; une future expérience A/B séparée exige toujours son budget et la preuve par trace.

**Résultat du 30/11, RTX 4070 Ti :** 760 images nouvelles sur l'A0, verdict neuf SHA `bc0cabfa7184561902236e4a5664c586cf3dec4660b71263616d799513686080`, `staged=1`, `fused_end=1`. Le chemin choisi n'est pas éligible à la CRD directe. Aucun bras B, aucun profilage et aucun gain mesuré ; le résultat ne réfute pas la CRD sur une forme qui choisirait naturellement la voie large.
