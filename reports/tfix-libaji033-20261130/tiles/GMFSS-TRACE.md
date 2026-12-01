# GMFSS 1080p : sonde privée des formes ordinaires

**Préparée et testée sur CPU seulement.** Aucun noyau, verdict, seuil, choix, présélection ni cache produit ne change. Aucun build CUDA, lien de module ou passage GPU effectué. Les cinq fichiers du patch sont produits par `gmfss_trace_patch.py` à partir des octets exacts du dossier 11.5 (quatre sources épinglées par SHA-256, un en-tête neuf). Ce dossier est une exportation, pas un dépôt Git indépendant. Ne lui appliquer **aucune** modification.

## Ce qui est observable

- Les lignes stderr `KT1` enregistrent l'identité exacte du verdict existant et son SHA-256 : carte, UUID, SM, pilote, runtime CUDA, TensorRT/build, artefact, manifeste, route, seuil, empreinte sources/options/compilateur/architectures, configuration et plans. Le nombre de SM est ajouté. ID distinct par tentative, y compris le second essai de fusion quand les projections directes sont refusées. Ne mélanger ni fichiers de processus différents, ni plusieurs ouvertures.
- Le réglage ordinaire pour la taille réseau de base 960×576 (source 1920×1080, remplie à 1920×1152) détaille FeatureNet, MetricNet et GridNet : indices local et cumulatif, morceau, kind, canaux, dimensions/LD, phases, activation, disposition bloquée, résiduel, bande et forme. `kind` reprend l'enum `rife_native_plan.h` : 0 same, 1 half, 2 image planaire, 3 phase transposée, 4 planes4, 5 shuffle ; `sums` correspond à f16/mixte/f32 dans cet ordre. Les identifiants `from/to/skip` sont propres au réseau.
- Candidats ordinaires : même configuration et décision que le tuner. Trace distincte pour cache revalidé, recherche, parité refusée, lancement indisponible et erreur CUDA. Le témoin mesuré est marqué seulement si son candidat a été joué ; un cache révalidé n'est pas une nouvelle recherche exhaustive. L'unique forme n'est pas chronométrée. Une jumelle cite son origine, sans recopier ses mesures.
- `Bench::time` capture déjà un graphe de trois lancements, avec un lot de chauffe et trois rejeux mesurés par candidat. La sonde copie les trois moyennes post-chauffe en hôte **après** lecture de l'événement existant, sans nouveau lancement, événement, attente ou nouvelle mesure. La décision reste basée sur le **minimum**. `p50_ms` est la médiane des trois **moyennes par rejeu**, pas la médiane de neuf lancements individuels. Les écritures stderr sont faites hors chrono, après le lot de candidats de la forme (la revalidation individuellement) ; ce passage ne mesure pas le temps d'ouverture du produit non instrumenté.
- Le traceur s'arme après la résolution de l'identité de l'essai TensorRT→natif, sur le même fil de chargement. Les routes CUDA direct (sans cet essai), les identités indisponibles, les réglages `KIRARI_AB_*` qui désactivent le cache GMFSS et les autres résolutions ne fournissent pas cette preuve. Pas de table si la sonde ne collecte aucune forme. L'IFNet, GMFlow, les variantes groupées, anneaux et queues ne sont pas des configurations ordinaires : conserver le journal complet pour leurs décisions et les refus d'unité ; ne pas réattribuer leurs temps au gagnant ordinaire.
- Le décodeur conserve le hash du journal, les trois valeurs et les refus. Son format est un diagnostic, **pas** `kirari-tile-samples/v1` et n'est pas accepté par `extract.py structured`. Il n'atteste ni nouvelle parité indépendante ni performance en lecture. L'identité d'un module instrumenté peut changer si le CMake recalcule son empreinte : même plans et modèles, mais indices mélange/formes propres au module privé, jamais renommer ceux du produit pour forcer un hit.

## Vérification et prochain passage

Depuis la racine de Kirari, vérification sans écriture du témoin :

```bash
set -o pipefail
tiles=reports/tfix-libaji033-20261130/tiles
exact=build/chantier-nvidia/upgrade-11.5-20261130/src
python3 -B "$tiles/gmfss_trace_patch.py" "$exact" | patch --dry-run --batch -p1 -d "$exact"
out=$(mktemp -d /tmp/kirari-gmfss-trace.XXXXXX)
c++ -std=c++20 -Wall -Wextra -Werror "$tiles/test_gmfss_trace.cpp" -o "$out/probe"
"$out/probe" 2>"$out/fixture.stderr"
python3 -B "$tiles/gmfss_trace_read.py" "$out/fixture.stderr" >"$out/fixture.json"
jq -e '.runs[0].shapes[0].candidates | .[0].p50_ms == null and .[1].status == "parity" and .[2].min_ms == 0.25 and .[2].p50_ms == 0.5' "$out/fixture.json"
```

Ensuite seulement, sur autorisation : appliquer le patch dans une **autre** copie privée, reconstruire le module Release instrumenté avec ses flags CUDA d'origine et conserver compilateur, empreintes du module et des plans, journaux de compilation et SASS témoin (aucune modification des noyaux attendue). Faire une seule ouverture sous les verrous RTX du chantier, avec le profil 1080p signé de la [qualification GMFSS](../../lot4-gmfss-qualification-guide.md), plans présents et pas de fichier `.formes` préexistant pour l'identité privée. Reprendre le lanceur et son environnement exacts ; ne pas reprendre `--work-height=360` du test 11.5 court. Dans ce profil isolé, le noyau de la commande est :

```bash
KIRARI_AB_GMFSS_TRACE_TILES=1 timeout --kill-after=10s 120s "$KIRARI_PRIVE" play "$CLIP_1080P" \
  --motion=gmfss --rife=2 --gmfss-native --trt-cache-only --no-scene-map \
  --mute --no-resume --seconds=2 --debug --sdr --data-dir="$CONFIG_PRIVE" \
  >"$out/open.stdout" 2>"$out/open.stderr"
sha256sum "$out/open.stdout" "$out/open.stderr" >"$out/open.sha256"
python3 -B "$tiles/gmfss_trace_read.py" "$out/open.stderr" >"$out/open.diagnostic.json"
```

Avant d'interpréter : clip 1920×1080 à 23,976, GMFSS réellement ouvert sans RIFE de repli, `FeatureNet` + `MetricNet` + `GridNet` présents, dimensions du banc cohérentes, aucune construction de plan, et décision native/refus textuel pour chaque unité. Dans un profil chaud, consigner l'origine `cache` ; une répétition de médiane par candidat ou un ABBA d'ouverture exige ensuite un protocole distinct et un témoin non instrumenté.
