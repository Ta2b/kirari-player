# RIFE 4.25 · diagnostic privé des formes

**Module privé Release RC11 construit sur CPU, prêt pour une collecte.** Le générateur épingle neuf
fichiers du RC11 et produit deux modifications hôte et un en-tête. Le module enregistre les scores du
réglage existant et utilise une empreinte de verdict propre à la sonde.

- Avec `KIRARI_AB_RIFE425_TRACE_TILES=1`, seule la recherche fraîche TensorRT→natif du RIFE 4.25 distribué
  est tracée, pour 1920×1088 remplis : manifeste nommé par le modèle et l'empreinte source, six morceaux
  vérifiés et réductions 8/8/4/2/1. Un verdict déjà tenu, CUDA direct, Lite ou une autre résolution ne
  produisent pas de trace. Les couches reprises à l'intérieur de l'échelle de précision ne sont pas
  recomptées. Aucun comportement du cache existant n'est forcé.
- Chaque recherche indique morceau (0 encodeur, 1–5 blocs), couche, dimensions d'entrée/sortie, canaux
  originaux et rembourrés, LD, phases, résiduel, activation, type et sommes. Les sommes sont 0 f16,
  1 mixtes, 2 f32 ; le type 0 pas 1, 1 pas 2, 2 image planaire, 3 transposée de bloc, 4 sortie planaire
  de l'encodeur. Les candidats distinguent tuile KC/CT, lignes, K découpé, avance des poids, bandes,
  encodeur compact et résiduel résident. Seuls ceux qui atteignent `Bench::time` sont relevés.
- `score_ms` est **le minimum des trois moyennes** de trois lancements par rejeu CUDA Graph, après un
  rejeu de chauffe, repris bit pour bit depuis `Bench::Timing::ms`. Ce n'est ni une médiane, ni le temps
  du premier lancement, ni le temps en lecture. Le candidat résident a son propre score, comparé avec la
  référence K32 existante ; la forme ordinaire garde le sien. Refus de parité, absence de lancement
  et erreur de chrono restent distincts. La forme de référence la plus simple reste éligible même si
  `differs` a été signalé, comme dans le tuner. `winner` est l'index du premier meilleur candidat
  admissible de **cette couche**, pas une décision de route ni une validation de la vidéo.
- Les lignes hôte bornées sont émises **après** les comparaisons de la couche, sans événement, lancement,
  synchronisation ou attente CUDA supplémentaire. Les écritures peuvent néanmoins changer le temps
  d'ouverture et l'état de la carte entre couches. `trial_ok` indique un retour de l'essai sans erreur,
  pas « natif retenu » : rapprocher le journal du verdict effectif. Aucun résultat KR425 ne doit servir de
  table ou être partagé avec le cache du lecteur ; le format n'est pas accepté par `tiles/extract.py`.
- L'identité recopie l'identité du verdict (carte, UUID, SM, pilote, artefact, empreinte courte et seuil) et
  ajoute les empreintes des morceaux, le nombre de SM et les identifiants CUDA/TensorRT disponibles. Elle
  n'authentifie ni les plans réellement chargés ni les options de compilation : joindre les preuves de la
  recette et le hash du module privé au journal. L'empreinte courte du verdict change avec la recompilation
  des sources instrumentées : ne pas réutiliser les verdicts du témoin ni substituer son identité.

## Vérifications reproductibles sans GPU

Depuis la racine de Kirari (Bash) :

```bash
set -o pipefail
p=reports/tfix-libaji033-20261130/rife-tile-telemetry
exact=build/chantier-nvidia/upgrade-11.5-20261130/src
python3 -B "$p/test_trace.py"
clang-format-20 --dry-run --Werror "$p/trace.h" "$p/test_trace.cpp"
python3 -B "$p/make_patch.py" "$exact" |
  patch --dry-run --batch --fuzz=0 -p1 -d "$exact"
```

Quatre tests couvrent l'identité échappée, l'absence de trace sans activation, les deux scores
ordinaire/résident, le refus de la forme la plus rapide, les scores absents et le rejet d'un gagnant
non mesuré ou d'une trace incomplète. Le code C++ hôte réellement embarqué par le patch est compilé
avec `-Wall -Wextra -Werror` ; les deux unités de l'export ne sont pas compilées par ce test.

## Module privé Release

[`build_probe.py`](build_probe.py) prépare le module `841d06f6…` avec les sources publiées
`fb6b1b58d4d3054904bbaff3ec60e23b322b2168` et les commandes Release du build 11.5.0.63. Les deux
unités modifiées compilent en mode avertissements fatals. La seule TU CUDA reconstruite ne contient
aucune fonction GPU SM89, côté témoin comme côté sonde. Les 37 autres membres de l’archive CUDA sont
réemployés après vérification des octets. L’empreinte GMFSS est recalculée car sa liste CMake inclut
`rife_native_net.cu`. Le lien réutilise la version source GMFSS de RC11 et donne les mêmes exports ELF
que le témoin. Le chargeur CPU et `kirari --version` passent dans le stage privé. Voir le [reçu](rc11-probe-v2/receipt.json).

```bash
p=reports/tfix-libaji033-20261130/rife-tile-telemetry
python3 -B "$p/run_probe.py" "$p/rc11-probe-v2"
# Pour reconstruire dans un nouveau dossier au besoin
python3 -B "$p/build_probe.py" "$p/rc11-probe-rebuild"
```

## Collecte sous les verrous RTX

Le prévol CPU vérifie le stage, le modèle RIFE 4.25, l’extrait SNK et les 11 plans du passage connu à
1080p. Le lanceur reproduit la recette 1080p→4K avec RIFE ×7 pendant deux secondes affichées et exige
la forme RIFE 1920×1088. Il prend les deux verrous, vérifie la RTX 4070 Ti et son pilote de référence,
clone le cache par reflink et retire les verdicts RIFE dans ce clone. Au retour, il vérifie les plans
et les poids, la route chargée et le lien entre le nouveau verdict et la trace. Le délai lecteur est borné
à 120 secondes. Au créneau GPU réservé, depuis la racine :

```bash
p=reports/tfix-libaji033-20261130/rife-tile-telemetry
python3 -B "$p/run_probe.py" "$p/rc11-probe-v2" --gpu "$p/trace-rc11-v1"
```

Le relevé strict a refusé le contexte KWin. Le passage privé sous bureau actif a d'abord ouvert la bonne recette 1920×1088 mais n'a écrit aucune trace. Le garde du nom du modèle contenait un caractère superflu après son suffixe à 16 chiffres. La version v3 corrige ce garde, sans changer l'algorithme de choix des tuiles. Le mode explicite `--desktop-diagnostic` ne permet que le contexte KWin et conserve le contrôle des plans, des verrous et des empreintes. Ses temps servent uniquement à lire les choix locaux de la sonde.

```bash
python3 -B "$p/build_probe.py" "$p/rc11-probe-nouveau"
python3 -B "$p/run_probe.py" "$p/rc11-probe-nouveau" \
  --gpu "$p/trace-rc11-desktop-nouveau" --desktop-diagnostic
```

Le premier relevé complet comporte **171 choix de couche** et **2 822 configurations admissibles**. Les 171 couches se ramènent à 63 signatures en omettant les identifiants de couche et de morceau. Trois signatures ainsi regroupées ont plusieurs gagnants. Sur les 166 couches avec plusieurs candidats, le second est à moins de 3 % du premier dans 86 cas. La médiane de l'écart vaut 2,92 %. Cette observation justifie de mesurer la stabilité d'une présélection courte et d'inclure l'identité de la couche si elle change le choix. [Rejeu instrumenté](trace-rc11-desktop-v2/summary.json) · [Analyse des choix](trace-rc11-desktop-v2/selection-diagnostic.json)

Le deuxième relevé reprend les mêmes six poids et les mêmes signatures de couche. Le premier choix se répète sur **156 / 171** couches. Le candidat retenu dans un passage figure parmi les deux premiers de l'autre dans **170 / 171** cas et dans ses trois premiers dans **171 / 171** cas, dans les deux sens. L'expérience donne un candidat à tester pour raccourcir la recherche au démarrage. La comparaison d'une présélection au balayage entier, à parité et avec repli, reste à exécuter. [Comparaison des rangs](trace-rc11-desktop-v3/rank-comparison.json)

## Présélection privée en ABBA

`generate_shortlist.py` produit 483 configurations de base à partir du premier relevé et vérifie que le second retrouve un équivalent du gagnant pour les 171 couches. Le module privé RC11 tient compte de l'identité de la carte, de l'artefact, des six morceaux, de la forme et des configurations permises par le moteur. Il effectue toujours la passe de référence de chaque couche, teste les variantes présélectionnées et conserve les gardes de fidélité. Le code reprend l'exhaustif dès qu'une liste compatible manque ou qu'aucune de ses options ne passe. Un repli global couvre aussi le refus de la chaîne. Le cache de verdict sépare les deux modes. [Génération](shortlist-generated-v1/generation.json) · [Surcouche](shortlist_overlay.py) · [Module Release](rc11-shortlist-v2/receipt.json)

```bash
p=reports/tfix-libaji033-20261130/rife-tile-telemetry
python3 -B "$p/build_probe.py" "$p/rc11-shortlist-nouveau" --shortlist
for arm in a1 b1 b2 a2; do
  choix=(--desktop-diagnostic)
  if [[ $arm == b* ]]; then choix+=(--shortlist); fi
  python3 -B "$p/run_probe.py" "$p/rc11-shortlist-nouveau" \
    --gpu "$p/trace-shortlist-nouveau-$arm" "${choix[@]}"
done
```

Sur le passage 1920×1088, les quatre lectures instrumentées sous KWin utilisent le même module et les mêmes plans. Les deux passages présélectionnés acceptent 171/171 couches et n'utilisent aucun repli. La médiane de recherche passe de **5,45 à 4,43 s** (−18,7 %). Le nombre de configurations chronométrées, y compris les essais résidents, passe de **2 822 à 618**. Le temps global du processus, lecture incluse, passe de 10,71 à 9,54 s.

Les quatre passages passent le seuil interne de 45 dB à **48,5 dB**. Le balayage entier retient une tête FP32 au bloc 3 et la présélection une tête FP16. Cette différence demande une comparaison indépendante avant intégration. Le test relève le temps de démarrage sous bureau actif, avec instrumentation. Le gain de débit en lecture et le repli forcé côté GPU restent à mesurer. [ABBA et provenances](shortlist-abba-v1.json)

Un passage réussi fournit des scores observés sur cette carte, les choix par couche et l’issue du
réglage natif. Il faudra une parité indépendante puis un ABBA non instrumenté, à recette et qualité
constantes, pour décider si une présélection raccourcit l’ouverture.
