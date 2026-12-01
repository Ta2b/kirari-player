# GMFSS — isoler le réemploi FeatureNet, 29 novembre 2026

## Preuve et limite du banc export

`/tmp/kirari-gmfss-export-reuse-20261129/` : 47 PTS concordants, 11 paires et 11 fusions de chaque côté, 10 reprises contre 0. L'identité bit à bit reste **rouge**, PSNR relatif 70,13 dB. Ce n'est pas un test contrôlé de la seule reprise : dans chaque processus, trois chargements des moteurs font leur propre sélection chronométrée des variantes natives. Les routes changent même entre chargements du même bras.

| Dernier chargement avant export | Avec reprise | Sans reprise |
|---|---|---|
| FeatureNet | f16 | f16 |
| MetricNet | f16 | f16 et tête f32 |
| GMFlow | TensorRT (natif 39,3 dB, seuil 45) | TensorRT (idem) |
| Fusion | lignes 0/1/2 f16, queue f16 | lignes 0/1/2 f16, queue f16 et tête f32 |

Sources : `reuse.log:354,355,385`, `no-reuse.log:354,355,387` ; premiers et deuxièmes chargements : lignes 58–91 et 228–260. Les réglages fins des convolutions natives peuvent également varier. Relancer l'export jusqu'à retrouver les mêmes noms de routes ne garantit donc pas le même calcul. Une option qui force seulement la précision n'est pas suffisante et éviterait incorrectement l'autovalidation de production.

## Expérience discriminante proposée

`tools/bench/gmfss_same_route.cpp` est un banc indépendant du produit : un backend, un unique chargement de `GmfssPairEngine`, même route native sélectionnée une fois par la porte existante, même moteur TRT de flot et mêmes poids. Aucun changement à GMFSS, ni seuil déplacé, ni optimisation du chantier en pause. Le backend ancien est refusé sur son ABI/empreinte/capacité cache-only ; un moteur absent est refusé sans constructeur. Le journal doit attester paire native et flot TensorRT.

- Trois vraies images consécutives A, B, C (RGB planaire FP16), mêmes octets dans toutes les passes, rembourrage de production `KernelOps::gmfss_frames` vers 1920×1152.
- AB frais puis BC frais (oracle exact interne), AB frais puis BC avec alias des trois sorties FeatureNet B de AB en entrée A de BC (comme le lecteur), répétés en ABBA, puis AB frais → BC reprise avec copie D2D distincte (contrôle de l'alias). Le même objet conserve tous les choix de calcul, pas seulement la précision globale. Pas de nouveau réglage d'exécution.
- Comparer chaque mot de chacune des 14 sorties FP16 de BC : `half0/1`, six caractéristiques, six mouvements (métrique comprise). Vérifier l'absence de NaN/Inf et empoisonner les sorties à chaque passe pour détecter une écriture manquante. Les sorties reprises aliasent les allocations B de la paire précédente ; les autres sont disjointes. En frais, les trois caractéristiques de B calculées en AB et BC doivent déjà être bit-identiques. A/A doit être exact avant d'interpréter A/B.
- Exiger exactement 7 appels paire native frais, 2 avec « A reprise sans copie », 1 avec « A reprise » (copie). L'annonce `Engine::next_gmfss_pair` doit également répondre vrai pour les deux formes de reprise et faux entre séquences. Ces compteurs ne se déduisent pas du PSNR. Un retour 0 exige les 14 rôles exacts et les compteurs exacts, 1 = désaccord, 2 = expérience inapplicable/refus.

Le banc synchronise les passes et relit les données sur l'hôte : c'est un test d'identité, **pas un chrono** de la lecture ni du GPU. L'extraction FFmpeg est uniquement une source indépendante, elle ne prétend pas reproduire l'étape couleur HDR du lecteur. Les plans réutilisés sont ceux de la campagne SDR 1080p. Il ne compare pas la qualité absolue à FP32 (la porte existante native est conservée), ni la fusion/splat, ni l'export complet. En cas de succès, le test suivant est une paire + consommateur fusion sur les deux chemins avec **le même objet fusion** et les mêmes instants, incluant un A/A pour les accumulations atomiques des soft-splats. Si A/A est non bit-identique, conserver ce résultat : l'export bit reste non prouvé. Si A/B est non bit-identique alors qu'A/A est exact, analyser le premier rôle divergent, sans baisse de seuil.

## Reproduction (Linux, sous verrou GPU, hors campagne concurrente)

À partir de la racine, le module et l'empreinte doivent venir du **même** build Release. L'empreinte suivante est extraite du fichier de compilation réel, pas recopiée d'un autre commit. Répertoire sortie neuf ; pas de réécriture des essais export précédents.

```bash
build="$PWD/build/chantier-nvidia/release-nvidia"
module="$build/src/gpu/cuda/backend/kirari_backend_tensorrt.so"
trial="$(mktemp -d /tmp/kirari-gmfss-same-route.XXXXXX)"
boundary="$(python - "$build/compile_commands.json" <<'PY'
import json, shlex, sys
entries = json.load(open(sys.argv[1]))
item, = [d for d in entries if d['file'].endswith('/tensorrt_backend.cpp')]
args = item.get('arguments') or shlex.split(item['command'])
flag, = [a for a in args if a.startswith('-DKIRARI_BOUNDARY_HASH=')]
print(flag)
PY
)"
/usr/bin/c++ -O2 -DNDEBUG -std=c++23 "$boundary" -I"$PWD/src" \
  -isystem /opt/cuda/targets/x86_64-linux/include \
  -isystem /opt/cuda/targets/x86_64-linux/include/cccl \
  tools/bench/gmfss_same_route.cpp -o "$trial/gmfss_same_route" \
  -L/opt/cuda/targets/x86_64-linux/lib -lcudart_static -ldl -lrt -pthread
python tools/bench/gmfss_same_route_inputs.py \
  build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv \
  "$trial/inputs" --first 2 > "$trial/inputs.log"
profile=/tmp/kirari-gmfss-lot4-20261128-sdr-v2/profil/.cache/kirari
manifest="$profile/modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7.gmfsspair"
read -r model_sha _ < <(sha256sum "$manifest")
sha256sum "$module" "$manifest" "$trial/gmfss_same_route" > "$trial/build.sha256"
set -o pipefail
"$trial/gmfss_same_route" "$module" "$profile/engines" "$manifest" "$model_sha" \
  "$trial/inputs/A.f16" "$trial/inputs/B.f16" "$trial/inputs/C.f16" 2>&1 | tee "$trial/run.log"
```

Garder également l'identité du GPU, CUDA, TensorRT, le `inputs.json` (PTS entiers, timebase, empreintes, ordre plans RGB, matrice/plage de source), les reçus des deux plans réellement résolus (paire entière et flot) et le journal des réglages de l'unique route. Si le triplet demandé contient des dessins exactement identiques, faire un nouveau dossier et choisir explicitement `--first` à un autre instant du même plan, sans suppression du premier refus. Le banc n'a pas été compilé/exécuté pendant les chronos GPU du chantier ; validation matérielle restante.

## Rejeu matériel exact 29/11, 02:35

Le banc C++ a compilé exit0 avec `KIRARI_BOUNDARY_HASH=0x51401715dace21f2ULL`. Le module figé du témoin ca7 (`build/chantier-nvidia/release-ca7-baseline-20261129/kirari_backend_tensorrt.so`, SDK TensorRT 11.3) a été chargé une seule fois, plans en cache uniquement. Triplet M3 réel déjà attesté (`lot3-gmflow-m3.AEiSBV/triplet/inputs.json`, `first=13`, PTS source 542/584/626 avec timebase du manifeste), aucune réextraction ni nouvelle recette.

GPU exit0 : route paire native attestée, les **14 sorties bit-identiques** sur fresh/alias/alias/fresh/copie ; compteur attendu 7/2/1 (inclut chauffes et A:B), compteur observé exact. Le profil commun donne p50 25,55 ms fresh, 22,41 ms alias sans copie et 22,85 ms copie D2D (7/2/1 observations, p95 fresh 27,80 et alias 23,76 ms). La réutilisation est donc démontrée sans écart de sortie **sur cette route**, mais le petit nombre d'échantillons interdit de conclure à un gain stable de chaîne. Aucun seuil changé ; l'export Auto antérieur rouge et la lecture sous le débit cible restent distincts.

Preuves `build/chantier-nvidia/lot4-gmfss-same-route-20261129/{build.log,build.sha256,run.log,telemetry-before.csv,telemetry-after.csv}` + manifeste triplet et plans cache exacts loggués. GPU RTX 4070 Ti, pilote 620.70.06, 36,78→43,95 °C. Pas de promotion de nouvelle recette.
