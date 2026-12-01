# Qualification privée du certificat GMFSS 11.5

Ne pas appliquer au stable 11.3. Candidat = 6a7fe551 + patch pile 11.5 + `gmfss-certified115-candidate.patch`
 (+ éventuels patches DRBA, dont `drba-backend-integration-candidate.patch`). Le module doit être construit
 en Release contre CUDA 13.5, TensorRT 11.5 b63, roue exacte et constructeur brut. Le producteur ci-dessous
 appelle le vrai `TrtexecBuilder` candidat et calcule réellement les deux noms de cache ; il ne renomme pas
 le plan de démonstration CLI. Les deux programmes privés ont été compilés hors GPU ; pas encore exécutés.

## 1. Production sous verrou (racines existantes, destinations neuves)

```bash
set -euo pipefail
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
private=/tmp/kirari-gmfss-certified115.58XERo
runtime="$root/build/chantier-nvidia/upgrade-11.5-20261130/runtime-exact"
model=/tmp/kirari-gmfss-conv-cache-final-20261129/profil/.cache/kirari/modeles/gmfss_fortuna_union_fusion-1920x1152-t2-8b50ad681f7c32ec.onnx
prior=/tmp/kirari-gmfss-reuse-abba.KKBK3Q
seed="$root/build/chantier-nvidia/gmfss-fusion-oracle-20261129/warm.cache"
out="$root/build/chantier-nvidia/upgrade-11.5-20261130/gmfss-cert-producer"
test ! -e "$out"
mkdir "$out"
exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for name in kirari trtexec nvcc; do rc=0; pgrep -x "$name" >/dev/null || rc=$?; [[ $rc == 1 ]] || exit 75; done
env LD_LIBRARY_PATH="$runtime" "$private/produce-certified-fusion" "$model" "$out/cache" "$runtime" "$seed" |& tee "$out/producer.log"
local_plan=$(sed -n 's/^LOCAL=//p' "$out/producer.log")
portable=$(sed -n 's/^PORTABLE=//p' "$out/producer.log")
test -f "$local_plan"; test -f "$local_plan.sha256"
test "$(stat -c %s "$local_plan")" -le 67108864
grep -F 'plan portable : ' "$out/producer.log"
sha256sum "$local_plan" "$seed" > "$out/producer.sha256"
```

Le producteur vérifie modèle, semence, constructeur, classe GPU/SM/TRT/CUDA, SHA de la bibliothèque
effectivement chargée et l'Inspector contextualisé. La semence est copiée sous le namespace de recette
certifié, reste privée et doit être intacte ; le builder ne reçoit jamais son fichier original. Si l'identité
ou l'Inspector ne concordent pas, aucun plan local qualifié ne doit être publié. Le constructeur produit son
plan dans un staging avec garde, et le producteur journalise `plan portable`. Il s'agit du builder de
production (préchauffage + retry habituel), pas du CLI strict `--errorOnTimingCacheMiss` déjà qualifié ;
l'oracle de ce nouveau plan est donc impératif.

## 2. Oracle indépendant (sur ce NOUVEAU plan, avant association au paquet)

```bash
[[ $(sha256sum "$prior/oracle/out.f32" | cut -d' ' -f1) == 69742bfc1a3486dde0944d896c6c672a59000927f42f34f24b84c305132332ca ]]
[[ $(sha256sum "$prior/oracle/out-trt113.f16" | cut -d' ' -f1) == 1e7db161aaa5bc7a3ff985a80fc95d35ad5833016193674d1f778f712387e7f6 ]]
[[ $(jq '.inputs|length' "$prior/oracle/oracle.json") == 9 ]]
input_spec=""
while IFS=$'\t' read -r name hash; do
  path="$prior/fusion-inputs/$name.f16"
  [[ $(sha256sum "$path" | cut -d' ' -f1) == "$hash" ]]
  [[ -z $input_spec ]] || input_spec+=,
  input_spec+="$name:$path"
done < <(jq -r '.inputs|to_entries[]|[.key,.value.sha256]|@tsv' "$prior/oracle/oracle.json")
mkdir "$out/infer"
(cd "$out/infer"; env LD_LIBRARY_PATH="$runtime" "$runtime/trtexec" --loadEngine="$local_plan" --loadInputs="$input_spec" --warmUp=0 --duration=0 --iterations=1 --dumpRawBindingsToFile > "$out/infer.log" 2>&1)
shopt -s nullglob
candidate=("$out/infer/"*.output.*.raw)
[[ ${#candidate[@]} == 1 ]]
python3 - "$prior/oracle/oracle.json" "$out/infer" <<'PY'
import hashlib, json, pathlib, sys
manifest = json.load(open(sys.argv[1]))
paths = list(pathlib.Path(sys.argv[2]).glob('*.input.*.raw'))
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
assert len(paths) == 9 and sorted(map(sha, paths)) == sorted(x['sha256'] for x in manifest['inputs'].values())
PY
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
"$py" "$root/build/chantier-nvidia/gmfss-fusion-oracle-20261129/fusion_compare.py" --oracle "$prior/oracle/out.f32" --baseline "$prior/oracle/out-trt113.f16" --candidate "${candidate[0]}" --out "$out/compare.json"
```

Exiger `valid=true`, seuils inchangés ≥73 dB par canal et garde max/p99, sorties finies, et noter le SHA de sortie
et de l'Inspector. Vérifier les neuf copies d'entrées émises par trtexec contre les hashes du manifeste oracle
comme dans le script `run-gmfss-115-raw-cli.sh`. Aucun raccourci « le seed était vert » ne remplace cet oracle.

## 3. Véritable import via module candidat (pas de signature de release)

Préparer un dossier module + vendor wheel exact, sans toucher l'installation du lecteur. `module` = chemin absolu
du nouveau `kirari_backend_tensorrt.so` construit avec le patch complet ; `module_dir` contient les DLL/SO du
runtime installé exact autorisé. Le programme `import-certified-fusion` appelle le point d'entrée ABI
`kirari_backend_create_prebuilt_v1` avec une liste de confiance synthétique ; ce n'est pas une preuve de
signature du lecteur. Les tests app existants doivent vérifier indépendamment la signature/révocation.

```bash
plan_sha=$(sha256sum "$local_plan" | cut -d' ' -f1)
plan_size=$(stat -c %s "$local_plan")
env LD_LIBRARY_PATH="$module_dir" "$private/import-certified-fusion" "$module" "$out/import-cache" "$model" cache-only "$portable" "$local_plan" "$plan_sha" "$plan_size" |& tee "$out/import.log"
env LD_LIBRARY_PATH="$module_dir" "$private/import-certified-fusion" "$module" "$out/import-cache" "$model" cache-only |& tee "$out/reuse.log"
# Cache neuf, même en mode normal, sans liste : refus FieldMissing, aucun trtexec/plan publié.
if env LD_LIBRARY_PATH="$module_dir" "$private/import-certified-fusion" "$module" "$out/missing-cache" "$model" normal; then exit 1; fi
# Cache neuf, reçu invalide : refus, aucun trtexec/plan publié.
if env LD_LIBRARY_PATH="$module_dir" "$private/import-certified-fusion" "$module" "$out/invalid-cache" "$model" normal "$portable" "$local_plan" "$(printf '%064d' 0)" "$plan_size"; then exit 1; fi
```

Contrôler `REUSED=0` à l'import, puis `REUSED=1` et la vraie garde contextualisée à la reprise, empreintes du
plan importé identiques à celles du producteur, absence de timing cache et de lancement du constructeur ;
les deux derniers appels doivent échouer. Répéter l'import avec le builder physiquement absent d'un **dossier
privé distinct** (ne supprimer aucun fichier réel). Vérifier un cache certifié corrompu, ainsi que le refus
runtime tar b63 différent. Le patch de revue doit journaliser la bibliothèque réellement chargée (`dladdr`)
et le SHA attendu de la roue `cb9bfff609c289d349c4782dedd16d38f4bb5417c444c62acba45ba80fb99268`.
Ce parcours ne doit pas modifier les clés des autres classes/graphes.

## 4. Préparation d'un manifeste NON signé (jamais intégré à une release par ce runbook)

Après module réel et oracle verts, seulement :

```bash
python3 "$root/tools/release/make_prebuilt_bundle.py" create --tag v0.13.0 --out "$out/prebuilt-unsigned" "$portable=$local_plan"
```

Vérifier le tag réellement choisi avant toute future signature. Ne pas créer de signature ni publier ici.
Le lecteur doit refuser ce dossier non signé ; un test de signature de fixture n'autorise pas un artefact
public. La signature de production, la redistribution du plan et l'intégration au paquet restent des décisions
du propriétaire après qualification de la chaîne, pas des effets de ce banc.
