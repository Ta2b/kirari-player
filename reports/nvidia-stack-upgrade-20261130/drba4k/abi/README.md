# Import ABI privé du compact DistilDRBA 4K 11.5 certifié

**Aucun GPU exécuté par ces fixtures lors de leur préparation.** Aucun changement à la pile stable, aucun
cache utilisateur modifié, aucun paquet signé, aucune publication. Le module candidat exact est celui du
stage `cert-exact-stage/stage`, SHA-256 `bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4`.
Le fichier du plan strict B (12 015 780 octets, SHA `17d405f5e76b44230be004cf35e8d0a61c11d4f3ed356d849ec391fe6ef4104d`)
est déjà qualifié par le builder brut et le seed strict aux deux étapes 3/0, l'Inspector, les trois sorties
indépendantes et les deux cycles ABBA. Il n'est pas construit une seconde fois : le builder usuel de Kirari
ne fournit pas `--errorOnTimingCacheMiss` et peut réessayer sans seed. Cette qualification teste donc la
chaîne **de réception du vrai plan strict par le vrai module livré**, pas un build froid du produit ni une
reconstruction non stricte.

## 1. Recompiler les fixtures sans GPU, sans modifier le build

```bash
set -euo pipefail
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
d="$root/build/chantier-nvidia/upgrade-11.5-20261130"
b="$d/build"
r="$root/reports/nvidia-stack-upgrade-20261130/drba4k/abi"
w=$(mktemp -d /tmp/kirari-drba115-abi.XXXXXX)
# Empreinte de frontière des compile_commands.json du candidat intégré ; ne pas reprendre celle du stable.
hash=0xf0c8ed2b280f0543ULL
flags=(-O2 -std=c++23 -Werror -Wall -Wextra -Wpedantic -Wno-missing-field-initializers
       "-DKIRARI_BOUNDARY_HASH=$hash" -I"$d/src/src")
g++ "${flags[@]}" -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT -isystem /home/ta2b/ajp-deps-main/include \
  "$r/identity.cpp" "$b/src/prepare/libkirari_prepare.a" "$b/src/core/libkirari_core.a" \
  /usr/lib/libz.so "$b/src/gpu/ir/libkirari_gpu_ir.a" "$b/src/kernels/libkirari_kernels.a" \
  "$b/src/core/libkirari_core_log.a" /home/ta2b/ajp-deps-main/lib/libspdlog.a -o "$w/identity"
g++ "${flags[@]}" "$r/import.cpp" -ldl -o "$w/import"
```

L'outil CPU `identity` appelle réellement `read_model` et `plan_build` du candidat. Il vérifie le graphe
exact et les deux entrées `pair01` et `pair12`, fixe la recette classique plus namespace Drba4k115,
l'empreinte du constructeur, le runtime et le device. L'UUID de la session provient des logs ABBA
(`734b8f77-0247-bd1e-82eb-5a94bb031e31`), pas d'un appel GPU. Le vrai nom local doit correspondre à celui
retourné par le module. Le portable est indépendant de l'UUID, et diffère des noms générique et classique
non certifié. `import` ne fabrique aucun reçu : il vérifie ABI et layout, passe une liste de confiance
synthétique à `kirari_backend_create_prebuilt_v1`, puis fait `build`, `load` et vérifie les deux liaisons
et la sortie `out`. Le module exécute ses propres gardes.

## 2. Preuve CPU (déjà verte)

```bash
module="$d/cert-exact-stage/stage/kirari_backend_tensorrt.so"
bash "$r/run.sh" verify "$w" "$module" "$w/verify-neuf"
```

Vérifie les huit membres NVIDIA, le modèle, le seed B, les preuves B/strict, les journaux stricts, les
sorties exactes, le rapport ABBA, et le contre-exemple C. L'exécution réelle CPU a été faite dans
`/tmp/kirari-drba115-abi.ZG0ZGS/verified`, exit 0. Identités :

- Local : `aji-v3-7148e939e312b729e8ac7f6459d72cbeca44cd2b329c87fef57d15d2b8f4ebd2.engine`.
- Portable : `kirari-prebuilt-v1-e0fcb9ce3e81e64c2bd9a76f6790749999bf71db0162bc6aaf75b95beca5d45d.engine`.

Le script verrouille ces preuves précises : une nouvelle reconstruction strict B pouvant différer en
octets exige une nouvelle vérification/oracle/ABBA, jamais l'édition silencieuse de leurs hashes.

## 3. Test GPU futur, exclusivement dans un cache privé neuf

```bash
# Une fois le créneau GPU autorisé et libre. Ne pas prendre les verrous en amont : le script les prend.
out="$d/drba-cert-abi-run"
bash "$r/run.sh" import "$w" "$module" "$out"
```

Critères : import normal froid sans trtexec adjacent `REUSED=0`, nom local exact, reçu et SHA du plan ;
reprise sans liste `REUSED=1` et garde Inspector/deux mires réexécutée, puis reprise cache-only explicite.
Les sources privées de paquet portent le **vrai basename portable**, obligatoire pour la lecture sûre de
Kirari ; ce sont de vraies copies, pas des liens. Les runtime NVIDIA sont liés en lecture seule pour éviter
1,4 Go de duplication. Les modules sont des vraies copies dans les deux dossiers privés ; pas de suppression
de trtexec dans l'installation ou les arbres de build.

Négatifs en mode normal, avec vrai trtexec adjacent et runtime exact : absence de plan, identités générique
et classique non certifiée, SHA ou taille mensongère, plan C réel (mêmes entrées mais garde refusée), copie
de cache certifié tronquée. Exiger les codes attendus et aucun builder/timing cache ni nouveau plan.
Le plan C n'est jamais intégré à un manifeste ; une entrée de liste de confiance synthétique est injectée
uniquement pour démontrer que le module refuse un plan numériquement non qualifié.

Option supplémentaire : répéter hors build un appel au module avec le vrai runtime tar 11.5 b63 qui a un
SHA différent de la roue. Il doit refuser la classe certifiée avant toute tentative de builder (si le
runtime n'est pas chargeable, relever séparément l'échec de chargement : ce n'est pas une preuve de garde).

## 4. Manifeste exclusivement privé, non signé

Après la réussite réelle de l'ABI, pour tester la forme du paquet :

```bash
export TAG=vX.Y.Z # remplacer par le tag autorisé du lecteur, jamais inventer un tag de release
artifact=$(sed -n 's/^ARTIFACT=//p' "$out/cold.log")
portable=$(sed -n 's/^PORTABLE=//p' "$out/identity.log")
test -f "$out/result"
python3 "$d/src/tools/release/make_prebuilt_bundle.py" create --tag "$TAG" --out "$out/unsigned" "$portable=$artifact"
test ! -e "$out/unsigned/plans.toml.sig"
```

Cet outil de fixture ne signe et ne stage rien. La validation de la signature/révocation du lecteur reste
distincte de l'injection ABI de la liste synthétique. Le plan importé doit rester non public ; le test
privé ne déroge pas à la provenance de release, aux autorisations NVIDIA, ni à la politique normale du
fabricant de bundle. Le seed de compilation et les caches privés ne sont jamais transférés.
