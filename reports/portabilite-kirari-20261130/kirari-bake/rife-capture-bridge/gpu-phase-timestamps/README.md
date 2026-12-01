# Horodatages Vulkan du rejeu Slang et NCNN

Le SDK privé livre `NCNN_BENCHMARK=0`. La sonde charge les appels existants de NCNN et insère les horodatages dans le command buffer que `submit_async` matérialise puis soumet. Le contexte emprunté désactive les descripteurs poussés, ce qui fixe où débute cet enregistrement. L’attente timeline de NCNN couvre toutes les étapes de la soumission. Le premier marqueur est posé après la réinitialisation des requêtes, et le second après les commandes de la phase. Les résultats se lisent sans attente supplémentaire, après le `wait_async` existant.

Le signal timeline et le nombre total de groupes relient chaque durée au reçu de la chaîne. Pour le chemin NCNN, les phases distinctes couvrent RIFE, chaque groupe de partitions SPAN et le warp. Quand le cache garde les deux extrémités, RIFE et le warp sont dans le même command buffer. Un troisième marqueur avant le dernier dispatch donne alors une estimation de leur séparation, sous réserve de confirmer la grille du warp. Le marqueur de séparation relève l’étape COMPUTE.

Le SPAN Slang s’enregistre dans un autre contexte Kirari sur la même file. Le script donne son intervalle entre la fin de RIFE et le début du warp, y compris les espaces de soumission et d’ordonnancement. La lecture P010, la présentation et la cadence du compositeur ont leurs propres reçus. Pour un temps isolé du SPAN Slang, le point de mesure est le command buffer persistant de `SpanPass`, avec un relevé avant son prochain rejeu qui réinitialise les requêtes.

## Construire et lire un rejeu instrumenté

```bash
p="$PWD/reports/portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/gpu-phase-timestamps"
async="$PWD/build/kirari-bake/rife-async-sdk-v2"
sdk=/tmp/kirari-ncnn-adopt-src/rife-install
base="$PWD/build/kirari-bake/rife-motion-runtime"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -shared -fPIC -fvisibility=hidden -isystem "$async/include" -isystem "$sdk/include" \
  -isystem "$sdk/include/ncnn" "$p/ncnn_phases.cpp" -ldl -pthread \
  -o "$base/ncnn-phase-timestamps.so"
```

Reprendre le rejeu sous les mêmes verrous. Le JSON exige un horodatage pour chaque soumission NCNN attendue et les mêmes totaux de groupes. La scission du command buffer mixte requiert une dernière grille de warp de 32 400 groupes sur cette fixture.

```bash
timeout -k 5s 100s env SDL_VIDEODRIVER=wayland \
  LD_PRELOAD="$base/ncnn-phase-timestamps.so${LD_PRELOAD:+:$LD_PRELOAD}" \
  stdbuf -oL -eL "$sequence_exe" "${sequence_args[@]}" > "$trace_log" 2>&1
python3 -B "$p/summarize.py" "$trace_log" > "$trace_log.json"
```

L’interposition porte sur l’ABI Linux du SDK privé. La compilation stricte et le chargeur du rejeu ont validé les quatre entrées NCNN sans lancer de GPU. Une bibliothèque factice a vérifié la pose des marqueurs dans le command buffer, la conservation de la soumission et le relevé après la réussite de la fence, après un essai d’attente expiré. Le test du parseur couvre la correspondance avec le reçu et le retour à zéro des compteurs. [Journal du test factice](../../../../../build/kirari-bake/rife-motion-runtime/ncnn-phase-timestamps-cpu-test.log)

## Frontières entre blocs RIFE

`phase_plan.h` fournit `NcnnPhasePlan`. Relever `cmd.pending_dispatch_total()` après chaque phase enregistrée et appeler `end(nom, total)`. Armer le plan avec `arm(&cmd)` juste avant la soumission asynchrone du même objet, sur le même thread. Les méthodes renvoient `true` aussi quand le traceur est absent. Une phase vide ou le réemploi d’un encodage ne consomme aucun marqueur. L’API accepte jusqu’à 20 frontières strictement croissantes, dont la dernière peut précéder la fin du command buffer.

La décomposition proposée suit la préparation de paire, E, la colle d’entrée, B0, puis chaque colle et son bloc B1 à B4. La finition et le warp reçoivent des marqueurs si le parcours les enregistre sur le même objet. Le traceur compare le cumul de groupes pendant la matérialisation des dispatchs et écrit le marqueur de bloc immédiatement après le dispatch correspondant. Les intervalles GPU comprennent les barrières qui tombent entre leurs bornes. Le temps global de soumission et le découpage automatique du dernier dispatch restent disponibles.

```bash
python3 -B "$p/summarize.py" --require-blocks "$trace_log" > "$trace_log.blocks.json"
```

Le format `vk-phase-block` conserve le signal, le nom, les bornes de groupes, les deux marques Vulkan et la durée. L’option `--require-blocks` vérifie la présence des plans RIFE et la continuité des bornes. Le test CPU a couvert deux soumissions au même objet, deux frontières mesurées à 4 et 7 µs sur un total simulé de 11 µs, et l’omission des frontières sans nouveau dispatch. [Journal du test de blocs](../../../../../build/kirari-bake/rife-motion-runtime/ncnn-phase-blocks-cpu-test.log)
