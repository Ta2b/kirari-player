# Jointure Vulkan de deux entrées et d’un slot avant NCNN

Cette sonde privée emploie la file Vulkan de Kirari et le SDK NCNN asynchrone emprunté. Elle vérifie la jointure de trois timelines indépendantes, une inférence à deux entrées, la copie de sortie dans un slot et la consommation de ce slot. Les données sont des tampons FP32 Vulkan. Les états `VulkanImageAccess` et le ticket `SlotFree` modélisent les frontières FFmpeg et présentation. Aucun décodage FFmpeg, transfert de famille d’une image ou accès libplacebo n’est exécuté.

| Soumission | Attend | Signale |
|---|---|---|
| `VkContext::enqueue_join`, puis `flush` | Image A à 2, image B à 6, slot libre à 4 | Pont NCNN à 1 |
| NCNN `submit_async` | Pont NCNN à 1 | Fin NCNN à 1 |
| Copie native du résultat dans le slot | Fin NCNN à 1 | Slot prêt à 5, rendus des images A à 3 et B à 7 |
| Copie native de présentation simulée | Slot prêt à 5, porte de présentation | Slot rendu à 6 |

Les producteurs de test signalent les trois points depuis l’hôte pour pouvoir retarder leur arrivée sans dépendre de la file qui les attend. La sonde vérifie que la jointure reste fermée et que le fence NCNN reste en vol après chaque état incomplet. Elle retarde ensuite la lecture du slot, vérifie que le fence NCNN peut déjà être retiré et que le slot est toujours occupé, puis laisse le consommateur le rendre. Les quatre soumissions passent chacune par le même verrou de file. L’oracle lit les 105 valeurs logiques du tampon de présentation et contrôle `max(A+B, 0)` à cstep réel. Le slot tient un offset non nul. Les propriétaires des buffers et enregistrements restent en vie jusqu’à la fin des copies. Sur exception, la sonde ouvre seulement les portes de ses producteurs fictifs et établit la fin du travail natif avant de libérer leurs vues.

Le contrat CPU vérifie les valeurs attendues et exerce neuf refus. Il exige des rails distincts, l’état `GENERAL`, une famille valable pour la file de calcul ou une vue concurrente pour les sources, un slot `GENERAL` concurrent, la génération et le numéro correspondants, une valeur paire de libération, et le progrès de chaque timeline FFmpeg. Une vraie intégration doit ouvrir `begin_vulkan_access`, enregistrer les transitions et transferts nécessaires, puis appeler `end_vulkan_access` avec l’état réellement soumis. Sur une file d’affichage partagée, les producteurs réels doivent être soumis ou rendre leurs points atteignables avant la jointure. Le test retarde les signaux uniquement sur sa file dédiée d’essai.

## Construire et vérifier côté CPU

Depuis la racine du dépôt. Le prévol compte aussi les neuf refus quand il est invoqué avant la création du contexte.

```bash
job="$PWD/reports/portabilite-kirari-20261130/kirari-bake/timeline-join"
async=/tmp/kirari-async-verify.81uW1j/test
sdk=/tmp/kirari-ncnn-adopt-src/portable-install
out=$(mktemp -d)
bash "$job/build.sh" "$async" "$sdk" "$PWD/build/linux-prefix-cuda-release" /home/ta2b/ajp-deps-main "$out"
"$out/timeline_join" --preflight
```

Le build cible les archives locales de Kirari et le SDK privé utilisé par la [sonde NCNN à une attente](../adopt-device/async/README.md). Il compile avec `-Werror`. L’exécution CPU se termine avant d’ouvrir Vulkan et le mode GPU doit être nommé explicitement.

## Créneau GPU réservé

```bash
(
  set -e
  exec 9</run/user/1000/kirari-banc-zml-1000.lock
  flock -n -x 9
  exec 8<"$PWD/build/chantier-nvidia/rtx.lock"
  flock -n -x 8
  timeout -k 5s 45s "$out/timeline_join" --local-authorized
)
```

La commande sélectionne la RTX 4070 Ti par UUID. Un rôle, une valeur ou un oracle en défaut arrête la sonde. Les délais de test et l’oracle hôte servent à la vérification fonctionnelle. Le débit, les vraies images décodées et la présentation ne sont pas qualifiés. Aucun GPU n’a été invoqué pendant la préparation.
