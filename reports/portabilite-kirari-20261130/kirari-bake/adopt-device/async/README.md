# Soumission asynchrone NCNN sur le périphérique Kirari

Le correctif privé s’applique à NCNN 20261020 après le [correctif d’adoption du périphérique](../ncnn-20261020-borrowed-device.patch). `submit_async` finalise les commandes GPU puis transmet l’attente timeline optionnelle et le signal timeline obligatoire à `vkQueueSubmit`. L’enregistreur conserve son fence, son tampon de commandes et ses pools. Le verrou partagé encadre le seul appel de soumission. `wait_async(0)` interroge le fence sans attendre, tandis que `wait_async(timeout_ns)` permet une attente bornée. Aucun reset ou nouvel enregistrement n’est permis tant que le fence reste en vol. La destruction attend un fence non retiré avant de libérer ses objets. Une perte de périphérique autorise cette libération, avec une sortie à abandonner. [Soumission des valeurs timeline](https://docs.vulkan.org/refpages/latest/refpages/source/VkTimelineSemaphoreSubmitInfo.html) · [Perte du périphérique et durée de vie](https://docs.vulkan.org/spec/latest/chapters/devsandqueues.html)

Les API `submit_and_wait()` et `reset()` restent disponibles. La variante asynchrone refuse les copies hôte enregistrées avant de finaliser le tampon et laisse alors le chemin synchrone utilisable. La lecture synchrone conserve l’invalidation, la copie et les conversions postérieures au fence. L’application continue de créer et de posséder le `VkDevice`. Son profil doit activer `timelineSemaphore`, et les sémaphores doivent être de ce type sur ce même périphérique. Le correctif conserve la structure d’adoption existante et s’en remet au propriétaire pour confirmer ces conditions.

## Contrat d’intégration

- Un seul thread hôte enregistre, soumet et retire un `VkCompute`. Un slot en vol doit garder ses tampons, son `Net`, ses pipelines, son extracteur et ses allocateurs jusqu’au retrait du fence. Les descripteurs de tampons NCNN contiennent des handles Vulkan, et la conservation du seul `VkCompute` ne prolonge pas leur allocation. Les slots simultanés doivent avoir des allocations inaccessibles au recyclage hôte et éviter les accès concurrents aux métadonnées d’un `VkMat` partagé.
- Le fence clôt le travail NCNN. Un consommateur aval prolonge la vie du tampon de sortie jusqu’à sa propre fin, même après retrait du fence NCNN. Une erreur de fermeture ou de soumission scelle le `VkCompute` jusqu’au reset. L’application doit abandonner la transaction et rétablir les métadonnées de synchronisation des ressources enregistrées avant toute reprise. Le prototype refuse le reset après une perte de périphérique.
- L’API accepte une attente et un signal timeline. Avec deux images FFmpeg et un slot du ring prêts sur des timelines indépendantes, une soumission native Kirari doit joindre les dépendances requises et signaler un point unique. En aval, un épilogue natif attend le point NCNN et l’échéance du slot suivant le chemin choisi. Le producteur des points attendus doit pouvoir les signaler sans être bloqué derrière leur attente sur la même file. Les transitions d’image, les familles de files, `begin_vulkan_access`/`end_vulkan_access` de FFmpeg et la remise du slot à la présentation restent sous le contrôle de Kirari. [Contrats du lecteur](../../../../../docs/ARCHITECTURE.md)
- Le correctif transmet le statut Vulkan d’origine lors des appels asynchrones. Le code de retrait est à appeler avant la destruction en régime normal. Si une attente infinie échoue sans établir la fin ou la perte du périphérique, le prototype arrête le processus avant de libérer un objet potentiellement encore utilisé.

## Construire et vérifier sans GPU

Le relien privé recompile `command.cpp` et `gpu.cpp` avec les commandes du build Ninja NCNN d’adoption. Il réutilise ses autres objets et écrit le résultat dans un nouveau répertoire. Les fichiers installés et le build de référence sont seulement lus.

```bash
p="$PWD/reports/portabilite-kirari-20261130/kirari-bake/adopt-device/async"
base=/tmp/kirari-ncnn-adopt-src
out="$(mktemp -d /tmp/kirari-async-verify.XXXXXX)/test"
python3 -B "$p/build_private.py" --source "$base/ncnn-20261020" --build "$base/smoke-portable" \
  --sdk "$base/portable-install" --kirari-src "$PWD/src" --out "$out"
```

Le faux pilote valide la structure timeline, les verrous équilibrés, un timeout sans destruction, le reset après retrait, la destruction en vol, les échecs injectés et le repli de lecture synchrone. La sonde synchrone d’adoption recompilée passe également, sans attente globale ni destruction du périphérique emprunté.

## Sonde matérielle

La sonde reprend le producteur Slang, le graphe `Input → ReLU` de NCNN et le consommateur Slang du témoin de résidence. Les trois soumissions sont distinctes et signalent successivement les valeurs 1, 2 et 3 d’un sémaphore créé sur le périphérique de Kirari. ReLU attend la valeur 1 et le consommateur attend la valeur 2. La vue de sortie éphémère est libérée après soumission de ReLU, tandis que le slot garde la référence du cache et ses propriétaires en vie. La première attente CPU intervient après les trois soumissions. Une quatrième soumission lit les 105 valeurs pour le seul oracle de la sonde.

```bash
bash "$p/build_smoke.sh" "$out" "$base/portable-install" "$PWD/build/linux-prefix-cuda-release" \
  /home/ta2b/ajp-deps-main "$PWD/build/rd-slang/usr/bin/slangc"
timeout -k 5s 45s "$out/smoke_gpu" "$out/zero_copy_stage.spv"
```

Le 1/12, cette sonde a passé le contrôle sur la RTX 4070 Ti, pilote 620.73.04, sous les deux verrous Kirari. Les trois soumissions avancent la timeline de 0 à 3. La vue retenue conserve un offset de 448 octets et un pas de plan de 36 éléments. Le seul téléchargement de contrôle donne 105 valeurs exactes et la file Kirari fonctionne après l'arrêt de NCNN. La sonde cible une seule file de calcul sur le périphérique emprunté. Les surfaces FFmpeg et la présentation ne sont pas couvertes.
