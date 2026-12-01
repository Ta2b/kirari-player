# RC11 Linux — Repli de GMFSS pur quand la fusion manque

Le paquet public a déjà joué GMFSS pur à 1080p ×2 en cache seul, avec les quatre plans locaux authentifiés, sans constructeur et sans repli. Il avait confirmé 112 présentations sur 114, avec 20 échéances manquées. DistilDRBA v2 Lite dispose en plus de preuves publiques à froid et à chaud en 1080p, d’un passage long et d’une lecture chaude 4K. Le cas retenu ici est le repli du lecteur public lorsque la paire GMFSS se charge et que la fusion manque. Les refus unitaires du prototype de constructeur privé ne couvraient pas ce comportement de bout en bout.

Le banc utilise les archives Linux publiques exactes `v0.13.0-rc.11` et `trt-ade577c98c9a`. Leurs SHA correspondent aux reçus archivés. Le prévol authentifie aussi les trois binaires, le catalogue, les bibliothèques NVIDIA chargées, les poids et la vidéo. Le constructeur n’est pas placé dans le dossier préparé. Le cache privé reçoit les trois plans GMFSS authentiques de la lecture publique et les six plans RIFE 4.25 déjà qualifiés à chaud. La seule clé GMFSS omise est la fusion `aji-v3-a3f258d9…`. Le témoin de fusion d’origine est également authentifié et reste intact.

## Exécution

```bash
job=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/rc11-gmfss-cache-fallback
python -B "$job/run.py"
python -B "$job/run.py" --local-authorized \
  --out "$PWD/build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-gmfss-missing-fusion-v1"
```

La première commande a passé sur CPU. Les archives sont disponibles par défaut dans `build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-recovery-assets`. L’option `--assets` permet d’utiliser un autre dossier contenant les mêmes fichiers. Les profils et extractions se font dans un espace temporaire privé.

La seconde commande prend les deux verrous GPU, puis lit trois secondes du même passage SNK à 1080p ×2, sans SPAN ni grade. Elle exige le chargement de la paire GMFSS, le refus explicite de la fusion en cache seul, des images effectivement interpolées avec RIFE 4.25, au moins 90 % de présentations confirmées sur 2,8 secondes ou plus et les neuf plans inchangés. Le mode choisit explicitement RIFE 4.25 en secours, dont les plans de 1080p sont disponibles. Ce test porte sur le repli en cache seul. La construction locale GMFSS à cache neuf et le débit temps réel constituent des questions distinctes.

Le second passage matériel complète ce contrôle. Le module officiel TensorRT est visible à côté du lecteur dans l'extraction privée. TensorRT refuse explicitement la fusion GMFSS absente et le lecteur interpole 68 paires avec RIFE 4.25. Le retour Wayland couvre 99,25 % des images soumises. Les neuf plans restent intacts et la fusion reste absente. La première extraction ne plaçait pas le module sur le chemin reconnu et a tenté Vulkan avant d'expirer. [Reçu du repli](../../../../build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-gmfss-missing-fusion-v2/result.json)
