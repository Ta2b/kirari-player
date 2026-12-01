# GMFSS : qualification hors de la paire de calibration

Le réglage stock `avgTiming=32` a produit 2 plans verts sur 3 pour une seule vraie paire. Le troisième conserve un bon PSNR mais échoue au pire échantillon. Aucun nouveau froid n'est prévu : la question maintenant est la généralisation des **plans qui existent déjà**, pas le nombre de relances avant un résultat vert.

## Pourquoi ces données

Deux scènes déterministes 1920×1080 RGB FP16 planaire, sans poids ni média externe :

- `pan-edges` : motifs fins défilant à 3,25 pixels/image derrière une forme se déplaçant à un autre rythme ; quatre échantillons intra-pixel, diagonales et bords.
- `occlusion` : objet opaque traversant un arrière-plan stationnaire, bord qui révèle le décor et motifs à contraste élevé.

Chaque scène est générée en entiers, puis convertie en FP16 une seule fois. Ce sont de nouveaux cas synthétiques de mouvement ; **pas** un corpus vidéo complet, ni une égalité au vrai milieu prétendue pour un modèle d'interpolation. Le véritable `gmfss_fusion_seed` 11.3, sur la route paire native réglée et GMFlow TRT, en construit les neuf entrées de fusion **physiquement cohérentes** à t=0,5. Le calcul de référence même graphe/poids est ORT CPU FP32 indépendant. Le test est hors produit et n'a pas de chronométrage.

## Preuves et critères fixés avant exécution

1. Authentifier le stage exact des deux librairies et leurs dépendances, le graphe original 1080 t2, le module de capture, neuf plans de semence et les cinq plans 11.5 existants. Le pilote doit d'abord reproduire `1e7db161…` de la paire réelle avec **le véritable plan 11.3 `ecc934ab…`** ; ne pas substituer l'autre plan 11.3 warm qui n'a pas les mêmes octets numériques.
2. Comparer chacun des plans de référence certifié, stock rouge, B, C, D sur les **mêmes neuf buffers** oracle. Reprendre sans modification le comparateur existant : PSNR ≥73 dB par canal et ≥ témoin 11.3 −0,25 dB ; max/p99 ≤1,10× le témoin, résultat fini et dans [0,1]. Lire d'abord l'admissibilité du 11.3 contre lui-même. S'il échoue sur une mire, celle-ci est un stress test hors de l'enveloppe numérique actuelle : documenter le rouge, pas de conclusion « régression 11.5 », pas de baisse du seuil.
3. Conserver **tous** les rouges et les empreintes du véritable résultat CPU/GPU. On ne sait pas d'avance si ces motifs discriminent les erreurs rares du cas réel ; s'ils ne distinguent pas au moins le témoin vert et un négatif, ne pas les choisir comme nouvelle garde de construction. Même si B ou C passe deux cas, cela ne qualifie pas une voie de release, la cadence ou un canari universel.

Deux verrous habituels. Pas de TRT build, pas de changement de plan, pas de titre de release. Les grands tenseurs de la campagne et la copie privée du cache sont créés sous un dossier temporaire contrôlé dans `/dev/shm`, libéré après calcul ; empreintes, commandes, blocs de mesure et identité sont conservés dans le workspace. Aucun fichier utilisateur n'est déplacé ou supprimé.

```sh
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
kit=reports/nvidia-stack-upgrade-20261130
"$py" -B "$kit/test_gmfss_canary_source.py"
"$py" -B "$kit/run_gmfss_canaries.py" --preflight
# Après la campagne RTX en cours, accord GPU local :
"$py" -B "$kit/run_gmfss_canaries.py" --local-authorized \
  --out build/chantier-nvidia/gmfss-canaries-20261130
```

Le prévol authentifie **50 SHA** (dont **9** plans de semence) et les trois tests CPU passent. Le module de capture historique a un `DT_RPATH` : le seul `libnvinfer.so.11` chargé depuis le SDK est autorisé pour cette capture, après vérification qu'il est octet pour octet celui du stage (`c562f1a0…`). Les inférences 11.3 et 11.5 gardent leurs voies de chargement de stage exactes. Les journaux des premiers essais refusés sont conservés ; ni les entrées ni les seuils n'ont changé. Chaque inférence écrit un fichier temporaire distinct, le binaire refusant tout écrasement.

Le contrôle réel de la paire de calibration a reproduit la sortie GPU 11.3 `1e7db161…`. La relance indépendante de l'oracle historique avec ORT 1.32.0 donne la même sortie `69742bfc…` que l'archive ORT 1.31.1. À l'inverse, deux captures `pan-edges` de la même source reproduisent `half0`, `half1` et `time` mais pas les six splats bit pour bit : ne pas réutiliser un oracle entre captures. Dans chaque essai contrôlé, les six plans et l'oracle consomment bien le même lot de buffers.

## Résultat RTX 4070 Ti, 30/11

Lot `build/chantier-nvidia/gmfss-canaries-20261130-unique`, exit0 ; `summary.json` SHA `2f5aab0af2d6ac718d54aa9887cf655769ad815c4c64d2a8b2823d94204774af`. Sur le panoramique, PSNR RGB du témoin 11.3 **35,17 / 35,32 / 35,52 dB**, max **0,38792** ; certifié 11.5 **35,17 / 35,32 / 35,52 dB**, max **0,38804**. Sur l'occlusion, témoin et certifié **41,68 / 42,72 / 43,09 dB**, max **0,44180**. Les 12 comparaisons ont réellement été exécutées ; témoin inclus, **aucun** résultat n'entre dans la porte 73 dB. Les deux mires sont donc des stress tests, pas des garde-fous discriminants. Cela ne démontre ni une régression 11.5 ni sa parité globale. Ne pas baisser le seuil et ne pas reroller des plans sur ces données. La prochaine preuve utile est une paire vidéo nouvelle qui fait d'abord passer le témoin 11.3 contre un oracle CPU indépendant, avant de différencier les plans 11.5.

Le lanceur court-circuite désormais une scène dès que son témoin échoue, sans évaluer ses cinq variantes. `--role` permet de ne tester qu'une scène ; `--full-stress` reproduit l'ancien parcours exhaustif si un diagnostic le justifie. Le fichier `comparison-policy.json` distingue les deux modes.
