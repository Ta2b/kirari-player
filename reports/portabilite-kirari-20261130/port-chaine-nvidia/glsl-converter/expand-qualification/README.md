# Parité Vulkan d’Expand

La sonde exécute la copie indexée d’`expand.comp` avec les 44 octets émis par `plan_expand`. Le prévol valide les deux SPIR-V pour Vulkan 1.2. Les champs du bloc de constantes sont aux offsets 0, 4 et 24, avec deux tableaux de pas 4. Les deux SSBO ont un pas de 2 ou 4 octets selon la variante. La variante 16 bits requiert uniquement `storageBuffer16BitAccess` en plus de la capacité `Shader`.

Le contrat ORT de S1 fournit la forme, le type et la grille de chacun des 23 nœuds, dont `/Expand` avec 3 110 400 valeurs et `/aligner/Expand_3` avec une entrée issue des images. La sonde les exerce avec des codes synthétiques, ainsi que quatre cas aux deux largeurs pour les tailles impaires, les dimensions cibles singleton, le scalaire et la grille sur deux axes. La sortie vide et les formes incompatibles sont vérifiées au prévol.

L’oracle énumère les coordonnées des tenseurs sans lire les strides ni la grille du planificateur. Chaque cas est exécuté deux fois sur des sorties initialisées à des sentinelles différentes. Le critère est zéro différence bit à bit, y compris pour les NaN, sous-normaux et zéros signés, avec entrée et gardes intactes à chaque passe. Les 31 cas couvrent 50 224 832 valeurs par passe. La sonde ne charge aucun poids et ne mesure aucune performance de lecture.

Depuis la racine du dépôt, construire le binaire Release et vérifier le contrat ORT sur processeur.

```bash
P=reports/portabilite-kirari-20261130/port-chaine-nvidia/glsl-converter/expand-qualification
python3 "$P/qualify.py" --build \
  --s1-contract build/chantier-nvidia/graph-recipe-probe/expand-glsl-v1/tfix-s1-contract.json
```

Sur la carte réservée, passer le `deviceUUID` Vulkan en 32 caractères hexadécimaux. Le programme prend les deux verrous existants et borne l'exécution à 30 secondes. Le reçu cible doit être nouveau.

```bash
python3 "$P/qualify.py" --run-local-authorized "$UUID" --output "$P/build/gpu-first.json"
```
