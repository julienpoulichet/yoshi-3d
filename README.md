# Yoshi 3D — modèle imprimable

Modèle 3D fan-art généré à partir d'un dessin de Yoshi stylisé.

## Fichiers

- `yoshi.stl` — modèle prêt à trancher (STL binaire, 151 284 triangles)
- `yoshi_model.py` — script Python générant le STL (numpy + scikit-image, marching cubes sur un SDF)
- `preview.png` — vues silhouette (face, profil, dessus)

## Caractéristiques

- Dimensions : 75 × 103 × 127 mm (modifiable à l'échelle dans le slicer)
- Maillage étanche (watertight), une seule composante connexe
- Base plate à z = 0 : pose directe sur le plateau

## Impression

- Aucun support normalement nécessaire (activer si le museau fait du filage)
- Couleur unique : peindre ensuite (vert, ventre blanc, carapace/pieds rouges)

## Régénérer le modèle

```bash
pip install numpy scikit-image
python yoshi_model.py
```
