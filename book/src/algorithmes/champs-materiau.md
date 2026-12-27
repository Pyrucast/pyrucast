# Champs matériau

Les **champs matériau** prêts pour l'assemblage vivent dans
`ops::element_field`, avec les autres producteurs de champs aux points de
Gauss : le module porte le nom du conteneur qu'il produit. L'ancien module
`ops::build`, dont le nom ne désignait aucune famille, a disparu avec le
redécoupage.

## Champs matériau

Un assemblage a besoin d'un [`ElementField`](../element-field.md) portant les
propriétés matériau (conductivité `k`, module `E`, Poisson `nu`…) **aux points
de Gauss**. Plutôt que de construire ce champ à la main, ces opérateurs le
fabriquent en appariant les zones aux sous-modèles qui consomment du matériau,
et en **ignorant** ceux qui n'en ont pas (les [contraintes](../contraintes.md)
comme Dirichlet).

| Python | Effet |
|---|---|
| [`material_field(model, …)`](../reference/element_field.md#element_field-material_field) | un `ElementField` **uniforme** : une zone par sous-modèle consommateur de matériau, chaque composante demandée mise à la valeur donnée |
| [`material_field_per_sub_model(model, …)`](../reference/element_field.md#element_field-material_field_per_sub_model) | un `ElementField` **uniforme par zone** : une liste de paires **par** sous-modèle du modèle, dans l'ordre, une liste vide pour un sous-modèle sans matériau, comme une contrainte (matériaux différents par zone) |
| [`sub_material_field(sub_model, …)`](../reference/element_field.md#element_field-sub_material_field) | une **seule** zone (`SubElementField`) pour un sous-modèle donné |

```python
{{#include ../../../tests/python/test_doc_ops_physiques.py:element_field-material_field}}
```

Le champ produit est ensuite passé tel quel à
[`stiffness(model, materials)`](../reference/matrix.md#matrix-stiffness) et à
[`integrate_behavior`](comportement.md). Comme l'assembleur sélectionne, pour
chaque sous-modèle, la zone dont le `SubFiniteElementSpace` correspond au sien,
un champ couvrant seulement certains sous-espaces reste valide tant que chaque
sous-modèle gourmand en matériau trouve sa zone.

> Le champ matériau est un `ElementField` ordinaire, qui ne change plus une fois
> créé. Pour une propriété qui varie dans l'espace, on crée un autre champ :
> `values=` donne une valeur par point de Gauss, zone par zone. Pour le mettre à
> l'échelle, l'arithmétique rend un champ neuf. Voir
> [Un champ se crée, puis ne change plus](../field.md#un-champ-se-crée-puis-ne-change-plus).
