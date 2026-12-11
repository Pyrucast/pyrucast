# Mécanique

Les physiques de tag `mechanical`. Leurs inconnues sont les déplacements
`u_x`, `u_y`, `u_z` (et les rotations `r_x`, `r_y`, `r_z` des poutres et des
coques), leurs duales les forces nodales `f_x`, `f_y`, `f_z` (et les moments
`m_x`, `m_y`, `m_z`).

**Milieux continus**, une même cinématique (`B`, la déformation tirée du
déplacement) et une loi qui change :

- [Élasticité linéaire](mecanique/elasticite.md) — `elasticity`, et sa
  [symétrie matériau orthotrope ou anisotrope](mecanique/orthotropie.md) ;
- [Plasticité de von Mises](mecanique/plasticite.md) — `plasticity_perfect`,
  `plasticity_isotropic` ;
- [Drucker-Prager et Ottosen](mecanique/lois-plastiques.md) — des surfaces qui
  voient la pression ;
- [Fluage et viscoplasticité](mecanique/fluage.md) — Norton, Blackburn,
  Lemaitre, Chaboche, Lemaitre-Chaboche ;
- [Endommagement de Mazars](mecanique/mazars.md) ;
- [Autres lois d'endommagement](mecanique/endommagement.md) — Damage TC,
  SiC/SiC, Gurson ;
- [Lois MFront](mecanique/mfront.md) — `mfront`, une loi compilée hors de
  pyrucast ;
- [Grandes transformations](mecanique/grandes-transformations.md) — les mesures
  de déformation `green_lagrange` et `hencky`, et `gradient` pour une loi
  MFront.

**Éléments de structure**, dont les efforts sont intégrés sur la section :

- [Barre](mecanique/truss.md) — `truss`, l'effort axial seul ;
- [Poutre d'Euler-Bernoulli](mecanique/bernoulli.md) — `bernoulli` ;
- [Poutre de Timoshenko](mecanique/timoshenko.md) — `timoshenko`, le
  cisaillement en plus ;
- [Coques](mecanique/coques.md) — `shell`, six inconnues par nœud.

## Ce que partagent les milieux continus

Une loi de milieu continu se déclare par
`pyrucast.model.<loi>(fespace, kinematics, …, strain_measure="linear")`.

`kinematics` est l'hypothèse cinématique :

| `kinematics` | espace | composantes de la déformation et de la contrainte |
|---|---|---|
| `"plane_stress"` | 2-D, \\(\sigma_{zz} = 0\\) | `xx`, `yy`, `zz`, `xy` |
| `"plane_strain"` | 2-D, \\(\varepsilon_{zz} = 0\\) | `xx`, `yy`, `zz`, `xy` |
| `"axisymmetric"` | 2-D, plan méridien d'un solide de révolution | `xx`, `yy`, `zz`, `xy`, où `zz` est l'orthoradiale \\(\theta\theta\\) |
| `"full_3d"` | 3-D | `xx`, `yy`, `zz`, `yz`, `xz`, `xy` |

L'axisymétrie demande des `Coords` de révolution
(voir [Coordonnées](coords.md#repère-de-révolution)), et réciproquement : un
modèle plan est refusé sur une géométrie de révolution. Un champ porte la vraie
composante : `eps_xy` vaut \\(\varepsilon_{xy}\\), la moitié du glissement
\\(\gamma_{xy}\\).

Les lois plastiques et de fluage intègrent leur état en 3-D, quelle que soit
la cinématique, et rendent en plus de la contrainte la déformation totale. La
sortie d'un pas de toute loi non linéaire est complète : elle sert telle quelle
de `start` au pas suivant.

Le matériau accepte deux composantes facultatives : `rho` (la masse) et
`alpha` (la dilatation thermique, lue par
`pyrucast.element_field.thermal_strain`). Une [loi MFront](mecanique/mfront.md)
n'accepte que `rho` : elle calcule sa dilatation elle-même.
