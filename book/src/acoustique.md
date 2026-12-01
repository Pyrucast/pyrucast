# Acoustique et couplage fluide-structure

## En bref

Deux physiques font vibrer ensemble une structure et le fluide qui la touche :
la table d'harmonie d'une guitare et l'air de sa caisse, une paroi et l'eau
d'un réservoir.

| | `acoustic_fluid` | `fluid_structure` |
|---|---|---|
| opérateur | `pyrucast.model.acoustic_fluid(fespace)` | `pyrucast.model.fluid_structure(paroi, structure, fluide)` |
| tag | `acoustic` | `other` |
| type | domaine sans comportement (`label()` : `"AcousticFluid"`) | domaine sans comportement (`label()` : `"FluidStructure"`) |
| éléments | volumiques (surfaciques en 2-D), Lagrange | la paroi : faces (arêtes en 2-D) |

Le fluide est au repos, compressible, sans viscosité. Ses inconnues sont la
**pression** `p` et le **potentiel de déplacement** `phi`, à chaque nœud. La paroi
mouillée Σ relie le déplacement de la structure au potentiel du fluide : un seul
terme de masse, symétrique, sans relation.

## Théorie

**Le potentiel.** Un fluide au repos se déplace sans tourner : son déplacement
dérive d'un potentiel, \\( u_F = \nabla\varphi \\). L'équation d'Euler,
\\( \rho\\,\ddot u_F = -\nabla p \\), donne alors \\( p = \rho\omega^2\varphi \\)
à la pulsation \\( \omega \\), et la compressibilité,
\\( p = -\rho c^2\\,\mathrm{div}\\,u_F \\), donne
\\( -\Delta\varphi = p/(\rho c^2) \\). Le fluide écrit ces deux relations sous
forme faible, pour des fonctions test \\( q \\) :

\\[
\int \frac{p\\,q}{\rho c^2} = \omega^2 \int \frac{\varphi\\,q}{c^2},
\qquad
0 = \omega^2\Big( \int \frac{p\\,q}{c^2} - \rho\int \nabla\varphi\cdot\nabla q +
\rho\int_\Sigma u\cdot n\\,q \Big).
\\]

La première est l'équation d'Euler ; sur un même maillage, elle donne
\\( P = \rho\omega^2\Phi \\) à chaque nœud. La seconde dit que le fluide suit la
paroi et se comprime sous la pression. Avec \\( Q_0 = \int N N^{\mathsf T} \\) et
\\( H = \int \nabla N\cdot\nabla N^{\mathsf T} \\), les matrices du fluide sur
\\( (p, \varphi) \\) sont

\\[
K = \begin{bmatrix} Q_0/(\rho c^2) & 0 \\\\ 0 & 0 \end{bmatrix},
\qquad
M = \begin{bmatrix} 0 & Q_0/c^2 \\\\ Q_0/c^2 & -\rho H \end{bmatrix}.
\\]

**Pourquoi deux inconnues.** Avec la pression seule, le couplage à une
structure est dissymétrique : la pression charge la structure par la raideur,
le mouvement de la paroi charge le fluide par la masse. En écrivant la force de
pression avec le potentiel, \\( p = \rho\omega^2\varphi \\), le couplage passe
tout entier dans la masse, des deux côtés :

\\[
M_{u_a(i),\\,\varphi(j)} = M_{\varphi(j),\\,u_a(i)} = \rho_f \int_\Sigma N_i\\, n_a\\, N_j ,
\\]

avec \\( n \\) la normale sortant du fluide. Le fluide seul se ramène à
\\( H\Phi = (\omega^2/c^2)\\,Q_0\Phi \\), l'équation de Helmholtz : ses
fréquences sont celles de la conduction avec \\( k = 1 \\) et
\\( \rho c_p = 1/c^2 \\).

**Les lignes de `phi` n'ont pas de raideur.** Leur équation, écrite sans
\\( \omega^2 \\), est rangée dans la masse : chaque nœud d'air ajouterait un faux
mode à \\( \lambda = 0 \\). `solver.eigen` retire du produit `b v` les lignes où
`a` n'a rien, ce qui écarte ces modes sans toucher les vrais (voir
[Modes propres](algorithmes/modes.md#le-calcul-de-eigen)). La pression et le
potentiel ont des tailles très différentes, \\( P/\Phi = \rho\omega^2 \\), de
10⁶ à 10⁷ en unités SI : `eigen` itère sur des inconnues mises à l'échelle, et
`solve` factorise un système équilibré (voir [Solveur](algorithmes/solveur.md)).

**Conditions aux limites.** Une paroi rigide est la condition naturelle
(\\( \nabla\varphi\cdot n = 0 \\)), sans rien à écrire. Une ouverture vers
l'extérieur tient \\( p = 0 \\) **et** \\( \varphi = 0 \\) : deux `dirichlet`.

**La paroi.** `fluid_structure` lie deux rôles :

- **la structure** donne ses déplacements `u_x…`, un par dimension : une coque, un
  massif ;
- **le fluide** donne `phi`, et le côté du fluide.

Les lignes duales de chaque variable se lisent sur le modèle qui la porte. Σ
partage ses nœuds avec les deux : on construit le fluide **sur les nœuds de la
paroi**, par exemple en extrudant la table. La normale n'a pas à être orientée
par l'utilisateur : chaque maille de Σ est retrouvée parmi les faces des mailles
du fluide, et retournée si elle pointe dedans. Une maille de Σ qui n'est la
face d'aucune maille du fluide est refusée, et c'est le cas d'un fluide maillé
sur ses propres nœuds.

## Variables

| | `acoustic_fluid` | `fluid_structure` |
|---|---|---|
| primales | `p`, `phi` | `u_x`…`u_d` (de la structure), `phi` (du fluide) |
| duales | `f_p`, `f_phi` | celles de la structure et du fluide |
| matériau requis | `rho`, `c` | `rho_fluid` |
| entrée et sortie du comportement | aucune | aucune |

La masse volumique de la paroi s'appelle `rho_fluid` et non `rho` : sur une
coque, Σ porte les mailles mêmes de la coque, dont `rho` est celle de la
structure.

## Ce qu'elles produisent

| | `acoustic_fluid` | `fluid_structure` |
|---|---|---|
| raideur | \\( Q_0/(\rho c^2) \\) sur `p` seul | — |
| masse | \\( Q_0/c^2 \\) entre `p` et `phi`, \\( -\rho H \\) sur `phi` | \\( \rho_f \int_\Sigma N n N \\) entre `u` et `phi`, dans les deux sens |
| géométrique | — | — |
| tangente | = raideur | — |
| forces internes | \\( \int p\\,N/(\rho c^2) \\), égales à \\( K x \\) | — |

## Exemple

Une plaque d'épicéa encastrée sur une boîte d'air ouverte en bas : l'air seul
(un quart d'onde, \\( c/4L = 850 \\) Hz), puis la plaque et l'air couplés.

```python
{{#include ../../tests/python/test_doc_acoustique.py:acoustique}}
```

## Côté Rust

`AcousticFluid` (`src/models/acoustic_fluid.rs`) et `FluidStructure`
(`src/models/fluid_structure.rs`). Le couplage oriente sa normale par les
faces orientées des mailles du fluide (`ops::mesh::orient`). `physics_operator!`
a un bras pour une physique portée par deux modèles nommés.

Les tests (`tests/acoustic.rs`) :

- **les noyaux** : sur un prisme de volume \\( V \\), une pression uniforme
  charge la raideur de \\( V/(\rho c^2) \\) et le potentiel de \\( V/c^2 \\) ;
  un potentiel uniforme ne déplace aucun fluide ;
- **le fluide seul** : il redonne les valeurs propres de la conduction sur le même
  maillage, à 10⁻⁹ près, en unités SI ;
- **le couplage** : une barre élastique encastrée et une colonne d'air ouverte,
  chacune un quart d'onde à 250 Hz, face à la forme fermée de leur couplage. On
  obtient 159,5323 et 340,4677 Hz à 3·10⁻⁴ près, et le rapport p/u à la paroi,
  dont le **signe** vérifie la normale, à 10⁻³ près. La paroi donnée dans un
  sens ou dans l'autre donne les mêmes modes.

```rust,ignore
{{#include ../../tests/acoustic.rs:bar-and-air}}
```
