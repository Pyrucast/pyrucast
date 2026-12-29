# Calcul sur les champs

Les modules `ops::node_field`, `ops::element_field`, `ops::coords`,
`ops::measure` et `ops::field` **dérivent et transforment** les
[champs](../field.md) — chacun nommé d'après ce qu'il produit :
coordonnées, restriction, projection sur un autre maillage, fusion, et
dérivations géométriques vers les points
de Gauss. Ces opérateurs croisent des conteneurs (maillage + champ, espace EF
+ champ) — ce sont donc des **fonctions libres**. L'arithmétique scalaire et
par composante, elle, reste **sur les types de champ** (cf. [Champ](../field.md)).

Les autres thèmes d'opérateurs ont leur propre page : construction du matériau
([Construction](champs-materiau.md)), l'assemblage
([`pyrucast.matrix`](../reference/matrix.md)), le chargement réparti
([Flux imposé](../echanges.md#flux-imposé)), [Comportement](comportement.md), [Résolution](solveur.md).

## Coordonnées et déplacement

| Python | Effet |
|---|---|
| [`node_field.positions(mesh, …)`](../reference/node_field.md#node_field-positions) | un `NodeField` portant les coordonnées des nœuds (`"X"`, `"Y"`, `"Z"`), une zone par sous-maillage. |
| [`coords.set(field, …)`](../reference/coords.md#coords-set) | **écrit** les coordonnées de la configuration active depuis un champ `"X"/"Y"/"Z"`. |
| [`coords.displace(field, …)`](../reference/coords.md#coords-displace) | **ajoute** un champ de déplacement aux coordonnées de la configuration active. |
| [`coords.displace_from(field, reference, target, …)`](../reference/coords.md#coords-displace_from) | **pose** la configuration `target` en `X + u`, en absolu à partir de la configuration `reference` : rappelée, elle repart de `X`, rien ne s'accumule. |
| `Coords.in_config(config)` (méthode) | `with coords.in_config(i):` le bloc calcule sur la configuration `config` ; celle d'avant redevient active à la sortie, même après une exception. Voir [Coords](../coords.md#plusieurs-configurations). |

`positions` est le pont géométrie → champ : on en tire un `NodeField` qu'on
peut tracer, dériver, ou réinjecter après calcul (`displace` pour passer à la
configuration déformée). En grandes transformations, la configuration courante
vit dans un jeu à part du même `Coords`, posé par `displace_from` et rendu
actif le temps d'un calcul par `in_config` : voir
[Grandes transformations](../mecanique/grandes-transformations.md).

## Restriction, fusion, consolidation

| Python | Effet |
|---|---|
| [`node_field.restrict(field, mesh)`](../reference/node_field.md#node_field-restrict) | restreint un `NodeField` aux nœuds de `mesh`, sur un support que partagent toutes les restrictions au même `mesh`. Chaque zone du résultat prend les composantes des zones de `field` qui portent au moins un de ses nœuds ; un sous-maillage qui n'en porte aucun ne donne pas de zone, et un `mesh` sur un autre `Coords` donne un champ vide. Un sous-maillage listé deux fois donne une seule zone. |
| [`node_field.restrict_like(field, target)`](../reference/node_field.md#node_field-restrict_like) | relit `field` sur le support **et** les composantes de `target`, zone par zone : chaque zone de `target` donne une zone, et les composantes que `field` ne donne pas à ses nœuds valent 0. Le résultat se combine directement avec `target`. |
| [`element_field.restrict(field, fespace)`](../reference/element_field.md#element_field-restrict) | pose un `ElementField` sur les sous-espaces de `fespace` (chacun une fois). Une maille prend ses valeurs d'une zone de même définition (type, interpolation, quadrature) qui tient la même maille (mêmes nœuds, même ordre), 0 sinon. Chaque zone du résultat prend les composantes des zones qui tiennent au moins une de ses mailles ; un sous-espace qui n'en partage aucune ne donne pas de zone. |
| [`element_field.restrict_like(field, target)`](../reference/element_field.md#element_field-restrict_like) | relit `field` sur les sous-espaces **et** les composantes de `target`, zone par zone, à 0 celles que `field` n'a pas. Le résultat se combine directement avec `target`. |
| [`node_field.merge(a, b)`](../reference/node_field.md#node_field-merge) | union de deux `NodeField`, consolidée — c'est le nom de `a \| b`. |
| [`node_field.consolidate(field)`](../reference/node_field.md#node_field-consolidate) | fusionne les zones de **même support** en vérifiant la cohérence des valeurs partagées. |
| [`element_field.consolidate(field)`](../reference/element_field.md#element_field-consolidate) | fusionne les zones d'une même `FiniteElementSpace` (union des composantes) — le pendant de `\|`, qui les laisse côte à côte. |

Les deux `restrict` et les deux `restrict_like` lisent le champ de la même
façon, pour chaque zone du résultat, qu'on appelle ici la cible :

1. si la cible n'est pas sur le `Coords` du champ, elle ne partage rien avec
   lui, et rien n'est cherché ;
2. pour chaque zone du champ, une **table de correspondance** donne, pour
   chaque nœud (ou maille) de la cible, sa ligne dans cette zone, ou son
   absence. Une zone posée sur le support même de la cible n'en a pas besoin :
   la ligne k est la ligne k. Les autres cherchent chaque nœud de la cible
   dans la table « nœud → ligne » de leur support, ou chaque maille dans une
   table de leurs mailles, en parallèle. Une seule table est construite par
   support, même s'il porte plusieurs zones ;
3. une zone dont la table ne trouve rien est écartée. `restrict` garde les
   composantes des zones restantes, et ne crée pas la zone cible s'il n'en
   reste aucune. `restrict_like` garde celles de la cible ;
4. la copie, en parallèle sur les lignes de la cible, ne cherche plus rien :
   elle lit les tables. Pour chaque composante, la première zone qui porte la
   ligne et la composante l'emporte.

La consolidation d'un `NodeField` est exactement la **finalisation** de l'union
`|` : après déduplication par handle, les zones définies sur le même `SubMesh`
deviennent une seule zone portant l'union de leurs composantes — une composante
définie par plusieurs zones doit y avoir la **même valeur** partout (sinon
erreur). Une vérification inter-supports finale impose qu'un nœud partagé par
des zones de supports différents s'accorde sur toute composante commune.
Le même `consolidate` accepte un `ElementField` (opération `element_field.consolidate`) :
les sous-champs d'une même `FiniteElementSpace` fusionnent en une zone portant
l'union de leurs composantes — utile pour réunir des zones matériau bâties par
physique sur une fespace partagée (`k` thermique + `E`/`nu`/`alpha` mécanique) en
un champ matériau unique lu par chaque physique.

## Projection sur un autre maillage

{{#pyalgo node_field.project}}

`project(field, mesh, target, tol=1e-6)` (aussi `field.project(mesh, target)`)
porte un champ nodal aux nœuds de `target` en l'interpolant par les **mailles
de `mesh`** : un nœud de `target` situé dans une maille de `mesh` reçoit
`Σ Nᵢ(ξ) f(nœudᵢ)`, les fonctions de forme de cette maille en ses coordonnées
de référence (une maille quadratique interpole quadratiquement), pour toutes
les composantes. C'est le `PROI` de Cast3M sur une géométrie. Un champ nodal ne
porte pas de mailles, d'où l'argument `mesh`, qui doit être sur le même
`Coords` que le champ ; `target` peut vivre dans un autre `Coords`, pour porter
un champ sur une pièce remaillée.

Un nœud de `target` **hors** de `mesh` — au-delà de `tol` hors de l'élément de
référence de chaque maille, un jeu sans unité — reçoit **0**, comme un champ
nodal lit un nœud qu'il ne définit pas : on projette ainsi un patch sur un
maillage plus grand. Le résultat a une zone par sous-maillage de `target`,
comme `positions`. Les nœuds de `target` sont localisés une seule fois.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:node_field-project}}
```

**Un champ aux points de Gauss se projette aussi.** Avec un `ElementField`,
chaque nœud de `target` reçoit la valeur que donnent **les seuls points de
Gauss de la maille qui le contient** : leur ajustement aux moindres carrés sur
cette maille — celui-là même qui colore la maille sur un tracé —, évalué au
point. Rien n'est moyenné entre mailles : deux voisines peuvent donner deux
valeurs différentes sur leur face commune, et une suite de points qui passe de
l'une à l'autre montre ce saut. Un point posé exactement sur une face partagée
est lu dans l'une des deux ; pour suivre un champ le long d'une ligne, on place
les points entre les nœuds. `mesh` est alors le maillage du champ : chacun de
ses sous-maillages doit porter une zone du champ.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:projection_gauss}}
```

Les valeurs relevées aux nœuds d'une zone POI1 se tracent ensuite le long de la
ligne qu'ils forment : voir [Le long d'une ligne](../evolution.md#le-long-dune-ligne).

## Bande de valeurs (`ge` / `gt` / `le` / `lt`)

`select` et `mask` partagent la même **bande de valeurs**, fixée par quatre
bornes de comparaison qui reprennent une pour une les opérateurs Python :

| Argument | Test | Opérateur |
|---|---|---|
| `ge` | `v ≥ ge` | `>=` |
| `gt` | `v > gt`  | `>`  |
| `le` | `v ≤ le` | `<=` |
| `lt` | `v < lt`  | `<`  |

On donne **au plus une** borne basse (`ge` *ou* `gt`) et **au plus une** borne
haute (`le` *ou* `lt`), et **au moins une** borne en tout ; une borne absente
laisse ce côté ouvert. Erreur si aucune borne, ou si la borne basse dépasse la
haute.

## Sélection par valeur

`select` extrait, **zone par zone**, la partie du support d'un champ dont les
valeurs tombent dans la bande. C'est un filtre par valeur qui renvoie un
`Mesh` — un sous-maillage par zone traitée (les zones restent séparées, rien
n'est moyenné ni fusionné).

| Python | Effet |
|---|---|
| `select(field, ge=None, gt=None, le=None, lt=None, components=None)` | sous-ensemble du support du champ respectant la bande, une zone à la fois. |

- **Type de champ.** Sur un `NodeField` / `SubNodeField`, on sélectionne les
  **nœuds** : chaque zone donne un sous-maillage **POI1** des nœuds retenus.
  Sur un `ElementField` / `SubElementField`, on sélectionne les **cellules** :
  chaque zone donne un sous-maillage de **son propre type d'élément**, et une
  cellule n'est retenue que si **tous** ses points de Gauss passent (la bande
  doit tenir tout le long de la cellule).
- **Composantes.** `components=None` teste **toutes** les composantes de chaque
  zone. Une liste `components` ne teste **que** ces composantes, et seulement
  sur les zones qui les portent **toutes** — une zone à laquelle il manque une
  composante demandée est **ignorée** (aucun sous-maillage produit).
- **Combinaison (ET).** Quand plusieurs composantes sont testées, elles sont
  combinées en **ET** : un nœud / une cellule n'est retenu que si **chaque**
  composante testée est dans la bande.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:mesh-select}}
```

## Masque par valeur

`mask` garde la **structure exacte** du champ (mêmes zones, même support, mêmes
composantes) et se contente de réécrire les valeurs : `1.0` là où la bande
tient, `0.0` sinon — **composante par composante** (le `MASQUE` de Cast3M). Le
résultat est donc du **même type** que l'entrée et se multiplie terme à terme
avec elle. Un `NodeField` est masqué par nœud, un `ElementField` par point de
Gauss.

| Python | Effet |
|---|---|
| [`node_field.mask(field, …)`](../reference/node_field.md#node_field-mask), [`element_field.mask(field, …)`](../reference/element_field.md#element_field-mask) | champ `0/1` de même structure que l'entrée. |

- **Pas de ET entre composantes** (contrairement à `select`) : chaque valeur est
  testée pour elle-même.
- **Composantes.** `components=None` teste toutes les composantes. Une liste
  `components` ne teste **que** celles-ci ; les autres restent à `1.0` (neutre
  pour le produit), et une zone à laquelle il manque une composante demandée
  reste tout à `1.0`.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:mask}}
```

Les opérateurs `>=`, `>`, `<=`, `<` sur un champ (`NodeField`, `SubNodeField`,
`ElementField`, `SubElementField`) renvoient le masque correspondant contre le
scalaire de droite. `==` / `!=` gardent leur sens Python habituel (identité).

> Exemple complet et exécutable : `examples/field_mask.py` (lancer avec
> `python examples/field_mask.py` après `maturin develop`).

## Extraction et renommage de composantes (`EXCO`)

Deux opérateurs travaillent sur le **jeu de composantes** d'un champ, sans
toucher au support ni aux valeurs — l'équivalent de `EXCO` de Cast3M. Tous deux
acceptent les quatre saveurs (`NodeField`, `SubNodeField`, `ElementField`,
`SubElementField`) et renvoient la même saveur.

| Python | Effet |
|---|---|
| `filter_components(field, components)` | ne garde que les composantes nommées, zone par zone. `components` est un **nom** (`str`) ou une **liste** de noms — typiquement le résultat de `model.primal_vars()`. |
| `rename_component(field, old, new)` | renomme la composante `old` en `new` (métadonnée seule, aucune valeur déplacée). |

`filter_components` traite chaque zone indépendamment :

- une zone ne portant **aucune** des composantes demandées est **abandonnée** ;
- une zone ne portant **que** des composantes demandées (rien à retirer) voit
  son sous-champ **partagé tel quel** (handle copié, pas de duplication) ;
- une zone mixte est reconstruite sur le même support avec les seules
  composantes demandées, dans **son propre** ordre.

`components` peut être un **sur-ensemble** des composantes du champ (les noms
absents sont ignorés) : passer `model.primal_vars()` à un résultat de `solve`
pour en retirer les inconnues duales (multiplicateurs de Lagrange) est l'usage
visé. Un champ qui ne porte aucune des composantes demandées donne un champ
**vide** : ce qu'il en porte, c'est rien. Sur un sous-champ, en revanche,
`filter_components` lève une erreur si aucune n'y est : une zone garde au moins
une composante.

`rename_component` laisse **inchangée** (handle partagé) toute zone ne portant
pas `old`. Erreur si aucune zone ne porte `old`, ou si une zone concernée a déjà
une composante nommée `new`.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:filter_rename}}
```

**Sucre d'indexation** (façon pandas/numpy) : sur **les quatre saveurs**
(`NodeField`, `SubNodeField`, `ElementField`, `SubElementField`), une clé
**chaîne** ou **liste de chaînes** appelle `filter_components` et renvoie la
même saveur. Les autres clés gardent leur sens : `int`/`slice` → accès aux
zones sur un agrégat ; le tuple d'accès à une valeur sur un sous-champ
(`sub[node, "UX"]`, `sub[cell, gauss, "E"]`) est inchangé.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:indexation}}
```

L'accesseur `champ.components()` (présent sur les quatre saveurs) donne la
liste des composantes, d'où l'idiome **« reprojeter `u1` sur les composantes
de `u2` »** :

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:alignement}}
```

Côté Rust, `filter_components` / `select_components` acceptent indifféremment
un `&str`, un tableau `["u_x", "u_y"]` ou un `Vec<String>` (trait
`IntoComponentNames`) — donc `field.filter_components(model.primal_vars())`
passe directement.

## Dérivation géométrique (vers les points de Gauss)

Ces opérateurs ne dépendent **que** de l'espace EF et du champ — aucune
physique. Ils produisent l'`ElementField` que le
[comportement](comportement.md) (`integrate_behavior`) consomme ensuite ; au
niveau d'un modèle, [`strain`](#le-b-du-modèle--strainmodel-solution-materials--elementfield)
choisit pour chaque loi celui qui la nourrit. Ils
partagent tous le même moteur parallèle : le driver `nodal_pointwise`
(déterministe bit-à-bit, cf. [Parallélisme](../developper/parallelisme.md)),
pendant nodal de `element_pointwise`.

### `interp_to_gauss(field, fespace)` → `ElementField`

{{#pyalgo element_field.interp_to_gauss}}

Interpole un champ **nodal** vers les points de Gauss (valeurs, pas dérivées) :

\\[
f(\xi_g) = \sum_i f_i\\, N_i(\xi_g).
\\]

Le résultat porte les **mêmes composantes** que l'entrée, une valeur par
`(cellule, point de Gauss)`. C'est le pendant « valeurs » de `gradient`
(direction nœuds → Gauss du `CHAN` de Cast3M) : typiquement pour porter une
température nodale aux points de Gauss avant `thermal_strain`.

### `gradient(field, fespace)` → `ElementField`

{{#pyalgo element_field.gradient}}

Gradient d'un champ nodal aux points de Gauss, cellule par cellule :

\\[
\nabla f = \sum_i f_i\\, \nabla N_i \quad \text{évalué en chaque } \xi_g.
\\]

Le rang de chaque composante se lit sur les noms du champ :

| Le champ porte | Le gradient a |
|---|---|
| un vecteur `u` : `u_x, u_y` (et `u_z` en 3D), dans n'importe quel ordre | son tenseur `grad_u_ij = ∂u_i/∂x_j`, rangé par lignes (ligne = composante, colonne = dérivée) : `grad_u_xx, grad_u_xy, grad_u_yx, grad_u_yy` en 2D, neuf composantes en 3D |
| en plus, sur un espace axisymétrique | le terme circonférentiel `grad_u_zz = u_r / r`, placé après toutes les dérivées |
| toute autre composante, comme `T` | une composante par axe : `grad_T_x, grad_T_y` |

En axisymétrie, `x` est le rayon `r` : un anneau de matière qui s'éloigne de
l'axe de `u_r` s'allonge autour de lui de `u_r / r`. Ce terme est celui que
`deformation` met dans `F_zz = 1 + u_r / r` ; un scalaire n'en a pas.

Un gradient scalaire est ce que lit une thermique (`grad_T_x`, `grad_T_y`). Un
gradient de vecteur est un tenseur, que `tensor_dot`, `tensor_ddot` et
`divergence` lisent sous le nom `grad_u`.

### `deformation(u, fespace, measure="linear")` → `ElementField`

{{#pyalgo element_field.deformation}}

Déformation d'un champ de déplacement aux points de Gauss, dans la **mesure**
choisie. `u` doit porter exactement `space_dim` composantes (déplacement selon
x, y, z). On note \\(H = \nabla u\\) et \\(F = I + H\\) :

| `measure` | formule | composantes |
|---|---|---|
| `"linear"` (défaut) | \\(\varepsilon = \tfrac12(H + H^\top)\\) | `eps_xx`, `eps_xy`, … |
| `"gradient"` (`"F"`) | \\(F = I + H\\) | toutes les `F_ij`, ligne par ligne |
| `"green_lagrange"` | \\(E = \tfrac12(F^\top F - I)\\) | `E_xx`, `E_xy`, … |
| `"right_cauchy_green"` (`"C"`) | \\(C = F^\top F\\) | `C_xx`, … |
| `"left_cauchy_green"` (`"b"`) | \\(b = F F^\top\\) | `b_xx`, … |
| `"hencky"` (`"log"`) | \\(\tfrac12 \ln C\\) | `H_xx`, … |
| `"euler_almansi"` (`"almansi"`) | \\(e = \tfrac12(I - b^{-1})\\) | `e_xx`, … |
| `"jacobian"` (`"J"`) | \\(J = \det F\\), le rapport des volumes | `J` seul |

Chaque mesure a son **préfixe** : on ne peut pas en lire une à la place d'une
autre. Une mesure symétrique produit une composante `<préfixe>_<ai><aj>` par
entrée indépendante `i ≤ j`. Le gradient `F`, qui n'est pas symétrique, les
produit toutes (9 en 3D, 4 en 2D).

La mesure linéarisée est en convention **tenseur**
(`eps_xy = ½(∂u_x/∂y + ∂u_y/∂x)`, **pas** le cisaillement ingénieur `γ`).
C'est l'entrée du comportement de l'[élasticité](../mecanique/elasticite.md).
Les mesures finies valent zéro (ou \\(I\\) pour `C` et `b`) sous une
rotation rigide finie, contrairement à `eps`.

En 2D, une composante `<préfixe>_zz` est ajoutée (sauf à `J`) : l'entrée
**hors plan**. Dans le plan, le déplacement ne déforme pas cette direction :
`eps_zz = 0`, \\(F_{zz} = 1\\). Sur un sous-espace
[axisymétrique](../coords.md#repère-de-révolution), c'est l'entrée
**orthoradiale**, construite sur \\(H_{\theta\theta} = u_r / r\\), que le
gradient méridien ne peut pas exprimer : `eps_zz = u_r / r`,
`F_zz = 1 + u_r / r`… (cf. [Axisymétrie](../mecanique/elasticite.md#théorie)).

Une transformation dégénérée (\\(\det F = 0\\)) donne des valeurs non
finies pour Hencky et Almansi : rien n'est vérifié au point de Gauss.

`"jacobian"` rend le seul scalaire `J`, entrée orthoradiale comprise sur un
sous-espace axisymétrique. Une maille **retournée** a `J ≤ 0` en un de ses
points : c'est ce que le [pas à pas](../pas-a-pas.md#grands-déplacements)
vérifie à chaque itéré en grands déplacements. Aucune autre mesure ne le voit :
`C = FᵀF` reste défini positif quand `F` change de signe, si bien que
Green–Lagrange et Hencky se calculent sans broncher sur une maille retournée.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:element_field-deformation}}
```

### `thermal_strain(model, temperature, materials, t_ref)` → `ElementField`

{{#pyalgo element_field.thermal_strain}}

Déformation thermique de libre dilatation (Cast3M `EPTH`), pour la
thermomécanique **non couplée** :

\\[
\varepsilon_{th} = \alpha\\,(T - T_{ref})\\,\big[\\,1,1,(1),0,0,0\\,\big].
\\]

Une zone par loi continue du modèle (élasticité, plasticité, endommagement)
dont le matériau donne `alpha`, sur son espace EF. Les autres sous-modèles
(une zone sans `alpha`, une conduction, une barre, une poutre, une contrainte)
n'en produisent pas : si rien ne se dilate, le champ rendu est vide, et le
soustraire ne change rien. `temperature` est un champ **par éléments** portant
`"T"` (p. ex. produit par `interp_to_gauss`) ; `alpha` est lu dans le champ
matériau, où il voyage comme composante **facultative** des lois continues (à
côté de `E`/`nu`, cf. [Élasticité](../mecanique/elasticite.md)).
`material_field` ignore un nom qu'aucune loi ne déclare : une faute de frappe
sur `alpha` supprime la dilatation sans message.

La sortie a **exactement la même disposition** que ce que `strain` donne à la
loi : composantes normales à `α·ΔT`, cisaillements nuls et, en 2D, la
composante hors plan `eps_zz`. Elle vaut `α·ΔT` en déformations planes (un
corps long se dilate aussi dans sa longueur, que la cinématique bloque) et en
axisymétrie (un solide de révolution se dilate aussi circonférentiellement) ;
elle est nulle en contraintes planes, où la loi calcule elle-même la
déformation hors plan sous \\(\sigma_{zz} = 0\\). Ainsi
`strain(model, u) - thermal_strain(model, ...)` donne la déformation
mécanique `ε(u) − ε_th`. Aucun couplage n'est fait ici : l'utilisateur compose
la charge thermique et la contrainte réelle `σ = D:(ε − ε_th)` à partir des
briques (`elastic_stress`, `integrate_behavior`, `internal_forces`) — cf.
l'[exemple thermomécanique](../mecanique/elasticite.md#théorie).

Le modèle donne aussi la mesure que lit chaque loi : la même dilatation y est
donnée exactement, `½((1 + αΔT)² − 1)` en Green–Lagrange (`E_*`),
`ln(1 + αΔT)` en Hencky (`H_*`), sous les noms que lit la loi — cf.
[Grandes transformations](../mecanique/grandes-transformations.md).

### `elastic_stress(model, strain, materials)` / `elastic_strain(model, stress, materials)` → `ElementField`

{{#pyalgo element_field.elastic_stress element_field.elastic_strain}}

L'**opérateur élastique** d'un modèle aux points de Gauss, dans les deux sens
(Cast3M `ELAS`) :

\\[
\sigma = \mathbb D : \varepsilon
\qquad\text{et}\qquad
\varepsilon = \mathbb D^{-1} : \sigma .
\\]

`D` est l'opérateur avec lequel chaque loi **prédit** — pas la réponse de la
loi elle-même : la matrice de Hooke d'une élasticité dans sa symétrie
(isotrope, orthotrope, anisotrope), le `D` isotrope du prédicteur élastique
d'une plasticité, le `D` **non endommagé** que dégrade une loi
d'endommagement. Le matériau n'a besoin que des constantes élastiques (`E`,
`nu` en isotrope) : le `sigma_y` d'une plasticité n'y joue aucun rôle. C'est ce
dont un solveur incrémental a besoin pour transformer un incrément de
déformation imposé (thermique, donné) en la contrainte qu'il causerait si rien
ne plastifiait — la pseudo-force `F* = ∫ Bᵀ D Δε*` — ou pour ramener une
contrainte à la déformation élastique qui la porte sous d'autres modules
(`(D⁻¹ₙ₊₁ − D⁻¹ₙ) σₙ` quand le matériau varie avec la température).

L'entrée et la sortie en déformation sont en convention **tensorielle**,
disposition de `deformation` et `thermal_strain`. En contraintes planes,
`elastic_stress` donne `sigma_zz = 0` quel que soit `eps_zz`, et
`elastic_strain` écrit dans `eps_zz` la déformation hors plan que cause la
contrainte, `−ν(σ_xx + σ_yy)/E` en isotrope : \\(\sigma_{zz} = 0\\) s'inverse
avec la souplesse complète du matériau. Une zone par
sous-modèle continu ; un sous-modèle sans opérateur élastique (conduction,
barre, poutre, contrainte) n'en produit pas. `elastic_strain` échoue là où `D`
est singulier (un module nul).

Deux fonctions plutôt qu'une qui lirait le sens sur les noms des composantes :
les deux sens ne font pas la même opération, et l'état que rend
`integrate_behavior` porte **à la fois** des `sigma_*` et des `eps_*`.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:element_field-elastic_stress}}
```

### `von_mises(model, stress, coefficients=[0.5, 0.5, 0.5, 1.5, 1.5, 1.5])` → `ElementField`

{{#pyalgo element_field.von_mises}}

La **contrainte équivalente** aux points de Gauss : von Mises par défaut, la
forme anisotrope de Hill avec ses six coefficients `[F, G, H, L, M, N]` :

\\[
\sigma\_{eq}^2 = F(\sigma\_{yy}-\sigma\_{zz})^2 + G(\sigma\_{zz}-\sigma\_{xx})^2 +
H(\sigma\_{xx}-\sigma\_{yy})^2 + 2L\\,\sigma\_{yz}^2 + 2M\\,\sigma\_{xz}^2 +
2N\\,\sigma\_{xy}^2
\\]

Avec \\( F = G = H = 1/2 \\) et \\( L = M = N = 3/2 \\), c'est von Mises,
\\( \sqrt{3 J\_2} \\) — la valeur par défaut. `stress` porte les contraintes
qu'écrivent les lois (`sigma_xx`, … : la sortie d'`elastic_stress` ou l'état
d'`integrate_behavior` conviennent, quoi qu'ils portent d'autre). Le **modèle**
dit quelles zones portent une contrainte de milieu continu ; leur dimension dit
quelles composantes lire :

| dimension | composantes lues | prises nulles |
|---|---|---|
| 3D | les six `sigma_*` | — |
| 2D (toute cinématique) | `sigma_xx`, `sigma_yy`, `sigma_zz`, `sigma_xy` | `yz`, `xz` |

En 2D, `sigma_zz` est la contrainte hors plan — nulle en contraintes planes —
ou l'orthoradiale en axisymétrie.

Le résultat a une zone par sous-modèle continu, sur ses points de Gauss, et une
seule composante, `von_mises`. Aussi en méthode : `model.von_mises(stress)`.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:element_field-von_mises}}
```

### `principal_stress(model, stress)` → `ElementField`

{{#pyalgo element_field.principal_stress}}

Les **contraintes principales** aux points de Gauss : les trois valeurs
propres de la matrice de contrainte, de la plus grande à la plus petite.
`stress` porte les contraintes qu'écrivent les lois (`sigma_xx`, …). Le
**modèle** dit quelles zones portent une contrainte de milieu continu ; leur
dimension dit quelles composantes lire :

| dimension | composantes lues | prises nulles |
|---|---|---|
| 3D | les six `sigma_*` | — |
| 2D (toute cinématique) | `sigma_xx`, `sigma_yy`, `sigma_zz`, `sigma_xy` | `yz`, `xz` |

En 2D, la contrainte hors plan `sigma_zz` prend sa place dans l'ordre avec les
deux valeurs dans le plan : `sigma_1` est toujours la plus grande.

Le résultat a une zone par sous-modèle continu, sur ses points de Gauss, et les
trois composantes `sigma_1`, `sigma_2`, `sigma_3`, de la plus grande à la plus
petite. Aussi en méthode : `model.principal_stress(stress)`.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:element_field-principal_stress}}
```

### `stress_measure(stress, gradient, target)` → `ElementField`

{{#pyalgo element_field.stress_measure}}

Une contrainte convertie, point par point, d'une mesure à l'autre, avec le
gradient de la transformation `F` (`deformation(u, fespace, "gradient")`) :
Cauchy `sigma_*`, Kirchhoff `tau_*`, Piola–Kirchhoff 1 `P_*` (non symétrique)
et 2 `S_*`, duale de Hencky `T_*`. La mesure d'entrée se reconnaît à ses noms,
une par zone ; `target` nomme celle qu'on veut (`"cauchy"`, `"kirchhoff"`,
`"pk1"`, `"pk2"`, `"hencky"`). C'est
ainsi que la contrainte lagrangienne d'une loi en grandes transformations
devient la `P` que lisent les forces internes, ou la Cauchy des résultats —
la moitié « contraintes » de Cast3M `CONF`. Une **barre** se reconnaît à son
effort de Piola–Kirchhoff 2 axial `S_n` : `"pk1"` en fait le vecteur effort
nominal `P_x, P_y(, P_z) = S_n F t₀`, `"cauchy"` l'effort vrai `n = λ S_n`
(`t₀` sa direction sur la configuration active, la référence, comme `F`).
Formules et exemples :
[Grandes transformations](../mecanique/grandes-transformations.md).

### `rotate_frame(field, gradient)` → `ElementField`

{{#pyalgo element_field.rotate_frame}}

Un champ de matériau dont les axes (`V1X, V1Y` en 2D, `V1X…V2Z` en 3D) tournent
avec la pièce, point par point, de la rotation `R` de la décomposition polaire
`F = R U` : `v = R v₀`, d'où `k = R k₀ Rᵀ`. `F` est lu dans `gradient`, que
produit `deformation(u, fespace, "gradient")` **sur la référence**. Les autres
composantes sont recopiées telles quelles : la matière est la même, seuls ses
axes suivent la rotation. Une zone sans axes (matériau isotrope) revient
partagée, sans copie ; une zone qui n'en porte qu'une partie est une erreur.
C'est ce que lit une conduction ou une diffusion calculée sur la pièce
déformée. Pas de méthode : elle exige des axes et un gradient nommés. Exemple :
[Grandes transformations](../mecanique/grandes-transformations.md#la-conduction).

### `divergence(field)` → `NodeField`

{{#pyalgo node_field.divergence}}

Divergence **faible** (consistante) d'un champ vectoriel par éléments — l'adjoint
de `gradient` :

\\[
d_i = \int_\Omega \nabla N_i \cdot F\\, d\Omega
\approx \sum_{\text{cell}} \sum_g (\nabla N_i \cdot F)\big|_g\\, |J|_g\\, w_g,
\\]

accumulé par nœud. C'est l'opérateur `Bᵀ`, transposé du gradient : il vérifie
`⟨∇f, F⟩ = ⟨f, div F⟩`. Ce sont des **quantités intégrées**, pas les valeurs
ponctuelles de `∇·F` (pas de projection L²). Le rang de la grandeur se lit à
ses noms : voir [`node_field.divergence`](../reference/node_field.md#node_field-divergence).

### `cell_integral(field, target)` → `ElementField` et `to_nodes(field, reduction)` → `NodeField`

{{#pyalgo element_field.cell_integral node_field.to_nodes}}

Deux briques par maille (Cast3M `INTG 'ELEM'`, puis `CHAN 'NOEUD'` et `CHAN 'CHPO'`) :

- `element_field.cell_integral` intègre chaque composante **maille par maille**,
  avec la quadrature du champ d'entrée :
  `v_e = Σ_g f(g)·|J|_g·w_g` (le `2πr` inclus en axisymétrique). Le résultat vit
  sur `target`, un espace **à un point par maille** du même maillage —
  `FiniteElementSpace(mesh, quadrature="REDUCED")`, un seul point au barycentre,
  le support `'GRAVITE'` de Cast3M ;
- `node_field.to_nodes` ramène un champ aux points de Gauss sur les nœuds.
  Chaque maille ajuste ses valeurs de Gauss sur ses propres nœuds, par moindres
  carrés sur ses fonctions de forme ; une maille qui a moins de points que de
  nœuds donne à chacun la moyenne de ses points, donc un champ à un point par
  maille donne à chaque nœud la valeur de la maille. Chaque nœud combine
  ensuite ce que lui donnent les mailles qui le touchent, zones confondues :
  - `"average"` (par défaut) : la **moyenne** des mailles qui portent la
    composante, 0 là où aucune ne la porte. C'est la valeur qu'on attend en un
    nœud : un champ interpolé depuis les nœuds revient exactement, et les sauts
    d'une maille à l'autre sont adoucis ;
  - `"sum"` : la **somme** `Σ_{e ∋ i} v_e`, sans moyenne ni poids.

Intégrer `1` donne la mesure de chaque maille ; la sommer aux nœuds donne le
volume que représente chaque nœud — le poids d'un solveur incrémental pour
mettre ses résidus à une échelle comparable (l'accélération d'Anderson pondère
par `(Σ_e |Ω_e|)^{-1/2}`).

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:node_field-to_nodes}}
```

### `beam_deformation(field, fespace, material)` → `ElementField`

{{#pyalgo element_field.beam_deformation}}

Déformations **généralisées** d'une poutre — [Bernoulli](../mecanique/bernoulli.md)
comme [Timoshenko](../mecanique/timoshenko.md) — à partir d'un champ de
déplacements et de rotations. Un opérateur pour les trois configurations, lues
sur la dimension du maillage :

| `Coords` | DDL lus | composantes produites |
|---|---|---|
| 1-D | `w, theta` | `kappa, gamma` |
| 2-D | `u_x, u_y, r_z` | `eps, kappa, gamma` |
| 3-D | six | `eps, kappa_y, kappa_z, torsion, gamma_y, gamma_z` |

C'est le produit `B · u`, avec le `B` de l'élément
(`models::beam::b_into`) — celui-là même dont la rigidité intègre `Bᵀ D B` et
dont les [forces internes](champs.md) intègrent le transposé. Les déformations
sont évaluées **à chaque point de Gauss** : la courbure varie le long d'une
travée non chargée (`M' = V`), seul le cisaillement est constant (`V' = 0`).

Le **matériau** est exigé, et c'est la signature honnête : `Φ = 12EI/(G·A_s·L²)`
décide de la distribution de courbure. Un matériau sans aire de cisaillement —
celui d'une poutre de Bernoulli, sans `A_s` (ni `A_sy`, `A_sz` en 3-D, où `G`
reste pour la torsion) — signifie `Φ = 0`, si bien que le même opérateur sert
les deux théories sans qu'on ait à lui dire laquelle. Le résultat se donne au
[comportement](comportement.md) pour obtenir les efforts de section.

### `shell_deformation(field, fespace, formulation)` → `ElementField`

{{#pyalgo element_field.shell_deformation}}

Déformations généralisées d'une [coque](../mecanique/coques.md), depuis les six
DDL `u_x…u_z, r_x…r_z`. `formulation` vaut `"thick"` ou
`"kirchhoff"` : les lignes de membrane, de vrillage et de cisaillement sont
partagées, mais celles de **flexion** sont toute la différence entre les deux.

| formulation | composantes produites |
|---|---|
| `thick` | `eps_xx, eps_yy, eps_xy`, `kappa_xx, kappa_yy, kappa_xy`, `drill`, `gamma_xz, gamma_yz` |
| `kirchhoff` | les mêmes, sans les deux déformations de cisaillement |

Toutes dans le repère **local** de la facette. `drill` est le résidu de
vrillage `θ_z − ω_z`, dont l'effort conjugué est un moment que la rigidité
intègre comme les autres.

Le cisaillement transverse est **constant par élément**, échantillonné au point
réduit — le point même où la rigidité l'intègre. Ce n'est pas une
simplification : c'est l'intégration réduite qui empêche une coque mince de
bloquer, lue de l'autre côté. L'échantillonner ailleurs rapporterait une
déformation que l'élément ne porte pas.

## Le `B` du modèle : `strain(model, solution, materials)` → `ElementField`

{{#pyalgo element_field.strain}}

Les producteurs ci-dessus connaissent un espace EF, pas une loi. `strain` est
leur pendant au niveau du **modèle** : il demande à chaque loi quel producteur
la nourrit, l'applique à **ses** inconnues sur **son** espace, et rend l'entrée
de toutes les lois du modèle — le `EPSI` de Cast3M, étendu à toutes les
physiques. Aussi en méthode : `model.strain(solution, materials)`.

| sous-modèle | producteur | zone rendue |
|---|---|---|
| élasticité, plasticité, endommagement, barre | `deformation` | `eps_*`, ou la mesure de la loi (`E_*`, `H_*`) |
| conduction, Fick | `gradient` | `grad_T_*`, `grad_c_<espèce>_*` |
| rayonnement | `interp_to_gauss` | `T` aux points |
| poutres Bernoulli, Timoshenko | `beam_deformation` | `eps`, `kappa*`, `gamma*`, `torsion` |
| coque | `shell_deformation` | `eps_*`, `kappa_*`, `drill`, `gamma_*` |

Chaque loi lit **ses** inconnues de `solution` par leur nom : une même solution
— déplacement, température, multiplicateurs — sert tout le modèle, et une
inconnue absente vaut zéro. Les sous-modèles sans loi (contraintes, charges,
échanges) ne produisent rien. `materials` n'est lu que par les poutres, dont la
répartition flexion / cisaillement dépend de `Φ = 12EI/(G·A_s·L²)`. Ce que la
loi déclare, c'est son producteur (`BehaviorSubModel::strain_operator`, méthode
**requise** : une physique nouvelle ne peut pas l'oublier) ; l'opérateur tient
la vue de la solution une fois pour toutes les lois.

**`strain` et `internal_forces` sont transposés.** Les éléments finis portent
deux couples de variables duales : déplacement / force aux nœuds,
déformation / contrainte aux points de Gauss. Le travail se mesure des deux
côtés — `f·u` aux nœuds, `Σ_g w_g |J_g| σ:ε` aux points — et `Bᵀ W` est
l'adjoint de `B` pour ces deux produits :

\\[
\sigma \cdot W (B u) = (B^\mathsf{T} W \sigma) \cdot u
\qquad \forall\\, u,\ \sigma ,
\\]

le principe des travaux virtuels écrit au niveau discret :

```text
   nœuds                         points de Gauss
   u      ───── strain (B) ─────▶  ε
                                   │  integrate_behavior (la loi)
   f_int  ◀── internal_forces ───  σ
                (Bᵀ W)
```

D'où `K = Bᵀ W D B`, symétrique si et seulement si `D` l'est, et, pour une loi
linéaire, `internal_forces(integrate_behavior(strain(u))) = K·u` à l'arrondi
près — ce que vérifie l'exemple. [`divergence`](#divergencefield--nodefield) est
le cas scalaire du même `Bᵀ`, et l'adjoint de `gradient`. En grandes
transformations, la transposition lie la *variation* `δE = sym(Fᵀ∇₀δu)` aux
efforts : `internal_forces` lit alors la contrainte nominale `P = F S`
(cf. [Grandes transformations](../mecanique/grandes-transformations.md)), et la
tangente gagne la rigidité géométrique. Elle ne tient plus pour un terme non
variationnel (advection, pression suiveuse, relation non associée), ni dès que
les deux côtés n'utilisent pas les mêmes points : c'est pourquoi
`shell_deformation` lit le cisaillement au point réduit où la rigidité
l'intègre.

**Un modèle couplé se passe de `consolidate`.** Deux lois sur un même maillage
(thermique et mécanique) donnent deux zones sur un même espace. Chaque
consommateur — `integrate_behavior` (les états de début et de fin de pas),
`internal_forces`, `tangent`, `geometric` — prend la zone qui porte ce qu'il lit,
comme le matériau est déjà résolu par ses composantes.

**Pourquoi `strain` et pas `deformation`.** En anglais, *deformation* désigne la
transformation elle-même (`F`, et les tenseurs `C`, `b`, qui valent `I` en
mouvement rigide) ; *strain* en est une **mesure**, qui s'annule en mouvement
rigide (`ε`, `E`, `ln U`), et le mot consacré pour les déformations
généralisées des poutres et coques. L'opérateur géométrique, qui produit les
deux, garde donc `deformation` ; ce que lit une loi est un *strain*. Le
gradient thermique en est un abus assumé, comme les `internal_forces` d'un
problème thermique.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:element_field-strain}}
```

## Maths élément par élément

Onze fonctions de [`pyrucast.field`](../reference/field.md) (`abs`, `sqrt`,
`exp`, `log`, `log10`, `cos`, `sin`, `tan`, `sinh`, `cosh`, `tanh`) appliquent
une fonction scalaire à **chaque valeur** d'un champ et renvoient un **nouveau**
champ du même type, comme numpy, sans protection sur le domaine. Elles se
combinent à l'arithmétique scalaire des champs (`f + s`, `f * s`, cf.
[Champ](../field.md)) pour bâtir des expressions par composante.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:maths}}
```

## Produits contractés de deux tenseurs

{{#pyalgo element_field.tensor_dot element_field.tensor_ddot}}

Deux opérateurs multiplient, point de Gauss par point de Gauss, deux tenseurs
d'ordre 2 portés par des champs aux points de Gauss. Ils ne demandent pas de
modèle : comme `divergence`, ils lisent chaque tenseur d'après les noms de ses
composantes, sous le nom qu'on leur donne (`A` ci-dessous).

| Espace | Lu symétrique | Lu complet (si `A_yx`, `A_zx`, `A_zy` existent) | Terme `A_zz` |
|---|---|---|---|
| 1D | `A_xx` | — | — |
| 2D plan | `A_xx, A_xy, A_yy` | `A_xx, A_xy, A_yx, A_yy` | lu si le champ le porte ; absent, il vaut 0 |
| 2D axisymétrique | `A_xx, A_xy, A_yy` | `A_xx, A_xy, A_yx, A_yy` | exigé : c'est le terme circonférentiel |
| 3D | `A_xx, A_xy, A_xz, A_yy, A_yz, A_zz` | les 9, rangés par lignes | dans la liste |

En 2D plan, le terme `A_zz` compte quand il existe : en déformations planes
avec dilatation, `σ_zz` et la déformation élastique `ε_zz` ne sont pas nuls, et
leur produit fait partie de l'énergie `σ:ε`. Un gradient de déplacement plan
n'en porte pas, et son produit n'en a pas.

Les deux champs sont appariés par sous-espace, comme dans
[`psca`](../reference/field.md#field-psca) : le résultat a une zone par
sous-espace que les deux portent, dans l'ordre du premier ; un sous-espace
qu'un seul des deux porte ne donne pas de zone. Les deux tenseurs peuvent
venir du même champ. Ces deux produits correspondent au `*` de Cast3M entre
deux gradients, et à ses opérateurs `ENER` et `WORK`.

### `tensor_dot(a, b, a_prefix, b_prefix, prefix)` → `ElementField`

Le produit simplement contracté :

\\[
(A \cdot B)\_{ij} = \sum_k A_{ik}\\, B_{kj}.
\\]

Le résultat est le tenseur complet `prefix`, rangé par lignes (`p_xx, p_xy,
p_yx, p_yy` en 2D, neuf composantes en 3D), suivi de `p_zz` quand les deux
tenseurs portent leur terme `zz`. L'ordre compte : `A·B` n'est pas `B·A`, et le
produit n'est pas symétrique, même quand un des deux tenseurs l'est.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:element_field-tensor_dot}}
```

Avec A = [[1, 2], [2, 3]] et B = [[4, 5], [6, 7]], `p` vaut [[16, 19], [26, 31]].

### `tensor_ddot(a, b, a_prefix, b_prefix)` → `ElementField`

Le produit doublement contracté :

\\[
A : B = \sum_{i,j} A_{ij}\\, B_{ij}.
\\]

Un terme hors diagonale rangé une seule fois dans un tenseur symétrique tient
la place de deux termes : il compte deux fois. Le résultat porte une seule
composante, `tensor_ddot`, et `A:B = B:A`. La trace d'un tenseur est `A:I`,
avec `I` un champ uniforme qui porte `I_xx = I_yy = I_zz = 1` et `I_xy = 0` :
il n'y a pas d'opérateur de trace à part.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:element_field-tensor_ddot}}
```

Ici `A:B` = 1·4 + 2·5 + 2·6 + 3·7 = 47, et la trace de B vaut 4 + 7 = 11.

## Réduction

{{#pyalgo measure.xty measure.integral measure.xtx}}

Deux produits scalaires, à ne pas confondre — ils diffèrent par **ce qui est
réduit** et donc par le **type du résultat** :

| Python | Cast3M | Réduit | Résultat |
|---|---|---|---|
| `xty(x, y)` | `XTY` | tout (nœuds/points × composantes) | un `float` |
| `psca(x, y)` | `PSCA` | les composantes seules, nœud par nœud | un **champ** à une composante `"psca"` |

Les deux exigent la **même saveur** d'opérandes (`NodeField`, `SubNodeField`,
`ElementField`, `SubElementField`), alignent les composantes **par nom** (l'ordre
peut différer ; `xty` accepte aussi des paires de noms, voir plus bas) et associent les valeurs comme l'arithmétique de
[Champ](../field.md#entre-deux-champs) : la somme ne porte que sur les
`(support, composante)` **partagés** par les deux champs ; un support ou une
composante d'un seul côté n'a pas de vis-à-vis et **ne contribue pas**. Un nœud
que plusieurs zones portent compte une fois dans `xty`.

- `xty` (produit scalaire **global**, `dot` / `dot_field`) → un `float` ;
- `psca` (`pscal` / `pscal_field`) → un **champ** (composante `"psca"`), une zone
  par support partagé.

### `xty(x, y)` → `float`

Produit scalaire **global** des deux champs entiers
([`measure.xty`](../reference/measure.md#measure-xty)) :

\\[
x \cdot y = \sum_i \sum_c x_{i,c}\\, y_{i,c},
\\]

la somme parcourant **toutes** les valeurs, un nœud que plusieurs zones portent
compté une fois.

Quand les noms diffèrent d'un champ à l'autre, `pairs` dit quelles composantes
multiplier : `xty(du, f, [("u_x", "f_x"), ("u_y", "f_y")])` est le travail de la
force `f` le long du déplacement `du`,

\\[
x \cdot y = \sum_i \sum_{(a, b)} x_{i,a}\\, y_{i,b}.
\\]

Une composante peut entrer dans plusieurs paires ; une paire qu'un des deux
champs ne porte pas n'ajoute rien.

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:measure-xty}}
```

L'addition flottante n'étant pas associative, le total dépend
du nombre de threads jusqu'au dernier ULP — comme le solveur, ce n'est pas
reproductible bit à bit.

### `psca(x, y)` → champ (même saveur que les entrées)

Produit scalaire **nœud par nœud** (ou point par point) — réduction sur les
**composantes seules**, le support est conservé :

\\[
p_i = \sum_c x_{i,c}\\, y_{i,c}.
\\]

Le résultat porte une seule composante `"psca"` (voir
[`field.psca`](../reference/field.md#field-psca)). Chaque sortie est écrite une
fois (par nœud) ⇒ indépendant du nombre de threads.

### `integral(field, component, fespace=None)` → `float`

Intègre un champ sur son support par la **quadrature éléments finis**
([`measure.integral`](../reference/measure.md#measure-integral)) :

\\[
\int_\Omega f \\, d\Omega \\;=\\; \sum_{\text{cell}} \sum_g f(\text{cell}, g)\\, |J|_g\\, w_g .
\\]

Un `NodeField` est d'abord relevé aux points de Gauss par les fonctions de
forme ; un `ElementField` y est déjà. Comme `xty`, la somme flottante dépend du
nombre de threads jusqu'au dernier ULP. En interne, la réduction parallèle sur
les cellules passe par le driver `kernel::reduce_cells`.

### Somme, `xtx` et norme

Pour une **résultante de forces déjà nodales** (sortie de `internal_forces`,
réactions…), la résultante est une simple **somme par nœud** — exposée comme
méthode, à côté de `min` / `max` :

| Réduction | Réduit | Résultat |
|---|---|---|
| `field.min(comp)` / `field.max(comp)` | une composante | un `float` (exact) |
| `field.min()` / `field.max()` | toutes les composantes | un `float` (exact) |
| `field.sum(comp)` | une composante (`Σ` nœuds/points) | un `float` |
| `xtx(field)` | toutes les valeurs au carré (`Σ v²`, `XTX`) | un `float` |
| `xtx(field, components=[…])` | seules ces composantes au carré | un `float` |
| `field.norm(p)` | toutes les valeurs : `(Σ \|v\|ᵖ)^(1/p)`, `p = 2` par défaut, `p = 0` pour le plus grand `\|v\|` | un `float` |
| `field.norm(p, components=[…])` | seules ces composantes | un `float` |

Sur un champ aux nœuds, `sum`, `xtx` et `norm` comptent une fois un nœud que plusieurs
zones portent : il n'y a qu'une valeur (voir [Champ](../field.md#les-règles-de-cohérence)).
Elles regroupent la somme en parallèle : dépendantes du nombre de threads au
dernier ULP (contrairement à `min` / `max`, exactes quel que soit l'ordre).
`norm()` vaut `√xtx(field)`, et `norm(components=[…])` vaut
`√xtx(field, components=[…])`. Un champ sans valeur, par exemple un
`filter_components` qui ne garde rien, a une norme nulle ; de même, `norm` et
`xtx` ignorent une composante que le champ ne porte pas, et valent `0` s'il
n'en porte aucune.

Appelées **sans argument**, `min` et `max` lisent le champ comme la liste plate
de ses valeurs — toutes composantes confondues, et, au niveau agrégat, toutes
zones confondues. C'est l'esprit de `xtx`, et la même mise en garde : sur un
champ dont les composantes ne portent pas la même unité (`sigma_xx` à côté de
`sigma_xy`), la réponse est « la plus petite valeur là-dedans », pas une
grandeur physique — il faut alors nommer la composante. Pour la liste des
extremums composante par composante, une compréhension suffit :
`{c: f.min(c) for c in f.components()}`.

Pour `xtx` et ses arguments, voir
[`measure.xtx`](../reference/measure.md#measure-xtx).

```python
{{#include ../../../tests/python/test_doc_ops_champs.py:sommes}}
```

## À venir

Le module est conçu pour accueillir d'autres dérivations sur le même patron
`(champ, espace EF) → champ` : projection L² vers les nœuds (`project_to_nodes`),
mesures non linéaires de déformation (Green-Lagrange). Elles arriveront avec les
premiers besoins.
