# Champ aux nœuds (NodeField/SubNodeField)

Un champ aux nœuds porte des valeurs **par nœud** : une température, un
déplacement, des forces nodales, les positions des nœuds. Là où un [champ aux
points de Gauss](element-field.md) donne une valeur à chaque point
d'intégration de chaque maille, celui-ci en donne une à chaque nœud, que les
mailles voisines partagent. C'est un [agrégat](aggregate.md) de **zones** :

- une **zone** (`SubNodeField`) range les valeurs des nœuds de son
  **support**, une zone de maillage POI1 ;
- un **champ** (`NodeField`) est une liste de zones, qui n'ont pas forcément
  les mêmes composantes : un champ multiphysique porte `T` sur tout le domaine
  et `ux`, `uy` sur la partie solide seulement.

Les règles communes aux deux familles de champs (composantes, règles de
cohérence, statistiques, arithmétique) sont décrites dans [Champ](field.md) ;
cette page en donne ce qui est propre aux nœuds.

## Créer et lire un champ

`pyrucast.NodeField(maillage, [("T", 20.0), "ux"])` crée une zone par zone du
maillage, avec ces composantes, et refuse un maillage qui liste deux fois la
même zone ; sur une seule zone de maillage (`SubMesh`), le champ a une zone. Un
couple `(nom, valeur)` donne à la composante cette valeur en tout nœud, un nom
seul la met à zéro. `pyrucast.NodeField.empty()` est un champ vide, que `|`
complète. `NodeField(zone, noms, values=a)` remplit une zone à partir d'un
tableau (voir [Échanger avec numpy](#échanger-avec-numpy)).
`NodeField.with_components_per_submesh(maillage, [["T", "ux"], ["T"]])` donne
une liste de composantes **par** zone. Une liste vide, un nom en double, un
nombre de listes qui ne correspond pas aux zones sont refusés, comme une même
composante donnée deux fois sur un même support.

Le champ se lit nœud par nœud : `champ.value(nœud, "T")` lit la première zone
qui porte ce nœud et cette composante, et lève une erreur si aucune ne les
porte. `champ.values(nœuds, "T")` lit plusieurs nœuds d'un coup et rend leurs
valeurs dans le même ordre ; `nœuds` est une liste de `Node`, ou une zone ou un
maillage dont la connectivité est lue dans l'ordre (pour une zone POI1, ses
nœuds). Un nœud d'un autre `Coords` est refusé.

On écrit **dans une zone** : `champ[i]` ou `champ.unit()` la rendent, et ce
sont des vues (écrire dans la zone, c'est écrire dans le champ). Dans une
zone, un nœud se désigne par lui-même (`zone[nœud, "T"]`, `set_value`) ou par
sa **ligne**, son rang dans le support de la zone (`get(ligne, rang)`, `set`,
`node_values`). Les opérations par composante, comme `add_to_component`,
s'appliquent au champ entier, en place, dans toutes les zones qui portent la
composante.

```python
{{#include ../../tests/python/test_doc_conteneurs.py:node_field_api}}
```

| `NodeField` | |
|---|---|
| `len(champ)`, `champ[i]`, `for zone in champ`, `unit()`, `\|`, `add_sub` | l'interface des [agrégats](aggregate.md) |
| `support()` | le support de chaque zone, dans l'ordre, partagé |
| `components()` | l'union des composantes des zones |
| `value(nœud, "c")`, `values(nœuds, "c")` | une valeur, ou une liste dans l'ordre des nœuds |
| `node_count` | le nombre de nœuds distincts, toutes zones confondues |
| `min(c)`, `max(c)`, `sum(c)` | sur toutes les zones qui portent `c` ; `sum` compte une fois un nœud partagé |
| `norm(p)`, `norm(p, [c, …])` | la norme des valeurs, de toutes les composantes ou de celles nommées, `p = 2` par défaut, `p = 0` pour la plus grande valeur absolue ; un nœud partagé compté une fois |
| `champ["c"]`, `filter_components([…])`, `rename_component(a, b)` | un champ réduit à ces composantes, ou une composante renommée |
| `add_to_component(c, s)`, `mul_to_component(c, s)`… | une opération sur une composante, en place |
| `check()` | vérifie que les zones s'accordent sur les nœuds qu'elles partagent |
| `consolidate()` | fond les zones posées sur un même support (voir [Combiner](#combiner-des-champs)) |
| `plot(…)` | le tracé, voir [Visualisation](#visualisation) |

| `SubNodeField` (zone) | |
|---|---|
| `support()` | son support, une zone POI1 partagée |
| `node_count`, `component_count` | ses deux dimensions |
| `value(nœud, "c")`, `zone[nœud, "c"]` | une valeur, par nœud et nom de composante |
| `set_value(nœud, "c", v)`, `zone[nœud, "c"] = v` | écrire une valeur |
| `get(ligne, rang)`, `set(ligne, rang, v)` | par ligne et rang de composante |
| `get_by_node(nœud, rang)`, `set_by_node(nœud, rang, v)` | par nœud et rang de composante |
| `node_values(ligne)` | toutes les composantes d'une ligne, dans l'ordre |
| `set_uniform("c", v)` | la composante `c` à `v` en tout nœud |
| `components()`, `component_index("c")` | les composantes, le rang de l'une |
| `numpy.asarray(zone)`, `memoryview(zone)` | ses valeurs, lues sans copie (voir [Échanger avec numpy](#échanger-avec-numpy)) |

## Échanger avec numpy

Une zone se lit comme un tableau : `numpy.asarray(zone)` rend ses valeurs
**sans les copier**, en lecture seule, sous la forme `(nœuds, composantes)`.

- Les **lignes** sont les nœuds du support, `zone.support()`, dans l'ordre de
  ses mailles : la ligne `i` est le nœud de rang `i`, celui que lit
  `zone.get(i, …)`.
- Les **colonnes** sont les composantes, dans l'ordre de `zone.components()`.

```python
{{#include ../../tests/python/test_doc_numpy.py:numpy_lire_noeuds}}
```

Le tableau lit la mémoire même du champ : tant qu'il existe, la zone refuse
toute écriture (`BufferError`), et l'accepte de nouveau quand le dernier
tableau a disparu (voir [Modèle mémoire](memory-model.md#prêter-la-mémoire-à-numpy)).
`numpy.array(zone)` en fait une copie, que l'on peut garder et modifier sans
bloquer la zone. `memoryview(zone)` donne le même bloc sans numpy.

Le champ entier n'est pas un tableau : ses zones peuvent porter des
composantes différentes et partager des nœuds. On lit donc zone par zone.

Dans l'autre sens, `NodeField(support, noms, values=a)` construit une zone à
partir d'un tableau :

- `support` donne **une** zone : un `SubMesh`, ou un maillage d'une seule zone ;
- `noms` sont des noms seuls, ceux des colonnes de `a`, dans l'ordre ;
- `a` a la forme que rend `numpy.asarray` : `(nœuds, len(noms))`, une ligne par
  nœud du support de la zone, ou `(nœuds,)` pour une seule composante.

```python
{{#include ../../tests/python/test_doc_numpy.py:numpy_construire_noeuds}}
```

Les valeurs sont copiées une fois, dans la mémoire du champ. Sont refusés :

- une forme qui ne correspond pas, même de bonne longueur (un tableau
  transposé n'est pas lu de travers) ;
- un tableau qui n'est pas en float64 C-contigu (le message renvoie à
  `numpy.ascontiguousarray(a, dtype=float)`) ;
- un couple `(nom, valeur)` dans `noms` ;
- un support de plusieurs zones : on construit une zone par zone, puis on les
  assemble avec `|`.

Une liste Python plate convient pour une seule composante.

## Le support : une zone POI1

Chaque zone est posée sur une zone de maillage **POI1** : une liste de nœuds,
un par maille. La ligne `i` de la zone est le `i`-ème nœud de ce support ; le
champ ne range que ses valeurs et lit ses nœuds dans le support.

Sur n'importe quelle zone, le champ prend pour support son **compagnon POI1** :
la zone POI1 de ses nœuds distincts, dans leur ordre de première apparition,
celle que rend `zone.to_poi1()`.

- **Une zone POI1 qui ne cite chaque nœud qu'une fois** est son propre
  compagnon : le champ la prend pour support, telle quelle.
- **Toute autre zone** (TRI3, HEX8…, ou une zone POI1 qui cite deux fois un
  nœud) reçoit un compagnon que la zone de maillage calcule une fois et garde
  en [cache](#ce-qui-est-mis-en-cache) : deux champs construits sur le même
  maillage reçoivent le même support. Une zone POI1 qui répète un nœud est
  donc acceptée, sur ses nœuds distincts : le champ range une ligne par nœud.

Le support est [scellé](mesh.md#scellement), puisque le champ range ses lignes
dans l'ordre de ses nœuds. La zone TRI3 d'où vient le compagnon, elle, reste
modifiable. Si on lui ajoute une maille, elle oublie son compagnon : les champs
déjà posés restent valides sur l'ancien, et un champ construit ensuite se pose
sur un nouveau compagnon. Les deux ne se combinent plus nœud à nœud ;
`pyrucast.node_field.restrict(champ, maillage)` porte l'ancien sur le nouveau
(voir [Maillage](mesh.md#ce-quune-zone-garde-en-cache)).

`champ.support()` rend le support de chaque zone, dans l'ordre, et
`zone.support()` celui d'une zone. C'est le même objet, pas une copie : un
champ construit dessus se combine nœud à nœud avec le premier. Le champ garde
son support en vie. Quand ce support est le compagnon d'une autre zone, un TRI3
par exemple, le champ ne tient pas cette zone : il n'a pas besoin d'elle.

```python
{{#include ../../tests/python/test_doc_conteneurs.py:node_field_support}}
```

## Nœuds partagés entre zones

Deux zones de maillage qui se touchent partagent leurs nœuds de frontière, et
un champ posé sur elles range ces nœuds **dans chaque zone**, comme `a` et `d`
dans le premier exemple. La [deuxième règle de
cohérence](field.md#les-règles-de-cohérence) veut qu'un tel nœud ait la même
valeur dans toutes les zones qui le portent, pour chaque composante qu'elles
ont en commun. Le champ s'appuie sur elle :

- `value`, `values` et les opérateurs qui lisent le champ (`restrict`,
  `gradient`…) prennent chaque composante dans la première zone qui porte le
  nœud et cette composante ;
- `sum`, `norm`, `node_count`, `pyrucast.measure.xtx` et `xty` comptent un nœud
  partagé une fois ;
- `add_to_component` et les autres opérations par composante modifient toutes
  les zones à la fois, et gardent donc la règle.

L'union la vérifie (voir [Combiner](#combiner-des-champs)), et une opération
entre deux champs vérifie son résultat quand une composante y est calculée
dans une zone et recopiée dans une autre (voir
[Champ](field.md#entre-deux-champs)). Écrire dans une zone, en revanche, ne
touche pas les autres :
`T[0][d, "T"] = 30.0` laisse l'ancienne valeur de `d` dans la zone du haut.
`champ.check()` compare alors les valeurs exactement et lève une erreur au
premier désaccord.

## Combiner des champs

Les opérations par un scalaire et entre deux champs suivent les règles de
[Champ](field.md#calculer-avec-des-champs) : les valeurs s'associent par support
et par composante, et deux zones s'associent quand leurs supports sont le même
objet.

L'**union** `a | b` réunit les zones sans toucher aux valeurs :

- les zones posées sur un **même** support sont fondues en une, qui porte
  l'union de leurs composantes ; une composante portée des deux côtés doit y
  avoir les mêmes valeurs ;
- les zones posées sur des supports **distincts** restent côte à côte, et
  doivent s'accorder sur les nœuds qu'elles partagent.

Un désaccord lève une erreur. `pyrucast.node_field.merge(a, b)` est cette même
union. `add_sub` ajoute une zone telle quelle, sans rien fondre, et refuse une
zone qui porterait une composante déjà portée sur son support ;
`consolidate()` fond ensuite les zones qui partagent un support, après la même
vérification.

```python
{{#include ../../tests/python/test_doc_conteneurs.py:node_field_combiner}}
```

## D'où viennent ces champs, et où ils vont

Les opérateurs qui **produisent** un champ aux nœuds sont rangés dans
`pyrucast.node_field` (détail dans [Opérateurs sur les
champs](algorithmes/champs.md) et [`pyrucast.node_field`](reference/node_field.md)) :

| Famille | Opérateurs |
|---|---|
| géométrie | `positions(maillage)`, les coordonnées des nœuds, une composante par axe |
| d'un champ aux points de Gauss | `divergence`, `to_nodes` |
| assemblage | `internal_forces`, `external_forces` |
| d'un champ aux nœuds | `restrict`, `restrict_like`, `project`, `merge`, `consolidate`, `mask` |
| d'une liste de modes | `project_on_basis` (des forces ramenées sur les modes), `recombine` (des coordonnées modales ramenées aux nœuds) ; voir [Modes propres et base modale](algorithmes/modes.md) |

La résolution en produit un aussi : `pyrucast.solver.solve(K, f)` pose sa
solution sur les supports des blocs de la matrice, ceux que
`restrict(…, maillage)` donne sur le même maillage (voir
[Résolution](algorithmes/solveur.md#les-supports-de-la-solution)).

Ces champs sont ensuite **consommés** :

- portés aux points de Gauss : `interp_to_gauss`, `gradient`, `deformation`,
  `beam_deformation`, `shell_deformation`, `strain` (dans
  `pyrucast.element_field`) ;
- comme second membre de `solve`, où un degré de liberté qu'aucune zone ne
  porte vaut zéro ;
- pour déplacer les nœuds : `pyrucast.coords.set`, `displace`,
  `displace_from`, qui traitent une fois un nœud partagé ;
- par `pyrucast.model.update_contact`, les réductions de `pyrucast.measure`
  (`integral`, `xtx`, `xty`), l'export (`pyrucast.export.to_arrays(…,
  node_fields=[…])`, `export_vtm`, `export_vtk`) et le tracé.

## Ce qui est mis en cache

Un champ aux nœuds ne garde **aucun cache** : une zone ne contient que ses
valeurs, les noms de ses composantes et son support. Il s'appuie sur deux
caches des zones de maillage (détaillés dans
[Maillage](mesh.md#ce-quune-zone-garde-en-cache)) :

- **le compagnon POI1**, gardé par la zone de maillage d'origine, calculé à la
  première demande puis rendu tel quel — ou la zone elle-même, pour une zone
  POI1 qui ne cite chaque nœud qu'une fois. C'est lui qui donne le même
  support à `NodeField(maillage, …)`, à `restrict(…, maillage)`, à la solution
  de `solve` et aux sorties de `divergence` et de `to_nodes` sur ce
  maillage : ils se combinent nœud à nœud. Il épargne aussi le dédoublonnage
  des nœuds de la zone à chaque nouveau champ ;
- **l'index des nœuds**, gardé par le support : la table « nœud → ligne »,
  construite à la première lecture par nœud (`value`, `set_value`, `values`,
  les opérateurs qui lisent le champ nœud par nœud). Elle sert ensuite à tous
  les champs posés sur ce support : trouver la ligne d'un nœud ne parcourt plus
  la liste.

Le support étant scellé, son index ne change plus. Le compagnon POI1, lui, est
oublié dès que la zone de maillage d'origine change.

## Visualisation

`champ.plot(component="T")` trace **un point coloré par nœud** : le support
POI1 n'a pas de mailles, aucune surface ne s'en déduit. Pour colorer les
mailles, on passe le champ au maillage : `maillage.plot(field=champ,
component="T")`. Voir [Visualisation](visualization.md).

## Sauvegarde

[`pyrucast.save`](sauvegarde.md) écrit le champ avec ce dont il a besoin : son
support et le `Coords` de ses nœuds. Deux champs posés sur un même support et
sauvés dans un même fichier sont relus sur un même support : ils se combinent
nœud à nœud, comme avant.

`load` fabrique des objets neufs, et leurs nœuds appartiennent au `Coords`
relu. Un `Node` du script qui a écrit le fichier y est refusé : on lit le champ
relu avec le nœud relu de même identifiant, que `coords().acquire(id)` rend.

```python
{{#include ../../tests/python/test_doc_sauvegarde.py:noeud_relu}}
```

Le compagnon POI1 d'une zone de maillage n'est pas écrit : c'est un cache. Le
champ relu retrouve son support, mais la zone de maillage relue ne sait plus
qu'il était son compagnon, et `to_poi1` lui en fabrique un nouveau. Un champ
construit sur le maillage relu se pose sur ce nouveau compagnon et ne se
combine pas nœud à nœud avec le champ relu : `|` les garde en deux zones, aux
mêmes nœuds. `restrict(champ, maillage)` porte le champ relu sur le nouveau
compagnon :

```python
{{#include ../../tests/python/test_doc_sauvegarde.py:compagnon}}
```

Une zone POI1 qui ne cite chaque nœud qu'une fois n'a pas de compagnon à
recalculer, puisqu'elle est le sien : un champ relu posé sur elle partage son
support avec les champs qu'on pose ensuite sur cette zone relue.

## Côté Rust

`SubNodeField` porte le `Handle<SubMesh>` de son support, ses noms de
composantes et un `Vec<f64>` à plat, rangé **ligne → composante** :

```text
values[ligne * component_count + c]
```

Les composantes d'un nœud sont donc contiguës : `node_values(ligne)` en rend
la tranche sans copie.

Le `Handle<SubMesh>` du support est le **compagnon POI1 lui-même**, sans objet
intermédiaire. `SubMesh::to_poi1(&zone)` rend un clone du `Handle` de la zone
quand elle est son propre compagnon, et sinon garde le compagnon dans un
`OnceLock` et en rend un clone du `Handle` ; le champ garde ce clone. Un
`Handle` étant un `Arc<RwLock<SubMesh>>`, le champ tient un clone du même
`Arc` que la zone (son propre compagnon) ou que son cache (le compagnon d'une
autre zone) ; dans le second cas, le champ ne référence pas la zone d'origine.

`NodeField` est l'agrégat de `Handle<SubNodeField>`. Son `check_push` refuse
une zone d'un autre `Coords`, son `check_add` une composante déjà portée sur le
support de la zone (première règle), et son `finalize`, appelé à la fin de
chaque union, est `ops::node_field::consolidate`.

```rust,ignore
{{#include ../../tests/doc_conteneurs.rs:champ_nodal}}
```

- **Contrat commun.** Les noms de composantes, `min`/`max`/`sum`, les
  opérations par composante et l'arithmétique viennent des traits `SubField`
  et `Field` (`src/containers/field.rs`), partagés avec le champ aux points de
  Gauss.
- **Ligne d'un nœud.** `SubNodeField::index_of` passe par
  `SubMesh::node_index()`, un `OnceLock<HashMap<NodeId, usize>>` du support ;
  `index_of_with` prend un verrou de lecture déjà tenu, pour une boucle qui
  cherche beaucoup de nœuds.
- **Lecture par les opérateurs.** `NodeFieldView` tient un verrou de lecture
  sur chaque zone et sur son support pendant tout un opérateur (`gradient`,
  `restrict`, `project`, le tracé…), et lit les valeurs en place.
- **Un nœud une fois.** `first_rows` parcourt les zones dans l'ordre et donne
  chaque nœud une fois, à la première zone qui le porte : c'est ce
  qu'utilisent `node_ids`, `node_count` et le déplacement des nœuds.
