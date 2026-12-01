# Visualisation

La visualisation des maillages est **optionnelle** : elle est gardée par des *features* Cargo et n'est donc compilée que sur demande.

| Feature Cargo | Apport | Dépendances ajoutées |
|---|---|---|
| (aucune) | rien — bibliothèque de calcul pure | — |
| `viz` | export PNG + SVG (rendu CPU) | `plotters` |
| `viz-interactive` | + fenêtre interactive (souris) | `plotters`, `winit`, `softbuffer` |

`viz-interactive` implique `viz`. Pour un environnement sans serveur d'affichage (CI headless, conteneur), on s'arrête à `viz` : tout l'export image fonctionne.

> **Installé depuis PyPI ?** Les wheels publiées compilent `viz` et `viz-interactive` ; la sdist, sur laquelle `pip` retombe quand aucune wheel ne correspond à la plateforme, ne compile que le cœur de calcul — `mesh.plot()` n'y existe pas. `pyrucast.__features__` dit ce que porte l'installation en cours, et [« Ce que porte chaque distribution »](compilation.md#ce-que-porte-chaque-distribution) détaille les deux cas.

```sh
# Bibliothèque de calcul pure (par défaut).
cargo build

# Avec export PNG/SVG.
cargo build --features viz

# Avec fenêtre interactive.
cargo build --features viz-interactive

# Côté Python (pour les tests pytest) : les features passées en ligne de
# commande *remplacent* celles du pyproject, il faut donc redonner
# `extension-module` en plus de `viz`.
maturin develop --features extension-module,viz
```

## Modèle de point de vue

La caméra est décrite par une structure `View`, située sur une sphère orientée autour d'un point cible :

- `yaw` : azimut en degrés (rotation autour de l'axe Z monde) ;
- `pitch` : élévation en degrés (au-dessus du plan XY monde) ;
- `scale` : `1.0` = la bounding-box remplit l'image ; `>1` zoom, `<1` dézoom ;
- `target` : point regardé. `None` ⇒ le centre de la bounding-box de l'objet visualisé ;
- `revolve` : sur une géométrie **axisymétrique** uniquement, balaie la section méridienne pour tracer le corps de révolution (voir [plus bas](#axisymétrie--section-méridienne-ou-corps-de-révolution)). `None` (défaut) ⇒ la section plane.

Préréglages disponibles :

```rust,ignore
{{#include ../../tests/doc_visualization.rs:vues}}
```

Convention : `yaw = pitch = 0` place la caméra en `+X`, regard vers l'origine, axe `Z` vers le haut. Le repère écran qui en résulte est `(Y, Z)`.

## Une seule fonction `plot`

Toute la sortie passe par la même méthode `plot(view, save)` exposée sur `SubMesh` et `Mesh` :

| `save` | Effet | Compilation nécessaire |
|---|---|---|
| `None` | ouvre une fenêtre interactive (souris : rotation au glisser, molette : zoom) | `viz-interactive` |
| `Some(path)` avec extension `.png` | écrit un PNG | `viz` |
| `Some(path)` avec extension `.svg` | écrit un SVG vectoriel | `viz` |
| `Some(path)` avec extension `.svgz` | écrit le même SVG, gzippé | `viz` |

Tout autre extension est rejetée avec une erreur explicite. Le format vectoriel est ce qui rend ce socle particulièrement utile pour les figures de rapport : on conserve un trait propre quel que soit le zoom.

### `.svgz` : quand une étude sort des figures par centaines

`.svgz` n'est pas un autre rendu, c'est le `.svg` compressé : le dézipper rend le fichier octet pour octet. Il pèse environ le dixième, parce qu'un maillage produit un balisage très répétitif, et se lit nativement dans un navigateur ou dans Inkscape.

Il est fait pour **s'accumuler sur un disque**, pas pour être publié. Sur le web le gain est nul : les serveurs compressent déjà le `.svg` à la volée, si bien qu'un `.svgz` ne change pas un octet transféré — et il rendrait binaires des fichiers que git suit très bien en texte. C'est pourquoi les figures de ce livre restent en `.svg`.

```python
{{#include ../../tests/python/test_doc_visualization.py:formats}}
```

Le `.svg` lui-même est déjà allégé à l'écriture : le générateur de SVG répète le style complet sur chaque balise, et pyrucast retire ce que le format sait hériter — un dessin identique au pixel près, pour environ la moitié des octets.

Dans la fenêtre interactive uniquement, le point de vue courant `view=(yaw, pitch, scale)` s'affiche en permanence en haut à droite — le même ordre que le tuple accepté par `view=`, pour recopier tel quel l'angle atteint à la souris/molette dans un appel `plot()` ultérieur.

Exemple Rust :

```rust,ignore
{{#include ../../tests/doc_visualization.rs:export}}
```

Côté Python, l'API miroir prend des tuples :

```python
{{#include ../../tests/python/test_doc_visualization.py:vue}}
```

## Nom de figure / de fenêtre (`title`)

Toutes les méthodes `plot(...)` — `Mesh`, `SubMesh`, `NodeField`, `ElementField` — acceptent un argument nommé optionnel `title`, qui sert de **nom de figure** :

- en export fichier (PNG/SVG), il est gravé **centré en bas de l'image**, dans une bande réservée sous le tracé ;
- en fenêtre interactive (`save=None`), il devient le **titre de la fenêtre** (barre de titre de l'OS).

`title=None` (défaut) : aucune légende en bas et titre de fenêtre par défaut (`pyrucast`). Une chaîne vide vaut `None`.

```python
{{#include ../../tests/python/test_doc_visualization.py:titre}}
```

> Pour les **courbes** d'`Evolution` / `SubEvolution`, le `title` est la légende en haut du graphe (voir plus bas) ; il n'est pas repris en bas. Pour une **évolution de champs**, il nomme la figure comme pour un champ seul : en bas de l'image exportée, ou en titre de la fenêtre.

## Couleur de face par `SubMesh`

Chaque `SubMesh` porte une propriété `face_color` (type `RgbColor`, format `(r, g, b)` sur 8 bits) utilisée par la couche viz pour remplir les facettes. Cette donnée n'a **aucun effet sur les calculs** ; elle est simplement persistée avec le maillage et consommée par `plot`. Couleur par défaut : un bleu clair (`180, 200, 230`).

Côté Rust :

```rust,ignore
{{#include ../../tests/doc_visualization.rs:couleur}}
```

Côté Python :

```python
{{#include ../../tests/python/test_doc_visualization.py:couleur}}
```

Quand on appelle `Mesh.plot`, chaque sous-maillage est rendu avec **sa propre** `face_color`, ce qui permet de distinguer visuellement des composants regroupés dans un même maillage (par exemple : peau / cœur / interfaces).

Pour peindre **toutes** les zones d'un coup, `Mesh.set_face_color((r, g, b))` pose la même couleur sur chacune et **rend le maillage** — les mêmes zones, pas des copies —, ce qui permet de l'enchaîner : `pyrucast.mesh.circle(...).set_face_color((220, 60, 60)).plot()`. La couleur étant une donnée de tracé, un maillage **scellé** l'accepte : le sceau fige la connectivité, pas la façon de la dessiner.

## Coloration par un champ — `NodeField` ou `ElementField`

`plot` accepte un argument optionnel `field` — un [`NodeField`](node-field.md) **ou** un [`ElementField`](element-field.md), interchangeables — qui **remplace la couleur uniforme** par une couleur tirée d'une *colormap* appliquée aux valeurs du champ.

Le rendu raisonne **par élément** : pour dessiner un élément, il lui faut des valeurs à ses nœuds, propres à cet élément.

- **`NodeField`** : les valeurs nodales sont lues directement (champ continu par construction ; un nœud absent du support prend la moyenne des nœuds présents).
- **`ElementField`** : les valeurs vivent aux points de Gauss. Les valeurs nodales du tracé viennent d'un **moindre carré local à l'élément** (fit de l'interpolant Lagrange aux valeurs de Gauss de *cet* élément). Aucune moyenne entre éléments voisins : **les discontinuités inter-éléments — flux, contraintes — restent visibles**, c'est une information physique. Avec un seul point de Gauss, le fit dégénère en couleur constante par élément.

Affichage commun aux deux types :

- **Composante affichée** : la première composante du champ par défaut ; on en choisit une autre via `component="<nom>"`.
- **Échelle** : linéaire entre le minimum et le maximum **observés** sur le maillage rendu, sauf si on fixe les bornes (voir [Bornes](#bornes-de-léchelle-vmin--vmax)).
- **Colorbar** : une barre verticale graduée est dessinée sur le bord droit de l'image (bas = borne basse, haut = borne haute), avec le même dégradé que les cellules.
- **Bandeau** : en haut de l'image, le nom de la composante affichée et l'intervalle `[min, max]`.

### Rendu interpolé (`smooth`)

Par défaut (`smooth=4`), la couleur **suit les fonctions de forme à l'intérieur de chaque élément** : chaque maille est sous-découpée en sous-triangles (TRI3 → n², QUA4 → 2n²) dont la géométrie et la valeur sont évaluées par `N_i(ξ)` — y compris le gauchissement bilinéaire des QUA4/HEX8. Le filaire noir n'est tracé que sur les arêtes d'origine des éléments. `smooth=0` revient à une couleur plate par cellule (moyenne des valeurs nodales) ; monter `smooth` lisse davantage au prix de `n²` polygones par élément.

Le sous-découpage est purement graphique et interne à chaque élément : les sous-sommets d'une arête partagée sont évalués séparément de chaque côté, donc les discontinuités d'un `ElementField` traversent le rendu interpolé sans être gommées.

### Tracé d'un champ seul

- `element_field.plot(...)` fonctionne sans maillage : chaque zone retrouve son sous-maillage via son sous-espace EF (partagé, pas copié).
- `node_field.plot(...)` trace **un point coloré par nœud** : son support POI1 ne porte pas de connectivité, aucune surface ne peut être inférée — pour des surfaces, passer par `mesh.plot(field=...)` avec le maillage d'origine.

### Échelles de couleur (`cmap`)

Cinq colormaps sont disponibles, sélectionnées par leur nom (insensible à la casse). Un nom inconnu lève une erreur listant les noms acceptés.

| `cmap` | Dégradé | Usage |
|---|---|---|
| `"viridis"` *(défaut)* | violet → bleu → vert → jaune | usage général ; perceptuellement uniforme, lisible en niveaux de gris et pour les daltoniens |
| `"coolwarm"` | bleu → blanc → rouge | données signées centrées sur 0 (le blanc marque le milieu de l'échelle) |
| `"hot"` | noir → rouge → jaune → blanc | rendu thermique |
| `"gray"` | noir → blanc | impression N&B, superposition |
| `"jet"` | bleu → vert → rouge | ancien défaut, conservé |

### Bornes de l'échelle (`vmin` / `vmax`)

Par défaut l'échelle couvre le min/max des valeurs **par cellule**. On peut fixer l'une ou l'autre borne (ou les deux) — celle laissée à `None` continue de suivre les données. Utile pour **comparer plusieurs figures** sur une échelle commune, ou pour centrer une colormap divergente (`vmin = -vmax` avec `"coolwarm"`).

Côté Rust, l'argument `scale` (`ColorScale`) regroupe colormap et bornes :

```rust,ignore
{{#include ../../tests/doc_visualization.rs:champ}}
```

Côté Python, `cmap`, `vmin` et `vmax` sont des arguments nommés de `plot` :

```python
{{#include ../../tests/python/test_doc_visualization.py:champ}}
```

### Bouton de sélection dans la fenêtre interactive

En mode interactif (`viz-interactive`), un **bouton cliquable** apparaît au sommet de la fenêtre, affichant la composante actuelle et son intervalle. Deux manières équivalentes d'en changer :

- **Clic** sur le bouton — cycle dans l'ordre des composantes du champ ;
- **Touche `Tab`** — même effet, sans toucher à la souris.

La caméra (rotation à la souris, molette, axes affichés via `A`) continue de fonctionner exactement comme en plot classique ; seul un clic *sur* le bouton est intercepté, les clics ailleurs lancent une rotation comme d'habitude.

## Tracé d'une évolution

L'objet [`Evolution` / `SubEvolution`](evolution.md) expose `plot(...)`, qui s'adapte au type de valeur tabulée :

- **évolution de scalaires** → une **courbe X-Y** : l'abscisse est la variable, l'ordonnée la valeur. Un agrégat à plusieurs zones trace **une ligne par zone** avec légende ; chaque échantillon tabulé est marqué d'un point. Les libellés se règlent par `x_label` / `y_label` / `title`. Les arguments de champ (`mesh`, `component`, `cmap`, …) sont sans effet ici.
- **évolution de champs** → le champ est rendu **comme par `mesh.plot(field=...)`**, pour **une valeur tabulée** à la fois. La géométrie suit la même règle que le tracé d'un champ seul : champ par éléments → reconstruit son maillage via le support EF ; champ aux nœuds → **un point par nœud** par défaut, ou surface si on passe `mesh=<maillage>`.

```python
{{#include ../../tests/python/test_doc_visualization.py:evolution}}
```

### Slider de valeur tabulée (fenêtre interactive)

En mode interactif (`viz-interactive`, `save=None`), une évolution de champs ouvre la fenêtre avec un **slider** dessiné en bas, qui choisit **quelle valeur tabulée** est affichée (le libellé indique `frame k/n   x=…`) :

- **glisser** le curseur du slider à la souris ;
- **touches `←` / `→`** pour reculer / avancer d'un pas tabulé.

Le **bouton de composante** (clic / `Tab`) et la caméra (rotation, molette, axes via `A`) fonctionnent comme d'habitude ; un clic *sur* le slider est intercepté, ailleurs c'est une rotation. Le slider ne choisit que parmi les valeurs **tabulées** — il n'interpole pas entre elles (pour une valeur intermédiaire, voir `interpolate_node_field` et `interpolate_element_field` sur la page [Évolution](evolution.md)).

> Toutes les sous-évolutions d'un agrégat tracé doivent partager la **même grille d'abscisses** (un index de frame global l'exige) ; sinon `plot` lève une erreur.

## Types d'éléments rendus

**Tous les types d'éléments sont rendus**, chacun converti en une primitive géométrique :

| Type | Primitive | Rendu |
|---|---|---|
| `POI1` | point | un point coloré |
| `SEG2` | segment | une arête |
| `TRI3` | face | triangle plein + contour noir |
| `QUA4` | face | quadrangle plein + contour noir |
| `TET4` | faces triangulaires | la **peau** du volume (facettes de bord) |
| `HEX8` | faces quadrangulaires | la **peau** du volume (facettes de bord) |

`Mesh.plot` parcourt tous ses sous-maillages et dessine chacun selon son type. L'ajout d'un éventuel nouveau type d'élément se fera sans changement d'API, en étendant le `match` de `submesh_primitives` dans `src/viz/mesh_draw.rs`.

### Maillages volumiques pleins

Pour un sous-maillage volumique (`TET4` / `HEX8`), seules les **facettes de bord** sont dessinées : une facette partagée par deux éléments est intérieure au solide, jamais visible, et donc supprimée (une facette est de bord quand elle n'apparaît que dans un seul élément). Cela rend un maillage volumique plein comme une **surface fermée opaque** au lieu d'un enchevêtrement de toutes les facettes internes, et divise à peu près par deux le nombre de primitives.

Les facettes sont tracées **opaques** : combinées au tri en profondeur de l'algorithme du peintre, elles réalisent l'élimination des faces cachées (une facette proche recouvre intégralement celles derrière elle), si bien qu'on ne voit que la peau tournée vers la caméra. La suppression des faces intérieures s'applique aussi bien au tracé géométrique qu'à la coloration par un champ (plate **et** interpolée), de sorte qu'un champ sur un maillage volumique colore correctement sa surface externe.

### Peau opaque ou fil de fer

Pour le tracé **d'un maillage seul** (sans champ), deux styles sont disponibles :

| Style | Rendu |
|---|---|
| `Surface` *(défaut)* | la peau externe opaque ; l'intérieur est masqué |
| `Wireframe` | **toutes** les arêtes en fil de fer (y compris les arêtes intérieures des volumes), sans remplissage — un tracé transparent |

Le fil de fer trace chaque arête distincte (les arêtes partagées par plusieurs cellules ne sont dessinées qu'une fois) dans la `face_color` du sous-maillage, donc les composants d'un `Mesh` restent distinguables. Ce choix **n'a pas de sens pour la coloration par un champ** (un champ peint toujours les faces) : le combiner avec `field` lève une erreur.

Côté Rust, le style est un argument [`MeshStyle`] passé à `plot_styled` :

```rust,ignore
{{#include ../../tests/doc_visualization.rs:style}}
```

Côté Python, c'est l'argument booléen `wireframe` de `plot` :

```python
{{#include ../../tests/python/test_doc_visualization.py:wireframe}}
```

## Axisymétrie : section méridienne ou corps de révolution

Un maillage bâti sur des [coordonnées axisymétriques](coords.md) est le **demi-plan méridien** `(r, z)` d'un corps de révolution : tracé tel quel, il se lit comme une section plane 2-D — ce qui est fidèle à l'objet calculé, mais peu parlant pour montrer la pièce.

L'option `revolve` balaie cette section autour de l'axe `r = 0` et dessine le solide qu'elle décrit. **Rien n'est recalculé** : le balayage a lieu sur les primitives de rendu, juste avant la projection, donc il s'applique de la même façon au maillage seul, au fil de fer, à la coloration par un champ (plate **et** interpolée) et aux évolutions.

| Argument | Défaut | Effet |
|---|---|---|
| `revolve` | `False` | `True` ⇒ trace le corps de révolution au lieu de la section |
| `revolve_angle` | `360.0` | angle balayé en degrés, dans `]0, 360]` |

Un angle **partiel** ouvre la pièce et dessine la section méridienne — et le champ qui la colore — aux deux extrémités du balayage, comme une coupe.

```python
{{#include ../../tests/python/test_doc_visualization.py:revolve}}
```

Côté Rust, c'est le champ `revolve` de la `View`, portant un [`Revolve`] :

```rust,ignore
{{#include ../../tests/doc_visualization.rs:revolution}}
```

Demander `revolve` sur une géométrie **non** axisymétrique est une erreur : l'abscisse n'y est pas un rayon, le balayage n'aurait aucun sens.

### Ce qui est dessiné

Seul ce qui est **visible** est émis, l'algorithme du peintre faisant le reste :

- une **face** balaie un anneau de matière. Seules les arêtes de **bord** de la section engendrent une surface latérale : une arête partagée par deux cellules reste enfouie dans la matière. C'est le pendant exact de la suppression des facettes intérieures des maillages volumiques ;
- le **contour d'élément** du rendu interpolé suit la même règle, si bien que le quadrillage du maillage reste tracé sur la surface balayée ;
- **segments et points** sont répétés à chaque station angulaire, et les cercles décrits par leurs extrémités sont ajoutés : c'est le fil de fer (resp. les nœuds) du maillage balayé ;
- une arête posée **sur l'axe** (`r = 0`) ne balaie rien ; une arête qui le touche par une extrémité balaie un cône (triangles au lieu de quadrangles).

### Bascule dans la fenêtre interactive

En mode interactif, sur une géométrie axisymétrique uniquement :

- un **bouton en haut à gauche** indique l'état courant (`2D section` / `3D 360deg`) et bascule au clic ;
- **touche `R`** — même effet, sans toucher à la souris.

La caméra se recentre à chaque bascule : le corps balayé est centré sur l'axe, la section ne l'est pas, sans quoi la pièce sortirait du cadre.

## Export vers ParaView (`export_vtk`)

{{#pyalgo export.export_vtk}}

Pour les maillages industriels — ou simplement pour exploiter les filtres de
**ParaView** — `export_vtk` écrit un fichier **VTK legacy**
(`UNSTRUCTURED_GRID`) que ParaView lit nativement. C'est l'opérateur
d'*export* (`src/ops/export`), pendant « écriture » du lecteur `read_gmsh`.

```python
{{#include ../../tests/python/test_doc_visualization.py:export-export_vtk}}
```

- Chaque sous-maillage est écrit ; les types d'éléments se traduisent un pour
  un (`POI1`→VERTEX, `SEG2`→LINE, `TRI3`→TRIANGLE, `QUA4`→QUAD, `TET4`→TETRA,
  `PYRA5`→PYRAMID, `PENTA6`→WEDGE, `HEX8`→HEXAHEDRON, et leurs variantes
  quadratiques) et l'ordre local des nœuds coïncide déjà avec celui de VTK :
  la connectivité est copiée telle quelle.
- Une `Coords` 2-D est complétée en 3-D avec `z = 0`.
- Un `NodeField` donne un tableau `SCALARS` par composante aux **points**
  (valeur nodale, `0` là où le champ n'est pas défini) ; un `ElementField`
  donne un tableau par composante aux **cellules**. La valeur par cellule est
  la moyenne des points de Gauss de *cette* cellule (moyenne **intra**-élément
  uniquement — les discontinuités inter-éléments restent visibles). Le champ
  aux éléments doit couvrir toutes les cellules du maillage : il provient d'un
  espace bâti sur **ce** maillage.

L'écrivain VTK n'est qu'un **formateur** : la mise à plat (quels points, quelles
cellules dans quel ordre, quelles valeurs) vient de `to_arrays`, la sortie que
partagent tous les échanges (voir
[`to_arrays`](algorithmes/maillage-echanges.md#le-chemin-inverse--to_arrays)).

### Binaire

`binary=True` écrit les mêmes sections, les nombres en binaire brut
**gros-boutiste** comme l'exige le format legacy : fichier bien plus petit,
lecture bien plus rapide pour un gros maillage.

```python
{{#include ../../tests/python/test_doc_visualization.py:vtk_binaire}}
```

### Séries temporelles

Passée une `Evolution` de champs, `export_vtk` écrit une **série** : un fichier
par valeur tabulée, `nom_0000.vtk`, `nom_0001.vtk`…, et un index
`nom.vtk.series` (JSON) qui donne à chacun son temps, l'abscisse de
l'évolution. ParaView ouvre l'index comme un seul jeu de données muni d'un
curseur de temps. Le maillage n'est mis à plat qu'une fois pour tous les pas.

```python
{{#include ../../tests/python/test_doc_visualization.py:vtk_serie}}
```

Côté Rust : `ops::export::write_vtk_mesh`, `write_vtk_node_field`,
`write_vtk_element_field` (avec un `VtkEncoding`), `write_vtk_series`, et les
variantes `vtk_*_string` qui rendent le texte ASCII sans toucher au disque.

### Limites

- **Un seul jeu de données.** Les sous-maillages ne se distinguent pas dans
  ParaView. `export_vtm` (ci-dessous) écrit un bloc par maillage nommé.
- **Composantes en scalaires séparés.** Chaque composante donne un tableau
  `SCALARS` distinct : un déplacement `(u_x, u_y, u_z)` sort en trois
  scalaires, que *Warp By Vector* ne sait pas utiliser. `export_vtm` regroupe
  les vecteurs et les tenseurs.
- **Un champ par fichier.** `export_vtm` en écrit plusieurs dans les mêmes
  fichiers.
- **`CELL_DATA` = moyenne des points de Gauss.** VTK ne connaît pas de donnée
  au point d'intégration, dans un format comme dans l'autre. Pour garder les
  points de Gauss, passer par MED (`to_medcoupling`, `ON_GAUSS_PT`).

## Export multiblock pour ParaView (`export_vtm`)

{{#pyalgo export.export_vtm}}

`export_vtm` écrit le format XML de VTK, celui que ParaView recommande : un
fichier `.vtu` par maillage nommé, réunis par un fichier `.vtm`. ParaView
affiche chaque maillage comme un **bloc** à son nom, qu'on montre, cache ou
extrait (*Extract Block*). Plusieurs champs vont dans les mêmes fichiers, et
le déplacement y devient un vecteur dont *Warp By Vector* déforme le maillage.

```python
{{#include ../../tests/python/test_doc_visualization.py:export-export_vtm}}
```

### Blocs et champs

- `meshes` est un `dict` du nom de bloc vers le `Mesh`, tous sur un même
  `Coords`. Un `Mesh` seul donne un bloc nommé d'après le fichier
  (`plaque.vtm` → `plaque`).
- Chaque bloc porte les cellules de son maillage et les nœuds qu'elles
  référencent. Les points sont la configuration active du `Coords`, complétée
  par `z = 0` en 2-D.
- Une zone de champ se pose sur un sous-maillage quand elle est construite sur
  lui : une zone de `NodeField` sur le compagnon POI1 du sous-maillage, une
  zone d'`ElementField` sur un espace bâti sur le sous-maillage. Sinon, elle
  n'est pas écrite sur ce bloc. Dans l'exemple, le déplacement construit sur
  la plaque n'apparaît pas sur le bloc `bas`, bien qu'ils partagent des nœuds.
- Un tableau est présent sur un bloc dès qu'un de ses sous-maillages le
  porte ; il vaut 0 sur les points ou les cellules des autres sous-maillages.
- Un `ElementField` donne, par cellule, la moyenne de ses points de Gauss.
- Une même composante portée deux fois sur un même support est refusée. Sur
  deux supports différents, les deux zones remplissent le même tableau.

### Vecteurs et tenseurs

Les composantes se regroupent d'après leur nom, coupé au dernier `_` :

| Composantes | Tableau VTK |
|---|---|
| `u_x`, `u_y` (et `u_z`) | vecteur `u` à 3 composantes, `u_z = 0` en 2-D |
| `sigma_xx`, `sigma_yy`, `sigma_zz`, `sigma_xy` (et `sigma_yz`, `sigma_xz`) | tenseur symétrique `sigma` à 6 composantes, dans l'ordre XX, YY, ZZ, XY, YZ, XZ |
| `F_xx`, `F_xy`, `F_yx`, `F_yy` (et les autres `F_ij`) | tenseur `F` à 9 composantes, ligne par ligne |
| `T`, `p`, `sigma_y` seule… | un tableau par composante |

Un regroupement demande au moins deux composantes d'une même base, toutes de
la même forme. `sigma_y` seule (une limite d'élasticité) reste donc un
scalaire, et une base qui mêle `q_x` et `q_xy` garde ses composantes séparées.
Les composantes absentes valent 0. ParaView affiche les vrais noms des
composantes (`u_x`, `u_y`, `u_z`).

### Voir la déformée dans ParaView

1. Ouvrir le `.vtm`, ou le `.vtm.series` d'une série.
2. Appliquer le filtre *Warp By Vector*, vecteur `u`.
3. Régler *Scale Factor* : 1 donne la déformée réelle, davantage l'amplifie.

Les points écrits sont ceux de la configuration active, c'est-à-dire la
référence après un `step_by_step` : *Warp By Vector* les déplace de `u`. Une
contrainte portée par les cellules se colore sur la déformée.

### Séries en temps

Une `Evolution` de champs en temps `t` (`abscissa_type="t"`, le nom du temps
de `step_by_step`) donne une série :

- `path` est l'index `.vtm.series`, que ParaView ouvre comme un seul jeu de
  données muni d'un curseur de temps ;
- chaque temps `k` a son `.vtm`, `stem/stem_000k.vtm`, qui renvoie à ses
  `.vtu`, `stem/<maillage>_000k.vtu` ;
- toutes les évolutions ont les mêmes temps. Un champ fixe est écrit à chaque
  temps, pour rester visible sur toute la série ;
- chaque temps porte son propre `u` : la déformée suit le curseur.

Une évolution de scalaires n'a pas de place dans un fichier VTK et est
refusée, comme une évolution dans une autre variable que `t`, ou deux
évolutions à des temps différents.

### Fichiers écrits

| Appel | Fichiers |
|---|---|
| `export_vtm({"plaque": p, "bas": b}, champs, "plaque.vtm")` | `plaque.vtm`, `plaque/plaque.vtu`, `plaque/bas.vtu` |
| `export_vtm({"plaque": p, "bas": b}, [evolution], "essai.vtm.series")`, deux temps | `essai.vtm.series`, `essai/essai_0000.vtm`, `essai/essai_0001.vtm`, `essai/plaque_0000.vtu`, `essai/plaque_0001.vtu`, `essai/bas_0000.vtu`, `essai/bas_0001.vtu` |

`stem` est le nom de `path` jusqu'à son premier point. Le `.vtu` d'un maillage
prend son nom, chaque caractère hors `[A-Za-z0-9._-]` devenant `_` ; deux
maillages qui donneraient le même fichier sont refusés. `binary=True` écrit
les nombres en binaire brut petit-boutiste à la fin de chaque `.vtu` : bien
plus petit et plus rapide à lire. La fonction rend la liste des fichiers
écrits, celui à ouvrir en dernier.

Tous les refus ont lieu avant l'écriture du premier fichier. Les fichiers
sont écrits au fil de l'eau : la géométrie d'un maillage est mise en forme
une fois pour tous les temps, puis les tableaux de valeurs l'un après l'autre.

Côté Rust : `ops::export::vtm::write(groups, fields, path, encoding)`, où
`fields` est une liste de `VtkField` (`Node`, `Element`, `Evolution`).

## Échanger avec gmsh et Salome (`to_gmsh`, `to_medcoupling`)

{{#pyalgo export.to_gmsh export.to_medcoupling}}

Les deux sens des échanges passent par le même format à plat. Pour la lecture,
voir [`from_gmsh`](algorithmes/maillage-echanges.md#déléguer-le-maillage-à-gmsh--from_gmsh)
et [`from_medcoupling`](algorithmes/maillage-echanges.md#lire-un-fichier-med--from_medcoupling).

`to_gmsh` pousse maillages et champs dans la session gmsh en cours, comme un
nouveau modèle : chaque clé devient un groupe physique, chaque champ une vue.

```python
{{#include ../../tests/python/test_doc_gmsh.py:export-to_gmsh}}
```

`to_medcoupling` construit un `medcoupling.MEDFileData`, qu'on écrit avec sa
propre méthode `write` : chaque clé devient un groupe MED, chaque champ un
champ MED, aux points de Gauss pour un champ aux éléments.

```python
{{#include ../../tests/python/test_doc_medcoupling.py:export-to_medcoupling}}
```

> **Limite de medcoupling pour `TRI6`, `PENTA15` et `HEX20` aux points de
> Gauss.** Les éléments de référence par défaut de medcoupling ne suivent pas,
> pour ces trois types, sa propre connectivité MED (le `TRI6` répète un sommet,
> les deux autres rangent leurs nœuds milieux autrement), et son localisateur
> de points de Gauss n'en accepte pas d'autres. pyrucast déclare l'élément
> cohérent avec la connectivité écrite : le fichier est juste et se relit dans
> pyrucast, mais `getLocalizationOfDiscr()` de medcoupling le refuse. Les douze
> autres types sont localisés exactement par medcoupling.

Ni gmsh ni medcoupling ne sont des dépendances : `import pyrucast` ne charge
aucun des deux, ils ne sont importés qu'à l'appel de ces fonctions.

## Notes techniques

- Le rendu utilise l'algorithme du **peintre** : projection 3D → 2D, tri des triangles par profondeur moyenne (du plus lointain au plus proche), puis dessin des facettes pleines **opaques** suivies des arêtes noires en superposition. L'opacité assure l'élimination des faces cachées (les facettes proches recouvrent les lointaines) ; c'est ce qui fait qu'un solide 3D se lit comme un solide et non comme une coque transparente. Coût : `O(n log n)` à chaque rafraîchissement, raisonnable jusqu'à quelques milliers de cellules. Pour des maillages plus lourds ou un post-traitement avancé, exporter vers ParaView avec `export_vtm` ou `export_vtk` (voir ci-dessus).
- Limite connue de l'algorithme du peintre : pour un solide **fortement non convexe**, le tri par profondeur moyenne peut mal ordonner deux facettes qui se chevauchent en profondeur. C'est inhérent à la méthode ; un *z-buffer* par pixel le corrigerait, au prix d'un rendu non vectoriel.
- Le balayage axisymétrique (`revolve`) multiplie le nombre de primitives par le nombre de secteurs, mais **seulement sur le bord** de la section (les arêtes intérieures ne balaient rien) : le coût reste proportionnel au périmètre, pas à la surface. Une section partielle ajoute en plus une copie de la section à chaque extrémité.
- L'export reste **portable Linux ↔ Windows** : tout le rendu se fait en CPU, sans pilote GPU. Le binaire `viz-interactive` nécessite en revanche un serveur d'affichage (X11, Wayland ou Windows) à l'exécution — ce qui est attendu pour une fenêtre interactive.
- Le mode interactif est confiné à `src/viz/window.rs` ; il est entièrement encapsulé derrière la feature `viz-interactive` et ne s'invite pas dans la couche de calcul.
