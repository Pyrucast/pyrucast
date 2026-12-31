# Contact (nœud-surface)

## En bref

Empêche les nœuds d'un maillage **esclave** de pénétrer une surface
**maître**, sans frottement : deux blocs posés l'un sur l'autre, une pièce
contre un appui.

| | |
|---|---|
| opérateur | `pyrucast.model.contact(slave, master, target, smooth_normals=False)` |
| tag | `constraint` et celui de la cible |
| type | contrainte (`label()` : `"Contact"`) |
| support | les nœuds esclaves, et les facettes maîtres : `SEG2`, `SEG3` en 2-D ; `TRI3`, `QUA4`, `TRI6`, `QUA8`, `QUA9` en 3-D |

La cible est mécanique : le contact relie ses déplacements `u_x`, `u_y`, et
`u_z` en 3-D, que toute physique mécanique déclare en premier. Les deux
maillages partagent un même `Coords`. La construction [scelle](../mesh.md#scellement)
la surface maître, qu'`update_contact` relit à chaque appel : on y met toutes
ses mailles avant. La surface maître doit être **orientée** vers le corps esclave : en
2-D, la normale d'un segment est sa tangente tournée de −90°,
\\(n = (t_y, -t_x)\\) ; en 3-D, elle suit la règle de la main droite sur
l'ordre des nœuds.

## Théorie

Chaque nœud esclave \\(s\\) est apparié à son point le plus proche sur la
surface maître : une facette, des poids \\(N_i(\xi)\\), une normale \\(n\\) et
un jeu signé \\(g_0\\), positif quand c'est décollé. La non-pénétration
linéarisée est une relation **unilatérale** par nœud esclave :

\\[
g_0 + n\cdot u(s) - \sum_i N_i(\xi)\\,n\cdot u(\text{maître}_i) \ \ge\ 0 .
\\]

Une seule relation scalaire par nœud esclave : la normale couple les
composantes, avec les coefficients \\(+n_c\\) sur l'esclave et
\\(-N_i\\,n_c\\) sur chaque nœud maître. `solve` y trouve des inégalités et lance
l'ensemble actif (voir [Contraintes](../contraintes.md#relations-unilatérales-inégalités)) :
le multiplicateur vaut \\(\lambda \le 0\\) tant que la paire touche, et
exactement 0 quand elle est décollée : la réaction de contact, \\(-C^{\mathsf
T}\lambda\\), ne fait que pousser.

L'appariement est calculé **à la construction**, par projection au point le
plus proche (`ops::geom::project_points`), \\(\xi\\) ramené au domaine de
référence : un nœud face à un bord se projette sur le bord. Avec
`smooth_normals=True`, il suit la normale lissée (voir plus bas). Il est
ensuite figé : petits déplacements, petits glissements.

> **Une surface maître courbe reste courbe.** La projection se fait sur la
> facette elle-même, avec ses propres fonctions de forme : une facette `TRI6`,
> `QUA8` ou `QUA9` est courbe, et le point apparié comme sa normale sont pris
> sur cette surface courbe. Pour une pièce maillée en éléments quadratiques,
> on donne donc comme surface maître les faces du maillage telles quelles : il
> ne faut **pas** les découper en triangles plats `TRI3`.
>
> Un triangle plat tendu entre deux nœuds d'un bord courbe en suit la corde,
> et la corde s'écarte du vrai bord. Dans un alésage, elle passe à l'intérieur
> du trou : un nœud esclave posé sur le vrai bord se retrouve derrière la
> facette, compté comme déjà enfoncé, et le solveur le repousse. L'axe entre
> alors en force dans un trou devenu trop petit, et les deux pièces sont
> chargées avant que le chargement commence. Sur une surface bombée vers
> l'esclave, c'est l'inverse : un jeu qui n'existe pas, et un contact qui se
> ferme trop tard.
>
> L'écart est la flèche de la corde, \\(r\\,(1 - \cos(\Delta\theta/2))\\) pour
> un bord de rayon \\(r\\) dont la facette couvre l'angle \\(\Delta\theta\\).
> Raffiner le maillage le réduit vite, puisqu'il se divise par quatre quand la
> taille des mailles est divisée par deux ; mais un contact se joue sur de
> petits déplacements, et cet écart s'y ajoute tel quel. Une face quadratique
> passe aussi par les nœuds milieux et se courbe entre eux : elle reste bien
> plus près du vrai bord. Dans un maillage linéaire, les faces `TRI3` et
> `QUA4` sont plates de toute façon : la flèche est là, et seul le raffinement
> du bord courbe la réduit.

**Normale lissée.** Par défaut, chaque relation suit la normale de la
facette maître au point apparié. Quand des facettes plates découpent une
surface courbe, un alésage maillé en `TRI3` ou en `QUA4` par exemple, cette
normale penche de la moitié de l'angle entre deux facettes. Un nœud esclave en
face d'un sommet est alors rattaché à l'une ou à l'autre facette selon l'ordre
des mailles. `smooth_normals=True` lisse la normale aux nœuds maîtres :
- en chaque nœud, la normale est la somme normalisée des normales des
  facettes qui l'entourent ;
- entre les nœuds, c'est l'interpolation de ces normales par les fonctions de
  forme de la facette.

Chaque nœud esclave est alors apparié le long de cette normale, sur la facette
où elle tombe parmi la plus proche et ses voisines, et son jeu se mesure le
long d'elle.

Sur un polygone régulier à 16 côtés de rayon 10, avec un nœud esclave au
rayon 10,2 :

| nœud esclave | normale de la facette | normale lissée |
|---|---|---|
| en face d'un sommet | à ±11,25° du rayon, selon la facette retenue ; jeu 0,196157 | le rayon ; jeu 0,2 |
| à 5° d'un sommet | s'appuie sur ce sommet ; jeu 0,192010 ou 0,198811 selon la facette | sur la facette où tombe le rayon ; jeu 0,202638 |

Sur un problème symétrique, la normale de la facette brise la symétrie : le
nœud en face d'un sommet est poussé de côté. La normale lissée la respecte.

Le lissage arrondit aussi les **vrais angles** de la surface maître, sur une
facette de chaque côté. Prenons un sol plat de A(−1, 0) à B(1, 0) qui se
relève en B en une rampe à 26,6°. La normale lissée penche de 13,3° en B, et
encore de 10° sur le plat, en (0,5 ; 0). Un appui sans frottement y pousserait
de côté. Là, c'est la normale de la facette qui est juste : seul celui qui
construit le modèle sait si ses facettes approchent une courbe ou bordent un
angle, d'où l'option. Une face quadratique (`TRI6`, `QUA8`, `QUA9`) est déjà
courbe et sa normale suit la surface : le lissage n'y change presque rien.

**Le jeu est un chargement que porte le contact.** Le second membre de chaque
relation est \\(-g_0\\), une donnée géométrique : `external_forces` le rend, à
la composante `imposed` de chaque nœud multiplicateur, avec les autres
chargements du modèle.

**Grands glissements.** `update_contact(modele, deplacement)` (ou
`modele.update_contact(deplacement)`) rend le modèle avec ses contacts
**appariés de nouveau** sur les positions \\(X + u\\), \\(X\\) étant la
configuration active ; les autres sous-modèles sont partagés tels quels. Les
nœuds multiplicateurs ne changent pas ; les coefficients et le second membre,
si. Le jeu rangé est celui du nouvel appariement mesuré sur \\(X\\),

\\[
\tilde g = n\cdot\Big(X_s - \textstyle\sum_i N_i\\,X_{m_i}\Big),
\\]

si bien que \\(\tilde g + C\\,u\\) est le jeu réel en \\(X + u_k\\), linéarisé
là. Pour une projection au point le plus proche, la variation du jeu se réduit
à \\(n\cdot(\delta x_s - \sum N_i\\,\delta x_{m_i})\\) ; seul le terme du second
ordre, la raideur géométrique du contact, est négligé. `update_contact(modele, 0)`
redonne l'appariement de construction. Le [pas à pas](../pas-a-pas.md#grands-déplacements)
met ses contacts à jour chaque fois qu'il reconstruit son opérateur.

## Variables

| | |
|---|---|
| primale | `lambda`, le multiplicateur de contact (la réaction est \\(-C^{\mathsf T}\lambda\\)) |
| duale | `imposed` |
| ce qu'il contraint | les déplacements de la cible, aux nœuds esclaves et maîtres |
| matériau, comportement | aucun |

## Ce qu'il produit

| | |
|---|---|
| raideur | une paire \\(C\\), \\(C^{\mathsf T}\\) |
| masse, géométrique | — |
| tangente | = raideur |
| forces internes | \\(C^{\mathsf T}\lambda\\) sur les duales, \\(C\\,u\\) sur les lignes `imposed` |
| forces externes | \\(-g_0\\) sur les lignes `imposed` |

## Exemple

Deux blocs élastiques empilés, `u_x` bloqué partout, une pression `S` sur le
bloc du haut : le contact se ferme et transmet \\(\sigma_{yy} = -S\\), les
réactions \\(-\lambda_i\\) étant les forces nodales de la pression.

```python
{{#include ../../../tests/python/test_doc_contraintes.py:model-contact}}
```

Le jeu que porte le contact, ici nul :

```python
{{#include ../../../tests/python/test_doc_contraintes.py:contact_rhs}}
```

Le bloc du haut glissé d'un quart, et les contacts appariés de nouveau :

```python
{{#include ../../../tests/python/test_doc_contraintes.py:model-update_contact}}
```

## Côté Rust

`Contact` (`src/models/contact.rs`) tient ses nœuds esclaves, sa surface
maître, ses jeux et un `Relations` : une relation par nœud esclave, ses termes
\\(+n_c\\) sur l'esclave puis \\(-N_i\\,n_c\\) sur les nœuds maîtres.
`update_contact` refait ce `Relations` sur les **mêmes** nœuds
multiplicateurs : même inconnue, d'un appariement à l'autre. Le contact
déclare ses jeux comme force externe. `tests/contact.rs` et `tests/python/test_contact.py`
déroulent les deux blocs en 2-D et en 3-D, et vérifient que soulever le bloc
du haut relâche toutes les paires.
