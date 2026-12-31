# Résolution d'un système linéaire

{{#pyalgo solver.solve}}

`solve` résout le système linéaire `A · x = b` issu de l'assemblage. Le calcul
est une **factorisation creuse parallèle** (faer), LU par défaut, confinée à `ops::solver` : il lit la
matrice assemblée par `nalgebra-sparse`. Chaque bibliothèque garde son rôle —
`nalgebra` (primitives), `nalgebra-sparse` (assemblage, stockage, sauvegarde),
`faer` (factorise et résout). Voir
[Parallélisme](../developper/parallelisme.md).

Une résolution :

1. obtient la **factorisation** de `A` (gardée sur la matrice, voir plus bas) ;
2. lit le second membre à chacune des **lignes** de la matrice (une valeur
   absente vaut 0) ;
3. effectue la descente-remontée pour ce second membre ;
4. range la solution dans un champ aux nœuds posé sur les **colonnes** de la
   matrice (déplacements, températures, multiplicateurs…).

## Les supports de la solution

La solution a **une zone par support de colonnes des blocs** de la matrice, et
chaque zone est posée sur le support du bloc lui-même : aucun support n'est
reconstruit. Ces supports sont créés une fois, à la construction des
sous-modèles, et réutilisés d'un assemblage à l'autre. Deux résolutions
successives partagent donc les mêmes supports, et leur arithmétique (`a - b`,
…) s'aligne zone à zone. Sur un modèle contraint, une zone porte les
multiplicateurs `lambda`, que les relations aient été gardées ou éliminées.

En Rust, la matrice donne ces supports en maillages : `k.row_mesh()` (les
lignes, où vivent le second membre et le produit `K·u`) et `k.col_mesh()` (les
colonnes, où vit la solution). `restrict(&f_ext, &k.row_mesh()?)` s'aligne
alors zone à zone avec `K·u` ; pour un résidu `f_ext − K·u` où chaque
composante est soustraite (une composante absente valant 0),
`restrict_like(&f_ext, &f_int)` ramène aussi `f_ext` sur les composantes de
`f_int`.

## La matrice se suffit

`solve` ne prend **pas** de modèle : tout ce qu'il lui faut est dans la matrice.

| ce que le solveur doit savoir | où il le lit |
|---|---|
| quelles lignes sont des relations | les lignes de nom `imposed`, le nom commun de toutes les contraintes |
| leurs coefficients | la ligne elle-même |
| leur multiplicateur | la colonne `lambda` du même nœud |
| leur sens (`=`, `>=`, `<=`) | le bloc `C` qui les porte (`SubMatrix::row_sense`), posé par la contrainte à l'assemblage |

Le sens voyage avec le bloc : une somme de matrices (`K + K_σ + M`) garde les
blocs de ses opérandes, et l'archive les écrit. Rien ne peut donc contredire la
matrice, et une matrice de contact ne peut pas être résolue comme si ses
relations étaient des égalités.

## Les voies de la résolution

`solve` choisit son calcul, sa **voie**, d'après deux choses : l'option
`relations`, et la présence d'inégalités dans la matrice (un bloc `C` dont le
sens est `>=` ou `<=`). Dans la boucle de l'ensemble actif, l'option
`active_set` choisit ensuite comment chaque statut est factorisé. Pour chaque
voie, le schéma dit ce qui est calculé, et ce que la matrice garde ensuite dans
sa case de cache (section suivante).

```text
solve(matrice, second_membre, relations=…, method=…, active_set=…)
├── relations="lagrange" (défaut)
│   ├── la matrice ne porte aucune inégalité
│   │     calcul : factorisation de la matrice, LU, LDLᵀ, LDMᵀ ou Cholesky selon method
│   │     case   : la factorisation
│   └── la matrice porte des inégalités
│         calcul : boucle de l'ensemble actif sur la matrice ; chaque
│                  factorisation, LU, LDLᵀ ou LDMᵀ selon method, ou Cholesky
│                  pour une base sans égalité
│         ├── active_set="schur" (défaut)
│         │     calcul : une factorisation de la base (la matrice, toutes les
│         │              inégalités relâchées), faite une fois ; à chaque
│         │              statut, une petite matrice dense, une ligne par
│         │              relation active
│         │     case   : l'état de l'ensemble actif : les inégalités, la base
│         │              factorisée, les colonnes déjà calculées, le dernier
│         │              statut convergé
│         │     base singulière : calcul de active_set="refactorize"
│         └── active_set="refactorize"
│               calcul : une factorisation de toute la matrice à chaque statut
│               case   : l'état de l'ensemble actif : les inégalités, le
│                        dernier statut convergé et sa factorisation
└── relations="eliminate"
    ├── la matrice ne porte aucune relation
    │     calcul : factorisation de la matrice, LU, LDLᵀ, LDMᵀ ou Cholesky selon method
    │     case   : la factorisation
    ├── la matrice ne porte que des égalités
    │     calcul : élimination des égalités, puis factorisation du système
    │              réduit K̂ = TᵀKT, LU, LDLᵀ, LDMᵀ ou Cholesky selon method
    │     case   : la condensation : T, Tᵀ, K sans ses contraintes, K̂ factorisé
    └── la matrice porte des inégalités
          calcul : élimination des égalités, puis boucle de l'ensemble actif
                   sur le système réduit [[K̂, Bᵀ], [B, 0]]
          ├── active_set="schur" (défaut)
          │     calcul : une factorisation de la base (le système réduit,
          │              toutes les inégalités relâchées), LU, LDLᵀ,
          │              LDMᵀ ou Cholesky selon method, faite une fois ;
          │              à chaque statut, une petite matrice dense, une
          │              ligne par relation active
          │     case   : la condensation : T, Tᵀ, K sans ses contraintes, le
          │              système réduit, et l'état de l'ensemble actif : les
          │              inégalités, la base factorisée, les colonnes déjà
          │              calculées, le dernier statut convergé
          │     base singulière : calcul de active_set="refactorize"
          └── active_set="refactorize"
                calcul : une factorisation de tout le système réduit à chaque
                         statut, LU, LDLᵀ ou LDMᵀ selon method
                case   : la condensation : T, Tᵀ, K sans ses contraintes, le
                         système réduit, et l'état de l'ensemble actif : les
                         inégalités, le dernier statut convergé et sa
                         factorisation
```

Quatre factorisations sont offertes par `method` :

| `method` | matrice acceptée | ce qui est gardé |
|---|---|---|
| `"lu"` (défaut) | carrée quelconque | deux triangles |
| `"ldlt"` | symétrique, avec ou sans multiplicateurs | un triangle et une diagonale |
| `"ldmt"` | quelconque, si ses termes non nuls sont placés symétriquement | deux triangles et une diagonale |
| `"cholesky"` | symétrique définie positive, donc sans multiplicateur | un triangle |

`"ldmt"` sert aux tangentes non symétriques : `L·D·Mᵀ`, où `M` remplace le second
`L`. Il garde deux triangles comme la LU, de taille voisine ; ce qu'il économise,
c'est la mémoire occupée pendant la factorisation
([mesures](#calculs-plus-gros-que-la-ram)). Une matrice assemblée à partir de
modèles a toujours un terme `(j, i)` en face d'un terme `(i, j)`, même quand leurs
valeurs diffèrent : c'est tout ce qu'il demande. Le reste de cette section vaut
pour `"ldlt"` et pour `"ldmt"`.

`"ldlt"` garde le système des multiplicateurs. Deux difficultés l'attendent, et
un même remède les lève. Un multiplicateur a un zéro sur la diagonale : on ne
peut pas l'éliminer en premier. Et une pièce que seules ses relations tiennent
est libre de bouger tant qu'aucune n'est entrée dans le calcul : on ne peut pas
non plus l'éliminer avant elles. Chaque relation \\( C\\,u = g \\) commence donc par
raidir les inconnues qu'elle lie :

\\[
\begin{bmatrix} K & C^{\mathsf T} \\\\ C & 0 \end{bmatrix}
\begin{bmatrix} u \\\\ \lambda \end{bmatrix} =
\begin{bmatrix} f \\\\ g \end{bmatrix}
\quad\longrightarrow\quad
\begin{bmatrix} K + \gamma\\,C^{\mathsf T} C & C^{\mathsf T} \\\\ C & 0 \end{bmatrix}
\begin{bmatrix} u \\\\ \lambda \end{bmatrix} =
\begin{bmatrix} f + \gamma\\,C^{\mathsf T} g \\\\ g \end{bmatrix}
\\]

La solution est la même, puisque \\( C\\,u = g \\) : on ajoute la même chose des deux
côtés. Mais la structure raidie tient toute seule, et chaque multiplicateur peut
être éliminé juste après la dernière inconnue qu'il lie, dont l'élimination lui
a donné une diagonale. La raideur \\( \gamma \\) de chaque relation est choisie pour
renforcer les inconnues qu'elle lie sans jamais annuler une diagonale, même
négative, comme en donne \\( K - \omega^2 M \\) : toutes les relations d'une
inconnue réunies changent sa diagonale au plus de moitié. C'est la méthode des
*doubles multiplicateurs de Lagrange* : chaque multiplicateur y est coupé en deux
moitiés, et la première, éliminée avant les inconnues de la relation, laisse
exactement ce terme.

Les pivots sont ensuite cherchés à l'intérieur de chaque bloc de colonnes
factorisées ensemble, et non dans toute la matrice comme le fait la LU. Chaque
factorisation est donc essayée sur un système dont on connaît la solution : si
elle la manque, `solve` lève une erreur au lieu de rendre un résultat faux. Les
relations doivent être indépendantes : deux relations qui disent la même chose
rendent la matrice singulière, quelle que soit la méthode. Une relation raidit
toutes ses inconnues d'un coup : si elle en lie des milliers, le facteur les
couple toutes entre elles, comme le ferait `relations="eliminate"`.

`method` vaut aussi pour la boucle de l'ensemble actif. Une relation inactive y
perd sa ligne **et** la colonne de son multiplicateur : une matrice symétrique le
reste à chaque statut. `"cholesky"` y factorise la base, toutes les inégalités
relâchées, à trois conditions : la structure tient sans aucun contact,
`active_set` vaut `"schur"`, et les égalités, s'il y en a, sont éliminées
(`relations="eliminate"`). Dans les autres cas, un multiplicateur est présent et
la matrice est refusée.

**Le système est équilibré avant d'être factorisé : ses inconnues, puis ses
relations.** Deux sortes d'échelles se rencontrent dans une matrice.

- **Des inconnues de tailles très différentes.** La pression et le potentiel
  d'un fluide acoustique (`φ ≈ p/(ρω²)`) mettent côte à côte, dans `a − σb`,
  des termes de 10⁻¹² et de quelques centaines. Factorisée telle quelle, une
  cavité de 39 190 prismes perd les petits, et `eigen` refuse son premier
  mode.
- **Des relations à côté d'une raideur.** Par la voie des multiplicateurs, un
  système `[[K, Cᵀ], [C, 0]]` mêle la raideur de la pièce (`E·h`, de l'ordre
  de 10⁹ pour de l'acier) et les coefficients des relations (1 pour un
  blocage). Factorisé tel quel, il perd de la précision justement sur les
  relations : les nœuds bloqués d'une pièce en acier gardent quelques
  millionièmes du plus grand déplacement.

D'abord, chaque inconnue dont le terme diagonal n'est pas nul est divisée par
\\( \sqrt{|A\_{ii}|} \\), sur sa ligne et sur sa colonne : la matrice mise à
l'échelle a une diagonale unité, et reste symétrique si elle l'était. Une ligne
de relation et une colonne de multiplicateur ont une diagonale nulle et gardent
le facteur 1. Ensuite, sur cette matrice mise à l'échelle, chaque relation est
ramenée à l'échelle des inconnues qu'elle lie : sa ligne (`imposed`) et la
colonne de son multiplicateur (`lambda`) sont multipliées par

\\[ s\_r = 1{,}5\\, \frac{\max\_k |\tilde K|\_k}{\max\_k |\tilde a\_{rk}|}, \\]

où \\( k \\) parcourt les inconnues de la relation, \\( \tilde a\_{rk} \\) ses
coefficients mis à l'échelle, et \\( |\tilde K|\_k \\) la plus grande valeur
mise à l'échelle, en valeur absolue, de la colonne de l'inconnue \\( k \\) hors
des relations. Une inconnue sans rien à mesurer retombe sur la plus grande
valeur de la matrice. Un facteur par relation, et non un seul pour toutes : une
relation posée sur une pièce souple, à côté d'une pièce mille fois plus raide,
est ramenée à l'échelle de sa pièce, non de l'autre. La solution est ensuite
remise à l'échelle : c'est la même, ses petites inconnues et ses relations
tenant à l'arrondi près. La boucle de l'ensemble actif travaille elle aussi sur
le système mis à l'échelle, qu'il vienne des multiplicateurs ou de
l'élimination : sa tolérance n'a pas d'unité (voir
[plus bas](#conditions-kkt-et-boucle-de-statut)).
Cela coûte une copie des valeurs de la matrice et un vecteur par inconnue :
sur une conduction de 70 602 inconnues, +0,58 Mo pour un pic de 3,30 Go, et un
temps de résolution inchangé (35,37 contre 35,03 s).

**Une relation relâchée ne pousse rien.** Dans l'ensemble actif, une relation
inactive est retirée du système : sa ligne devient \\( \lambda\_r = 0 \\), et la
colonne de \\( \lambda\_r \\) est vidée. Plus rien ne lie \\( \lambda\_r \\) aux autres
inconnues : il vaut exactement 0, et aucun arrondi ne passe de l'un aux autres.

## Factorisation réutilisable (cache transparent)

`solve` **factorise une fois, résout N fois**. Ce qui coûte est rangé **dans la
`Matrix`**, dans **une seule case** : selon la voie, une factorisation, une
condensation ou l'état de l'ensemble actif (schéma ci-dessus). La condensation
et l'état de l'ensemble actif contiennent eux-mêmes leurs factorisations. Les
résolutions suivantes sur la même matrice reprennent ce contenu et ne font que
la descente/remontée, bien moins chère (cas de charge multiples, itérations de
Newton, transitoire à matrice constante) ; la boucle de l'ensemble actif repart
en plus du dernier statut convergé.

- Le contenu n'est repris que s'il répond à la demande : la même voie et la
  même `method`. Sinon il est recalculé et remplace l'ancien : alterner deux
  voies sur une même matrice recalcule à chaque changement.
- Demander `check_singular=True` après une résolution sans contrôle refait la
  factorisation. Avec des inégalités, ce qui est rangé est gardé : seul l'état
  final des contacts est contrôlé.
- Il appartient à la matrice : une matrice neuve (`K | bloc`, `M / dt + K`, un
  nouvel assemblage) part sans. Il n'est pas sauvegardé, et `cache=False` ne le
  lit ni ne le remplit.
- On ne stocke **jamais l'inverse explicite** (dense, coûteux, instable) —
  seulement la factorisation.

## Refuser une matrice singulière : `check_singular`

Une pièce que rien ne retient (un blocage oublié, un second corps non attaché)
a une matrice singulière : elle peut bouger sans effort. À cause des arrondis,
le calcul ne s'arrête pas toujours : `solve` peut rendre un déplacement énorme
et faux, sans erreur. Avec `check_singular=True`, il lève une erreur qui nomme
une inconnue restée libre et son nœud, sauf si une division par un zéro exact
empêche de la reconnaître :

```python
{{#include ../../../tests/python/test_doc_ops_physiques.py:check_singular}}
```

La petitesse d'un pivot (un des nombres par lesquels la factorisation divise) ne
suffit pas à reconnaître ces matrices : une poutre encastrée très élancée en a
de plus petits qu'une poutre qui tourne librement sur une rotule. Le contrôle
estime donc le **conditionnement** `‖A‖·‖A⁻¹‖`, qui dit combien les erreurs
d'arrondi sont amplifiées, sur la matrice ramenée à une diagonale unité, et ses
relations à des coefficients de l'ordre de un, pour que les unités des inconnues
n'y changent rien. Au-delà de `4,5·10¹⁵`, l'inverse de la précision machine,
plus aucun chiffre de la solution n'est garanti : la matrice est refusée.

- **Le coût** : au plus 20 résolutions après chaque factorisation. Mesuré sur
  des pièces encastrées de 16 000 à 81 000 inconnues, un appel à `solve` dure
  8 à 18 % de plus avec une LU, 17 à 32 % de plus avec une Cholesky et 11 à
  37 % de plus avec une `L·D·Lᵀ`. C'est pourquoi l'option est désactivée par
  défaut. Une factorisation déjà contrôlée et reprise du cache ne coûte rien de
  plus.
- **Avec des inégalités**, le contrôle porte sur l'état final des contacts :
  une pièce que seul le contact retient est acceptée. Avec
  `active_set="schur"`, qui ne factorise pas cet état, le contrôle ajoute une
  factorisation, par `"ldlt"` si la méthode demandée est `"cholesky"`. Il ne
  l'ajoute pas si la résolution précédente finissait sur le même état, déjà
  contrôlé.
- **Un refus ne prouve pas qu'un blocage manque.** Une structure bien tenue, mais
  si élancée ou aux raideurs si différentes que les arrondis faussent le
  résultat, est refusée aussi.

## L'élimination : `relations="eliminate"`

Voie **alternative** pour un modèle contraint : au lieu de border le système par
des multiplicateurs de Lagrange, on **élimine** les contraintes par
condensation maître/esclave. Pour chaque relation `Σ aₖ·u(nœudₖ, varₖ) = g`, un
terme *esclave* `s` est exprimé par les autres (*maîtres*) :
`u_s = (g − Σ_{k≠s} aₖ·u_k)/a_s`. Le système se réduit à `K̂ û = f̂` avec
`K̂ = Tᵀ K T`, résolu par le **même** back-end (sur une matrice plus petite et
définie, sans degré multiplicateur), puis prolongé `u = T·û + u₀`.

- les relations sont lues dans la matrice, comme ci-dessus ; le `K` physique est
  son bloc point-selle sans les nœuds multiplicateurs ;
- récupère en post-traitement le **multiplicateur** de chaque relation,
  `aₛ·λ = f − K·u` à la ligne de son esclave, et le rend à son nœud : la
  solution est celle de la voie Lagrange, mêmes inconnues sur les mêmes
  supports ;
- met en cache la **condensation** (`T`, `K̂` factorisé) sur la matrice, comme la
  factorisation ;
- une matrice **sans relation** retombe sur la factorisation simple.

**Les inégalités ne s'éliminent pas.** Qu'une relation unilatérale tienne en
égalité dépend de la solution : seules les égalités sont éliminées, et chaque
inégalité `C_I·u ≥ g_I` reste une relation du système réduit, écrite sur les
inconnues libres, avec son multiplicateur :

```text
⎡ Tᵀ K T   (C_I T)ᵀ ⎤ ⎡û⎤   ⎡Tᵀ(f − K·u₀)⎤
⎣ C_I T       0     ⎦ ⎣λ⎦ = ⎣ g_I − C_I·u₀ ⎦
```

Les multiplicateurs des égalités ont disparu (`C_E·T = 0`) ; ceux des
inégalités restent, et la même boucle d'[ensemble actif](#les-relations-unilatérales--lensemble-actif)
décide lesquelles sont saturées. Le `λ` de chaque inégalité revient à son nœud
multiplicateur, comme par la voie Lagrange ; celui de chaque égalité éliminée
est la part propre de son esclave, celle des inégalités (`C_Iᵀλ`) ôtée.

**Périmètre** : non chaîné, esclaves disjoints — chaque égalité élimine un
esclave distinct, jamais réutilisé comme maître ni esclave ailleurs (couvre la
périodicité ; erreur explicite sinon). Une inégalité peut porter sur un
esclave : elle passe par `T` comme toute autre ligne.

```python
{{#include ../../../tests/python/test_doc_ops_physiques.py:eliminate}}
```

Voir l'exemple `examples/mpc_condensation.py` et la page
[Contraintes](../contraintes.md).

## Les relations unilatérales : l'ensemble actif

Dès que la matrice porte une relation **unilatérale** (contrainte construite
avec `sense=">="` / `"<="`, ou un [contact](../contraintes/contact.md)),
`solve` la résout par la méthode **actif/inactif** (méthode du statut) : chaque
relation est soit *active* (imposée en égalité, son multiplicateur `λ` du
signe d'une poussée), soit
*inactive* (`λ = 0`, le jeu reste du côté admissible).

### Conditions KKT et boucle de statut

Une relation unilatérale `Cᵣ·u ≥ gᵣ` (ou `≤`) n'obéit pas à une équation mais
aux **conditions de complémentarité** de Karush–Kuhn–Tucker : soit elle est
active (`Cᵣ·u = gᵣ`, le multiplicateur `λᵣ` non nul), soit inactive
(le jeu `Cᵣ·u − gᵣ` est du côté admissible et `λᵣ = 0`). Les deux ne peuvent
être violées à la fois. On ne sait pas *a priori* quelles relations sont
actives ; la méthode du statut itère dessus :

1. partir d'un statut d'essai (toutes actives, ou le statut convergé précédent
   quand le cache est chaud — un *warm start*) ;
2. résoudre le système point-selle, chaque relation **inactive** en étant
   retirée : sa ligne devient `λᵣ = 0` et la colonne de son multiplicateur est
   vidée (la matrice garde sa taille, et reste symétrique si elle l'était) ;
3. vérifier les signes : une relation active dont le `λ` **tire** (signe
   inadmissible pour son sens) est **relâchée** ; une relation inactive dont le
   jeu **pénètre** est **activée** ;
4. aucun changement de statut ⇒ convergence (la boucle finie classique du
   statut) ; sinon on recommence.

La **convention de signe** vient du système point-selle assemblé `K·u + Cᵀ·λ =
f`, `C·u = g` : contre le multiplicateur KKT `μ ≥ 0` d'une contrainte `≥` on a
`λ = −μ`. Donc, dans le champ solution : `≥` active a `λ ≤ 0` (relâchée si `λ >
ε`) ; `≤` active a `λ ≥ 0` (relâchée si `λ < −ε`).

**La tolérance n'a pas d'unité.** Les signes sont lus sur le système mis à
l'échelle, où les inconnues, les multiplicateurs et les jeux sont comparables :
`ε` vaut `tol` fois la plus grande valeur de la solution de ce système. Le même
`tol = 1e-10` convient donc à une pièce en acier comme à une pièce très souple.

Cette échelle compte surtout quand rien n'appuie sur le contact. Le `λ` exact est
alors nul, et le `λ` calculé est une erreur d'arrondi, positive ou négative, de la
taille des efforts qui circulent dans la pièce. Si la tolérance était plus petite
que cette erreur, la relation serait relâchée sur un signe dû au hasard. Quand
elle est seule à tenir la pièce, celle-ci retomberait, toutes les relations se
réactiveraient, et la boucle ne finirait pas.

Les relations d'**égalité** sont imposées inconditionnellement, comme sans
inégalité.

### Deux stratégies de factorisation (`active_set`)

Les deux stratégies parcourent **exactement la même** trajectoire de statuts
(mêmes tests KKT, même résultat convergé) — elles ne diffèrent que par la façon
de factoriser le système d'un statut donné.

**`"refactorize"` — refactorisation par itération.** La méthode d'origine :
à chaque changement de statut, on refactorise le point-selle creux complet.
Robuste (aucune hypothèse sur la structure), mais paie
une factorisation creuse à chaque pas.

**`"schur"` (défaut) — complément de Schur / opérateur de Delassus.** On
factorise **une seule fois** le **socle sans inégalités** `A` (physique `K` +
contraintes d'égalité, toutes les relations unilatérales relâchées), on le met
en cache sur la matrice, et on obtient chaque statut par un petit système dense.

Dans le socle, chaque relation relâchée est retirée : `λᵣ = 0`, et rien d'autre
ne la touche. Une relation active `r` fait deux choses de plus : elle impose sa
ligne, `Cᵣ·u = gᵣ`, et son multiplicateur pousse la structure par sa colonne,
`Cᵣᵀ`. La solution du statut est donc celle du socle, moins ce que poussent les
multiplicateurs actifs :

```text
y₀ = A⁻¹·b                       la solution du socle (b = 0 aux inégalités)
zᵣ = A⁻¹·Cᵣᵀ − e_λ(r)            ce que λᵣ = 1 retranche ; le −1 porte λᵣ lui-même
(C·Z)·λ = C·y₀ − g               les relations actives doivent tenir
x = y₀ − Z·λ
```

Un ressort de raideur 2 tiré par une force de 4, en butée à `u ≤ 1` : `y₀ = 2`,
`z = (½, −1)`, donc `½·λ = 2 − 1`, `λ = 2` et `x = (2 − ½·2, 2)`, soit `u = 1` et
`λ = 2`. La force du ressort et celle de la butée font bien `2·1 + 2 = 4`.

- les colonnes `zᵣ` (une descente/remontée creuse par relation)
  sont **mises en cache paresseusement** : calculées la première fois qu'une
  relation devient active, réutilisées ensuite ;
- le petit système `k × k` `C·Z` est l'**opérateur de Delassus**
  restreint aux relations actives — dense, factorisé par une LU dense
  (`nalgebra`) à chaque itération (coût `k³/3`, négligeable jusqu'à quelques
  milliers de contacts) ;
- une itération de statut ne coûte donc plus **aucune factorisation creuse** —
  seulement des descentes/remontées sur `A` (cachée) et une LU dense `k × k`.
  Un re-solve à chargement identique ou proche est quasi gratuit.

**Repli automatique sur socle singulier.** Le socle `A` doit être inversible,
c.-à-d. la structure doit tenir **sans aucun contact** (bloquée par ailleurs).
Un corps simplement *posé* sur un appui n'a pas ce luxe : `A` est singulière
(mode rigide) alors que la méthode du statut converge très bien. Comme une
factorisation creuse peut donner, pour une matrice singulière, des valeurs
*finies mais fausses*, sans erreur, la non-singularité du socle est confirmée
par un **aller-retour** `A⁻¹·(A·1) ≈ 1` ; s'il échoue, la voie `"schur"`
**retombe automatiquement** sur `"refactorize"` (marqué une fois pour toutes sur
la matrice). Aucune régression possible : le résultat est le même, seul le coût
change.

```python
{{#include ../../../tests/python/test_doc_ops_physiques.py:unilateral}}
```

Voir la section « Relations unilatérales » de la page
[Contraintes](../contraintes.md) pour les conditions de complémentarité et la
convention de signe.

## Calculs plus gros que la RAM

Sur un gros modèle, c'est la **factorisation** qui sature la mémoire, pas
l'assemblage. Mesuré sur un cube de conduction thermique HEX8, face inférieure
imposée :

| DDL | assemblage | `solve` (Lagrange + LU) | `relations="eliminate"` + `method="cholesky"` |
|---|---|---|---|
| 31 k | 28 Mo | 1,01 Go, 10,8 s | 0,28 Go, 1,8 s |
| 135 k | 118 Mo | 10,6 Go, 330 s | 2,22 Go, 42 s |
| 363 k | 348 Mo | — | 7,20 Go, 217 s |

Premier levier, donc : quand le système éliminé est symétrique défini positif
(thermique, élasticité), `solve(…, relations="eliminate", method="cholesky")` divise le pic
par cinq et le temps par huit.

Quand on garde les multiplicateurs, `method="ldlt"` fait presque aussi bien sans
rien éliminer : sur le cube de 31 k inconnues, le pic passe de 1035 Mo en LU à
295 Mo, et le temps de 8,3 s à 1,9 s (Cholesky après élimination, mesuré de la
même façon : 299 Mo et 1,5 s).

Quand la tangente n'est pas symétrique, `method="ldmt"` reste loin devant la LU :
474 Mo et 2,9 s sur le même cube. L'écart dépend du maillage. Sur des tangentes
de Drucker-Prager, le pic passe de 1155 à 697 Mo pour un cube de 29 k inconnues,
et de 643 à 355 Mo pour une plaque de 34 k ; le temps baisse de 12 % et de 30 %.
Une fois la résolution finie, les facteurs gardés pèsent à peu près autant : 478 Mo
contre 416 pour ce cube, 190 contre 221 pour cette plaque.

Un cube est le pire cas du remplissage. Une pièce mince ou élancée s'en tient
bien en dessous, à nombre de DDL égal.

### Déborder sur disque sans être root

Une roue compilée avec la feature `spill` (Linux ; c'est le cas de la roue
Python) sait placer ses grosses allocations dans des **fichiers mappés en
mémoire** plutôt qu'en mémoire anonyme. Le noyau peut écrire ces pages sur
disque et les évincer sous pression, puis les recharger au besoin. C'est un
swap, sans swap configuré et sans droit root. Les facteurs de faer en profitent
sans le savoir.

| Variable | Rôle |
|---|---|
| `PYRUCAST_SPILL_DIR` | Répertoire des fichiers de débordement. Absente, le débordement est inactif. |
| `PYRUCAST_SPILL_MIN` | Taille, en octets, à partir de laquelle une allocation déborde. Défaut : 64 Mio. |
| `PYRUCAST_SPILL_LOG` | Présente, chaque bloc mappé et démappé s'écrit sur la sortie d'erreur. |

Les variables sont lues **une seule fois**, à la première allocation du
processus. Il faut donc les poser avant de le lancer, par exemple
`PYRUCAST_SPILL_DIR=/scratch/moi python calcul.py`, et non depuis le script. Un
répertoire illisible arrête le processus avec un message. Les fichiers sont
anonymes (`O_TMPFILE`) : rien à nettoyer, même après un plantage.

Le répertoire doit être sur un **disque local**. `/tmp` est souvent un
`tmpfs`, c'est-à-dire de la RAM, et y déborder ne sert à rien. Un montage
réseau (NFS) rendrait chaque éviction très lente. Il faut aussi la place des
facteurs : l'espace est réservé à l'allocation, donc un disque plein fait
échouer l'allocation au lieu de planter plus loin.

Même cube à 363k DDL, Cholesky, RAM suffisante, débordement sur ext4, les cinq
configurations dans une même série :

| Configuration | blocs débordés | pic anonyme | pic total | temps |
|---|---|---|---|---|
| sans la feature `spill` | — | 6,84 Go | 6,84 Go | 163 s |
| feature, sans `PYRUCAST_SPILL_DIR` | — | 6,84 Go | 6,85 Go | 159 s |
| seuil 8 Gio | 0 | 6,87 Go | 6,88 Go | 160 s |
| seuil 1 Gio | 2 | 1,13 Go | 6,85 Go | 441 s |
| seuil 64 Mio | 25 | 0,26 Go | 6,84 Go | 475 s |

La solution est identique au bit près dans les cinq cas.

**Le test ne coûte rien de mesurable** : sans répertoire de débordement, ou avec
un seuil au-dessus du plus gros bloc, on retrouve le temps du binaire compilé
sans la feature — l'écart entre les trois premières lignes est du bruit.

**Le pic total ne bouge pas**, et c'est voulu : tant que la RAM est libre, le
noyau garde en cache les pages des fichiers. Ce qui change, c'est qu'elles sont
**évinçables**. La colonne qui décide si un calcul passe ou se fait tuer est le
pic **anonyme**, qui tombe ici de 6,84 Go à 1,13 Go.

**Le prix est payé même sans pression mémoire** : une page écrite d'un fichier
mappé part sur disque au bout d'une trentaine de secondes, pression ou non, et
ce délai n'est réglable que par root. D'où un débordement **à la demande**, par
exécution. Ici, ×2,7 à ×2,9 sur un RAID à ~50 Mo/s utiles ; un NVMe en
demanderait beaucoup moins.

### Choisir le seuil

Le seuil ne connaît pas les types : **tout tampon assez gros déborde**, quel
qu'il soit. Le monter haut ne laisse partir que les tableaux qui comptent
vraiment, et garde en RAM les données petites et souvent relues. Sur le cube
ci-dessus, avec un seuil de 1 Gio, deux blocs seulement sont partis sur disque
— 5,22 Go, qui sont les valeurs du facteur de Cholesky, et 1,08 Go de tampon de
factorisation ; la CSR (146 Mo) est restée en mémoire. Le seuil bas, lui, fait
déborder vingt-cinq blocs pour 0,9 Go d'anonyme gagnés de plus.

Un seuil de l'ordre du gigaoctet est donc le réglage d'un gros calcul ; un seuil
bas ne se justifie que si la RAM manque à ce point. L'écart de temps entre les
deux, environ 8 %, est du même ordre que la variabilité d'une exécution à
l'autre.

`spill_stats()` en Python, `spill::stats()` en Rust, rendent le seuil, le nombre
de blocs débordés, le plus gros, ce qui est mappé à l'instant et le maximum d'un
coup — en octets, le seuil valant `None` quand rien ne déborde.
`PYRUCAST_SPILL_LOG` donne la même chose bloc par bloc, au fil de l'eau, dans
l'unité qui se lit le mieux.

```python
{{#include ../../../tests/python/test_doc_ops_physiques.py:pyrucast-spill_stats}}
```

Le journal, lui, ressemble à ceci :

```text
pyrucast spill: +5.2 GB, 5.2 GB mapped
pyrucast spill: +1.0 GB, 6.2 GB mapped
pyrucast spill: -1.0 GB, 5.2 GB mapped
```

## Déterminisme

Contrairement au reste des opérateurs (bit-à-bit identiques quel que soit le
nombre de threads), le solveur n'est **pas** bit-à-bit identique à l'ancien LU
dense : pivotage et ordering diffèrent. Les résultats restent dans les
tolérances numériques usuelles.

## Exemples complets

La résolution de bout en bout (assemblage + contraintes + lecture de la
solution **et** des multiplicateurs) est déroulée sur des cas à
solution analytique :

- [Dirichlet](../contraintes/dirichlet.md) — Poisson 1-D `-u'' = 0`,
  `u(0)=0`, `u(1)=1` ;
- [Conduction thermique](../thermique.md) — ligne chauffée et carré ;
- [Mécanique](../mecanique.md) — treillis, élasticité, poutres.

Les modes propres reposent sur la même factorisation, celle de la matrice
décalée `a − shift·b` : voir [Modes propres et base modale](modes.md).
