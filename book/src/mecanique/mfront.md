# Lois MFront

## En bref

[MFront](https://thelfer.github.io/tfel/web/index.html) compile une loi de
comportement, écrite dans un fichier `.mfront`, en bibliothèque partagée.
`pyrucast.model.mfront` ouvre cette bibliothèque et emploie la loi comme une loi
de pyrucast : raideur, tangente, masse, forces internes, pas à pas, archive.

| | |
|---|---|
| opérateur | `pyrucast.model.mfront(fespace, kinematics, library, behaviour, strain_measure="linear", symmetrize_tangent=False)` |
| tag | `mechanical` |
| type | domaine avec comportement (`label()` : `"MFront"`) |
| éléments | 2-D, en plan ou en axisymétrie : `TRI3`, `QUA4`, `TRI6`, `QUA8`, `QUA9` ; 3-D : `TET4`, `PYRA5`, `PENTA6`, `HEX8`, `TET10`, `PENTA15`, `HEX20`, `HEX27` |
| cinématiques | `plane_stress`, `plane_strain`, `axisymmetric`, `full_3d`, si la loi a été compilée pour l'hypothèse correspondante |

Il faut TFEL 5.2.0 ou plus récent pour compiler une loi et pour l'exécuter. Ni
l'installation de pyrucast ni ses autres lois n'en ont besoin.

Une loi compilée par une version plus ancienne de TFEL s'ouvre encore, mais
pyrucast affiche alors un avertissement : ses résultats peuvent être faux, et
le calcul peut s'arrêter. Il faut la compiler de nouveau avec MFront 5.2 ou
plus récent.

```text
mfront --obuild --interface=generic LinearHardening.mfront
```

écrit `src/libBehaviour.so`. Une loi s'ouvre par le nom qu'elle donne à
`@Behaviour` :

```python
{{#include ../../../tests/python/test_doc_mfront.py:model-mfront}}
```

## Ce que la loi lit et écrit

Le matériau porte les noms du fichier MFront : ses propriétés
(`YoungModulus`…) puis ses variables externes, `Temperature` en tête, que toute
loi MFront lit. `rho`, facultative, sert à la masse.

| champ | composantes |
|---|---|
| matériau requis | les propriétés, puis les variables externes |
| matériau d'une loi orthotrope | en plus, les axes `V1X`, `V1Y` (2-D) ou `V1X` … `V2Z` (3-D) |
| matériau facultatif | `rho` |
| contrainte | `sigma_*`, ou la duale de la mesure choisie |
| état, écrit après la contrainte | la déformation ; les variables internes ; les variables externes ; `StoredEnergy` et `DissipatedEnergy` si la loi les calcule |

Les noms MFront sont ceux de `setGlossaryName` ou de `setEntryName`, et à
défaut celui de la variable. Un tenseur s'écrit composante par composante :
`ElasticStrain_xx`, …, `ElasticStrain_xy`. MFront range le cisaillement d'un
tenseur symétrique multiplié par √2 ; pyrucast convertit, et
`ElasticStrain_xy` vaut bien \\(\varepsilon^e_{xy}\\).

## Matériau orthotrope

La symétrie n'est pas un argument : la bibliothèque la déclare
(`@OrthotropicBehaviour`). Le matériau porte alors les axes d'orthotropie, comme
pour l'[élasticité orthotrope](orthotropie.md). pyrucast tourne la déformation
et la contrainte vers ces axes avant d'appeler la loi, puis ramène la contrainte
et la tangente. Les **variables internes** restent dans les axes du matériau :
`ElasticStrain_xx` y est la déformation élastique le long du premier axe, pas
le long de `x`.

## Grandes transformations

Une loi de petites déformations se lit aussi sur `"green_lagrange"` ou
`"hencky"`, comme [toute loi de pyrucast](grandes-transformations.md). Une loi
MFront écrite pour les grandes déformations (`@DSL DefaultFiniteStrainDSL`, ou
`@StrainMeasure` dans une loi de petites déformations) lit le gradient de la
transformation et se déclare avec `strain_measure="gradient"` :

| `strain_measure` | la loi lit | elle écrit | pour |
|---|---|---|---|
| `"linear"` | `eps_*` | `sigma_*` | une loi de petites déformations |
| `"green_lagrange"` | `E_*` | `S_*` | une loi de petites déformations |
| `"hencky"` | `H_*` | `T_*` | une loi de petites déformations |
| `"gradient"` | `F_*` | `P_*`, la contrainte nominale | une loi de grandes déformations |

`F` et `P` ne sont pas symétriques : `F_xy` et `F_yx` sont deux composantes.
`stress_measure(state, gradient, "cauchy")` donne la contrainte de Cauchy.

La tangente est celle de la configuration **déformée** : le module
\\(\partial S/\partial E\\) de la loi, transporté par `F`,

\\[
c_{ijkl} = \frac{1}{J}\\,F_{iI}\\,F_{jJ}\\,F_{kK}\\,F_{lL}\\,
\frac{\partial S_{IJ}}{\partial E_{KL}} .
\\]

Assemblée sur cette configuration avec la rigidité géométrique de la contrainte
de Cauchy, elle est la dérivée exacte des forces internes. C'est ce que fait le
pas à pas avec `"tangent": True`.

Deux limites : une loi de grandes déformations est refusée en contraintes
planes, où elle garde l'étirement hors plan pour elle ; et `automatic` sans
crochet `automatic_measure`, comme `indirect_control`, est refusé dans le pas à
pas, car ces deux pilotages mesurent la déformation d'un incrément de
déplacement, que `F` ne donne pas.

## Le début et la fin du pas

MFront lit un état complet au début du pas et un autre à la fin.
`integrate_behavior(model, start, end, materials, dt)` les remplit ainsi :

| MFront lit | au début du pas | à la fin du pas |
|---|---|---|
| la déformation | `start` | `end` |
| la contrainte, les variables internes, les énergies | `start` | écrites par la loi |
| les propriétés matériau | non lues | `materials` |
| les variables externes (`Temperature`) | `start` | `materials` |

`materials` est donc le matériau de la **fin** du pas. La loi recopie la
déformation et les variables externes dans l'état qu'elle rend : le `start` du
pas suivant les contient. De 293 à 400 puis 500 K :

```python
{{#include ../../../tests/python/test_doc_mfront.py:mfront_temperature}}
```

`dt` est obligatoire : une bibliothèque ne dit pas si sa loi dépend du temps, et
un fluage intégré sans durée répondrait comme une élasticité. Le pas à pas le
donne de lui-même.

## Dans le pas à pas

Rien ne change pour `stepping.step_by_step`, sauf la température : pyrucast
l'appelle `T`, MFront `Temperature`. Une courbe de
[`material_laws`](../pas-a-pas.md) donne l'une à partir de l'autre, et fait au
passage la conversion de °C en K :

```python
{{#include ../../../tests/python/test_doc_mfront.py:mfront_celsius}}
```

Une variable interne qui ne part pas de zéro s'écrit dans l'état de repos,
donné par `initial["behaviour"]`.

## Dilatation thermique

Une loi MFront calcule sa dilatation elle-même, par
`@ComputeThermalExpansion`. [`thermal_strain`](../algorithmes/champs.md) ne
traite donc pas une zone MFront : la déformation totale arrive entière à la
loi. Dans un modèle mixte, il dilate les autres zones comme d'habitude.

## La tangente

| `symmetrize_tangent` | tangente de `matrix.tangent` | factorisation |
|---|---|---|
| `False` (défaut) | celle de la loi | LDMᵀ ou LU |
| `True` | sa partie symétrique | LDLᵀ ou Cholesky |

Pour une loi dont la tangente n'est pas symétrique (un écoulement non associé),
`True` factorise plus vite, mais la matrice n'est plus la tangente exacte : le
pas à pas converge vers la même solution, en plus d'itérations ; employée seule,
`matrix.tangent` rend alors une valeur approchée.

La raideur de `matrix.stiffness` est l'opérateur élastique de la loi, au repos
et aux variables externes de `materials` : un module qui dépend de la
température a la bonne raideur.

## Ce qu'elle produit

| | |
|---|---|
| raideur | l'opérateur élastique de la loi |
| masse | exige `rho` |
| géométrique | sous la contrainte de Cauchy `sigma_*` |
| tangente | celle de la loi, `dt` obligatoire |
| forces internes | \\(\int B^{\mathsf T}\sigma\\) ; avec `P`, sur la configuration de référence, en grandes transformations |

## À savoir

- **Ouvrir une bibliothèque exécute son code.** N'ouvrir que celles que MFront a
  écrites. Une [archive](../sauvegarde.md) garde le chemin de la bibliothèque et
  la rouvre à la relecture : ne relire que les archives dont on connaît
  l'origine.
- **Recompiler une loi demande de relancer Python** : une bibliothèque ouverte
  le reste, et la modifier sous un calcul le fait échouer.
- **Un `@Parameter` est commun à toute la bibliothèque** : le changer change
  tous les modèles qui l'emploient. Ce qui varie d'un matériau à l'autre se
  déclare en `@MaterialProperty`.
- **Un modèle mixte a plusieurs noms pour une même grandeur** :
  `EquivalentPlasticStrain` dans la zone MFront, `p` dans une zone
  `plasticity_isotropic`. `rename_component` les réunit au dépouillement.
- **Une loi qui ne converge pas arrête le calcul**, comme une loi de pyrucast,
  en donnant le message de MFront. Une loi peut aussi réussir en conseillant un
  pas de temps plus court : le résultat est gardé, et le conseil n'est pas lu.

Sont refusées, en nommant la loi : une zone cohésive, une loi généralisée ou un
modèle ponctuel, une loi de grandes déformations en contraintes planes, et une
loi dont une propriété s'appelle `rho`, nom de la masse volumique dans pyrucast ;
`setEntryName` la renomme.

## Côté Rust

`MFrontLaw` (`src/models/mfront.rs`) est une famille de lois de `Continuum`, à
côté de l'élasticité, de la plasticité et de l'endommagement : `B`, la masse,
les forces internes et la raideur géométrique sont celles de tout milieu
continu. La crate `rustfront` ouvre la bibliothèque et appelle la loi en un
point ; `MFrontLaw` range les champs dans l'ordre de MFront.

`tests/python/test_mfront.py` compare l'élasticité et l'écrouissage linéaire
compilés par MFront aux lois de pyrucast, sur des axes obliques aussi, un fluage
et un bloc néo-hookéen à leur solution analytique, et la tangente de grandes
déformations aux différences finies des forces internes.
`bash script/check_mfront.sh` lance ces tests ; ils demandent `mfront`.
