# Calcul pas à pas (`pyrucast.stepping`)

`pyrucast.stepping` mène un calcul pas à pas, une fonction Python par étape :
boucle en temps, thermique (trois schémas, rayonnement, échange), mécanique non
linéaire (Newton modifié accéléré, sous-pas de convergence forcée, prédicteur),
contact, dynamique (Newmark), pilotages automatique et indirect, pas adaptatif,
crochets utilisateur. Le package est du Python pur, mais tout calcul sur un
champ passe par un opérateur pyrucast : seuls les trois scalaires de
l'accélération d'Anderson sont calculés en Python.

## Utilisation

On décrit le calcul par un dictionnaire, puis on le lance :

```python
{{#include ../../tests/python/test_doc_pas_a_pas.py:donnees}}
```

```python
{{#include ../../tests/python/test_doc_pas_a_pas.py:lancement}}
```

Les résultats sont rangés dans `data["results"]`, un enregistrement par
instant de `save_times` (par défaut `times`), l'état initial compris :

```python
{{#include ../../tests/python/test_doc_pas_a_pas.py:resultats}}
```

Chaque enregistrement porte aussi `velocity` et `acceleration` (dynamique),
`load_multiplier` (pilotage indirect), `iterations`, `accelerations` et
`converged`. Il garde l'état calculé, pas ce qui s'en déduit : en grands
déplacements, `behaviour` contient la contrainte qu'écrit la loi (`S_*` ou
`T_*`), et la contrainte de Cauchy se calcule à partir de `displacement` et
`behaviour`, par `deformation(…, "gradient")` puis `stress_measure` (voir
[Grandes transformations](mecanique/grandes-transformations.md)).

### Les entrées

| clé | rôle |
|---|---|
| `model` | modèle complet : physiques, contraintes, charges portées |
| `times` | instants calculés |
| `save_times` | instants enregistrés (défaut : `times`) |
| `materials` | champ matériau, ou `Evolution` de champs dans le temps |
| `material_laws` | lois scalaires de l'état, `E(T)`, `σ_y(T, φ)`, `E(t)`…, chacune sur son support ([Évolution](evolution.md#où-sapplique-une-loi)) |
| `loads` | charges nodales et valeurs imposées, champ ou `Evolution` |
| `variables` | variables imposées aux points de Gauss, champ par éléments ou `Evolution` de tels champs : sa composante `T` est la température imposée, sans modèle thermique ; les autres (`phi`…) sont lues par les lois |
| `initial` | l'état de départ : `time`, son instant (défaut : le premier de `times`), `displacement`, `behaviour`, `temperature`, `velocity`, `acceleration`, `load_multiplier` (pilotage indirect) ; ce qui manque part du repos : déplacement et mouvement nuls, l'état de repos des lois (`element_field.initial_state`) et, avec un modèle thermique, une température uniforme `t_ref` |
| `t_ref` | température sans dilatation |
| `hooks` | crochets utilisateur, par nom : `after_mechanics`, `after_heat`, `after_step`, `extra_mechanical_load`, `extra_heat_load`, `heat_material_update`, `automatic_measure` (`stepping.HOOKS`) |

Une `Evolution` donnée à `materials`, `loads` ou `variables` est lue au
temps courant sous le nom `t` : elle se construit avec `abscissa_type="t"`
(voir [Des variables nommées](evolution.md#des-variables-nommées)). Le résultat
`temperature` d'un pas est la température qu'un modèle thermique a calculée,
aux nœuds ; sans modèle thermique, il vaut `None`, une température imposée
passant par `variables`. Donner un `T` dans `variables` à côté d'un modèle
thermique est refusé : le modèle le calcule.

### Reprendre un calcul

Un enregistrement des résultats contient tout ce que lit `initial`, son
instant `time` compris. On le donne tel quel, avec la liste complète des
instants ; ceux qui ne dépassent pas `time` sont sautés :

```python
{{#include ../../tests/python/test_doc_pas_a_pas.py:reprise}}
```

La nouvelle liste de résultats commence par l'état de départ. Un état donné
sans `time` est placé au premier instant de `times` : pour partir d'un état
atteint à t = 1, la liste doit alors commencer à 1.

Repris à l'un des instants de `times`, un calcul donne les valeurs du calcul fait
en une fois, sauf avec deux réglages qui se servent du pas précédent. Pour eux,
le premier pas repris est fait comme le premier pas de tout calcul, et la suite
s'en trouve changée :

- le schéma thermique `dupont` lit les deux températures précédentes, et
  l'enregistrement n'en contient qu'une : ce pas est fait par `nonlinear` ;
- `adaptive_step` règle la longueur d'un pas sur celle du précédent, que
  l'enregistrement ne contient pas : ce pas va droit au prochain instant de
  `times`.

### Changer le problème pendant le calcul

Un jeu se ferme et laisse passer la chaleur, un appui est retiré, une maille
cassée disparaît : le problème à résoudre dépend de ce que le calcul vient de
trouver. Les crochets `after_heat`, `after_mechanics` et `after_step` peuvent
alors rendre les entrées de `data` à remplacer, parmi `model`, `materials`,
`material_laws`, `loads` et `variables` ; ils rendent `None` quand rien ne
change.

```python
{{#include ../../tests/python/test_doc_pas_a_pas.py:changement}}
```

`data` contient ensuite les nouvelles entrées, et la résolution suivante les
utilise :

| crochet | appelé | première résolution qui voit le changement |
|---|---|---|
| `after_heat` | après la thermique, à chaque passe | la mécanique de la même passe ; la thermique suit à la passe suivante avec `coherence`, au pas suivant sinon |
| `after_mechanics` | après la mécanique, à chaque passe | la passe suivante avec `coherence`, le pas suivant sinon |
| `after_step` | après chaque pas réussi | le pas suivant |

- **Le calcul continue de là où il en est.** Le déplacement et la température
  sont gardés. L'état des lois (contraintes, variables internes) est repris
  maille par maille ; une loi, un échange ou une maille qu'on vient d'ajouter
  part du repos.
- **Une entrée est relue quand `data` contient un autre objet.** Il faut donc
  rendre un nouveau modèle ou un nouveau champ, et non modifier l'ancien sur
  place. Rendre à chaque appel le même objet ne coûte rien.
- **Avec `coherence`**, un problème qui vient de changer demande toujours une
  passe de plus, même sans modèle thermique. S'il change encore à la dernière
  passe permise, le calcul s'arrête en le disant : c'est ce qui arrive à un
  crochet qui rend un nouvel objet à chaque passe.
- **Avec `adaptive_step`**, un pas rejoué repart des entrées qu'il avait : ce
  que ses crochets ont changé est oublié. Un crochet appelé pendant le pas doit
  donc décider d'après l'état qu'il reçoit, et non d'après un souvenir de ses
  appels précédents.
- **Relancer le calcul depuis le début** demande de redonner les entrées du
  départ, puisque `data` contient celles de la fin. Pour reprendre au dernier
  enregistrement, celles de `data` conviennent telles quelles : si `after_step`
  a changé le modèle à cet instant, l'état est repris sur le nouveau.

Le nouveau modèle peut perdre des mailles, changer de lois, gagner ou perdre des
contraintes et des échanges. Le calcul garde les physiques avec lesquelles il
commence : ajouter ou retirer la thermique ou la mécanique est refusé. Des nœuds
que le calcul n'avait pas le sont aussi, faute d'état d'où repartir. De même
pour l'interpolation ou la quadrature d'une maille qui reste : l'état de sa loi
est connu à ses points de Gauss, et pas à d'autres.

### Lois par matériau

Une loi de `material_laws` lit ses variables par leur nom dans un champ aux
points de Gauss qui porte le temps `t`, la température — calculée par le
modèle thermique et portée aux points de Gauss, ou imposée par `variables` —
et les autres composantes de `variables`. Posée sur le sous-espace d'un modèle
(`support=modèle.fespace()`), elle ne s'applique qu'à lui : l'acier et le
cuivre ont chacun leurs lois. Une loi sans support s'applique partout.

**Sur son support, la loi remplace la constante.** La partie constante des
matériaux se construit au début du calcul, puis chaque fois qu'un crochet
remplace une entrée de `data` : chaque zone y perd les composantes qu'une loi
donne sur son sous-espace, et le reste est fusionné en une zone par sous-espace. Une `Evolution` de matériaux perd ces composantes
courbe par courbe, chacune gardant sa politique hors plage, et le champ qu'elle
donne à un instant est fusionné à cet instant. À chaque itération, les zones des
lois rejoignent la partie constante.
On peut donc laisser dans les constantes la valeur d'une composante que donne
une loi, ou l'omettre. Un `cp` donné par une loi rend la thermique transitoire
comme un `cp` constant.

Une limite : une loi s'évalue aux points de Gauss des modèles qui portent un
comportement (`modèle.fespace()`). Un modèle qui lit un matériau sans porter de
comportement, comme la charge `flux` et sa densité, n'en reçoit pas.

Les réglages et leurs valeurs par défaut :
`precision` et `strain_precision` (1e-4), `max_iterations` (49, 250 en
convergence forcée ou piloté), `delta_iterations` (10), `max_substeps` (100),
`forced_convergence` (vrai), `relaxation` (1), `acceleration` (vrai),
`tangent` et `tangent_every`, `predictor` (vrai), `adaptive_step`, `dynamics`,
`heat_scheme` (`nonlinear`, `linear`, `dupont`), `theta` (1),
`dupont_relaxation` (¼), `coherence` et `coherence_passes` (10), `automatic`,
`automatic_target` (1e-3), `indirect_control` (`{"load": F_p, "increment":
Δτ}`, et `"region"` si l'on veut), `augmented_stiffness` (matrice ajoutée à
l'opérateur), `geometric_stiffness` (vrai en grands déplacements), `trace`. Une
fonctionnalité absente du package (non local, MAN, FEFP, frottement,
rayonnement de cavité, changement de phase, THM, advection,
augmentation automatique de la rigidité) est **refusée** avec sa raison, jamais
ignorée.

## L'algorithme

### La boucle en temps (`step_by_step`)

```text
options ← resolve_options(data) ; problème ← describe_problem ; état ← initial_state
pour chaque instant cible TI de times
  pas adaptatif : instant ← adjust_time_step (Δt/√2 au-delà de 20 itérations,
                  Δt·√2 en deçà de 7, Δt/2 après un échec, sans dépasser TI)
  pour chaque passe (une ; jusqu'à coherence_passes avec coherence)
    thermique jusqu'à l'instant ; crochet after_heat             // heat_step
    mécanique jusqu'à l'instant, à la température atteinte ;
      crochet after_mechanics                                    // mechanical_step
    coherence : sortir si T n'a plus bougé d'une passe à l'autre
                et si aucun crochet n'a changé le problème
  échec : pas adaptatif → rejouer, Δt divisé par 2 ; sinon erreur
  t ← instant (pilotage automatique : t ← t + α (instant − t), et rejouer TI)
  store_step ; crochet after_step
avant chaque résolution : si un crochet a remplacé une entrée de data,
  problème ← describe_problem, et l'état est repris sur ce problème
```

### La thermique (`heat_step`, `heat.heat_step_linear`, `heat.heat_step_dupont`)

L'inconnue porte la température et les multiplicateurs des températures
imposées. Le schéma θ itéré (`nonlinear`) résout

\\[
\Bigl(\theta K(T_n) + \tfrac{C(T_n)}{\Delta t}\Bigr)\\,\delta T
= F - F_{int}(T_\theta) - \tfrac{C(T_\theta)}{\Delta t}(T - T_n),
\qquad T_\theta = T_n + \theta (T - T_n),
\\]

l'opérateur étant figé à `T_n` (la tangente : conduction, et `4σεT³` pour le
rayonnement, voir [Rayonnement](rayonnement.md#dans-un-calcul)), le résidu
exact, les matériaux réévalués à `T_θ`. Quand une loi donne `cp` ou `rho`,
l'opérateur est refait à chaque itération, à `T_θ` : figé, il ne convergerait
pas là où la capacité varie beaucoup dans un pas. Arrêt quand la correction est sous
`precision` relativement à la température ; accélération d'Anderson non
pondérée aux itérations paires à partir de la quatrième. Sans `cp`, le problème
est stationnaire (`θ = 1`). `linear` fait une seule résolution, linéarisée à
`T_n` rayonnement compris, avec les matériaux du début ; `dupont` résout le
schéma à trois niveaux

\\[
\Bigl(\tfrac{C}{\Delta t} + (\tfrac12+\lambda)K\Bigr) T_{n+1}
= \Bigl(\tfrac{C}{\Delta t} + (2\lambda-\tfrac12)K\Bigr) T_n - \lambda K T_{n-1} + F ,
\\]

linéarisé à la température extrapolée au milieu du pas. Chaque système est
résolu comme au pas mécanique, ci-dessous.

### Le pas mécanique (`mechanical_step`)

L'inconnue `x` porte le déplacement **et** les multiplicateurs des
contraintes. Chaque résolution rend une correction de déplacement et les
multiplicateurs **en total**, dont le solveur unilatéral teste le signe ; la
réaction est `−Cᵀλ` :

\\[
\begin{bmatrix} K & C^\mathsf{T} \\\\ C & 0 \end{bmatrix}
\begin{bmatrix} \delta u \\\\ \lambda \end{bmatrix}
= \begin{bmatrix} F_{ext} - F_{int}(u) \\\\ g - C u \end{bmatrix},
\qquad r = F_{ext} - F_{int}(u) - C^\mathsf{T}\lambda .
\\]

Le système est résolu tel quel, avec ses multiplicateurs : par `ldlt` si la
matrice est symétrique, avec bien moins de mémoire que la LU ; par `ldmt` sinon,
qui en occupe moins que la LU pendant la factorisation
(voir [Résolution](algorithmes/solveur.md#les-voies-de-la-résolution)).
Le contact, les relations enchaînées et une raideur qui n'est plus définie
positive, au-delà d'un flambement, passent par le même chemin. Si une matrice est
refusée, la LU la résout, et résout toutes les suivantes de la même physique,
thermique ou mécanique, jusqu'à la fin du calcul.

```text
pour chaque sous-pas (max_substeps au plus)
  données du pas à l'instant visé : matériaux, charges, ε_th = α (T − T_ref)
  K ← iteration_operator : rigidité élastique gardée tant que le matériau ne
      change pas (tangente cohérente avec `tangent`, + 4/Δt² M en dynamique)
  R⁰ au début du pas ; δx⁰ = K⁻¹R⁰ ; F_ref ← reference_forces (1er sous-pas)
  prédicteur : R⁰ += a·F_NL du pas précédent (nonlinear_predictor)
  equilibrium_iterations
  convergé : fin ; sinon (convergence forcée) l'itéré atteint devient le
  départ d'un nouveau sous-pas, vers une cible rapprochée si relaxation < 1
```

`F_ref = |δx⁰·(F_ext ; −g)| / ‖δu⁰‖∞ + 2 F_s`, borné par la plus grande force
appliquée (`F_s` : la plus grande force interne au début du pas). Un résidu
de force est accepté s'il est inférieur à `max(precision · F_ref, plancher)`,
et un résidu de moment s'il l'est de même avec `M_ref`, la précision des
moments et le plancher des moments. Le plancher (`roundoff_forces`), calculé
séparément pour les forces et pour les moments, vaut cent fois l'epsilon
machine fois le plus grand coefficient de `K` fois le déplacement atteint :
les termes `K_ij·u_j` d'une ligne se compensent jusqu'à un résidu dont
l'erreur reste de cet ordre, en dessous duquel le résidu ne dit plus rien.
`F_NL = K Δx − ΔR⁰ + r` mesure ce que l'opérateur n'a pas prévu ; le pas
suivant en reprend la part `a`, rapport des incréments de charge projetés,
borné par `Δt/Δt_prec`.

### Les itérations d'équilibre (`mechanics.equilibrium_iterations`)

```text
pour i = 1, 2, …
  tangent : K ← tangente à l'itéré, toutes les tangent_every itérations
  i > 3 et pas de correction à l'itération précédente :
      R ← R − correction d'Anderson                              // anderson_correction
  (δu, λ) ← K⁻¹R (unilatéral) ; u ← u + δu
  pilotage : rééchelonner δu et le niveau de charge
  lois intégrées à u                                             // integrate_increment
  R, r, réactions ← bilan ; tests de convergence_status
```

L'accélération (`anderson.anderson_correction`, mémoire 3) minimise
`‖F₀ + Σ xⱼ (Fⱼ − F₀)‖` sur les quatre derniers résidus pondérés par
`(Σ mesures des mailles autour du nœud)^-½` ; elle recule à deux directions,
une, aucune, et une correction qui reviendrait en arrière le long du dernier
incrément est abandonnée.

### Les lois (`mechanics.integrate_increment`)

La déformation que lit chaque loi vient de l'opérateur `strain` du modèle,
moins la dilatation thermique ; les lois avancent depuis l'état convergé du
début du sous-pas (`integrate_behavior`). Toutes calculent leur contrainte à
partir de leur déformation élastique avec le matériau de fin de pas
(voir [comportement](algorithmes/comportement.md)) : la contrainte suit donc
d'elle-même un module qui dépend de la température, sans terme correctif.

### Les critères (`mechanics.convergence_status`)

Convergé quand le résidu des forces — et la variation des réactions — sous
`F_ref` est sous `precision`, la variation de déformation de l'itération sous
`strain_precision`, et le résidu des moments sous `M_ref` sous la précision
des moments. Non-convergence détectée quand le résidu n'a pas baissé de 1 % en
`delta_iterations` itérations, ou au plafond d'itérations : le plafond triple,
et l'échec est déclaré quand la déformation ne bouge plus. Rien n'est détecté
sous pilotage.

Un pas qui déplace une pièce sans la déformer — une translation rigide — ne
laisse qu'un résidu d'arrondi. Le plancher de `F_ref` le fait converger du
premier coup : sans lui, on comparerait cet arrondi à une référence elle-même
d'arrondi, et le pas ne convergerait jamais.

### Dynamique, contact, pilotages

- **Newmark** (γ = ½, β = ¼) : `(K + 4/Δt² M) δu = F − F_int − M a(u)`, avec
  `a = 4/Δt² (u − uₙ) − 4/Δt vₙ − aₙ` ; il conserve l'énergie d'une vibration
  libre linéaire.
- **Contact** : une contrainte d'inégalité (`sense=">="` ou `Model.contact`) est
  résolue par le solveur à statuts à chaque itération ; les multiplicateurs
  en total en portent le signe. Le jeu d'un contact est une charge qu'il
  porte : le pas à pas le reçoit avec les autres charges du modèle.
- **Automatique** (`control.automatic_control`) : `Δu` est mis à l'échelle
  pour que sa déformation vaille `automatic_target`, et la fraction de charge
  `α ← α − (r·Δu)/(R·Δu)` ; le temps n'avance que de `α`. Le crochet
  `automatic_measure(data, state, Δu, αΔu_él)` remplace cette taille : une
  taille **négative** retourne `Δu`. Une grandeur choisie pour croître — la
  flèche d'un sommet — fait ainsi franchir les points limites, où la réponse de
  l'opérateur change de sens ; la déformation, toujours positive, ne le peut
  pas.
- **Indirect** (`control.indirect_control`) : `F = F_ext + η F_p`, `η` choisi
  pour que la déformation avance de `Δτ` dans sa propre direction au point le
  plus sollicité. `region`, un modèle, limite la mesure à ses mailles ; sans
  elle, toutes les mailles comptent. Celles qu'un crochet a retirées ne
  comptent plus, et une région qui n'en a plus aucune arrête le calcul.

Ces deux pilotages mesurent la déformation d'un incrément de déplacement. Une
[loi MFront](mecanique/mfront.md) qui lit le gradient `F` n'en a pas : ils sont
alors refusés, sauf `automatic` avec le crochet `automatic_measure`.

### Grands déplacements

Il n'y a pas de clé à activer : les lois mécaniques construites avec
`strain_measure="green_lagrange"`, `"hencky"` ou `"gradient"` (une
[loi MFront](mecanique/mfront.md)) déclarent leur mesure, et
`describe_problem` la lit. Le calcul suit alors la voie du lagrangien total
(cf. [Grandes transformations](mecanique/grandes-transformations.md)), sur les
deux configurations, référence et courante, d'un même `Coords`
(`configuration.Configurations`) :

```text
describe_problem : mesure lue sur les lois ; jeu « current » du Coords (nommé
                   « stepping:current »), ajouté au premier calcul, retrouvé ensuite
pour chaque itéré u :
  E ← strain(u) ; S ← loi(E)                     sur la référence
  P ← stress_measure(S, F(u), "pk1")
  r ← F_ext − internal_forces(P) − Cᵀλ           sur la référence
      + pression suiveuse évaluée en x = X + u   sur « current »
opérateur : stiffness + geometric(σ)              sur « current », en x = X + u
  + 4/Δt² M en dynamique                         sur la référence (ρ₀ dV₀)
  construit en début de sous-pas, puis à la 2ᵉ itération,
  puis toutes les max(delta_iterations, 20) itérations ; au-delà de 20, échec
contact : mis à jour en X + u à chaque construction de l'opérateur
          (model.update_contact) ; figé entre deux ; à convergence, mis à
          jour au dernier itéré : l'équilibre doit tenir avec lui, sinon
          l'opérateur est reconstruit là et l'on continue
thermique : conduction, échanges, rayonnement et flux sur « current »,
            en x = X + u, le dernier u atteint par la mécanique (début du
            pas, puis passe précédente avec coherence), axes matériau tournés par R ;
            capacité sur la référence (ρ₀ c dV₀) ; l'opérateur additionne
            les matrices des deux
résultats : "behaviour" garde S (ou T) ; σ, à la demande, par stress_measure
```

L'opérateur, `stiffness + geometric(σ)` sur la géométrie courante, ne règle que
la vitesse de convergence, la solution étant fixée par le résidu. Il est
reconstruit dès la deuxième itération, la première correction ayant déplacé la
géométrie. `geometric_stiffness=False` en retire `geometric(σ)` ;
`geometric_stiffness=True` en petits déplacements est refusé.

Le prédicteur `F_NL` n'est pas appliqué en grands déplacements : une rotation
finie n'est pas dans le noyau de l'opérateur, si bien que `K Δx` y lit des
efforts là où rien ne se déforme, et l'opérateur change d'un pas à l'autre.

La conductivité donnée est celle de la matière telle qu'elle est : la
thermique se calcule sur la pièce déformée, les axes d'une conduction orientée
tournant avec elle (`rotate_frame`, rotation `R` de `F = R U`), et le flux de
la loi est le flux réel. Seule la capacité reste sur la référence, où elle est
exacte (cf. [Grandes transformations](mecanique/grandes-transformations.md#la-conduction)).

**Le contact** suit le glissement du point projeté. Chaque fois que
l'opérateur est reconstruit, ses contacts sont mis à jour à l'itéré
([`update_contact`](reference/model.md#model-update_contact)) : facette, poids
et normale de `X + u`, mêmes multiplicateurs, et le jeu de ce nouvel appariement mesuré sur `X`. Entre deux
reconstructions, les relations restent celles de l'opérateur : la résolution
rend les multiplicateurs en total, contre les relations de l'opérateur, et un
résidu écrit avec d'autres ne s'annulerait pas. À convergence, le contact est
mis à jour une dernière fois au dernier itéré, et l'équilibre recalculé avec
lui doit passer le **même test de convergence** (même mesure, même référence,
même seuil) ; sinon l'opérateur est reconstruit là, l'accélération marque une
pause, la fenêtre de stagnation repart, et les itérations continuent.

**Une maille retournée** arrête le pas. Après chaque résolution, le pas à pas
mesure `J = det F` (`deformation(u, fes, "jacobian")`) sur les zones qui
remplissent l'espace — une barre ou une coque n'a pas de volume à perdre. Si
`J ≤ 0` en un point, l'itéré est rejeté : aucune loi n'y a de sens, et aucun
sous-pas ne doit partir de là. Le pas échoue donc, depuis le dernier itéré
encore à l'endroit ; avec `adaptive_step`, il est repris plus court, sinon le
calcul s'arrête en le disant. Rien ne le verrait sinon : la mesure
d'intégration est `|det J|`, et `C = FᵀF` reste défini positif quand `F`
change de signe. En petits déplacements, une cinématique linéaire ne retourne
pas une maille : rien n'est vérifié.

**Des itérations qui divergent** arrêtent aussi le pas, en mécanique comme en
thermique : le résidu grandit à chaque itération, jusqu'à dépasser ce qu'un
nombre peut contenir. Avec `adaptive_step`, le pas est repris plus court, sinon
le calcul s'arrête en le disant. Si c'est la thermique qui diverge, la mécanique
du pas n'est pas résolue.

Sont refusés en grands déplacements : une loi de petites déformations à côté
d'une loi en grandes transformations (poutres et coques n'ont pas encore de
formulation en grandes transformations ; une barre lit `green_lagrange`, cf.
[Les barres et les câbles](mecanique/grandes-transformations.md#les-barres-et-les-câbles)).

## Écrire sa propre boucle

Chaque fonction s'appelle seule ; `step_by_step` n'est que leur
enchaînement :

```python
{{#include ../../tests/python/test_doc_pas_a_pas.py:procedures}}
```
