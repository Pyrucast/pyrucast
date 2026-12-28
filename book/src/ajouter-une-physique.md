# Ajouter une physique

Ce chapitre liste **tous les points de code à toucher** pour ajouter une
nouvelle physique. L'architecture est conçue pour que ce coût soit
**constant** : il ne dépend pas du nombre de physiques déjà présentes — voir
*[Pourquoi ça passe l'échelle](#pourquoi-ça-passe-léchelle)* en fin de
chapitre.

## Le principe en une phrase

L'énum [`SubModel`](model.md) liste les physiques ; **ce qui change d'une
physique à l'autre** vit dans une struct par physique (sous `src/models/`) qui
implémente le trait `SubModelKind`. Un unique point de dispatch,
`SubModel::as_kind()`, relie les deux. **Les règles d'assemblage** sont des
méthodes de l'énum, écrites une fois : aucune physique ne peut les redéfinir.
Le code générique (l'agrégat `Model`, l'assembleur, `Dump`) ne fait **jamais**
de `match` sur toutes les variantes ; seul `update_contact` reconnaît la sienne,
`SubModel::Contact`.

```text
SubModel  (enum : les physiques, stockées et archivées)
├── ScalarDiffusion(ScalarDiffusion)       conduction et Fick
├── BoundaryTransfer(BoundaryTransfer)
├── Relations(Relations)
├── Contact(Contact)
├── Truss(Truss)
├── Continuum(Continuum)                   élasticité, plasticité, endommagement
├── Beam(Beam)                             Bernoulli et Timoshenko
├── InterfaceTransfer(InterfaceTransfer)
├── Radiation(Radiation)
├── Shell(Shell)
├── Flux(Flux)
├── AcousticFluid(AcousticFluid)
├── FluidStructure(FluidStructure)
├── BeamFlux(BeamFlux)                     charge répartie sur une poutre
├── as_kind(&self) -> &dyn SubModelKind    ← le seul match sur toutes les variantes
└── les règles : has_behavior, requires_dt, matrix_layout, stiffness_layout,
    mass_layout, geometric_layout, stiffness_blocks, et les Dump et Display du
    conteneur

SubModelKind  (ce qui change d'une physique à l'autre)
├── label / primal_vars / dual_vars / physics / fespace   (requis)
├── relations      -> Option<&Relations>                  (défaut : None)
├── as_behavior    -> Option<&dyn BehaviorRules>          (défaut : None)
├── detail         -> String     ce que l'affichage écrit entre parenthèses
├── material_components / optional_material_components
├── mass_components    ce que lit la masse    (défaut : rien)
├── geometric_reads    ce que la raideur géométrique lit dans la contrainte
├── matrices       -> &'static [MatrixKind]   les matrices calculées maille par maille
├── layout(kind, galerkin)                    (défaut : galerkin)
├── element_stiffness / element_mass / element_geometric / element_tangent
│                                             un noyau par genre (défaut : erreur)
├── coupling_element                          entre deux maillages (défaut : erreur)
├── tangent_is_stiffness                      (défaut : vrai s'il tient des relations)
├── contributions(kind)                       (défaut : la règle commune)
├── internal_force_reads / internal_force_element   (défaut : rien / erreur)
├── residual_input                            (défaut : le primal interpolé)
├── internal_force_contribution               (défaut : la règle commune)
└── load / external_force_element             (défaut : rien / erreur)

BehaviorSubModel  (une loi évaluée en chaque point de Gauss)
├── strain_operator / deformation_reads / behavior_output_components /
│   integrate_point                           (requis)
└── state_reads / initial_state / requires_dt / tangent_source /
    continuum / elastic_operator / tangent_point   (avec défaut)

BehaviorRules: BehaviorSubModel + SubModelKind
└── zone_layout / integrate_zone   écrits une fois, compilés pour chaque physique
```

## Les étapes

Ajouter une physique de forme courante — celle qui couvre un espace éléments
finis — coûte **un fichier** et quelques lignes de raccordement :

1. **`src/models/<ma_physique>.rs`** (nouveau) — une struct portant ses
   sous-espaces EF, un `impl SubModelKind` (et `BehaviorSubModel` si elle a une
   loi au point), un
   constructeur `new(...)`, ses tests, et une invocation de
   `physics_operator!` qui déclare l'opérateur public avec sa documentation
   (calque sur `truss.rs`, le cas le plus court).
2. **`src/containers/model.rs`** — **une** variante dans `enum SubModel`, en fin
   de liste ; **une** ligne dans `SubModel::as_kind()` ; et le constructeur
   `SubModel::<ma_physique>(…)`, qui enveloppe `new(...)` dans sa variante :
   c'est lui que `physics_operator!` appelle (`via SubModel::<ma_physique>`).

Puis le raccordement : `pub mod` dans `src/models/mod.rs`, `pub use` dans
`src/ops/model/mod.rs`, l'enregistrement `add_function` dans le `#[pymodule]`
de `src/lib.rs` (le module `_pyrucast` est plat), et l'import, avec son entrée
dans `__all__`, dans `python/pyrucast/model.py`.

**Ce qu'on n'écrit pas.** Le balayage des sous-espaces, le `#[pyfunction]`, son
attribut de stub, le déballage des enveloppes Python : `physics_operator!` les
émet. Un auteur de physique n'ouvre jamais `src/py/`.

**Un argument peut porter une valeur par défaut**, `arg: T = défaut`, comme la
mesure de la barre ci-dessous. Rust n'en a pas : son appelant passe
l'argument ; la face Python le prend en mot-clé, avec cette valeur. Même nom,
l'idiome de chaque langage. La macro écrit cette valeur dans la documentation
Rust, pour qu'un lecteur qui n'écrit que du Rust sache ce que Python obtient
sans rien dire.

```rust
{{#include ../../src/models/truss.rs:operator}}
```

**Un terme qui écrit dans les lignes d'une autre physique** — une charge
répartie (`flux`), un échange de bord (`boundary_transfer`), un rayonnement
(`radiation`) — déclare la forme `(fespace, target, …)`. Il a besoin du modèle
qu'il charge ou refroidit : pour y vérifier que ses lignes sont assemblées, y
lire la duale de chaque variable et, quand ses noms de variables sont libres, en
hériter la nature. La macro fait suivre la cible au constructeur de chaque zone
et l'ajoute à la face Python ; l'auteur appelle `transfer::target_pairs` (des
variables, dont la cible donne les duales et la nature),
`transfer::component_of` (une variable fixée, comme la température du
rayonnement) ou `transfer::owner_physics` (une ligne seule) dans son `new`, une
fois, à la construction.

**Deux blocs de documentation, et c'est voulu** : le Rust porte son `///` et son
doctest, le Python un littéral qui atterrit dans le `.pyi`. Les partager
mettrait un doctest Rust dans une docstring Python.

Côté documentation : la page de la physique dans le book, son rangement dans un
thème de [`operateurs.md`](operateurs.md) (le garde-fou `reference` refuse un
oubli), un exemple à l'ancre `model-<ma_physique>` dans un
`tests/python/test_doc_*.py`, et sa ligne dans la
[correspondance Rust ↔ Python](developper/correspondance-rust-python.md).

### Les formes que la macro ne couvre pas

`physics_operator!` a trois formes : la physique sur son espace EF seul, la
physique qui porte sur un modèle cible (`fespace, target, …`), et la façade
nommée d'une loi (voir plus bas). Restent écrits à la main, dans
`src/ops/model/`, chacun avec sa raison :

- les **contraintes** (`dirichlet`, `mpc`, `embedded`, `mean_value`, `contact`), portées par
  des maillages fournis par l'utilisateur et non par un espace EF ;
- `restrict` et `update_contact`, qui transforment un modèle existant ;
- `interface_transfer`, qui apparie deux espaces avec un contrôle de longueur ;
- les deux opérateurs génériques `plasticity` et `damage`, qui reçoivent la loi
  en argument et vers lesquels délèguent les façades.

### Ajouter une loi plutôt qu'une physique

Une loi de comportement n'est **pas** une physique : c'est un attribut d'une
physique existante, qui en partage les DDL, la modélisation et les layouts. Elle
coûte son fichier sous `src/models/<physique>/` — struct unitaire, `impl` du
trait de sa famille, façade `physics_operator!` déléguant à l'opérateur
générique — plus une variante d'énuméré, en fin de liste, et un bras dans
`as_law()`.

Deux niveaux, et ils ne disent pas la même chose : l'**énuméré** porte l'identité
physique — c'est lui que `bincode` archive, et une nouvelle variante va donc
toujours en fin de liste — tandis que le **trait** porte la *structure
d'intégration*, celle qui fixe sa signature. D'où trois familles, nommées d'après
cette structure et non d'après la physique :

| trait | ce que le sous-modèle fait avant d'appeler la loi | signature | énuméré |
|---|---|---|---|
| `StatelessLawKind` | rien : la loi ne voit ni état, ni `dt` | `stress(strain, mat, continuum, out)` | `ElasticLaw` |
| `ReturnMapLawKind` | le prédicteur élastique | `return_map(trial, start, mat, dt)` | `PlasticLaw` |
| `DirectUpdateLawKind` | rien : la loi reçoit ε et l'état de A | `update(eps, start, mat, space_dim)` | `DamageLaw` |

C'est bien la structure qui décide, pas le nom : `ViscoplasticLemaitreChaboche`
est physiquement « viscoplasticité **+ endommagement** » et siège du côté
plastique, parce qu'elle est de forme retour radial. Une loi hyperélastique
relève de `StatelessLawKind` ; une loi viscoélastique, de
`DirectUpdateLawKind`.

Chaque énuméré est une famille de [`Continuum`](#une-physique-plusieurs-variantes),
une variante de `Law`, et répond au continuum par le trait `LawKind` : une loi
de plus dans une famille ne touche ni `Law` ni `LawKind`. La quatrième variante,
`Law::MFront`, n'a pas d'énuméré : la loi est dans une bibliothèque, et une
[loi MFront](mecanique/mfront.md) de plus ne demande aucun code ici.

Tout le reste est générique et **ne change pas**.

## Le trait `SubModelKind`

Défini dans `src/models/mod.rs`, il pose à chaque physique les questions dont la
réponse change de l'une à l'autre. Six méthodes sont **sans défaut** : `label`,
`primal_vars`, `dual_vars`, `physics`, `fespace` et `laid_on`. Les autres ont un
défaut, que la physique redéfinit à la carte.

```text
pub trait SubModelKind: Sync {
    fn label(&self) -> &'static str;
    fn primal_vars(&self) -> Vec<String>;
    fn dual_vars(&self) -> Vec<String>;
    // Nature(s) de la physique, pendant de `label` ; sert aux sélecteurs
    // `Model::filter` / `Matrix::filter` (choix par appartenance) :
    fn physics(&self) -> &'static [Physics];
    // L'espace EF où le terme intègre, maille par maille, et lit son
    // matériau ; None pour un terme sans maille (Relations, Contact) :
    fn fespace(&self) -> Option<&Handle<SubFiniteElementSpace>>;
    // La même physique, avec les mêmes réglages, sur `fespace`, qui a une
    // partie de ses mailles, dans le même ordre : `model.restrict` s'en sert.
    // Ce que la physique range par maille, elle le garde pour chacune de ses
    // mailles que `SubMesh::cells_in` trouve dans `fespace`. Cherchée dans ce
    // sens, une maille présente deux fois garde les deux valeurs. `facing` a
    // les mailles en face, pour une physique entre deux côtés. None pour un
    // terme sans maille :
    fn laid_on(&self, fespace: Handle<SubFiniteElementSpace>,
        facing: Option<Handle<SubFiniteElementSpace>>) -> Option<SubModel>;
    // Le second côté d'une physique entre deux côtés, dont la maille `i` est en
    // face de la maille `i` de `fespace` :
    fn facing(&self) -> Option<&Handle<SubFiniteElementSpace>> { None }

    // Les relations qu'il impose par multiplicateurs de Lagrange, s'il en
    // tient ; ses blocs, sa tangente et ses forces internes en découlent :
    fn relations(&self) -> Option<&Relations> { None }
    // Sa loi au point de Gauss, s'il en a une (voir plus bas) :
    fn as_behavior(&self) -> Option<&dyn BehaviorRules> { None }
    // Ce que l'affichage écrit entre parenthèses, après le nom :
    fn detail(&self) -> String { String::new() }

    // Les constantes exigées, dans l'ordre où le noyau les lira, et celles
    // acceptées sans être exigées (voir plus bas) :
    fn material_components(&self) -> Vec<String> { Vec::new() }
    fn optional_material_components(&self) -> &'static [&'static str] { &[] }
    // Les constantes que lit la masse, dans l'ordre où son noyau les lira ;
    // à déclarer dès que `Mass` est dans `matrices()` :
    fn mass_components(&self) -> Vec<String> { Vec::new() }
    // Ce que la raideur géométrique lit dans la contrainte courante :
    fn geometric_reads(&self) -> Vec<String> { Vec::new() }

    // Les matrices calculées maille par maille, et le layout de chacune :
    fn matrices(&self) -> &'static [MatrixKind] { &[] }
    fn layout(&self, kind: MatrixKind, galerkin: MatrixLayout) -> MatrixLayout { galerkin }
    // La raideur d'une maille, pure et séquentielle. Chaque genre de matrice a
    // son noyau, qui reçoit exactement ce qu'il lit. Défaut : une erreur qui
    // nomme la physique :
    fn element_stiffness(&self, cells: &[KernelCell], material: &SubElementField,
        lay: &ElementLayout, ke: &mut [f64]) -> Result<()> { /* erreur */ }
    // La masse, avec les mêmes entrées :
    fn element_mass(&self, cells: &[KernelCell], material: &SubElementField,
        lay: &ElementLayout, ke: &mut [f64]) -> Result<()> { /* erreur */ }
    // La raideur géométrique lit la contrainte courante, pas le matériau :
    fn element_geometric(&self, cells: &[KernelCell], stress: &SubElementField,
        lay: &ElementLayout, ke: &mut [f64]) -> Result<()> { /* erreur */ }
    // La tangente lit les deux états du pas, le matériau et le pas de temps :
    fn element_tangent(&self, cells: &[KernelCell], lay: &ZoneLayout,
        start: &SubElementField, end: &SubElementField, material: &SubElementField,
        dt: f64, ke: &mut [f64]) -> Result<()> { /* erreur */ }
    // Le bloc entre les deux maillages d'une interface (défaut : erreur) :
    fn coupling_element(&self, row_cells: &[KernelCell], col_cells: &[KernelCell],
        material: &SubElementField, lay: &ElementLayout,
        ke: &mut [f64]) -> Result<()> { /* erreur */ }
    // Physique linéaire sans noyau de tangente (ou contrainte) : sa tangente
    // EST sa raideur. Défaut : vrai s'il tient des relations :
    fn tangent_is_stiffness(&self) -> bool { self.relations().is_some() }
    // Les blocs tels que l'assembleur les consomme. Défaut : la règle
    // commune ; seule l'interface la redéfinit :
    fn contributions(&self, kind: MatrixKind) -> Result<Vec<Contribution>> { /* règle commune */ }

    // Forces internes f = ∫ Bᵀ σ, le transposé de B. `lay` et `mat` disent où
    // chaque composante lue se trouve dans l'état et dans le matériau :
    fn internal_force_reads(&self) -> Vec<String> { Vec::new() }
    fn internal_force_element(&self, cells: &[KernelCell], stress: &SubElementField,
        lay: &[usize], material: &SubElementField, mat: &[usize],
        fe: &mut [f64]) -> Result<()> { /* erreur */ }
    // Ce à quoi le terme applique son Bᵀ quand il n'a pas de loi (défaut : le
    // primal interpolé aux points de Gauss) :
    fn residual_input(&self, subfespace: &Handle<SubFiniteElementSpace>,
        solution: &NodeField) -> Result<Handle<SubElementField>> { /* interpolation */ }
    // Ce que les forces internes intègrent. Défaut : la règle commune ;
    // seule l'interface la redéfinit :
    fn internal_force_contribution(&self) -> Vec<ResidualContribution> { /* règle commune */ }

    // Ce que le terme pose au second membre, et son noyau par maille :
    fn load(&self) -> Load { Load::None }
    fn external_force_element(&self, cells: &[KernelCell], material: &SubElementField,
        lay: &ElementLayout, fe: &mut [f64]) -> Result<()> { /* erreur */ }
}

pub enum Load {
    None,                // rien : tout le terme répond aux inconnues
    Cells,               // une densité intégrée maille par maille par external_force_element
    Literal(NodeField),  // un champ que le terme a rempli lui-même (le −g du contact)
}
```

**Pourquoi un noyau absent est une erreur, et pas une matrice nulle.** Les
règles n'appellent un noyau que pour ce que la physique déclare : celui d'un
genre de `matrices()` (`element_stiffness`, `element_mass`…),
`external_force_element` quand
`load()` vaut `Cells`. On ne rencontre donc cette erreur que si une physique
déclare une matrice sans écrire son noyau. Une matrice nulle passerait sans
rien dire (une masse oubliée donne des fréquences fausses) ; l'erreur nomme la
physique au premier assemblage.

**`contributions` et `internal_force_contribution` restent dans le trait**, avec
la règle commune pour défaut, parce qu'une seule physique la change :
l'interface (`InterfaceTransfer`) intègre sur deux faces, avec un bloc par côté
et deux blocs de couplage. Plutôt qu'une question de plus au trait pour cette
seule physique, elle décrit ses blocs elle-même. La règle commune des blocs,
dans cet ordre :

- un terme qui tient des relations : leurs blocs `C` / `Cᵀ`, à la raideur
  seulement ;
- un genre de `matrices()` : un bloc calculé maille par maille, sur le layout
  que rend `SubModel::matrix_layout` ;
- une tangente demandée à une physique qui a une raideur, sans noyau de
  tangente ni tangente égale à sa raideur : une erreur ;
- sinon, rien.

### Le layout de Galerkin, et `layout`

La règle `SubModel::matrix_layout(kind)` construit le layout d'un genre de
`matrices()` : l'espace `fespace()`, les `dual_vars()` en lignes, les
`primal_vars()` en colonnes. C'est le layout **de Galerkin**, que la plupart des
physiques gardent tel quel. Deux le changent selon la matrice, en
redéfinissant `layout(kind, galerkin)` à partir de celui-là :

- le fluide acoustique : la raideur porte sur `p` seul, la masse sur `p` et
  `phi` ;
- la coque : la raideur ajoute l'espace de cisaillement à ses espaces, et la
  masse ne porte que sur les trois translations.

### Le trait `BehaviorSubModel` : une loi au point de Gauss

Une physique qui a une loi évaluée en chaque point de Gauss implémente aussi
`BehaviorSubModel`, et la rend par `as_behavior()`. Un transfert de bord intègre
`∫ h NᵀN` sur son espace sans avoir de loi : il ne l'implémente pas.

```text
pub trait BehaviorSubModel: Sync {
    // Le `B` qui produit l'entrée de la loi depuis la solution —
    // `Deformation(mesure)`, `Gradient`, `Value`, `Beam`, `Shell(formulation)` ;
    // `element_field.strain` l'exécute :
    fn strain_operator(&self) -> StrainOperator;
    // Ce que la loi lit dans l'état de fin de pas, dans l'ordre de ses indices :
    fn deformation_reads(&self) -> Vec<String>;
    // Ce qu'elle écrit : l'état en fin de pas :
    fn behavior_output_components(&self) -> Vec<String>;
    // Ce qu'elle relit dans l'état de début de pas (défaut : rien) :
    fn state_reads(&self) -> Vec<String> { Vec::new() }
    // L'état au repos, et la question « cette loi exige-t-elle un pas de
    // temps ? », posées une fois, pas au point de Gauss :
    fn initial_state(&self, material: &SubElementField) -> Result<SubElementField> { /* des zéros */ }
    fn requires_dt(&self) -> bool { false }
    // Le continuum dont la contrainte est celle d'un milieu continu, que lit
    // par exemple `von_mises` :
    fn continuum(&self) -> Option<&Continuum> { None }
    // Le même, s'il a des constantes élastiques dont les opérateurs élastiques
    // tirent leur `D` :
    fn elastic_operator(&self) -> Option<&Continuum> { None }
    // Ce que coûtera la tangente : forme fermée ou différences finies :
    fn tangent_source(&self) -> TangentSource { TangentSource::Analytic }
    // La loi en UN point de Gauss, du début du pas (`start`) à sa fin (`end`).
    // Chaque entrée est la ligne de ce point, empruntée au tampon du champ ;
    // `lay` dit où chaque composante s'y trouve (résolu une fois par zone) :
    fn integrate_point(&self, geom: &CellGeom, g: usize, lay: &ZoneLayout,
        start: &[f64], end: &[f64], material: &[f64],
        dt: f64, out: &mut [f64]) -> Result<()>;
    // La tangente cohérente en un point. Défaut : une erreur :
    fn tangent_point(&self, geom: &CellGeom, g: usize, lay: &ZoneLayout,
        start: &[f64], end: &[f64], material: &[f64], dt: f64,
        d: &mut [[f64; 6]; 6]) -> Result<()> { /* erreur */ }
}

// Les règles d'une loi, écrites une fois et compilées pour chaque physique.
// L'implémentation générique est la seule : une physique qui écrirait la
// sienne entrerait en conflit avec elle, et ne compilerait pas.
pub trait BehaviorRules: BehaviorSubModel + SubModelKind {
    fn zone_layout(&self, start: &SubElementField, end: &SubElementField,
        material: &SubElementField) -> Result<ZoneLayout> { /* … */ }
    fn integrate_zone(&self, start: &Handle<SubElementField>,
        end: &Handle<SubElementField>, material: &Handle<SubElementField>,
        dt: f64) -> Result<SubElementField> { /* résout la zone, pilote integrate_point */ }
}
impl<T: BehaviorSubModel + SubModelKind> BehaviorRules for T {}
```

**Pourquoi `integrate_zone` n'est pas une règle de l'énum comme les
autres.** Écrite dans l'énum, elle ne verrait la loi qu'à travers un `&dyn
BehaviorSubModel` : l'appel à `integrate_point` passerait par la table
virtuelle en chaque point de Gauss, et le compilateur ne pourrait pas l'insérer
dans la boucle. `BehaviorRules` la compile pour chaque physique, où la loi a son
type exact : l'appel en chaque point est direct, et le seul appel virtuel est
l'entrée dans `integrate_zone`, une fois par zone.

### Deux voies de lecture, une même forme

La voie du point de Gauss et celle de la matrice ont la même forme : la
physique déclare ce qu'elle lit, la zone le traduit en positions une fois, le
noyau indexe. Un noyau ne compare jamais un nom de composante.

| | déclare | résout (1× par zone) | consomme |
|---|---|---|---|
| voie **point de Gauss** (`BehaviorSubModel`) | `deformation_reads` / `state_reads` / `material_components` | `zone_layout` → `ZoneLayout` | `integrate_point`, `tangent_point` |
| voie **matrice** (`SubModelKind`) | `material_components`, `mass_components` pour la masse, `geometric_reads` pour la raideur géométrique | `stiffness_layout`, `mass_layout`, `geometric_layout` de `SubModel` → `ElementLayout` | `element_stiffness`, `element_mass`, `element_geometric`, `element_tangent`, `coupling_element` |

### Ce qu'un noyau reçoit d'une maille

Un noyau de maille reçoit une `KernelCell` par espace EF, en deux moitiés : la
**géométrie**, qui place les points, et la base de l'**inconnue**, qui interpole
le champ.

| appel | rôle |
|---|---|
| `cell.geom.det_j_w(g)`, `x_at_g`, `radius`, `normal`, `node_coord`… | la géométrie de la maille (`CellGeom`) |
| `cell.field.n(g)` | `N` de l'inconnue au point `g` (`FieldBasis`) : une tranche empruntée à la table de la zone |
| `cell.dn_dx(g, dn)` | `∂N/∂x` de l'inconnue : la seule opération qui croise les deux, `J` venant de la géométrie et `∂N/∂ξ` de l'inconnue. Rend aussi le poids `det_j_w(g)`, dont elle a déjà calculé le jacobien |

Une fonction qui ne lit que la géométrie prend `&CellGeom` : le repère d'une
coque, la longueur d'une poutre, la loi en un point de Gauss. Son type dit alors
qu'elle n'interpole rien.

Les noyaux supposent une fonction par nœud et ne le vérifient pas. Une physique
qui interpole son inconnue appelle donc `kernel::require_nodal_basis` dans son
`new` : les espaces `Hermite3` et `ModelEmbedded` y sont refusés, une fois, avant
tout assemblage.

Conséquences pratiques :

- **Un terme intégré sur un espace EF** : `fespace()` rend son sous-espace —
  l'assembleur (`src/ops/matrix.rs`) y sélectionne et valide le
  `SubElementField` de matériau d'après `material_components()`, ou
  `mass_components()` pour une masse —, `matrices()`
  dit quelles matrices il calcule, et il écrit le noyau de chacune, une méthode
  par genre. Ceux de la barre (`src/models/truss.rs`) :

  ```text
  fn element_stiffness(&self, cells: &[KernelCell], material: &SubElementField,
                       lay: &ElementLayout, ke: &mut [f64]) -> Result<()> {
      element_stiffness(&cells[0].geom, material, lay, ke)
  }
  fn element_mass(&self, cells: &[KernelCell], material: &SubElementField,
                  lay: &ElementLayout, ke: &mut [f64]) -> Result<()> {
      element_mass(&cells[0].geom, material, lay, ke)
  }
  fn element_geometric(&self, cells: &[KernelCell], stress: &SubElementField,
                       lay: &ElementLayout, ke: &mut [f64]) -> Result<()> {
      element_geometric(&cells[0].geom, stress, lay, ke)
  }
  ```

  L'assembleur choisit le noyau une fois par bloc, d'après le genre de la
  matrice : aucune maille ne refait ce choix.
- **Une loi au point** : `impl BehaviorSubModel`, et `as_behavior()` qui rend
  `Some(self)`. Déclarer `behavior_output_components()`, `deformation_reads()`,
  `strain_operator()` (quel producteur géométrique fabrique l'entrée depuis la
  solution : c'est ce qu'exécute `element_field::strain`) et
  `integrate_point(...)`, la loi **en un point de Gauss**. `integrate_zone`
  est **fourni** par `BehaviorRules` : il résout la zone, puis pilote ce noyau en
  parallèle sur toutes les mailles. Un élément linéaire a bien une loi,
  simplement triviale (`N = E·A·ε`) ; un transfert de bord, lui, n'en a pas —
  son `h·a` est le coefficient de son propre opérateur appliqué en un point, et
  son résidu suit de l'opérateur.

  **Une convention fixe la forme de la loi** : la contrainte en B est le
  matériau de B appliqué à la déformation élastique de B,
  `σ(B) = C(B) : ε_e(B)` — jamais `σ(A) + C:Δε`. C'est ce qui la garde juste
  quand le matériau dépend de la température, sans que le pas-à-pas ait à
  corriger quoi que ce soit (détail dans
  [comportement](algorithmes/comportement.md)).

  **Deux règles tiennent dans ce noyau**, et elles décident de la forme du
  reste : aucun test que l'amont a déjà tranché — présence d'une composante,
  forme d'un champ, `Option` à déballer — et aucune allocation dynamique. Un
  noyau conforme s'écrit sans un seul `?` sur ses lectures. Ce que l'auteur
  déclare (`deformation_reads`, `state_reads`, `material_components`) est
  exactement ce qui permet cela : la convention est traduite en positions **une
  fois par zone**, dans `zone_layout`, où un champ fabriqué à la main dans un
  autre ordre est refusé avec un message qui nomme le champ et l'écart. Les
  branchements qui restent sont ceux de la physique.

  **La modélisation, elle, ne s'écrit pas ici.** Une loi du continu est une loi
  de `Continuum` (`src/models/continuum/`) : il porte le sous-espace EF, la
  cinématique, la mesure de déformation et la symétrie des constantes
  élastiques, valide leurs cohérences à la construction (élément solide et non
  variété plongée, cinématique possible dans cet espace, accord géométrie ↔
  axisymétrie, symétrie lue par la loi), et fournit ses noyaux ainsi que la
  nomenclature Voigt. Voir [Une physique, plusieurs
  variantes](#une-physique-plusieurs-variantes).
- **Contrainte** (multiplicateurs de Lagrange) : pas de struct à écrire. Une
  contrainte est une fonction qui construit un `Relations` (voir
  [plus bas](#une-contrainte--une-fonction-qui-écrit-des-relations)) ; un
  sous-modèle qui en tient un, comme `Contact`, redéfinit `relations()` pour le
  rendre. `SubModel::multiplier_nodes()` et `SubModel::multiplier_mesh()` en
  découlent.
- **Terme de masse, raideur géométrique, tangente cohérente** : l'ajouter à
  `matrices()` et écrire son noyau, `element_mass`, `element_geometric` ou
  `element_tangent` (voir ci-dessous). Une masse déclare aussi
  `mass_components()` : la densité, et ce qu'il faut de la section. C'est tout ce
  que `ops::matrix::mass` demande au matériau ; l'oublier est une erreur au
  premier assemblage, qui nomme la physique.
- **Tangente d'une physique linéaire** : pas de noyau à écrire. Déclarer
  `tangent_is_stiffness()` à `true` suffit, et une demande de tangente assemble
  alors la raideur de ce sous-modèle, exactement. C'est le cas de la conduction,
  de Fick, des échanges, des barres, poutres et coques, et de toutes les
  contraintes, dont les relations sont linéaires. Une physique qui ne déclare ni
  ceci ni `Tangent` dans ses `matrices()` fait **échouer** la tangente : un bloc
  nul ferait diverger le Newton loin de la cause.

Un sous-modèle de **relations** n'a ni espace EF ni loi : il ne déclare aucune
matrice, et ses blocs, sa tangente et ses forces internes sortent des défauts
que `relations()` déclenche.

### Une physique, plusieurs variantes

Quand plusieurs physiques ont le même opérateur `B`, les mêmes inconnues et les
mêmes noyaux de maille, elles forment une seule variante de `SubModel`. Ce qui
les distingue décide de la forme :

- **Si elles diffèrent par le code de la loi au point**, une struct tient le
  milieu et un énum tient la loi. C'est `Continuum` : il tient l'espace, la
  cinématique, la mesure, la symétrie des constantes élastiques, et une `Law`
  — `Law::Elastic`, `Law::Plastic`, `Law::Damage` ou `Law::MFront`. Chaque famille répond au
  continuum par le trait interne `LawKind` : son nom, ses constantes, son état,
  les symétries qu'elle accepte, son intégration et sa tangente au point. Au
  point de Gauss, `Continuum` fait un `match` sur la famille, pour que le noyau
  de la loi soit appelé directement.
- **Si elles ne diffèrent que par des données** (des noms, des coefficients,
  un paramètre), une struct tient le milieu et ces données, sans trait de plus.
  C'est `ScalarDiffusion`, qui tient une `Quantity` — la chaleur (`T`, `q`, `k`,
  une capacité `rho · cp`) ou une espèce (`c_<s>`, `j_<s>`, `D_<s>`, une capacité
  `poro`) —, et `Beam`, dont le booléen `shear` dit si la section se déforme en
  cisaillement : Bernoulli est Timoshenko avec `Φ = 0`.

`label()` rend toujours le nom de la physique (`"HeatConduction"`, `"Fick"`,
`"Elasticity"`, `"Bernoulli"`…), et chaque opérateur garde son nom, en Rust
comme en Python.

### Les calculs communs : `models::kernel`

Toutes les matrices de maille ont la forme `∫ Bᵀ D B`, tous les résidus la
forme `∫ Bᵀ σ`. Pour `B = N` et `B = ∇N`, le calcul est écrit une fois, dans
une fonction de `models::kernel` que les physiques appellent avec leur
coefficient :

| fonction | ce qu'elle ajoute | appelée par |
|---|---|---|
| `value_matrix(geom, c, ke)` | `∫ Nᵢ c Nⱼ` | capacités et masses, échanges, rayonnement, fluide acoustique |
| `value_vector(geom, s, fe)` | `∫ s_v Nᵢ` | forces internes des échanges, du rayonnement et du fluide acoustique ; charge répartie |
| `gradient_matrix(geom, k, ke)` | `∫ k ∇Nᵢ · ∇Nⱼ` | conduction et Fick isotropes, fluide acoustique |
| `gradient_tensor_matrix(geom, k, ke)` | `∫ ∇Nᵢᵀ K ∇Nⱼ` | conduction et Fick orientés, raideur géométrique du continuum |
| `gradient_vector(geom, q, fe)` | `∫ q · ∇Nᵢ` | forces internes de la conduction et de Fick, opérateur `divergence` |

Le coefficient est une fonction du point de Gauss `g` : un appelant qui lit un
champ passe `|g| champ.row(geom.cell, g)[lay[k]]`.

### La nature : `physics()`

`physics()` rend une **slice constante** de `Physics` (`Mechanical`, `Thermal`,
`Constraint`, `Other`, `Diffusion`, `Radiation`, `Contact`) : la classification
grossière de la physique, indépendante de sa loi et de ses relations. Elle est **requise** — chaque physique déclare sa nature à son
site de définition, une physique couplée en déclarant plusieurs. Cette
information voyage avec chaque bloc assemblé jusqu'à la `SubMatrix`, et
alimente les sélecteurs `Model::filter` / `Matrix::filter`, qui retiennent un
bloc par **appartenance**. La conduction rend `&[Physics::Thermal]`, des
relations sur `T` `&[Physics::Constraint, Physics::Thermal]`.

### Un genre de matrice = un layout + un noyau

{{#pyalgo matrix.stiffness matrix.mass matrix.geometric matrix.tangent}}

L'assemblage ne dépend pas du genre de matrice. L'énum `MatrixKind`
(`Stiffness`, `Mass`, `Geometric`, `Tangent`) est le discriminant qui fait
tourner **la même machinerie** — recette, dispersion par coloration, cache de
motif creux par genre — avec un noyau élémentaire différent. La dispersion lit
le genre de chaque bloc et choisit son noyau une fois pour tout le bloc :

| `MatrixKind` | intégrale | le noyau, et ce qu'il reçoit en plus de la maille |
|---|---|---|
| `Stiffness` | `∫ Bᵀ D B` | `element_stiffness` : le matériau |
| `Mass` | `∫ ρ Nᵀ N` | `element_mass` : le matériau |
| `Geometric` | `∫ Gᵀ σ̂ G` | `element_geometric` : la contrainte courante |
| `Tangent` | `∫ Bᵀ D_alg B` | `element_tangent` : les deux états du pas, le matériau et le pas de temps |

Ajouter un terme à une physique, c'est donc son genre dans `matrices()` et la
méthode de son noyau. Le layout est celui de
Galerkin, sauf si `layout(kind, galerkin)` le change. Une physique sans terme
d'un genre ne le déclare pas : elle ne contribue pas, et
`ops::matrix::mass(...)` sur un modèle qui la contient l'ignore simplement. Côté opérateurs, un point d'entrée par genre —
`ops::matrix::{stiffness, mass, geometric, tangent}`, plus `lump` qui condense
une masse — les quatre premiers adossés au même `assemble_kind`.

La raideur **géométrique** reçoit en plus un `state` : la contrainte courante,
produite par `integrate_behavior`. C'est le couple producteur/consommateur.

La **tangente**, elle, ne reçoit aucun champ d'état préparé : `D_alg` est évalué
**au point de Gauss** par `tangent_point`, à partir des mêmes entrées que
`integrate_point`, et seulement quand on appelle `ops::matrix::tangent`.
L'intégration du comportement ne paie donc jamais une tangente qu'on ne
demande pas, et aucun champ de modules (6 à 21 réels par point) n'est stocké.
`BehaviorSubModel::tangent_source()` dit d'avance ce qu'elle coûtera : `Analytic` pour
une forme fermée, `Numerical` pour une dérivée par différences centrées, soit
douze retours radiaux par point de Gauss.

### Les forces internes

`ops::node_field::internal_forces` lit la recette de chaque sous-modèle,
`internal_force_contribution()` : par défaut un
`ResidualContribution::Computed` sur le layout de la raideur, dont le noyau est
`internal_force_element`, piloté en parallèle sur les espaces EF du layout et
dispersé aux nœuds du premier. Chaque physique qui a une raideur écrit ce
noyau ; celui du continuum est `f_{i,a} = Σ_g Σ_b (∂N_i/∂x_b) σ_ab`, lu en
nommage Voigt (`sigma_xx`, `sigma_xy`, …), terme de cerceau compris en
axisymétrie. Un sous-modèle qui tient des relations déclare, par défaut,
`ResidualContribution::Relations` : ses relations, appliquées à la solution
courante. Pour une loi linéaire, le résultat vaut
`K·u`.

Redéfinir, c'est écrire le transposé du `B` que la physique intègre déjà dans sa
rigidité — non en dériver un second. Les structurels rendent donc ce `B`
explicite et le partagent entre les deux sens : `models::beam::b_into` pour les
poutres, `models::shell::b_into` pour les coques. `tests/internal_forces.rs`
mesure l'égalité `f_int == K·u` qui en découle, et elle est **exacte** : la loi
d'un élément structurel est linéaire, il n'y a pas de tolérance physique à
choisir.

Le noyau reçoit la géométrie, l'**état** et le matériau. Le `B` d'un continuum
est le gradient symétrique, il ignore tout module ; un échange, lui, lit son
coefficient `h` dans le matériau. Une physique dont le `B` dépend d'une
grandeur dérivée du matériau la fait porter par son état :
la poutre de [Timoshenko](mecanique/timoshenko.md), un `Beam` avec cisaillement,
ajoute `Φ` (`phi`, ou `phi_y` et `phi_z` en 3-D) aux efforts de son
comportement, parce que le résidu le relit à **chaque** itération de Newton.

### Le parallélisme est gratuit (et invisible)

Les noyaux qu'une physique écrit — `integrate_point` (un point de Gauss),
`element_stiffness` et les autres noyaux de maille (la matrice élémentaire d'une
maille), `internal_force_element`
— sont **séquentiels et purs** : ils ne
voient ni rayon, ni un handle, ni un verrou. Les *drivers* de `models::kernel`
portent la parallélisation et le zéro-copie au-dessus d'eux. Voir
[Parallélisme](developper/parallelisme.md).

Concrètement, une physique de continuum déclare ses `matrices()` : le défaut de
`contributions()` en tire une `Contribution::Computed` sur le layout de chacune,
et l'assembleur global bâtit un bloc **calculé** puis disperse le noyau
élémentaire directement dans le CSR, en parallèle par coloration des cellules —
sans construire de matrice COO intermédiaire. La voie **littérale**, la règle
`stiffness_blocks` de `SubModel`, remplit le bloc de raideur par le même
`element_stiffness` via `kernel::assemble_block` ; elle sert de référence
d'équivalence dans les tests, et une physique ne l'écrit pas.

Un sous-modèle qui tient des relations (aucune matrice, rien d'intégré sur une
cellule) passe par le défaut de `contributions()` : `Vec::new()` pour tout
genre autre que `Stiffness`, et ses blocs C / Cᵀ en `Contribution::Literal`
pour celui-là — l'assembleur reste sans aucun cas particulier « contrainte ».

### Un bloc inter-maillages : `Coupling`

Une physique d'**interface** (l'échange `h(c₁ − c₂)` entre deux corps qui ne
partagent pas leurs nœuds) a besoin de blocs dont les **lignes vivent sur un
maillage et les colonnes sur un autre**. C'est la troisième variante,
`Contribution::Coupling(CouplingLayout)`.

Sous cette variante, tout est déjà asymétrique lignes/colonnes :
`SubMatrix::computed` prend deux supports, et la dispersion comme les drivers de
noyau les passent séparément. Seul un `MatrixLayout` prend ses lignes et ses
colonnes sur les mêmes espaces EF ; un layout séparé évite d'y ajouter un membre
dont aucune autre physique n'a besoin :

```rust,ignore
{{#include ../../src/models/mod.rs:coupling_layout}}
```

Pas de champ `symmetric` : un bloc de couplage n'est jamais symétrique seul —
seule la réunion des quatre l'est, comme la paire C / Cᵀ.

Le noyau correspondant est `coupling_element(row_cells, col_cells, material,
lay, ke)` : il reçoit **deux** jeux de `KernelCell`, la maille du côté ligne et
la maille en vis-à-vis du côté colonne. Seule une raideur a de tels blocs : une
loi d'interface n'ajoute ni masse ni raideur géométrique. Le driver
`kernel::coupling_block_values_per_cell` parcourt les deux connectivités en pas
à pas ; il exige des maillages **conformes** (même type d'élément, même nombre de
mailles, maille `i` face à maille `i`) et le signale sinon.

C'est aussi le noyau qui porte le **signe** — `+h∫NᵢNⱼ` en diagonale via
`element_stiffness`, `−h∫NᵢNⱼ` hors diagonale via `coupling_element` — puisque
chaque bloc choisit son noyau depuis sa propre variante de contribution.
L'assembleur n'a rien à savoir des interfaces.

Une réserve de mise en œuvre : la dispersion d'un bloc de couplage est
**séquentielle** (ses matrices élémentaires sont, elles, calculées en
parallèle). La coloration qui rend la dispersion parallèle sûre repose sur *une*
connectivité ; avec deux, elle ne prouve plus rien. Une interface porte un
maillage de bord : l'effet n'est pas mesurable, et une coloration à deux côtés
ne rapporterait rien.

Voir [`interface_transfer`](echanges.md#transfert-dinterface), son seul
utilisateur.

Le membre `fespaces` du `MatrixLayout` est un **`Vec`** : un seul espace EF
pour une physique de continuum, ou plusieurs — partageant un maillage, ne
différant que par la quadrature — pour un élément **multi-quadrature**. C'est ce
que fait la **coque de Reissner-Mindlin** (l'espace complet, puis l'espace de
cisaillement : membrane et flexion en Gauss complet, cisaillement transverse en
quadrature réduite, contre le verrouillage) : `element_stiffness` reçoit alors deux
`KernelCell`, `cells[0]` pour la membrane et la flexion, `cells[1]` pour le
cisaillement, et l'élément passe par le **même** chemin de dispersion parallèle
que le reste — la sparsité ne dépendant que de la connectivité, pas de la
quadrature.

Les lignes et les colonnes du bloc sont les nœuds distincts de la zone du premier
espace : l'assembleur prend son compagnon POI1
(`SubMesh::to_poi1(&fespaces[0].read().submesh())`), la physique n'a pas à le
tenir.

Le second espace est construit par la physique, pas reçu en argument : il est
entièrement déterminé par le premier, et les deux `KernelCell` doivent désigner
*la même maille*, une propriété qu'on préfère établir plutôt que vérifier. Une
même physique peut d'ailleurs en déclarer un nombre variable selon sa
formulation — la coque en Kirchhoff discret n'en déclare qu'un, n'ayant aucun
cisaillement à intégrer.

### Une contrainte : une fonction qui écrit des relations

`Relations` (`src/models/relations.rs`) stocke les relations à plat, relation
après relation :

```text
pub struct Term { pub node: NodeId, pub component: usize, pub coefficient: f64 }

pub struct Relations {
    components: Vec<(String, String)>, // les paires (primale, duale) des termes
    offsets: Vec<usize>,               // la relation r : terms[offsets[r]..offsets[r + 1]]
    terms: Vec<Term>,
    multipliers: Handle<SubMesh>,      // un nœud par relation, dans leur ordre
    columns: Vec<Handle<SubMesh>>,     // par composante, les nœuds que citent ses termes
    sense: RelationSense,              // =, ≥ ou ≤, le même pour toutes
    target_physics: Option<Physics>,   // None : une relation entre deux physiques
}
```

Une contrainte est une fonction `impl Relations { pub fn ma_contrainte(…) ->
Result<Self> }`, dans son fichier de `src/models/` : elle vérifie ses
arguments, écrit ses termes relation après relation en poussant `offsets`,
crée un nœud multiplicateur par relation, puis appelle `Relations::new`, qui
range les colonnes (une zone POI1 par composante, partagée entre composantes
qui citent les mêmes nœuds) et scelle ses zones. Le reste en découle :

- `Relations::blocks` écrit les blocs `C` et `Cᵀ`, une paire par composante,
  chacun rempli d'un coup par `SubMatrix::from_coo` : la ligne est le rang de
  la relation, la colonne celui du nœud dans sa zone. Les deux blocs d'une
  paire reçoivent une même identité (`Symmetry::Half`), et le bloc `C` porte le
  sens (`SubMatrix::set_row_sense`) ;
- `Relations::internal_forces` applique les relations à la solution : `Cᵀλ`
  sur la zone de colonnes de chaque composante, `C·u` sur les nœuds
  multiplicateurs — des zones que les relations tiennent déjà, plutôt
  qu'une zone neuve à chaque résidu ; `constraint_rhs` écrit les valeurs
  imposées sur ces mêmes nœuds multiplicateurs ;
- la **résolution**, elle, ne lit que la matrice : la ligne `imposed` est la
  relation, ses coefficients sont la ligne, son sens est celui du bloc ;
  multiplicateurs, ensemble actif ou élimination s'en servent tous trois.

`Relations::mean_value` (`src/models/mean_value.rs`) en est le plus court
exemple : une relation, \\(N\\) termes de coefficient \\(1/N\\), un nœud
multiplicateur à la position moyenne des nœuds. La fonction se raccorde
ensuite comme les autres : `SubModel::<nom>`, l'opérateur de `ops::model`, son
pendant Python et sa page du book ; aucune variante de `SubModel`, aucune
méthode de trait.

### Le comportement : le montage incrémental A → B

`integrate_point` intègre le pas **A → B** en un point de Gauss, entre deux
états, dans cet ordre :

- `start` — l'**état convergé au début du pas** A : le flux/contrainte σ(A), les
  variables internes en A, et pour les lois incrémentales la cinématique
  ε(A). Il existe toujours : au premier pas, c'est l'état de repos que fabrique
  `initial_state` (zéro partout, sauf ce que la loi fait partir d'une constante
  du matériau) ;
- `end` — l'état de **fin de pas**, où la loi lit sa cinématique ε(B),
  produite par l'opérateur que désigne `strain_operator` : `deformation`,
  `gradient`, `interp_to_gauss`, `beam_deformation` ou `shell_deformation` ;
- `material` — les données matériau du point, vides pour une physique qui n'en
  déclare pas ;
- `dt` — l'incrément de temps, `0.0` pour une loi indépendante du temps ; une
  loi qui en a besoin le reçoit toujours, l'intégration refusant de démarrer
  sinon.

Le noyau écrit dans `out` les composantes déclarées par
`behavior_output_components()` : l'état matériau en B — σ(B), les variables
internes en B, et l'éventuelle ε(B) recopiée. La sortie devient le `start` du
pas suivant. La tangente cohérente n'y est pas : `tangent_point` l'évalue au
point, à la demande de `matrix.tangent`.

### Une composante matériau facultative

Un coefficient annexe, consommé par un opérateur tiers et non par l'assemblage
(typiquement `alpha`, la dilatation thermique lue par
`ops::element_field::thermal_strain`), se déclare dans
`optional_material_components()` : il traverse le canal matériau s'il est fourni,
mais n'est jamais exigé à l'assemblage — seules les composantes **requises**
discriminent la zone matériau. Ce n'est donc jamais un argument scalaire d'un
opérateur.

## Le dispatch — `src/containers/model.rs`

```text
#[derive(Serialize, Deserialize)]
pub enum SubModel {
    ScalarDiffusion(ScalarDiffusion),
    BoundaryTransfer(boundary_transfer::BoundaryTransfer),
    Relations(Relations),
    Contact(contact::Contact),
    Truss(truss::Truss),
    Continuum(Continuum),
    Beam(Beam),
    // Les nouvelles variantes vont en fin de liste : bincode écrit l'indice.
    InterfaceTransfer(interface_transfer::InterfaceTransfer),
    Radiation(radiation::Radiation),
    Shell(shell::Shell),
    Flux(flux::Flux),
    AcousticFluid(acoustic_fluid::AcousticFluid),
    FluidStructure(fluid_structure::FluidStructure),
    BeamFlux(flux::BeamFlux),
}

impl SubModel {
    pub fn as_kind(&self) -> &dyn SubModelKind {
        match self {
            SubModel::ScalarDiffusion(p) => p,
            SubModel::BoundaryTransfer(p) => p,
            // une ligne par variante, dans le même ordre
            SubModel::BeamFlux(p) => p,
        }
    }
}
```

`Debug`, `Display`, `Dump`, les règles de `SubModel` et l'assembleur
appellent tous `self.as_kind().<méthode>()` — ils sont écrits une fois pour
toutes. `Dump` et `Display` écrivent l'en-tête et les lignes communes autour
de `detail()`, ce que la physique ajoute entre parenthèses.

## Ce qui est générique (rien à toucher)

- `src/ops/matrix.rs` : `stiffness()` / `mass()` / `geometric()` / `tangent()`
  délèguent tous à `assemble_kind()`, qui boucle sur `contributions(kind)` et
  sélectionne le matériau sur `fespace()`. Aucun `match` par variante.
- `src/ops/element_field/behavior.rs` et `material_field.rs`, avec leur wrapper
  `src/py/ops/element_field.rs`.
- `src/ops/node_field/internal_forces.rs` et `external_forces.rs` : les
  opérateurs lisent ce que chaque sous-modèle déclare par
  `internal_force_contribution()` et `load()`. Aucun `match` par physique.
- `src/py/ops/matrix.rs` : les assembleurs délèguent à `model.inner`.

## Pour finir

Régénérer le stub `python/pyrucast/_pyrucast/__init__.pyi` (`cargo run --bin
stub_gen --features stub-gen`, venv activé), puis **compiler et tester avant de
commiter** — `script/check_all.sh` pour la passe complète, ou le seul bloc
concerné (`check_rust.sh`, `check_doc.sh`…).

---

## Pourquoi ça passe l'échelle

Avec des dizaines de physiques, deux propriétés comptent : le **coût
d'ajout** et la **persistance**.

### Coût d'ajout : constant

Le comportement d'une physique est **co-localisé** dans son fichier (struct
+ `impl SubModelKind` + les `impl` de capacité qui la concernent). Ajouter une
physique ne touche, en plus de ce fichier, que les lignes de raccordement de
[Les étapes](#les-étapes) — trois dans `model.rs`, une dans chacun de
`models/mod.rs`, `ops/model/mod.rs`, `lib.rs` et `python/pyrucast/model.py` —,
quel que soit le nombre de physiques présentes. Aucune des méthodes génériques
n'est modifiée. Un enum où chaque méthode ferait son propre `match` forcerait,
lui, à éditer chacune de ces méthodes à chaque physique ajoutée.

Sur l'autre axe, un **genre de matrice** est une variante de `MatrixKind`, avec
son point d'entrée dans `ops::matrix`, sa méthode de noyau dans `SubModelKind`
(une erreur par défaut) et sa branche dans la dispersion, qui choisit ce noyau
une fois par bloc. Puis, par physique concernée, sa place dans `matrices()` et
son noyau. Le cache de motif ne fait pas de cas par genre.

### Pourquoi garder l'enum (et pas `Box<dyn SubModelKind>`)

La persistance utilise **`bincode`** sur des `Serialize/Deserialize`
*dérivés* (`src/archive/portable.rs`), un format **non auto-descriptif**. Or :

- un `enum SubModel` se sérialise nativement (indice de variante + contenu),
  zéro code manuel ;
- un `Box<dyn SubModelKind>` imposerait `typetag`, qui **ne supporte pas** les
  formats non auto-descriptifs comme `bincode` : la persistance serait perdue.

L'enum donne aussi l'**exhaustivité** : le compilateur refuse d'oublier un
cas dans `as_kind()`. On obtient donc le meilleur des deux mondes —
sérialisation triviale et exhaustivité de l'enum, comportement co-localisé
et coût d'ajout constant du trait.

### Bilan

- Format de persistance : enum + `bincode`, nouvelle variante en fin de liste.
- Coût d'ajout : **un fichier** et des lignes de raccordement en nombre fixe.
- Comportement : **co-localisé** par physique.
- Le seul `match` sur toutes les variantes de la couche modèle est
  `as_kind()` ; `update_contact` ne distingue que `SubModel::Contact` du
  reste.

## To-do : ajouter une physique

Pour une physique de forme courante, sur un espace EF. `<nom>` est le nom de
l'opérateur (`flux`), `<Nom>` celui de la struct et de la variante (`Flux`).

**Code**

- [ ] Créer le fichier de la physique et y définir la struct `<Nom>` et son
  constructeur `new(...)` (`src/models/<nom>.rs`).
- [ ] Implémenter `SubModelKind` pour `<Nom>` : ses variables, sa nature, son
  espace (`fespace`), la même physique sur un autre espace (`laid_on`), ses
  matrices et le noyau de chacune (`matrices`, `element_stiffness`,
  `element_mass`…) (`src/models/<nom>.rs`).
- [ ] Si elle a une loi au point, implémenter `BehaviorSubModel` et la rendre
  par `as_behavior()` (`src/models/<nom>.rs`).
- [ ] Écrire ses tests (`src/models/<nom>.rs`).
- [ ] Déclarer son opérateur avec `physics_operator!` (`via SubModel::<nom>`),
  avec sa doc Rust et sa docstring Python (`src/models/<nom>.rs`).
- [ ] Ajouter la variante `<Nom>` en fin de `enum SubModel` et importer le
  module `<nom>` (`src/containers/model.rs`).
- [ ] Brancher la variante dans `SubModel::as_kind()`
  (`src/containers/model.rs`).
- [ ] Écrire le constructeur `SubModel::<nom>(…)`, qui appelle `<Nom>::new`,
  avec sa doc et son doctest (`src/containers/model.rs`).
- [ ] Déclarer le module : `pub mod <nom>;` (`src/models/mod.rs`).
- [ ] Exposer l'opérateur Rust : `pub use crate::models::<nom>::<nom>;`
  (`src/ops/model/mod.rs`).
- [ ] Enregistrer la fonction Python : `add_function` dans le `#[pymodule]`
  (`src/lib.rs`).
- [ ] Ré-exporter la fonction Python : import et entrée dans `__all__`
  (`python/pyrucast/model.py`).
- [ ] Régénérer le stub : `cargo run --bin stub_gen --features stub-gen`, venv
  activé (`python/pyrucast/_pyrucast/__init__.pyi`).

**Documentation**

- [ ] Écrire la page de la physique et l'ajouter au sommaire
  (`book/src/<page>.md`, `book/src/SUMMARY.md`).
- [ ] Classer la physique dans les tables des tags et des types de modèle
  (`book/src/physiques.md`).
- [ ] Indiquer ses éléments dans la table « Ce que chaque physique pose sur
  quels éléments » (`book/src/elements/index.md`).
- [ ] Ranger `model.<nom>` dans un thème du sommaire des opérateurs
  (`book/src/operateurs.md`).
- [ ] Écrire un exemple Python à l'ancre `model-<nom>`
  (`tests/python/test_doc_*.py`).
- [ ] Ajouter sa ligne à la table `ops::model`
  (`book/src/developper/correspondance-rust-python.md`).

**Vérification**

- [ ] Formater (`cargo fmt`, `ruff format .`), puis lancer toutes les
  vérifications (`script/check_all.sh`).
