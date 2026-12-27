# `pyrucast.stepping` and Cast3M's `PASAPAS`

A working note, outside the book. The book page
[Calcul pas à pas](book/src/pas-a-pas.md) describes `pyrucast.stepping` on its
own terms; this note relates it to Cast3M: which procedure each function
ports, how the page's sections map to the numbered algorithms of the
`PASAPAS` analysis, the comparisons section by section, and the deliberate
deviations.

Status as of **28 November 2026**.

## What is ported

`pyrucast.stepping` reproduces Cast3M's `PASAPAS` procedure and those it
calls, one Python function per procedure. The data dictionary given to
`step_by_step` plays the part of the `PASAPAS` table, and its `hooks` entry
(`stepping.HOOKS`) the user procedures.

| Cast3M | pyrucast |
|---|---|
| `PASAPAS` | `stepping.step_by_step` |
| `PAS_DEFA` | `stepping.resolve_options` |
| `PAS_MODL` | `stepping.describe_problem` |
| `PAS_INIT` | `stepping.initial_state` |
| `PAS_ETAT`, `PAS_MATE` | `stepping.materials_at` |
| `PAS_RESU` | `stepping.store_step` |
| `PAS_AJUSTE` | `stepping.adjust_time_step` |
| `TRANSNON`, `TRANSLIN`, `DUPONT2` | `stepping.heat_step`, `stepping.heat.heat_step_linear`, `stepping.heat.heat_step_dupont` |
| `UNPAS` | `stepping.mechanical_step` |
| initial operator, `F_ref`, `F_NL` | `stepping.mechanics.iteration_operator`, `reference_forces`, `nonlinear_predictor` |
| iterations, `COMP`, criteria | `stepping.mechanics.equilibrium_iterations`, `integrate_increment`, `convergence_status` |
| `ACT3` | `stepping.anderson.anderson_correction` |
| `AUTOPILO`, `PILOINDI` | `stepping.control.automatic_control` (or the `automatic_measure` hook), `indirect_control` |
| `REEV_MEC`, `REEV_THE`, `PERSO1`, `CHARMECA`, `CHARTHER`, `PARATHER` | hooks `after_mechanics`, `after_heat`, `after_step`, `extra_mechanical_load`, `extra_heat_load`, `heat_material_update` |
| the entries of `WTABLE` a user procedure replaces (`MODELE`, `CARACTERISTIQUES`, `BLOCAGES_*`, `CHARGEMENT`) | the entries of `data` returned by `after_step`, `after_heat`, `after_mechanics` |
| calling `PASAPAS` again on the same table with a longer `TEMPS_CALCULES` | `initial` = the last record, `times` = the whole list |
| `GRANDS_DEPLACEMENTS`, `LAGRANGIEN` | the laws' measure (`strain_measure`); always the total Lagrangian |
| `K_SIGMA` | `geometric_stiffness` |
| `FORM` (GEOM2) | `stepping.configuration.Configurations` |
| `RFCO` | `model.update_contact`, called by `stepping.mechanics.mechanics_at` at each rebuild of the operator |

## The algorithm numbering

The sections of *L'algorithme* on the book page follow the numbering of the
`PASAPAS` analysis:

| Algo | section of the book page | pyrucast |
|---|---|---|
| 1 | *La boucle en temps* | `step_by_step` |
| 2 | *La thermique* | `heat_step`, `heat.heat_step_linear`, `heat.heat_step_dupont` |
| 3 | *Le pas mécanique* | `mechanical_step` |
| 4 | *Les itérations d'équilibre* | `mechanics.equilibrium_iterations` |
| 5 | *Les lois* | `mechanics.integrate_increment` |
| 6 | *Les critères* | `mechanics.convergence_status` |

## Comparisons, section by section

- **The thermal step (Algo 2).** The iterated θ scheme (`heat_scheme`
  `nonlinear`) is `TRANSNON`.
- **The equilibrium iterations (Algo 4).** The Anderson correction is `ACT3`:
  it backs off to two directions, one, none, as `ACT3` does.
- **The laws (Algo 5).** Every law computes its stress from its elastic strain
  with the end-of-step material, so a temperature-dependent modulus needs no
  correction, where Cast3M adds `(D⁻¹ₙ₊₁ − D⁻¹ₙ)σₙ` to the increment.
- **Automatic control** is `AUTOPILO`. The `automatic_measure` hook replaces
  the increment size as a redefinition of `AUTOPILO` does. The strain, always
  positive, cannot cross a limit point; neither can Cast3M, whose `snap.dgibi`
  file redefines `AUTOPILO` the same way.
- **Indirect control** is `PILOINDI`.
- **The large-displacement operator** is Cast3M's, `K_e(GEOM2) + K_σ`. It is
  rebuilt from the second iteration on, as `UNPAS` rebuilds it at `i = 2`.
- **Contact in large displacements.** `update_contact` is Cast3M's `RFCO`. At
  convergence, once the contact is updated at the last iterate, Cast3M
  compares the variation of the reactions, `max|ΔR|²/max|R|²`, to the
  precision; pyrucast applies the test that already decides convergence.
- **An inverted element.** `UNPAS` does not test the sign of the Jacobian;
  only some element routines report it. pyrucast measures `J = det F` after
  each solve in large displacements and fails the step when `J ≤ 0`.

## Deliberate deviations

- **Secant laws, without a modulus correction** (see *The laws* above).
- **Three-level Dupont from one step to the next**: `T_{n−1}` is the true
  previous temperature; `DUPONT2` degenerates into θ = ¾ between two steps.
- **Radiation**: the operator is the tangent `4σεT³` at `T_n` rather than the
  secant `σε(T² + T∞²)(T + T∞)` evaluated at the nodes; the residual is the
  flux `σε(T⁴ − T∞⁴)` computed at the Gauss points, and the `linear` scheme
  linearises the radiation instead of ignoring it. Both methods, and what
  separates them, are described on the book page
  [Rayonnement](book/src/rayonnement.md#dans-un-calcul).
- **A failed adaptive step is not kept**: it is replayed, reduced, from the
  last converged state.
- **The initial temperature** is `t_ref` when it is not given.
- **A problem changed by a hook under `coherence`** is always solved once more.
  `PASAPAS` tests the temperature only, and puts the loading of the start of the
  step back at each pass: what `REEV_MEC` writes in `CHARGEMENT` serves the next
  step, not the next pass (`formation_pasapas_4_solution_bis.dgibi`).
- **The tangent** (`tangent`) is the law's consistent tangent, where `KTAN`
  gives the continuum tangent.
- **The augmented stiffness** is a given matrix (`augmented_stiffness`);
  automatic augmentation is not offered.
- **Large displacements in total Lagrangian**, for every law: neither a
  mid-step Δε (GEOMM) nor a transport of the stresses, the state staying on
  the reference. The small-perturbation (HPP) predictor is not carried over.
- **No `F_NL` predictor in large displacements**: a finite rotation is not in
  the kernel of the operator, so `K Δx` reads forces where nothing deforms,
  and the operator changes from one step to the next.
- **The round-off floor of `F_ref` and `M_ref`** (`mechanics.roundoff_forces`):
  the residual is accepted when it is below `precision · F_ref`, or below a
  floor of `100 · eps · max|K| · max|u|`, under which it is only round-off. A
  step that moves the body without straining it leaves a round-off residual:
  pyrucast converges at the first iteration, where Cast3M converges only at
  the next substep, by forced convergence.
- **The axes of an oriented conduction in large displacements** turn with the
  rotation `R` of `F = R U`. Cast3M stores them in the local frame of each
  element, recomputed on the current geometry: the two agree under a rigid
  rotation, not under a shear. The capacity is computed on the reference,
  `ρ₀ cp dV₀`, where it is exact.
