# The choices of `pyrucast.stepping`

A working note, outside the book. The book page
[Calcul pas à pas](book/src/pas-a-pas.md) describes how `pyrucast.stepping`
works; this note says where each part is and lists the choices behind it.

## Where each part is

| section of the book page | `pyrucast.stepping` |
|---|---|
| *La boucle en temps* | `step_by_step` |
| *La thermique* | `heat_step`, `heat.heat_step_linear`, `heat.heat_step_dupont` |
| *Le pas mécanique* | `mechanical_step` |
| *Les itérations d'équilibre* | `mechanics.equilibrium_iterations` |
| *Les lois* | `mechanics.integrate_increment` |
| *Les critères* | `mechanics.convergence_status` |

## Every computation

- **The initial temperature** is `t_ref` when it is not given.
- **Three-level Dupont from one step to the next**: `T_{n−1}` is the true
  previous temperature.
- **Radiation**: the operator is the tangent `4σεT³` at `T_n`, the residual is
  the flux `σε(T⁴ − T∞⁴)` computed at the Gauss points, and the `linear` scheme
  linearises the radiation. See the book page
  [Rayonnement](book/src/rayonnement.md#dans-un-calcul).
- **The laws** compute their stress from their elastic strain with the
  end-of-step material, so a temperature-dependent modulus needs no correction.
- **The tangent** (`tangent`) is the law's consistent tangent.
- **The augmented stiffness** is a given matrix (`augmented_stiffness`);
  automatic augmentation is not offered.
- **The Anderson correction** backs off to two directions, one, none.
- **The round-off floor of `F_ref` and `M_ref`** (`mechanics.roundoff_forces`):
  the residual is accepted when it is below `precision · F_ref`, or below a
  floor of `100 · eps · max|K| · max|u|`, under which it is only round-off. A
  step that moves the body without straining it leaves a round-off residual,
  and converges at the first iteration.
- **A failed adaptive step is not kept**: it is replayed, halved, from the last
  converged state.
- **Automatic control** measures the strain, always positive: it cannot cross a
  limit point. The `automatic_measure` hook replaces this measure by one that
  can.

## Large displacements

- **Total Lagrangian**, for every law: the state stays on the reference, with
  neither a mid-step Δε nor a transport of the stresses.
- **The operator** is `stiffness + geometric(σ)` on the current configuration,
  rebuilt from the second iteration on.
- **No `F_NL` predictor**: a finite rotation is not in the kernel of the
  operator, so `K Δx` reads forces where nothing deforms, and the operator
  changes from one step to the next.
- **Contact**: at convergence, the contact is updated at the last iterate, and
  the test that already decides convergence is applied again with it.
- **An inverted element**: `J = det F` is measured after each solve, and the
  step fails when `J ≤ 0`.
- **The axes of an oriented conduction** turn with the rotation `R` of
  `F = R U`. The capacity is computed on the reference, `ρ₀ cp dV₀`, where it is
  exact.
