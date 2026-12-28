"""Operators producing a model — mirror of ``ops::model`` (Rust).

The **physics declarations**: conduction, diffusion, radiation,
transfers, elasticity, plasticity, damage, structural elements
(bar, beam, shell) and constraints (Dirichlet, MPC, embedding, mean value,
contact).

Every operator consumes the **parent support** — a ``FiniteElementSpace``, or
the meshes a constraint relates — and returns a ``Model`` covering it in full:
one sub-model per subspace. A one-zone support gives the unit case, an N-zone
support gives N zones. Heterogeneous physics are composed with ``|``:


    m = model.heat_conduction(fes) | model.dirichlet(...)

None of the declarations is exposed as a method: their first argument is the
support the model covers, not a subject being transformed. The two operators
that transform a model are also methods: ``restrict`` (cut down to the cells of
a mesh, ``Model.restrict``) and ``update_contact`` (its contacts paired again
on a displaced configuration, ``Model.update_contact``).
"""

from ._pyrucast import (
    acoustic_fluid,
    bernoulli,
    boundary_transfer,
    contact,
    creep_blackburn,
    creep_lemaitre,
    creep_norton,
    damage_sic_sic,
    damage_tc,
    dirichlet,
    drucker_prager,
    elasticity,
    embedded,
    fick,
    fluid_structure,
    flux,
    gurson,
    heat_conduction,
    interface_transfer,
    mazars,
    mean_value,
    mfront,
    mpc,
    ottosen,
    plasticity_isotropic,
    plasticity_perfect,
    radiation,
    shell,
    timoshenko,
    truss,
    update_contact,
    viscoplasticity_chaboche,
    viscoplasticity_lemaitre_chaboche,
)
from ._pyrucast import (
    restrict_model as restrict,
)

__all__ = [
    "acoustic_fluid",
    "bernoulli",
    "boundary_transfer",
    "contact",
    "creep_blackburn",
    "creep_lemaitre",
    "creep_norton",
    "damage_sic_sic",
    "damage_tc",
    "dirichlet",
    "drucker_prager",
    "elasticity",
    "embedded",
    "fick",
    "fluid_structure",
    "flux",
    "gurson",
    "heat_conduction",
    "interface_transfer",
    "mazars",
    "mean_value",
    "mfront",
    "mpc",
    "ottosen",
    "plasticity_isotropic",
    "plasticity_perfect",
    "radiation",
    "restrict",
    "shell",
    "timoshenko",
    "truss",
    "update_contact",
    "viscoplasticity_chaboche",
    "viscoplasticity_lemaitre_chaboche",
]
