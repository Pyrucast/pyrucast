//! Laws compiled by **MFront** — a family of the continuum whose law is not
//! written here but read in a shared library.
//!
//! `mfront --obuild --interface=generic Norton.mfront` compiles a law into a
//! library; [`rustfront`] opens it, reads what the law declares and integrates
//! it at one point. [`MFrontLaw`] turns these declarations into the answers the
//! [continuum](crate::models::continuum) asks of every law: `B`, the mass, the
//! internal forces and the geometric stiffness are the continuum's, as for an
//! elasticity.
//!
//! ## Names
//!
//! The material and the internal variables keep the names the MFront file
//! gives them (`YoungModulus`, `EquivalentPlasticStrain`), a tensor being
//! written component by component (`ElasticStrain_xx`, …, `ElasticStrain_xy`).
//! The strain and the stress keep the names every continuum law reads and
//! writes (`eps_*` and `sigma_*`, `E_*` and `S_*`, `H_*` and `T_*`): the other
//! operators find them. A component holds what its name says: MFront stores the
//! shears of a symmetric tensor times `√2`, a field of pyrucast never does.
//!
//! ## Small strains and finite strains
//!
//! A small-strain law reads the linear strain, or the Green–Lagrange or Hencky
//! one, and writes the dual stress. A finite-strain law reads the deformation
//! gradient `F` and writes the nominal stress `P`, which the internal forces
//! read on the reference configuration. Its consistent tangent is the modulus
//! `dS/dE` carried to the deformed configuration,
//! `c_ijkl = F_iI F_jJ F_kK F_lL C_IJKL / J`: assembled there with the geometric
//! stiffness of the Cauchy stress, it is the exact derivative of the internal
//! forces.
//!
//! ## Material axes
//!
//! An orthotropic law, which its library declares, reads the material axes that
//! close its material (`V1X`, …). The strain and the stress of the start are
//! rotated to these axes before the call, the stress and the tangent back after
//! it; the internal variables stay in the material axes.
//!
//! ## The two states
//!
//! MFront reads a whole state at each end of the step:
//!
//! | MFront reads | start | end |
//! |---|---|---|
//! | strain | `start` | `end` |
//! | stress, internal variables, energies | `start` | written by the law |
//! | material properties | — | `materials` |
//! | external variables (`Temperature`) | `start` | `materials` |
//!
//! `materials` is that of the end of the step. The law copies the strain and
//! the external variables into the state it returns: the `start` of the next
//! step holds them.

use crate::containers::element_field::SubElementField;
use crate::containers::field::SubField;
use crate::containers::model::SubModel;
use crate::error::{PyrucastError, Result};
use crate::models::continuum::elastic::{OPTIONAL_COMPONENTS, RHO_SLOT};
use crate::models::continuum::{Continuum, LawKind};
use crate::models::symmetry::{self, MaterialSymmetry};
use crate::models::tensor::{self, Kinematics};
use crate::models::ZoneLayout;
use crate::ops::element_field::StrainMeasure;
use nalgebra::Matrix3;
use rustfront::voigt::{self, Shear};
use rustfront::{
    Behaviour, BehaviourData, BehaviourType, FinalState, FiniteStrainTangentOperator, Frame,
    Hypothesis, InitialState, IntegrationOptions, IntegrationType, Rotated, Rotation, Settings,
    StressMeasure, Symmetry, Variable, VariableType,
};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::f64::consts::SQRT_2;
use std::path::Path;
use std::sync::Arc;

/// The density, which the mass matrix reads in the material of every
/// continuum law.
const RHO: &str = OPTIONAL_COMPONENTS[RHO_SLOT];

/// The law of an MFront library, opened under one kinematics. The library stays
/// loaded as long as a law reads it; a clone shares it.
///
/// Two laws are equal when they read the same behaviour of the same library
/// with the same settings.
///
/// ```
/// # use pyrucast::models::mfront::MFrontLaw;
/// # use pyrucast::models::tensor::Kinematics;
/// // Opening a library that does not exist is an error naming it.
/// let missing = MFrontLaw::load("libNowhere.so", "Norton", Kinematics::Full3D, false);
/// assert!(missing.unwrap_err().to_string().contains("libNowhere.so"));
/// ```
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "Saved", into = "Saved")]
pub struct MFrontLaw {
    /// The library, as an absolute path when it names a file.
    library: String,
    /// The kinematics, which gave the hypothesis of MFront.
    kinematics: Kinematics,
    behaviour: Arc<Behaviour>,
    /// Whether the consistent tangent is replaced by its symmetric part.
    symmetrize_tangent: bool,
    /// Where each component of the state goes in the arrays of MFront, in the
    /// order of the state the law writes: the stresses, then its
    /// [`state_names`](LawKind::state_names).
    state: Vec<Slot>,
    /// The same for the material: the properties, then the external variables.
    material: Vec<Slot>,
    /// Where each array of a point starts in its buffer.
    at: Offsets,
}

/// What an archive keeps of an [`MFrontLaw`]: the arguments of
/// [`load`](MFrontLaw::load), run again when the archive is read.
#[derive(Serialize, Deserialize)]
struct Saved {
    library: String,
    behaviour: String,
    kinematics: Kinematics,
    symmetrize_tangent: bool,
}

impl From<MFrontLaw> for Saved {
    fn from(law: MFrontLaw) -> Self {
        Self {
            behaviour: law.name().to_string(),
            library: law.library,
            kinematics: law.kinematics,
            symmetrize_tangent: law.symmetrize_tangent,
        }
    }
}

impl TryFrom<Saved> for MFrontLaw {
    type Error = PyrucastError;

    fn try_from(s: Saved) -> Result<Self> {
        Self::load(&s.library, &s.behaviour, s.kinematics, s.symmetrize_tangent)
    }
}

impl PartialEq for MFrontLaw {
    fn eq(&self, other: &Self) -> bool {
        self.library == other.library
            && self.name() == other.name()
            && self.kinematics == other.kinematics
            && self.symmetrize_tangent == other.symmetrize_tangent
    }
}

impl Eq for MFrontLaw {}

/// Where one component of a field sits in the arrays of MFront, and the factor
/// MFront stores it with: `√2` for a shear of a symmetric tensor, 1 otherwise.
#[derive(Clone, Copy, Debug)]
struct Slot {
    at: usize,
    factor: f64,
}

/// Where each array of a state starts in the buffer that holds them one after
/// the other: the stress, the strain, the internal variables, the external
/// variables, the two energies, then the material properties; and the size of
/// the tangent operator.
#[derive(Clone, Copy, Debug)]
struct Offsets {
    strain: usize,
    internal: usize,
    external: usize,
    energies: usize,
    properties: usize,
    end: usize,
    tangent: usize,
}

thread_local! {
    /// The arrays of one Gauss point, kept from one point to the next: a law
    /// allocates them at the first point of each thread.
    static POINT: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// The component suffixes of `variable` in the order of MFront, with the factor
/// it stores each one with. On a body of revolution `x`, `y`, `z` are `r`, `z`,
/// `θ`, for MFront as for pyrucast.
fn suffixes(variable: &Variable, space_dim: usize) -> &'static [(&'static str, f64)] {
    match (variable.variable_type, space_dim) {
        (VariableType::Scalar, _) => &[("", 1.0)],
        (VariableType::Vector, 2) => &[("_x", 1.0), ("_y", 1.0)],
        (VariableType::Vector, _) => &[("_x", 1.0), ("_y", 1.0), ("_z", 1.0)],
        (VariableType::Stensor, 2) => &[("_xx", 1.0), ("_yy", 1.0), ("_zz", 1.0), ("_xy", SQRT_2)],
        (VariableType::Stensor, _) => &[
            ("_xx", 1.0),
            ("_yy", 1.0),
            ("_zz", 1.0),
            ("_xy", SQRT_2),
            ("_xz", SQRT_2),
            ("_yz", SQRT_2),
        ],
        (VariableType::Tensor, 2) => &[
            ("_xx", 1.0),
            ("_yy", 1.0),
            ("_zz", 1.0),
            ("_xy", 1.0),
            ("_yx", 1.0),
        ],
        (VariableType::Tensor, _) => &[
            ("_xx", 1.0),
            ("_yy", 1.0),
            ("_zz", 1.0),
            ("_xy", 1.0),
            ("_yx", 1.0),
            ("_xz", 1.0),
            ("_zx", 1.0),
            ("_yz", 1.0),
            ("_zy", 1.0),
        ],
    }
}

/// The component names of `variables`, in the order of MFront.
fn names(variables: &[Variable], space_dim: usize) -> impl Iterator<Item = String> + '_ {
    variables.iter().flat_map(move |v| {
        suffixes(v, space_dim)
            .iter()
            .map(|(suffix, _)| format!("{}{suffix}", v.name))
    })
}

/// The slots of `variables`, whose array starts at `offset`.
fn slots(
    variables: &[Variable],
    offset: usize,
    space_dim: usize,
) -> impl Iterator<Item = Slot> + '_ {
    variables
        .iter()
        .flat_map(move |v| suffixes(v, space_dim))
        .enumerate()
        .map(move |(i, &(_, factor))| Slot {
            at: offset + i,
            factor,
        })
}

/// The slots of a symmetric tensor whose array starts at `offset`, in the Voigt
/// order of pyrucast: the shears are `xy` in 2-D, `yz, xz, xy` in 3-D, where
/// MFront stores `xy, xz, yz`.
fn voigt_slots(offset: usize, space_dim: usize) -> impl Iterator<Item = Slot> {
    let order: &[usize] = if space_dim == 2 {
        &[0, 1, 2, 3]
    } else {
        &[0, 1, 2, 5, 4, 3]
    };
    order.iter().map(move |&i| Slot {
        at: offset + i,
        factor: if i < 3 { 1.0 } else { SQRT_2 },
    })
}

/// The entries of an unsymmetric tensor in the order its components are read:
/// row by row, then the out-of-plane `zz` in 2-D.
fn full_entries(space_dim: usize) -> &'static [(usize, usize)] {
    if space_dim == 2 {
        &[(0, 0), (0, 1), (1, 0), (1, 1), (2, 2)]
    } else {
        &[
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 0),
            (1, 1),
            (1, 2),
            (2, 0),
            (2, 1),
            (2, 2),
        ]
    }
}

/// Where MFront stores the entry `(i, j)` of an unsymmetric tensor: the
/// diagonal, then `xy, yx`, `xz, zx`, `yz, zy`.
const STORED: [[usize; 3]; 3] = [[0, 3, 5], [4, 1, 7], [6, 8, 2]];

/// The slots of an unsymmetric tensor whose array starts at `offset`, in the
/// order of [`full_entries`].
fn full_slots(offset: usize, space_dim: usize) -> impl Iterator<Item = Slot> {
    full_entries(space_dim).iter().map(move |&(i, j)| Slot {
        at: offset + STORED[i][j],
        factor: 1.0,
    })
}

/// The material axes of one point, in the two forms they are read in: by
/// columns, to rotate `F` here, and as the rotation MFront takes, checked once.
struct Axes {
    columns: Matrix3<f64>,
    rotation: Rotation,
}

/// Read the components `idx` of `row` into the arrays of MFront.
#[inline]
fn gather(slots: &[Slot], idx: &[u32], row: &[f64], arrays: &mut [f64]) {
    for (slot, &i) in slots.iter().zip(idx) {
        arrays[slot.at] = row[i as usize] * slot.factor;
    }
}

fn failure(error: &rustfront::Error) -> PyrucastError {
    PyrucastError::Message(format!("MFront: {error}"))
}

impl MFrontLaw {
    /// Open the law `behaviour` of `library` under `kinematics`.
    ///
    /// `library` is a path, or a name the system searches for (`LD_LIBRARY_PATH`
    /// on Linux). Opening it **runs its code**: it must come from
    /// `mfront --interface=generic`, and stay unchanged while a law reads it.
    ///
    /// With `symmetrize_tangent`, the consistent tangent is its symmetric part,
    /// and declared so; otherwise it is kept as MFront gives it.
    ///
    /// # Errors
    ///
    /// When the library or the law cannot be opened, when the law was not
    /// compiled for the hypothesis of `kinematics`, and for a law pyrucast does
    /// not integrate: a cohesive zone, a generalised behaviour, a point-wise
    /// model, a finite-strain law in plane stress, a material named `rho`.
    ///
    /// ```
    /// # use pyrucast::models::mfront::MFrontLaw;
    /// # use pyrucast::models::tensor::Kinematics;
    /// assert!(MFrontLaw::load("libNowhere.so", "Norton", Kinematics::PlaneStrain, false).is_err());
    /// ```
    pub fn load(
        library: &str,
        behaviour: &str,
        kinematics: Kinematics,
        symmetrize_tangent: bool,
    ) -> Result<Self> {
        let hypothesis = match kinematics {
            Kinematics::PlaneStress => Hypothesis::PlaneStress,
            Kinematics::PlaneStrain => Hypothesis::PlaneStrain,
            Kinematics::Axisymmetric => Hypothesis::Axisymmetrical,
            Kinematics::Full3D => Hypothesis::Tridimensional,
        };
        // The loader searches a bare name in its own directories, never in the
        // current one: a file is given by its whole path.
        let library = match Path::new(library).canonicalize() {
            Ok(path) => path.to_string_lossy().into_owned(),
            Err(_) => library.to_string(),
        };
        let open = |settings: &Settings| {
            // SAFETY: the library is one MFront generated, which the
            // documentation asks of the caller. Neither parameters nor policy
            // are set: none of its static variables is written, and an
            // integration may run meanwhile.
            unsafe { Behaviour::load(&library, behaviour, hypothesis, settings) }
                .map_err(|e| failure(&e))
        };
        let mut opened = open(&Settings::default())?;
        if opened.description().behaviour_type == BehaviourType::FiniteStrain {
            // These two settings exist for such a law only.
            opened = open(&Settings {
                stress_measure: StressMeasure::FirstPiolaKirchhoff,
                finite_strain_tangent_operator:
                    FiniteStrainTangentOperator::SecondPiolaKirchhoffByGreenLagrange,
                ..Settings::default()
            })?;
        }

        let d = opened.description();
        let refuse = |why: &str| {
            Err(PyrucastError::Message(format!(
                "MFront: `{}` is {why}",
                d.name
            )))
        };
        match d.behaviour_type {
            BehaviourType::FiniteStrain if kinematics == Kinematics::PlaneStress => {
                return refuse(
                    "a finite strain behaviour, whose out-of-plane stretch plane stress keeps \
                     inside the law — use plane_strain, or a small strain law",
                )
            }
            BehaviourType::SmallStrain | BehaviourType::FiniteStrain => {}
            BehaviourType::CohesiveZoneModel => {
                return refuse("a cohesive zone model, not the law of a continuum")
            }
            BehaviourType::General => {
                return refuse(
                    "a generalised behaviour or a point-wise model, not the law of a continuum",
                )
            }
        }
        let space_dim = hypothesis.space_dimension();
        let mut inputs = d
            .material_properties
            .list
            .iter()
            .chain(&d.external_state_variables.list);
        if inputs.any(|v| v.name == RHO) {
            return Err(PyrucastError::Message(format!(
                "MFront: `{}` reads a material named `rho`, which is the density of the mass \
                 matrix — give it another name with `setEntryName` in the MFront file",
                d.name
            )));
        }

        let strain = d.thermodynamic_forces.size;
        let internal = strain + d.gradients.size;
        let external = internal + d.internal_state_variables.size;
        let energies = external + d.external_state_variables.size;
        let properties = energies + 2;
        let at = Offsets {
            strain,
            internal,
            external,
            energies,
            properties,
            end: properties + d.material_properties.size,
            tangent: d.tangent_operator_size,
        };
        let energies = [d.computes_stored_energy, d.computes_dissipated_energy];
        let mut state: Vec<Slot> = if d.behaviour_type == BehaviourType::FiniteStrain {
            full_slots(0, space_dim)
                .chain(full_slots(at.strain, space_dim))
                .collect()
        } else {
            voigt_slots(0, space_dim)
                .chain(voigt_slots(at.strain, space_dim))
                .collect()
        };
        let rest = slots(&d.internal_state_variables.list, at.internal, space_dim)
            .chain(slots(
                &d.external_state_variables.list,
                at.external,
                space_dim,
            ))
            .chain((0..2).filter(|&i| energies[i]).map(|i| Slot {
                at: at.energies + i,
                factor: 1.0,
            }));
        state.extend(rest);
        let material = slots(&d.material_properties.list, at.properties, space_dim)
            .chain(slots(
                &d.external_state_variables.list,
                at.external,
                space_dim,
            ))
            .collect();
        Ok(Self {
            library,
            kinematics,
            behaviour: Arc::new(opened),
            symmetrize_tangent,
            state,
            material,
            at,
        })
    }

    /// The name of the law in its library.
    ///
    /// ```no_run
    /// # use pyrucast::models::mfront::MFrontLaw;
    /// # use pyrucast::models::tensor::Kinematics;
    /// let law = MFrontLaw::load("src/libBehaviour.so", "Norton", Kinematics::Full3D, false)?;
    /// assert_eq!(law.name(), "Norton");
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn name(&self) -> &str {
        &self.behaviour.description().name
    }

    /// The symmetry of the material, which the library declares.
    ///
    /// ```no_run
    /// # use pyrucast::models::mfront::MFrontLaw;
    /// # use pyrucast::models::symmetry::MaterialSymmetry;
    /// # use pyrucast::models::tensor::Kinematics;
    /// let law = MFrontLaw::load("src/libBehaviour.so", "Norton", Kinematics::Full3D, false)?;
    /// assert_eq!(law.symmetry(), MaterialSymmetry::Isotropic);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn symmetry(&self) -> MaterialSymmetry {
        match self.behaviour.description().symmetry {
            Symmetry::Isotropic => MaterialSymmetry::Isotropic,
            Symmetry::Orthotropic => MaterialSymmetry::Orthotropic,
        }
    }

    /// Whether the law reads the deformation gradient, for finite strains.
    fn finite_strain(&self) -> bool {
        self.behaviour.description().behaviour_type == BehaviourType::FiniteStrain
    }

    /// Run `f` on the arrays of one Gauss point: the state at the start of the
    /// step, the state at its end followed by the material properties, and the
    /// tangent operator.
    fn with_point(
        &self,
        f: impl FnOnce(&mut [f64], &mut [f64], &mut [f64]) -> Result<()>,
    ) -> Result<()> {
        let at = &self.at;
        POINT.with_borrow_mut(|buffer| {
            let size = at.properties + at.end + at.tangent;
            if buffer.len() < size {
                buffer.resize(size, 0.0);
            }
            let (s0, rest) = buffer.split_at_mut(at.properties);
            let (s1, k) = rest.split_at_mut(at.end);
            f(s0, s1, &mut k[..at.tangent])
        })
    }

    /// The material axes of one point of an orthotropic law, which the
    /// components closing the material give; `None` for an isotropic law,
    /// which has none.
    fn axes(&self, idx: &[u32], material: &[f64]) -> Result<Option<Axes>> {
        let d = self.behaviour.description();
        if d.symmetry == Symmetry::Isotropic {
            return Ok(None);
        }
        let columns = symmetry::frame_rotation(
            |k| material[idx[k] as usize],
            self.material.len(),
            d.hypothesis.space_dimension(),
        )?;
        // By rows for MFront, where a nalgebra matrix gives its columns.
        let rotation = Rotation::new(columns.transpose().into()).map_err(|e| failure(&e))?;
        Ok(Some(Axes { columns, rotation }))
    }

    /// Rotate one array of a point, in place, to the frame `to`.
    fn rotate(&self, what: Rotated, axes: &Axes, to: Frame, values: &mut [f64]) -> Result<()> {
        self.behaviour
            .rotate(what, &axes.rotation, to, values)
            .map_err(|e| failure(&e))
    }

    /// Rotate the strain of a point, or its gradient `F`, to the material axes.
    ///
    /// `Rᵀ F R` is computed here: the rotation MFront generates for a law under
    /// `@StrainMeasure` takes `F` for a symmetric strain (TFEL 5.2.0).
    fn strain_to_material(&self, axes: &Axes, strain: &mut [f64]) -> Result<()> {
        if !self.finite_strain() {
            return self.rotate(Rotated::Gradients, axes, Frame::Material, strain);
        }
        let entries = full_entries(self.behaviour.description().hypothesis.space_dimension());
        let mut f = Matrix3::zeros();
        for &(i, j) in entries {
            f[(i, j)] = strain[STORED[i][j]];
        }
        let f = axes.columns.transpose() * f * axes.columns;
        for &(i, j) in entries {
            strain[STORED[i][j]] = f[(i, j)];
        }
        Ok(())
    }

    /// Put the inputs of the step into the arrays of MFront, in the material
    /// axes for an orthotropic law, and return these axes. The internal
    /// variables are those the law wrote: they stay in its axes.
    fn read_step(
        &self,
        lay: &ZoneLayout,
        [start, end, material]: [&[f64]; 3],
        s0: &mut [f64],
        s1: &mut [f64],
    ) -> Result<Option<Axes>> {
        let at = &self.at;
        gather(&self.state, &lay.state, start, s0);
        // The state holds the strain right after the stress.
        let strain = at.strain..at.internal;
        gather(&self.state[strain.clone()], &lay.deformation, end, s1);
        gather(&self.material, &lay.material, material, s1);
        let axes = self.axes(&lay.material, material)?;
        if let Some(axes) = &axes {
            self.strain_to_material(axes, &mut s0[strain.clone()])?;
            self.strain_to_material(axes, &mut s1[strain])?;
            let stress = &mut s0[..at.strain];
            self.rotate(Rotated::ThermodynamicForces, axes, Frame::Material, stress)?;
        }
        Ok(axes)
    }

    /// Integrate from the state `s0` to the state `s1` over `dt`, writing the
    /// operator `wanted` into `k`.
    ///
    /// An integration the law accepts while proposing a shorter step
    /// ([`rustfront::Status::Unreliable`]) is a success: its results are those
    /// of the step asked for, and nothing here cuts a step.
    fn call(
        &self,
        s0: &[f64],
        s1: &mut [f64],
        k: &mut [f64],
        dt: f64,
        wanted: IntegrationType,
    ) -> Result<()> {
        let at = &self.at;
        let (written, properties) = s1.split_at_mut(at.properties);
        let (stress1, rest) = written.split_at_mut(at.strain);
        let (strain1, rest) = rest.split_at_mut(at.internal - at.strain);
        let (internal1, rest) = rest.split_at_mut(at.external - at.internal);
        let (external1, energies1) = rest.split_at_mut(at.energies - at.external);
        let mut data = BehaviourData {
            dt,
            rdt: 1.0,
            k,
            speed_of_sound: 0.0,
            s0: InitialState {
                gradients: &s0[at.strain..at.internal],
                thermodynamic_forces: &s0[..at.strain],
                mass_density: 0.0,
                // MFront reads the properties at the end of the step only.
                material_properties: properties,
                internal_state_variables: &s0[at.internal..at.external],
                stored_energy: s0[at.energies],
                dissipated_energy: s0[at.energies + 1],
                external_state_variables: &s0[at.external..at.energies],
            },
            s1: FinalState {
                gradients: strain1,
                thermodynamic_forces: stress1,
                mass_density: 0.0,
                material_properties: properties,
                internal_state_variables: internal1,
                stored_energy: 0.0,
                dissipated_energy: 0.0,
                external_state_variables: external1,
            },
        };
        let options = IntegrationOptions {
            integration_type: wanted,
            compute_speed_of_sound: false,
        };
        self.behaviour
            .integrate(&mut data, options)
            .map_err(|e| failure(&e))?;
        energies1.copy_from_slice(&[data.s1.stored_energy, data.s1.dissipated_energy]);
        Ok(())
    }

    /// The modulus `dS/dE` of a finite-strain law carried to the deformed
    /// configuration: `c_ijkl = F_iI F_jJ F_kK F_lL C_IJKL / J`, `F` being read
    /// in `end`.
    fn push_forward(&self, idx: &[u32], end: &[f64], d: &mut [[f64; 6]; 6]) {
        let space_dim = self.behaviour.description().hypothesis.space_dimension();
        let mut f = Matrix3::zeros();
        for (&entry, &i) in full_entries(space_dim).iter().zip(idx) {
            f[entry] = end[i as usize];
        }
        let voigt = tensor::voigt_slots(space_dim);
        let mut modulus = [[0.0_f64; 6]; 6];
        for (row, &i) in d.iter().zip(voigt) {
            for (value, &j) in row.iter().zip(voigt) {
                modulus[i][j] = *value;
            }
        }
        let mut carried = symmetry::rotate_voigt(&modulus, &f);
        let inverse_j = 1.0 / f.determinant();
        for value in carried.as_flattened_mut() {
            *value *= inverse_j;
        }
        symmetry::reduce_to_model_into(&carried, self.kinematics, d);
    }

    /// The operator `dσ/dε` of MFront as the `D` of `σ = D:ε`, whose strain has
    /// engineering shears.
    fn write_modulus(&self, k: &[f64], d: &mut [[f64; 6]; 6]) -> usize {
        let v = k.len().isqrt();
        let mut modulus = [0.0_f64; 36];
        voigt::tangent_from_tfel(k, Shear::Engineering, &mut modulus[..v * v]);
        for (row, values) in d.iter_mut().zip(modulus.chunks_exact(v)).take(v) {
            row[..v].copy_from_slice(values);
        }
        v
    }
}

impl LawKind for MFrontLaw {
    fn label(&self) -> &'static str {
        "MFront"
    }

    /// `F` for a finite-strain law, the strains of a small-strain one otherwise.
    fn measures(&self) -> &'static [StrainMeasure] {
        if self.finite_strain() {
            &[StrainMeasure::Gradient]
        } else {
            &[
                StrainMeasure::Linear,
                StrainMeasure::GreenLagrange,
                StrainMeasure::Hencky,
            ]
        }
    }

    /// The one the library declares.
    fn symmetries(&self) -> &'static [MaterialSymmetry] {
        match self.behaviour.description().symmetry {
            Symmetry::Isotropic => &[MaterialSymmetry::Isotropic],
            Symmetry::Orthotropic => &[MaterialSymmetry::Orthotropic],
        }
    }

    /// The properties, then the external variables, under their MFront names,
    /// then the material axes of an orthotropic law.
    fn material_components(&self, c: &Continuum) -> Vec<String> {
        let d = self.behaviour.description();
        let frame = symmetry::frame_components(self.symmetry(), c.space_dim());
        names(&d.material_properties.list, c.space_dim())
            .chain(names(&d.external_state_variables.list, c.space_dim()))
            .chain(frame.iter().map(|name| name.to_string()))
            .collect()
    }

    /// The density alone: a law that dilates computes its dilation itself
    /// (`@ComputeThermalExpansion`), so that
    /// [`thermal_strain`](fn@crate::ops::element_field::thermal_strain) writes
    /// none.
    fn optional_material_components(&self) -> &'static [&'static str] {
        &[RHO]
    }

    fn has_elastic_constants(&self) -> bool {
        false
    }

    /// The strain at the end of the step, the internal variables, the external
    /// variables at the end of the step, then the energies the law computes.
    fn state_names(&self, c: &Continuum) -> Vec<String> {
        let d = self.behaviour.description();
        let energies = [
            ("StoredEnergy", d.computes_stored_energy),
            ("DissipatedEnergy", d.computes_dissipated_energy),
        ];
        c.strain_reads()
            .into_iter()
            .chain(names(&d.internal_state_variables.list, c.space_dim()))
            .chain(names(&d.external_state_variables.list, c.space_dim()))
            .chain(
                energies
                    .iter()
                    .filter(|(_, computed)| *computed)
                    .map(|(name, _)| name.to_string()),
            )
            .collect()
    }

    /// Everything the law wrote at the end of the previous step.
    fn state_reads(&self, c: &Continuum) -> Vec<String> {
        let mut names = c.stress_names();
        names.extend(self.state_names(c));
        names
    }

    /// Zero, but for the gradient `F` of a body at rest, the identity, and the
    /// external variables, those of `material`: the first step starts from the
    /// temperature the body has.
    fn fill_initial_state(
        &self,
        state: &mut SubElementField,
        material: &SubElementField,
    ) -> Result<()> {
        if self.finite_strain() {
            for name in ["F_xx", "F_yy", "F_zz"] {
                state.set_uniform(name, 1.0)?;
            }
        }
        let d = self.behaviour.description();
        let space_dim = d.hypothesis.space_dimension();
        for name in names(&d.external_state_variables.list, space_dim) {
            let slot = state.component_index_or_err(&name)?;
            let from = material.component_index_or_err(&name)?;
            for cell in 0..state.cell_count() {
                for g in 0..state.gauss_count() {
                    state.set(cell, g, slot, material.get(cell, g, from)?)?;
                }
            }
        }
        Ok(())
    }

    /// Always: a library does not say whether its law depends on the rate, and
    /// a creep over no time would answer as an elasticity.
    fn requires_dt(&self) -> bool {
        true
    }

    fn has_tangent(&self) -> bool {
        true
    }

    fn symmetric_tangent(&self) -> bool {
        self.symmetrize_tangent
    }

    /// The name of the law.
    fn detail(&self, _c: &Continuum) -> String {
        format!(", {}", self.name())
    }

    /// The operator MFront calls elastic, at rest and under the external
    /// variables of `material`.
    fn elastic(
        &self,
        _c: &Continuum,
        idx: &[u32],
        material: &[f64],
        d: &mut [[f64; 6]; 6],
    ) -> Result<()> {
        self.with_point(|s0, s1, k| {
            let at = &self.at;
            s0.fill(0.0);
            s1.fill(0.0);
            if self.finite_strain() {
                // At rest `F` is the identity, whose diagonal comes first.
                let diagonal = at.strain..at.strain + 3;
                s0[diagonal.clone()].fill(1.0);
                s1[diagonal].fill(1.0);
            }
            gather(&self.material, idx, material, s1);
            let external = at.external..at.energies;
            s0[external.clone()].copy_from_slice(&s1[external]);
            let wanted = IntegrationType::IntegrationElasticOperator;
            self.call(s0, s1, k, 0.0, wanted)?;
            if let Some(axes) = &self.axes(idx, material)? {
                self.rotate(Rotated::TangentOperator, axes, Frame::Global, k)?;
            }
            self.write_modulus(k, d);
            Ok(())
        })
    }

    fn integrate(
        &self,
        _c: &Continuum,
        lay: &ZoneLayout,
        start: &[f64],
        end: &[f64],
        material: &[f64],
        dt: f64,
        out: &mut [f64],
    ) -> Result<()> {
        self.with_point(|s0, s1, k| {
            let at = &self.at;
            let axes = self.read_step(lay, [start, end, material], s0, s1)?;
            let wanted = IntegrationType::IntegrationNoTangentOperator;
            self.call(s0, s1, k, dt, wanted)?;
            if let Some(axes) = &axes {
                let stress = &mut s1[..at.strain];
                self.rotate(Rotated::ThermodynamicForces, axes, Frame::Global, stress)?;
            }
            for (value, slot) in out.iter_mut().zip(&self.state) {
                *value = s1[slot.at] / slot.factor;
            }
            // The strain as it was read, not as it went through the axes.
            let strain = &mut out[at.strain..at.internal];
            for (value, &i) in strain.iter_mut().zip(&lay.deformation) {
                *value = end[i as usize];
            }
            Ok(())
        })
    }

    fn tangent(
        &self,
        _c: &Continuum,
        lay: &ZoneLayout,
        start: &[f64],
        end: &[f64],
        material: &[f64],
        dt: f64,
        d: &mut [[f64; 6]; 6],
    ) -> Result<()> {
        self.with_point(|s0, s1, k| {
            let axes = self.read_step(lay, [start, end, material], s0, s1)?;
            let wanted = IntegrationType::IntegrationConsistentTangentOperator;
            self.call(s0, s1, k, dt, wanted)?;
            if let Some(axes) = &axes {
                self.rotate(Rotated::TangentOperator, axes, Frame::Global, k)?;
            }
            let v = self.write_modulus(k, d);
            if self.finite_strain() {
                self.push_forward(&lay.deformation, end, d);
            }
            if self.symmetrize_tangent {
                for r in 0..v {
                    for c in 0..r {
                        let mean = 0.5 * (d[r][c] + d[c][r]);
                        (d[r][c], d[c][r]) = (mean, mean);
                    }
                }
            }
            Ok(())
        })
    }
}

crate::physics_operator! {
    /// `Model` whose law is the MFront behaviour `behaviour` of `library`,
    /// spanning **every** subspace of `fespace` — one [`SubModel::Continuum`]
    /// each. Parent-level operator.
    ///
    /// `library` is a shared library compiled by
    /// `mfront --obuild --interface=generic`: a path, or a name the system
    /// searches for. Opening it runs its code — see [`MFrontLaw::load`].
    /// `kinematics` chooses the hypothesis of MFront. `strain_measure` is the
    /// strain the law reads — `Linear`, `GreenLagrange` or `Hencky`, and
    /// `Gradient` for a finite-strain law — and names the stress it writes. The
    /// symmetry of the material is the one the library declares.
    ///
    /// With `symmetrize_tangent`, the consistent tangent is its symmetric part,
    /// which a Cholesky factorises; otherwise it is kept as MFront gives it.
    ///
    /// The material is supplied at assembly time, under the names of the MFront
    /// file: its properties, its external variables (`Temperature`), and `rho`
    /// for a mass matrix.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::models::tensor::Kinematics;
    /// # use pyrucast::ops::element_field::StrainMeasure;
    /// # use pyrucast::ops::model;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// // The library is opened here: a missing one is refused at once.
    /// let missing = model::mfront(
    ///     &fes, Kinematics::PlaneStrain, "libNowhere.so", "Norton", StrainMeasure::Linear, false);
    /// assert!(missing.is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn mfront(
        fespace,
        kinematics: Kinematics,
        library: &str,
        behaviour: &str,
        strain_measure: StrainMeasure = StrainMeasure::Linear,
        symmetrize_tangent: bool = false,
    ) via SubModel::mfront;
    python: "A law compiled by MFront, spanning every subspace of `fespace`.\n\nThe law is read in a shared library, which\n`mfront --obuild --interface=generic Norton.mfront` writes (TFEL 5.2.0 or\nlater). Same unknowns as `pyrucast.model.elasticity`.\n\nThe material takes the names of the MFront file: its properties\n(`YoungModulus`, …) and its external variables (`Temperature`, …), given at\nthe end of the step; those of the start of the step are read in the state.\nAn orthotropic law, which its library declares, adds the material axes\n(`V1X`, `V1Y` in 2-D, `V1X` … `V2Z` in 3-D). `rho` is optional, for a mass\nmatrix.\n\nThe state carries the stress and the strain under the names of every continuum\nlaw, the internal variables under their MFront names — a tensor component by\ncomponent, `ElasticStrain_xx` … `ElasticStrain_xy` —, the external variables,\nand the energies the law computes (`StoredEnergy`, `DissipatedEnergy`). The\ninternal variables of an orthotropic law are in the material axes.\n\n`dt` is required to integrate the law and to assemble its tangent: a library\ndoes not say whether its law depends on the rate.\n\n# Parameters\n\n- `fespace`: the FE space; one sub-model per subspace.\n- `kinematics`: `\"plane_stress\"`, `\"plane_strain\"` or `\"axisymmetric\"` on a\n  2-D space, `\"full_3d\"` (also `\"solid\"`) on a 3-D one; the law must have been\n  compiled for the matching hypothesis of MFront.\n- `library`: the shared library, a path or a name the system searches for.\n  **Opening it runs its code**: give one that MFront wrote. After compiling the\n  law again, restart Python.\n- `behaviour`: the name of the law in the library.\n- `strain_measure`: the strain the law reads: `\"linear\"` (small strains, the\n  default), `\"green_lagrange\"` (large rotations) or `\"hencky\"` (large plastic\n  strains) for a law of small strains, `\"gradient\"` for one MFront wrote for\n  finite strains, which reads the deformation gradient; the stress it writes is\n  the dual, named after it (`sigma_*`, `S_*`, `T_*`, `P_*`).\n- `symmetrize_tangent`: `True` replaces the consistent tangent by its symmetric\n  part, which a Cholesky factorises. `False`, the default, keeps the tangent of\n  MFront, factorised by `ldmt` or the LU.\n\n# Returns\n\nA `Model` with one sub-model per subspace of `fespace`; the material is\nsupplied at assembly time.\n\n# Raises\n\n- `ValueError` for an unknown `kinematics` or `strain_measure`.\n- `RuntimeError` if the library or the law cannot be opened, if the law was not\n  compiled for this `kinematics`, if it is not the law of a continuum (a\n  cohesive zone, a point-wise model), if it does not read `strain_measure`, if\n  it is a finite-strain law in plane stress, or if `kinematics` does not match\n  the space."
}
