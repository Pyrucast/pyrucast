//! Delegation methods — the "subject" face of this module's operators.
//!
//! See `CONVENTIONS.md` § "The verb also exposed as a method". The free
//! function stays the canonical form; these methods contain no logic.
//!
//! Some operators stay free functions only: `NO_METHOD`, in
//! `tests/python/test_method_exposure.py`, lists them with the reason of each.
//!
//! `sub_material_field` becomes `SubModel::material_field`: the type supplies
//! the `sub` qualifier already, the method's name need not carry it.

use crate::atoms::Band;
use crate::containers::element_field::{ElementField, SubElementField};
use crate::containers::finite_element_space::FiniteElementSpace;
use crate::containers::model::{Model, SubModel};
use crate::containers::node_field::NodeField;
use crate::error::Result;

impl ElementField {
    /// See [`element_field::cell_integral`](fn@crate::ops::element_field::cell_integral).
    pub fn cell_integral(&self, target: &FiniteElementSpace) -> Result<ElementField> {
        crate::ops::element_field::cell_integral(self, target)
    }

    /// See [`element_field::consolidate`](fn@crate::ops::element_field::consolidate).
    pub fn consolidate(&self) -> Result<ElementField> {
        crate::ops::element_field::consolidate(self)
    }

    /// See [`element_field::mask`](fn@crate::ops::element_field::mask).
    pub fn mask(&self, band: &Band, components: Option<Vec<String>>) -> Result<ElementField> {
        crate::ops::element_field::mask(self, band, components)
    }

    /// See [`element_field::restrict`](fn@crate::ops::element_field::restrict).
    pub fn restrict(&self, fespace: &FiniteElementSpace) -> ElementField {
        crate::ops::element_field::restrict(self, fespace)
    }

    /// `self` on the subspaces **and components** of `target`, see [`element_field::restrict_like`](fn@crate::ops::element_field::restrict_like).
    pub fn restrict_like(&self, target: &ElementField) -> ElementField {
        crate::ops::element_field::restrict_like(self, target)
    }
}

impl SubElementField {
    /// See [`element_field::mask_sub`](fn@crate::ops::element_field::mask_sub).
    pub fn mask(&self, band: &Band, components: Option<Vec<String>>) -> SubElementField {
        crate::ops::element_field::mask_sub(self, band, components)
    }
}

impl NodeField {
    /// See [`element_field::gradient`](fn@crate::ops::element_field::gradient).
    pub fn gradient(&self, fespace: &FiniteElementSpace) -> Result<ElementField> {
        crate::ops::element_field::gradient(self, fespace)
    }

    /// See [`element_field::interp_to_gauss`](fn@crate::ops::element_field::interp_to_gauss).
    pub fn interp_to_gauss(&self, fespace: &FiniteElementSpace) -> Result<ElementField> {
        crate::ops::element_field::interp_to_gauss(self, fespace)
    }
}

impl Model {
    /// See [`element_field::material_field`](fn@crate::ops::element_field::material_field).
    pub fn material_field(&self, components_and_values: &[(&str, f64)]) -> Result<ElementField> {
        crate::ops::element_field::material_field(self, components_and_values)
    }

    /// See [`element_field::material_field_per_sub_model`](fn@crate::ops::element_field::material_field_per_sub_model).
    pub fn material_field_per_sub_model(
        &self,
        per_sub_model: &[&[(&str, f64)]],
    ) -> Result<ElementField> {
        crate::ops::element_field::material_field_per_sub_model(self, per_sub_model)
    }

    /// See [`element_field::behavior::integrate`](fn@crate::ops::element_field::behavior::integrate).
    pub fn integrate_behavior(
        &self,
        start: &ElementField,
        end: &ElementField,
        materials: &ElementField,
        dt: Option<f64>,
    ) -> Result<ElementField> {
        crate::ops::element_field::behavior::integrate(self, start, end, materials, dt)
    }

    /// See [`element_field::behavior::initial_state`](fn@crate::ops::element_field::behavior::initial_state).
    pub fn initial_state(&self, materials: &ElementField) -> Result<ElementField> {
        crate::ops::element_field::behavior::initial_state(self, materials)
    }

    /// See [`element_field::strain`](fn@crate::ops::element_field::strain).
    pub fn strain(&self, solution: &NodeField, materials: &ElementField) -> Result<ElementField> {
        crate::ops::element_field::strain(self, solution, materials)
    }

    /// See [`element_field::elastic_stress`](fn@crate::ops::element_field::elastic_stress).
    pub fn elastic_stress(
        &self,
        strain: &ElementField,
        materials: &ElementField,
    ) -> Result<ElementField> {
        crate::ops::element_field::elastic_stress(self, strain, materials)
    }

    /// See [`element_field::elastic_strain`](fn@crate::ops::element_field::elastic_strain).
    pub fn elastic_strain(
        &self,
        stress: &ElementField,
        materials: &ElementField,
    ) -> Result<ElementField> {
        crate::ops::element_field::elastic_strain(self, stress, materials)
    }

    /// See [`element_field::von_mises`](fn@crate::ops::element_field::von_mises).
    pub fn von_mises(
        &self,
        stress: &ElementField,
        coefficients: &[f64; 6],
    ) -> Result<ElementField> {
        crate::ops::element_field::von_mises(self, stress, coefficients)
    }

    /// See [`element_field::principal_stress`](fn@crate::ops::element_field::principal_stress).
    pub fn principal_stress(&self, stress: &ElementField) -> Result<ElementField> {
        crate::ops::element_field::principal_stress(self, stress)
    }
}

impl SubModel {
    /// See [`element_field::sub_material_field`](fn@crate::ops::element_field::sub_material_field).
    pub fn material_field(&self, components_and_values: &[(&str, f64)]) -> Result<SubElementField> {
        crate::ops::element_field::sub_material_field(self, components_and_values)
    }
}
