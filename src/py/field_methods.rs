//! The field verbs whose call serves **two classes at once**.
//!
//! The four component methods (`add_`, `sub_`, `mul_`, `div_to_component`) hold
//! for both flavours of a family, and therefore belong to no class module: their
//! call lives here, and its documentation with it.
//!
//! The macros they call are in `field_macros.rs`. The other field verbs are
//! written by hand in `node_field.rs` and `element_field.rs`, or call a macro
//! there when they are slots.
//!
//! The documentation stays **distinct per family**: the operation on an aggregate
//! bears on the zones defining the component, the one on a sub-field on its
//! single zone.

use crate::py::element_field::{PyElementField, PySubElementField};
use crate::py::node_field::{PyNodeField, PySubNodeField};

// ─── The four component methods ─────────────────────────────────────────────

crate::impl_field_component_pymethod! {
    /// A new field with `scalar` added to `component`, on every zone that
    /// defines it. The other zones are shared, not copied.
    [PyNodeField, PyElementField], add_to_component
}
crate::impl_subfield_component_pymethod! {
    /// A new zone with `scalar` added to every value of `component`.
    [PySubNodeField, PySubElementField], add_to_component
}

crate::impl_field_component_pymethod! {
    /// A new field with `scalar` subtracted from `component`, on every zone
    /// that defines it. The other zones are shared, not copied.
    [PyNodeField, PyElementField], sub_to_component
}
crate::impl_subfield_component_pymethod! {
    /// A new zone with `scalar` subtracted from every value of `component`.
    [PySubNodeField, PySubElementField], sub_to_component
}

crate::impl_field_component_pymethod! {
    /// A new field with `component` multiplied by `scalar`, on every zone that
    /// defines it. The other zones are shared, not copied.
    [PyNodeField, PyElementField], mul_to_component
}
crate::impl_subfield_component_pymethod! {
    /// A new zone with every value of `component` multiplied by `scalar`.
    [PySubNodeField, PySubElementField], mul_to_component
}

crate::impl_field_component_pymethod! {
    /// A new field with `component` divided by `scalar`, on every zone that
    /// defines it. The other zones are shared, not copied.
    [PyNodeField, PyElementField], div_to_component
}
crate::impl_subfield_component_pymethod! {
    /// A new zone with every value of `component` divided by `scalar`.
    [PySubNodeField, PySubElementField], div_to_component
}
