//! Delegation methods — the "subject" face of this module's operators.
//!
//! A free function meeting the three conditions of `CONVENTIONS.md`
//! (§ "The verb also exposed as a method") is **also** exposed as a method of
//! its subject, to allow chaining. These methods contain **no** logic: they
//! call the free function, receiver included. The free function stays the
//! canonical form and carries the documentation.

use crate::containers::mesh::Mesh;
use crate::containers::model::Model;
use crate::error::Result;

impl Model {
    /// See [`model::restrict`](fn@crate::ops::model::restrict).
    pub fn restrict(&self, mesh: &Mesh) -> Result<Model> {
        crate::ops::model::restrict(self, mesh)
    }
}
