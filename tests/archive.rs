//! Saving and reloading a graph of objects.
//!
//! The requirement these tests exist for: *the objects must be readable back,
//! keep their coherence, and introduce no duplication — two fields on one
//! support stay two fields on one support.* Everything else here follows from
//! that, or guards the rule that decides what the file carries.

mod common;

use pyrucast::aggregate::Aggregate;
use pyrucast::archive::{self, ArchiveRoot};
use pyrucast::atoms::element_type::ElementType;
use pyrucast::atoms::node::Node;
use pyrucast::containers::finite_element_space::FiniteElementSpace;
use pyrucast::containers::mesh::{Mesh, SubMesh};
use pyrucast::containers::node_field::{NodeField, SubNodeField};
use pyrucast::coords::Coords;
use pyrucast::error::Result;
use pyrucast::handle::Handle;
use pyrucast::models::symmetry::MaterialSymmetry;
use pyrucast::ops::{element_field, matrix, model};

/// A path named `name` in a directory of its own, removed with the file when
/// the value is dropped.
struct TempPath {
    path: std::path::PathBuf,
    _dir: common::TempDir,
}

impl AsRef<std::path::Path> for TempPath {
    fn as_ref(&self) -> &std::path::Path {
        &self.path
    }
}

fn tmp(name: &str) -> TempPath {
    let dir = common::TempDir::new("pyrucast_archive");
    TempPath {
        path: dir.join(name),
        _dir: dir,
    }
}

/// A segment mesh of `n` cells along x, its coordinates, and its node ids.
fn line_with_ids(n: usize) -> Result<(Handle<Coords>, Mesh, Vec<pyrucast::atoms::NodeId>)> {
    let coords = Handle::new(Coords::new(2)?);
    let nodes: Vec<Node> = (0..=n)
        .map(|i| Node::create_in(coords.clone(), &[i as f64, 0.0]).unwrap())
        .collect();
    let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
    for i in 0..n {
        sm.add_cell(&[nodes[i].id(), nodes[i + 1].id()])?;
    }
    let mesh = Mesh::from_submesh(sm);
    let ids = nodes.iter().map(|n| n.id()).collect();
    Ok((coords, mesh, ids))
}

/// The same, when the node ids are not needed.
fn line(n: usize) -> Result<(Handle<Coords>, Mesh)> {
    let (c, m, _) = line_with_ids(n)?;
    Ok((c, m))
}

// ─── The requirement ────────────────────────────────────────────────────────

/// Two fields built on one support come back on **one** support, not two
/// copies of it. Written through one, read through the other.
#[test]
fn sharing_survives_the_round_trip() -> Result<()> {
    let (_coords, mesh) = line(3)?;
    let poi = SubMesh::to_poi1(&mesh.get(0).unwrap());

    let t = NodeField::from_sub(SubNodeField::from_poi1(&poi, vec!["T".into()])?);
    let f = NodeField::from_sub(SubNodeField::from_poi1(&poi, vec!["f".into()])?);
    assert!(
        t.get(0).unwrap().read().support().same_object(&poi),
        "the fixture itself must share the support"
    );

    let path = tmp("sharing.pyr");
    archive::save(
        &path,
        &[
            ("temperature", &t as &dyn ArchiveRoot),
            ("force", &f),
            ("maillage", &mesh),
        ],
    )?;

    let mut back = archive::load(&path)?;
    let t2 = back.node_field("temperature")?;
    let f2 = back.node_field("force")?;

    let st = t2.get(0).unwrap().read().support();
    let sf = f2.get(0).unwrap().read().support();
    assert!(
        st.same_object(&sf),
        "the two reloaded fields must share ONE support, not two copies"
    );

    // Not merely equal by value: writing through one is seen through the other.
    st.write()
        .set_face_color(pyrucast::atoms::RgbColor::new(7, 8, 9));
    assert_eq!(
        sf.read().face_color(),
        pyrucast::atoms::RgbColor::new(7, 8, 9)
    );
    Ok(())
}

/// A reloaded zone keeps its POI1 companion: a field reloaded on it, a block
/// assembled from the reloaded model and a field built on the reloaded mesh all
/// stand on one support, so they combine.
#[test]
fn a_zone_keeps_its_poi1_companion() -> Result<()> {
    let coords = Handle::new(Coords::new(2)?);
    let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        .iter()
        .map(|p| Node::create_in(coords.clone(), p))
        .collect::<Result<_>>()?;
    let mut sm = SubMesh::new(coords, ElementType::TRI3);
    sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    sm.add_cell(&[n[1].id(), n[3].id(), n[2].id()])?;
    let mesh = Mesh::from_submesh(sm);
    let fes = FiniteElementSpace::lagrange1(&mesh)?;
    let conduction = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    let t = NodeField::from_submesh(&SubMesh::to_poi1(&mesh.get(0)?), vec!["T".into()])?;

    let path = tmp("companion.pyr");
    archive::save(
        &path,
        &[
            ("mesh", &mesh as &dyn ArchiveRoot),
            ("model", &conduction),
            ("T", &t),
        ],
    )?;
    let mut back = archive::load(&path)?;
    let (mesh, conduction, t) = (
        back.mesh("mesh")?,
        back.model("model")?,
        back.node_field("T")?,
    );

    let support = t.get(0)?.read().support();
    assert!(SubMesh::to_poi1(&mesh.get(0)?).same_object(&support));
    let k = matrix::stiffness(
        &conduction,
        &element_field::material_field(&conduction, &[("k", 1.0)])?,
    )?;
    assert!(k[0].read().row_support().same_object(&support));
    Ok(())
}

/// The mesh saved alongside shares its coordinates with the fields' support.
#[test]
fn one_coords_for_the_whole_file() -> Result<()> {
    let (coords, mesh) = line(2)?;
    let poi = SubMesh::to_poi1(&mesh.get(0).unwrap());
    let t = NodeField::from_sub(SubNodeField::from_poi1(&poi, vec!["T".into()])?);

    let path = tmp("one_coords.pyr");
    archive::save(
        &path,
        &[
            ("maillage", &mesh as &dyn ArchiveRoot),
            ("T", &t),
            ("coords", &coords),
        ],
    )?;

    let mut back = archive::load(&path)?;
    let mesh2 = back.mesh("maillage")?;
    let t2 = back.node_field("T")?;
    let c2 = back.coords("coords")?;

    let from_mesh = mesh2.get(0).unwrap().read().coords();
    let from_field = t2.get(0).unwrap().read().coords();
    assert!(from_mesh.same_object(&c2));
    assert!(from_field.same_object(&c2));
    Ok(())
}

// ─── The counters ───────────────────────────────────────────────────────────

/// Node refcounts come back as a fresh build would leave them: exactly the
/// references the file carries, recounted from zero.
#[test]
fn node_counts_are_those_of_a_fresh_build() -> Result<()> {
    let (coords, mesh, ids) = line_with_ids(2)?;
    // The fixture has already dropped its `Node` atoms, so what counts these
    // nodes now is the submesh alone — which is precisely what the file holds.

    let path = tmp("counts.pyr");
    archive::save(&path, &[("maillage", &mesh as &dyn ArchiveRoot)])?;

    let mut back = archive::load(&path)?;
    let mesh2 = back.mesh("maillage")?;
    let c2 = mesh2.get(0).unwrap().read().coords();

    for &id in &ids {
        assert_eq!(
            c2.read().refcount(id),
            coords.read().refcount(id),
            "node {id:?} must come back counted exactly as it is counted live"
        );
    }
    // Every node the submesh holds is counted.
    assert!(ids.iter().all(|&id| c2.read().refcount(id) > 0));
    Ok(())
}

/// A `Node` the caller holds is **not** archived: it is an atom of their stack.
/// The reloaded graph is therefore counted one reference less — the
/// documented consequence of recounting from zero.
#[test]
fn a_node_the_caller_holds_is_not_archived() -> Result<()> {
    let coords = Handle::new(Coords::new(2)?);
    let a = Node::create_in(coords.clone(), &[0.0, 0.0])?;
    let b = Node::create_in(coords.clone(), &[1.0, 0.0])?;
    let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
    sm.add_cell(&[a.id(), b.id()])?;
    let mesh = Mesh::from_submesh(sm);

    let path = tmp("loose_node.pyr");
    archive::save(&path, &[("maillage", &mesh as &dyn ArchiveRoot)])?;

    let mut back = archive::load(&path)?;
    let mesh2 = back.mesh("maillage")?;
    let c2 = mesh2.get(0).unwrap().read().coords();

    // Live: the Node atom plus the submesh. Reloaded: the submesh alone.
    assert_eq!(coords.read().refcount(a.id()), 2);
    assert_eq!(c2.read().refcount(a.id()), 1);

    // And a bare Coords, saved with nothing that uses it, comes back with its
    // nodes at zero, exactly as documented — and with both nodes still there.
    let alone = tmp("bare_coords.pyr");
    archive::save(&alone, &[("c", &coords as &dyn ArchiveRoot)])?;
    let bare = archive::load(&alone)?.coords("c")?;
    let bare = bare.read();
    assert_eq!((bare.refcount(a.id()), bare.refcount(b.id())), (0, 0));
    assert_eq!(bare.node_count(), 2);
    Ok(())
}

// ─── The rule: recomputable ⇒ not written ───────────────────────────────────

/// A nodal field weighs its values and its POI1 support, nothing more: saving the
/// mesh beside it adds the mesh's own connectivity, not a second node list.
#[test]
fn what_is_recomputable_is_not_written() -> Result<()> {
    let n = 2000;
    let (_coords, mesh) = line(n)?;
    let poi = SubMesh::to_poi1(&mesh.get(0).unwrap());
    let t = NodeField::from_sub(SubNodeField::from_poi1(&poi, vec!["T".into()])?);

    let with_mesh = tmp("field_and_mesh.pyr");
    let field_only = tmp("field_only.pyr");
    archive::save(&with_mesh, &[("m", &mesh as &dyn ArchiveRoot), ("T", &t)])?;
    archive::save(&field_only, &[("T", &t as &dyn ArchiveRoot)])?;

    // The field's own node list is not in the file: adding the mesh (which does
    // carry a connectivity) must cost roughly one connectivity, not two.
    let a = std::fs::metadata(&with_mesh).unwrap().len();
    let b = std::fs::metadata(&field_only).unwrap().len();
    let one_connectivity = (n as u64 + 1) * 4;
    assert!(
        a - b < 3 * one_connectivity,
        "adding the mesh cost {} bytes, about {} connectivities — the field is \
         carrying its node list after all",
        a - b,
        (a - b) / one_connectivity
    );

    // And it is back, correct, after the reload.
    let mut back = archive::load(&field_only)?;
    let t2 = back.node_field("T")?;
    assert_eq!(t2.get(0).unwrap().read().node_count(), n + 1);
    Ok(())
}

// ─── The format ─────────────────────────────────────────────────────────────

/// Saving the same objects twice gives the same bytes.
#[test]
fn the_file_is_reproducible() -> Result<()> {
    let (_coords, mesh) = line(4)?;
    let poi = SubMesh::to_poi1(&mesh.get(0).unwrap());
    let t = NodeField::from_sub(SubNodeField::from_poi1(&poi, vec!["T".into()])?);

    let (a, b) = (tmp("repro_a.pyr"), tmp("repro_b.pyr"));
    for path in [&a, &b] {
        archive::save(
            path,
            &[
                ("zzz", &t as &dyn ArchiveRoot),
                ("aaa", &mesh),
                ("n", &4_i64),
            ],
        )?;
    }
    assert_eq!(
        std::fs::read(&a).unwrap(),
        std::fs::read(&b).unwrap(),
        "two saves of the same objects must be byte-identical"
    );
    Ok(())
}

/// An unknown format number is refused, naming both versions.
#[test]
fn an_unknown_format_is_refused() -> Result<()> {
    let (_coords, mesh) = line(1)?;
    let path = tmp("version.pyr");
    archive::save(&path, &[("m", &mesh as &dyn ArchiveRoot)])?;

    let mut bytes = std::fs::read(&path).unwrap();
    bytes[8] = 99;
    std::fs::write(&path, &bytes).unwrap();

    let e = archive::load(&path).unwrap_err().to_string();
    assert!(e.contains("99"), "should name the file's version: {e}");
    assert!(e.contains("format"), "should say what went wrong: {e}");
    Ok(())
}

/// A file that is not an archive is refused on its signature, not by a partial
/// decode.
#[test]
fn a_foreign_file_is_refused() {
    let path = tmp("foreign.pyr");
    std::fs::write(&path, b"this is not an archive at all").unwrap();
    let e = archive::load(&path).unwrap_err().to_string();
    assert!(e.contains("signature"), "{e}");
}

// ─── Simple values ──────────────────────────────────────────────────────────

#[test]
fn simple_values_travel_too() -> Result<()> {
    let path = tmp("values.pyr");
    archive::save(
        &path,
        &[
            ("actif", &true as &dyn ArchiveRoot),
            ("pas", &12_i64),
            ("dt", &0.05_f64),
            ("cas", &"charge répartie".to_string()),
            ("instants", &vec![0.0_f64, 0.1, 0.2]),
            ("noms", &vec!["a".to_string(), "b".to_string()]),
        ],
    )?;

    let back = archive::load(&path)?;
    assert!(back.bool("actif")?);
    assert_eq!(back.int("pas")?, 12);
    assert_eq!(back.float("dt")?, 0.05);
    assert_eq!(back.text("cas")?, "charge répartie");
    assert_eq!(back.floats("instants")?, vec![0.0, 0.1, 0.2]);
    assert_eq!(back.texts("noms")?, vec!["a", "b"]);
    Ok(())
}

/// The error names the key, what was expected and what was there.
#[test]
fn a_wrong_type_says_so() -> Result<()> {
    let path = tmp("wrong_type.pyr");
    archive::save(&path, &[("dt", &0.05_f64 as &dyn ArchiveRoot)])?;
    let mut back = archive::load(&path)?;

    let e = back.mesh("dt").unwrap_err().to_string();
    assert!(
        e.contains("dt") && e.contains("float") && e.contains("Mesh"),
        "{e}"
    );

    let e = back.float("absent").unwrap_err().to_string();
    assert!(
        e.contains("absent") && e.contains("dt"),
        "should list what is there: {e}"
    );
    Ok(())
}

// ─── The scope ──────────────────────────────────────────────────────────────

/// Outside an archive a handle has no meaning, and saying so is the job of an
/// error — not of a byte written at random.
#[test]
fn a_handle_alone_cannot_be_serialized() -> Result<()> {
    use pyrucast::archive::Portable;
    let (_coords, mesh) = line(1)?;
    let sm = mesh.get(0).unwrap();
    let e = sm.read().to_bytes().unwrap_err().to_string();
    assert!(e.contains("archive"), "{e}");
    Ok(())
}

// ─── A whole study ──────────────────────────────────────────────────────────

/// Mesh, FE space, model, material, load, stiffness — saved together, reloaded,
/// then reassembled and solved. The answer must be the one from before, to the
/// bit: what came back is the same problem, not a lookalike.
#[test]
fn a_whole_study_makes_the_round_trip() -> Result<()> {
    use pyrucast::ops::solver::solve;

    const K: f64 = 1.0;
    const Q: f64 = 10.0;
    const T_IMPOSED: f64 = 20.0;
    const N: usize = 4;
    let h = 1.0 / N as f64;

    let coords = Handle::new(Coords::new(1)?);
    let nodes: Vec<Node> = (0..=N)
        .map(|i| Node::create_in(coords.clone(), &[i as f64 * h]))
        .collect::<Result<_>>()?;
    let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::SEG2));
    for i in 0..N {
        mesh.add_cell(&[nodes[i].id(), nodes[i + 1].id()])?;
    }
    let fes = FiniteElementSpace::lagrange1(&mesh)?;

    let imposed = Mesh::from_submesh(SubMesh::poi1_from_nodes(std::slice::from_ref(
        nodes.last().unwrap(),
    ))?);
    let conduction = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    let dirichlet = model::dirichlet(&imposed, &conduction, "T", Default::default())?;
    let mult = dirichlet.multiplier_mesh()?.node(0, 0, 0)?.id();
    let model = conduction.union(&dirichlet)?;
    let materials = pyrucast::ops::element_field::material_field(&model, &[("k", K)])?;

    let node0 = nodes[0].id();
    let mut load_sm = SubMesh::new(coords.clone(), ElementType::POI1);
    load_sm.add_cell(&[node0])?;
    load_sm.add_cell(&[mult])?;
    let load_sm = Handle::new(load_sm);
    let mut r = SubNodeField::from_poi1(&load_sm, vec!["imposed".into(), "q".into()])?;
    r.set_value(node0, "q", Q)?;
    r.set_value(mult, "imposed", T_IMPOSED)?;
    let rhs = NodeField::from_sub(r);

    let stiffness = pyrucast::ops::matrix::stiffness(&model, &materials)?;
    let before = solve(&stiffness, &rhs)?;

    // ── Everything into one file ───────────────────────────────────────────
    let path = tmp("study.pyr");
    archive::save(
        &path,
        &[
            ("maillage", &mesh as &dyn ArchiveRoot),
            ("espace", &fes),
            ("modele", &model),
            ("materiaux", &materials),
            ("chargement", &rhs),
            ("rigidite", &stiffness),
            ("solution", &before),
            ("k", &K),
        ],
    )?;

    let mut back = archive::load(&path)?;
    let model2 = back.model("modele")?;
    let materials2 = back.element_field("materiaux")?;
    let rhs2 = back.node_field("chargement")?;
    let solution2 = back.node_field("solution")?;
    assert_eq!(back.float("k")?, K);

    // Reassembling from the reloaded model must give the same answer. The CSR
    // and the factorization were not in the file — they rebuild themselves.
    let stiffness2 = pyrucast::ops::matrix::stiffness(&model2, &materials2)?;
    let after = solve(&stiffness2, &rhs2)?;

    for node in &nodes {
        assert_eq!(
            after.value(node.id(), "T")?,
            before.value(node.id(), "T")?,
            "reassembling the reloaded study must be bit-for-bit the same"
        );
        // And the solution field saved alongside came back untouched.
        assert_eq!(
            solution2.value(node.id(), "T")?,
            before.value(node.id(), "T")?
        );
    }
    assert_eq!(after.value(mult, "lambda")?, before.value(mult, "lambda")?);
    Ok(())
}

/// The sense of a unilateral relation is part of its block: a matrix saved and
/// reloaded still tells its inequality rows from its equations.
#[test]
fn a_unilateral_matrix_keeps_its_sense() -> Result<()> {
    use pyrucast::containers::finite_element_space::FiniteElementSpace;
    use pyrucast::models::RelationSense;

    let (coords, mesh, ids) = line_with_ids(2)?;
    let fes = FiniteElementSpace::lagrange1(&mesh)?;
    let support = Mesh::from_submesh(SubMesh::poi1_from_node_ids(coords, &ids[..1])?);
    let conduction = model::heat_conduction(&fes, MaterialSymmetry::Isotropic)?;
    let floor = model::dirichlet(&support, &conduction, "T", RelationSense::GreaterEqual)?;
    let model = conduction.union(&floor)?;
    let materials = pyrucast::ops::element_field::material_field(&model, &[("k", 1.0)])?;
    let stiffness = pyrucast::ops::matrix::stiffness(&model, &materials)?;
    let senses = |m: &pyrucast::containers::matrix::Matrix| -> Vec<RelationSense> {
        m.iter().map(|b| b.read().row_sense()).collect()
    };
    assert!(senses(&stiffness).contains(&RelationSense::GreaterEqual));

    let path = tmp("unilateral.pyr");
    archive::save(&path, &[("rigidite", &stiffness as &dyn ArchiveRoot)])?;
    let back = archive::load(&path)?.matrix("rigidite")?;
    assert_eq!(senses(&back), senses(&stiffness));
    Ok(())
}

// ─── A cycle ────────────────────────────────────────────────────────────────

/// The written graph is acyclic only *because* caches are not written — nothing
/// in the type system enforces it. So the writer must refuse a cycle by naming
/// it, rather than recurse until the stack gives out.
#[test]
fn a_cycle_is_refused_by_name() {
    use pyrucast::archive::Archivable;
    use serde::{Deserialize, Serialize};

    #[derive(Serialize, Deserialize, Default)]
    struct Knot {
        next: Option<Handle<Knot>>,
    }
    impl Archivable for Knot {
        const TAG: &'static str = "Knot";
    }

    let knot = Handle::new(Knot::default());
    knot.write().next = Some(knot.clone()); // tie it to itself

    let path = tmp("cycle.pyr");
    let e = archive::save(&path, &[("noeud", &knot as &dyn ArchiveRoot)])
        .unwrap_err()
        .to_string();
    assert!(e.contains("cycle"), "should say what is wrong: {e}");
    assert!(e.contains("Knot"), "should name the object: {e}");
}

/// A law saved with the FE space of its support comes back placed on that
/// subspace — the same object, not a copy.
#[test]
fn a_law_keeps_its_support_through_the_archive() -> Result<()> {
    use pyrucast::containers::evolution::{Evolution, Input, OutOfRange};
    use pyrucast::containers::field::SubField;
    use pyrucast::containers::finite_element_space::FiniteElementSpace;

    let (_coords, mesh) = line(2)?;
    let fes = FiniteElementSpace::lagrange1(&mesh)?;
    let mut law = Evolution::from_scalars(vec![(20.0, 210e3), (320.0, 190e3)], OutOfRange::Clamp)?
        .with_support(&fes)?;
    law.set_abscissa_types(vec!["T".into()])?;
    law.set_ordinate_type("E".into())?;

    let path = tmp("law.pyr");
    archive::save(&path, &[("law", &law as &dyn ArchiveRoot), ("fes", &fes)])?;
    let mut back = archive::load(&path)?;
    let law2 = back.evolution("law")?;
    let fes2 = back.fespace("fes")?;

    let sub = law2.get(0)?;
    let support = sub
        .read()
        .support()
        .cloned()
        .expect("the law keeps a support");
    assert!(support.same_object(&fes2.get(0)?));
    assert_eq!(sub.read().abscissa_types(), ["T"]);
    let zone = law2.interpolate_element_field(Input::Uniform(&[("T", 170.0)]), None)?;
    assert!(zone.get(0)?.read().support().same_object(&fes2.get(0)?));
    assert_eq!(zone.get(0)?.read().value(0, 0, "E")?, 200e3);
    Ok(())
}
