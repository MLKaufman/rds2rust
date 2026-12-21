#![cfg(not(target_arch = "wasm32"))]
//! Read-then-write round trips must reproduce R's own serialization.
//!
//! Fixtures are committed (tests/fixtures/*.rds, added with `git add -f`
//! because `*.rds` is gitignored) and need only base R + methods to
//! regenerate, from the repository root (R 4.6.1):
//!
//! ```r
//! setClass("Holder", representation(x = "numeric", label = "character"))
//! s4_after_classed <- list(
//!   meta = data.frame(id = factor(c("a", "b")), n = c(1L, 2L)),
//!   holder = new("Holder", x = 1, label = "h"),
//!   holders = list(new("Holder", x = 2), new("Holder", x = 3, label = "z"))
//! )
//! saveRDS(s4_after_classed, "tests/fixtures/s4-after-classed-attrs.rds", compress = FALSE)
//! e <- new.env(parent = emptyenv()); assign("v", 1, envir = e)
//! f <- function(x) sqrt(x + v); environment(f) <- e
//! classed_env <- structure(new.env(parent = emptyenv()), class = "myenv")
//! refs_after_envs <- list(
//!   classed_env, f,
//!   structure(1, foo = "a"), structure(2, foo = "b"),
//!   new("Holder", x = 4, label = "after-env")
//! )
//! saveRDS(refs_after_envs, "tests/fixtures/refs-after-envs.rds", compress = FALSE)
//! ```
//!
//! Regressions covered:
//! - The parser merged a stash of earlier classed attribute sets (a factor's
//!   `levels`, a data.frame's `names`/`row.names`) into every later S4
//!   object, adding bogus slots (seen as `levels`/`row.names`/`names` on
//!   Seurat `JackStrawData` and `Assay5` objects, failing `validObject()`).
//! - The writer's reference indices drifted from the ones R's reader
//!   assigns, so a later REFSXP named the wrong symbol (e.g. an attribute tag
//!   `class` read back as `sqrt`).
//! - The parser dropped an environment's inline attributes (its class).
use std::io::Read;

use rds2rust::{read_rds, read_rds_from_path_chunked, write_rds, write_rds_atomic, RObject};

const S4_AFTER_CLASSED: &str = "tests/fixtures/s4-after-classed-attrs.rds";
const REFS_AFTER_ENVS: &str = "tests/fixtures/refs-after-envs.rds";

fn decompressed(bytes: &[u8]) -> Vec<u8> {
    if bytes.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::new();
        flate2::read::GzDecoder::new(bytes)
            .read_to_end(&mut out)
            .expect("gunzip");
        out
    } else {
        bytes.to_vec()
    }
}

/// Compare two serialized streams, ignoring the header's "written by R
/// version" field (bytes 6..10), which records the writer, not the data.
fn assert_same_stream(expected: &[u8], actual: &[u8], fixture: &str) {
    let (expected, actual) = (decompressed(expected), decompressed(actual));
    assert!(
        expected.len() >= 14 && actual.len() >= 14,
        "{fixture}: stream too short"
    );
    assert_eq!(expected[..6], actual[..6], "{fixture}: header differs");
    let (e, a) = (&expected[10..], &actual[10..]);
    if let Some(i) = e.iter().zip(a).position(|(x, y)| x != y) {
        panic!(
            "{fixture}: round trip differs from R's bytes at offset {} \
             (expected {:02x?}, got {:02x?})",
            i + 10,
            &e[i..(i + 16).min(e.len())],
            &a[i..(i + 16).min(a.len())],
        );
    }
    assert_eq!(e.len(), a.len(), "{fixture}: round trip length differs");
}

#[test]
fn round_trip_reproduces_r_bytes() {
    for fixture in [S4_AFTER_CLASSED, REFS_AFTER_ENVS] {
        let original = std::fs::read(fixture).expect("fixture");
        let parsed = read_rds(&original).expect("parse").object;
        let written = write_rds(&parsed).expect("write");
        assert_same_stream(&original, &written, fixture);
    }
}

#[test]
fn chunked_read_then_atomic_write_reproduces_r_bytes() {
    let dir = tempfile::tempdir().expect("tempdir");
    for fixture in [S4_AFTER_CLASSED, REFS_AFTER_ENVS] {
        let parsed = read_rds_from_path_chunked(fixture).expect("parse").object;
        let out = dir.path().join("out.rds");
        write_rds_atomic(&parsed, &out).expect("write");
        let original = std::fs::read(fixture).expect("fixture");
        let written = std::fs::read(&out).expect("read back");
        assert_same_stream(&original, &written, fixture);
    }
}

fn collect_s4_slots(obj: &RObject, out: &mut Vec<(Vec<String>, Vec<String>)>) {
    match obj {
        RObject::Shared(inner) => collect_s4_slots(&inner.read().unwrap(), out),
        RObject::S4Object(data) => {
            out.push((
                data.class.iter().map(|c| c.to_string()).collect(),
                data.slots.keys().map(|k| k.to_string()).collect(),
            ));
            data.slots.values().for_each(|v| collect_s4_slots(v, out));
        }
        RObject::List(items) => items.iter().for_each(|v| collect_s4_slots(v, out)),
        RObject::WithAttributes { object, attributes } => {
            collect_s4_slots(object, out);
            attributes
                .iter()
                .for_each(|(_, v)| collect_s4_slots(v, out));
        }
        _ => {}
    }
}

#[test]
fn s4_slots_do_not_absorb_earlier_classed_attributes() {
    let parsed = read_rds(&std::fs::read(S4_AFTER_CLASSED).unwrap())
        .unwrap()
        .object;
    let mut found = Vec::new();
    collect_s4_slots(&parsed, &mut found);
    assert_eq!(found.len(), 3, "expected three Holder objects: {found:?}");
    for (class, slots) in found {
        assert_eq!(class, vec!["Holder"]);
        assert_eq!(slots, vec!["x", "label"], "bogus slots on Holder");
    }
}

#[test]
fn environment_attributes_are_kept() {
    let parsed = read_rds(&std::fs::read(REFS_AFTER_ENVS).unwrap())
        .unwrap()
        .object
        .into_concrete();
    let RObject::List(items) = parsed else {
        panic!("expected a list");
    };
    let RObject::WithAttributes { object, attributes } = items[0].as_concrete() else {
        panic!("classed environment lost its attributes: {:?}", items[0]);
    };
    assert!(matches!(*object, RObject::Environment { .. }));
    let class = attributes.get("class").expect("class attribute");
    assert!(
        matches!(class, RObject::Character(v) if v.iter().map(|s| s.as_deref()).eq([Some("myenv")])),
        "unexpected class {class:?}"
    );
}
