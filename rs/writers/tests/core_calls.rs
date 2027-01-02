//! The three calls of the writer door that need no wing: the planes of a unit's group, the exports block of a library set and
//! the author text of a kernel; each answers its text with 0 or a refusal record with its kind.
//!
//! The graphs are built through the IR core.

// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

mod common;
#[path = "common/stored.rs"]
mod stored;

use aether_contract::types::{Dtype, Exports, Role};
use aether_writers::door::{
    aw_author_text, aw_exports_block, aw_group_planes, aw_text, aw_text_free,
};
use aether_writers::unit::text::UNIT_INCLUDES;
use aether_writers::unit::{exports, LIBRARY_SIZES};
use common::{leaf, op, slot};
use std::ffi::{c_char, CString};
use stored::stored;

/// The status and text of one call that writes an `aw_text`.
fn answer(call: impl FnOnce(*mut aw_text) -> i32) -> (i32, String) {
    let mut out = aw_text {
        bytes: std::ptr::null_mut(),
        len: 0,
    };
    let status = call(&mut out);
    let text = if out.bytes.is_null() {
        String::new()
    } else {
        // SAFETY: the door answered `len` bytes at `bytes`.
        let bytes = unsafe { std::slice::from_raw_parts(out.bytes.cast::<u8>(), out.len) };
        String::from_utf8(bytes.to_vec()).expect("utf-8")
    };
    // SAFETY: the text was answered by the door and is released once.
    unsafe { aw_text_free(&mut out) };
    (status, text)
}

/// The exports block for the sizes text.
fn block(sizes: &str) -> (i32, String) {
    // SAFETY: the text is valid for its length.
    answer(|out| unsafe { aw_exports_block(sizes.as_ptr().cast::<c_char>(), sizes.len(), out) })
}

/// The refusal record of a bad request with this reason.
fn bad(reason: &str) -> (i32, String) {
    (
        2,
        format!(r#"{{"kind":"bad_request","reason":"{reason}"}}"#),
    )
}

/// Oracle: the include line the block's text needs (the library's layout header, spelled as the units' prelude spells it), then
/// the core's own export block for the same sizes, at a host library's array type.
#[test]
fn the_exports_block_states_its_header() {
    let header = "#include \"plugin/gref_layout.h\"\n";
    assert!(UNIT_INCLUDES.contains(header));
    let derived = exports(&Exports::Derived, LIBRARY_SIZES).unwrap();
    assert_eq!(block(""), (0, format!("{header}{derived}")));
    let stated = exports(&Exports::Sizes([1, 2, 3, 4, 5]), LIBRARY_SIZES).unwrap();
    assert_eq!(block("[1,2,3,4,5]"), (0, format!("{header}{stated}")));
}

/// Oracle: the header's rule: anything but five whole numbers of at least 0, or no text, is a bad request.
#[test]
fn sizes_other_than_five_whole_numbers_are_a_bad_request() {
    let wrong = "sizes: a list of five whole numbers of at least 0, or no text for the build's own";
    for sizes in [
        "[1,2,3,4]",
        "[1,2,3,4,5,6]",
        "[-1,2,3,4,5]",
        "[1.5,2,3,4,5]",
        "{}",
    ] {
        assert_eq!(block(sizes), bad(wrong), "{sizes}");
    }
    assert_eq!(block("[1,2").0, 2);
    // SAFETY: a null text with a length is what the call is refused for; `out` is valid.
    let null = answer(|out| unsafe { aw_exports_block(std::ptr::null(), 3, out) });
    assert_eq!(null, bad("sizes: no bytes for a length of 3"));
}

/// Oracle: the header's refusals: no context, sinks that are not a list of nodes, a sink or group the context does not hold, and
/// a group node that is not a `Group`.
#[test]
fn the_group_planes_call_refuses_what_is_not_a_group_of_the_context_by_name() {
    let f = stored(
        "Float64",
        vec![slot(Role::PlaneIn, "x", Dtype::F64, 1)],
        |c, real| {
            let x = leaf(c, "plane_in", "x", real, 1);
            op(c, "exp", real, &[x])
        },
    );
    let sinks = format!("[{}]", f.unit.sinks[0]);
    let call = |sinks: &str, group: u32| {
        // SAFETY: the context is live, the sinks text is valid for its length and `out` is valid.
        answer(|out| unsafe {
            aw_group_planes(
                f.ctx.raw(),
                sinks.as_ptr().cast::<c_char>(),
                sinks.len(),
                group,
                out,
            )
        })
    };
    let core = aether_writers::unit::group::of(f.ctx, f.walk, &f.unit).unwrap();
    assert_eq!(core, None, "the fixture's unit has no group");
    let not_a_group = call(&sinks, f.unit.sinks[0]);
    assert_eq!(
        not_a_group,
        bad(&format!("group {} is not a Group node", f.unit.sinks[0]))
    );
    assert_eq!(call("{", 0).0, 2);
    assert_eq!(
        call(r#"{"sinks":[0]}"#, 0),
        bad("sinks: a list of node numbers of the context")
    );
    assert_eq!(
        call("[-1]", 0),
        bad("sinks: a list of node numbers of the context")
    );
    let unknown = call("[99999]", 0);
    assert_eq!(unknown.0, 2);
    assert!(
        unknown
            .1
            .contains("sink 99999 is not a node of the context"),
        "{}",
        unknown.1
    );
    let no_group = call(&sinks, 99999);
    assert!(
        no_group
            .1
            .contains("group 99999 is not a node of the context"),
        "{}",
        no_group.1
    );
    // SAFETY: the null context is what the call is refused for.
    let no_context =
        answer(|out| unsafe { aw_group_planes(std::ptr::null_mut(), std::ptr::null(), 0, 0, out) });
    assert_eq!(no_context, bad("aw_group_planes was handed no context"));
    // SAFETY: a null `out` is what the call answers 2 for, writing nothing.
    let no_out = unsafe {
        aw_group_planes(
            f.ctx.raw(),
            sinks.as_ptr().cast(),
            sinks.len(),
            0,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(no_out, 2);
}

/// Oracle: the core's author text for the same statements and name, and the header's refusals for a missing name or a companion
/// that is not a pair of texts.
#[test]
fn the_author_text_is_the_core_s_and_a_missing_name_or_a_bad_companion_is_refused() {
    let f = stored(
        "Float64",
        vec![slot(Role::PlaneIn, "x", Dtype::F64, 1)],
        |c, real| {
            let x = leaf(c, "plane_in", "x", real, 1);
            op(c, "exp", real, &[x])
        },
    );
    let name = CString::new("k").unwrap();
    let want = aether_writers::author::kernel_text(f.ctx, &f.unit.sinks, "k", &[])
        .expect("an author text");
    let call = |companions: &str| {
        // SAFETY: the context is live, the sinks and texts are valid for their lengths and `out` is valid.
        answer(|out| unsafe {
            aw_author_text(
                f.ctx.raw(),
                f.unit.sinks.as_ptr(),
                f.unit.sinks.len(),
                name.as_ptr(),
                companions.as_ptr().cast(),
                companions.len(),
                out,
            )
        })
    };
    assert_eq!(call(""), (0, want));
    assert_eq!(
        call(r#"[["c"]]"#),
        bad("companions: a pair of two texts, [correction plane, plane it corrects]")
    );
    // SAFETY: the null name is what the call is refused for.
    let nameless = answer(|out| unsafe {
        aw_author_text(
            f.ctx.raw(),
            f.unit.sinks.as_ptr(),
            1,
            std::ptr::null(),
            std::ptr::null(),
            0,
            out,
        )
    });
    assert_eq!(
        nameless,
        bad("aw_author_text was handed no context, no name or no nodes for a count of nodes")
    );
}
