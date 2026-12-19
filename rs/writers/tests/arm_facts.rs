//! Each arm states its facts: the record `aw_arm_facts` answers for each arm of the door, and the refusals the door answers
//! for a call it cannot serve.
use aether_writers::door::{
    aw_arm, aw_arm_facts, aw_render, aw_text, aw_text_free, aw_written, aw_written_free,
};

/// The text `aw_arm_facts` answers for the arm, with its status.
fn facts(arm: *const aw_arm) -> (i32, String) {
    let mut out = aw_text {
        bytes: std::ptr::null_mut(),
        len: 0,
    };
    // SAFETY: `arm` is a static arm or null and `out` is valid for one write.
    let status = unsafe { aw_arm_facts(arm, &mut out) };
    // SAFETY: the door answered `len` bytes at `bytes`.
    let text = unsafe { std::slice::from_raw_parts(out.bytes.cast::<u8>(), out.len) };
    let text = String::from_utf8(text.to_vec()).expect("utf-8");
    // SAFETY: the text was answered by the door and is released once.
    unsafe { aw_text_free(&mut out) };
    (status, text)
}

/// Oracle: the six members of each arm, written by hand from the specification's record (name, the meta JSON's target
/// word, one sample per thread, banded mode, warp form, a loadable module per unit).
#[test]
fn each_arm_states_its_facts() {
    let row = |name: &str, word: &str, device: bool| {
        format!(
            r#"{{"name":"{name}","meta_word":"{word}","sample_per_thread":{device},"writes_banded":{device},"writes_warp_form":{device},"unit_image":{device}}}"#
        )
    };
    assert_eq!(
        facts(writer_host::door::aw_arm_host()),
        (0, row("host", "host", false))
    );
    assert_eq!(
        facts(writer_device::door::aw_arm_device()),
        (0, row("device", "cuda", true))
    );
    assert_eq!(
        facts(writer_c::door::aw_arm_c()),
        (0, row("c", "host", false))
    );
}

/// Oracle: the header's numbering (a bad request is 2) and the refusal record `{"kind","reason"}`.
#[test]
fn a_call_without_an_arm_or_a_unit_is_refused_as_a_bad_request() {
    assert_eq!(
        facts(std::ptr::null()),
        (
            2,
            r#"{"kind":"bad_request","reason":"aw_arm_facts was handed no arm"}"#.into()
        )
    );
    // SAFETY: an all-null record is what the door writes for a refusal.
    let mut out: aw_written = unsafe { std::mem::zeroed() };
    // SAFETY: the arm is static; the null context and unit are what the call is refused for.
    let status = unsafe {
        aw_render(
            writer_host::door::aw_arm_host(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            0,
            &mut out,
        )
    };
    assert_eq!(status, 2);
    assert!(out.text.bytes.is_null() && out.entry.bytes.is_null());
    // SAFETY: the door answered `len` bytes at `bytes`.
    let record = unsafe { std::slice::from_raw_parts(out.facts.bytes.cast::<u8>(), out.facts.len) };
    assert_eq!(
        record,
        br#"{"kind":"bad_request","reason":"aw_render was handed no unit text or no context"}"#
    );
    // SAFETY: the record was filled by the door and is released once.
    unsafe { aw_written_free(&mut out) };
}
