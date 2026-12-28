//! Each wing states its facts: the record `aw_wing_facts` answers for each wing of the door, and the refusals the door answers
//! for a call it cannot serve.
// the IR core and the wing analyses the door declares resolve against these crates in this test binary
use raptor_ir as _;
use raptor_wings as _;

use aether_writers::door::{
    aw_render, aw_text, aw_text_free, aw_wing, aw_wing_facts, aw_written, aw_written_free,
};

/// The text `aw_wing_facts` answers for the wing, with its status.
fn facts(wing: *const aw_wing) -> (i32, String) {
    let mut out = aw_text {
        bytes: std::ptr::null_mut(),
        len: 0,
    };
    // SAFETY: `wing` is a static wing or null and `out` is valid for one write.
    let status = unsafe { aw_wing_facts(wing, &mut out) };
    // SAFETY: the door answered `len` bytes at `bytes`.
    let text = unsafe { std::slice::from_raw_parts(out.bytes.cast::<u8>(), out.len) };
    let text = String::from_utf8(text.to_vec()).expect("utf-8");
    // SAFETY: the text was answered by the door and is released once.
    unsafe { aw_text_free(&mut out) };
    (status, text)
}

/// Oracle: the properties of each wing, written by hand from the specification's record (name, the meta JSON's target word,
/// one sample per thread, the emulated precision written, the emulation's four facts: an 8-byte cell, a 16-byte partial that
/// carries its compensation, sums on the ordered route; warp form, a loadable module per unit), then the box cap (the host and
/// the device wing write a thread box of up to 16 lanes per thread, the C wing writes none), then the include lines its units
/// start with: the C++ wings the core's common includes, the C wing the C library's three headers.
#[test]
fn each_wing_states_its_facts() {
    let row = |name: &str, word: &str, device: bool, box_lanes_max: i64, flat: i64, stack: i64| {
        let includes = if name == "c" {
            "#include <math.h>\n#include <stddef.h>\n#include <stdint.h>\n".to_string()
        } else {
            aether_writers::unit::text::UNIT_INCLUDES.to_string()
        };
        let includes = aether_contract::json::Json::Str(includes).to_text();
        format!(
            r#"{{"name":"{name}","meta_word":"{word}","sample_per_thread":{device},"writes_emulated":{device},"cell_bytes":8,"partial_bytes":16,"partial_compensated":true,"sums_ordered":true,"writes_warp_form":{device},"box_lanes_max":{box_lanes_max},"flat_loop_elements":{flat},"unit_image":{device},"unit_includes":{includes},"stack_value_bytes":{stack}}}"#
        )
    };
    assert_eq!(
        facts(writer_host::door::aw_wing_host()),
        (0, row("host", "host", false, 16, 0, 256))
    );
    assert_eq!(
        facts(writer_device::door::aw_wing_device()),
        (0, row("device", "cuda", true, 16, 64, 0))
    );
    assert_eq!(
        facts(writer_c::door::aw_wing_c()),
        (0, row("c", "host", false, 0, 0, 0))
    );
}

/// Oracle: the header's numbering (a bad request is 2) and the refusal record `{"kind","reason"}`.
#[test]
fn a_call_without_a_wing_or_a_unit_is_refused_as_a_bad_request() {
    assert_eq!(
        facts(std::ptr::null()),
        (
            2,
            r#"{"kind":"bad_request","reason":"aw_wing_facts was handed no wing"}"#.into()
        )
    );
    // SAFETY: an all-null record is what the door writes for a refusal.
    let mut out: aw_written = unsafe { std::mem::zeroed() };
    // SAFETY: the wing is static; the null context and unit are what the call is refused for.
    let status = unsafe {
        aw_render(
            writer_host::door::aw_wing_host(),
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

/// Oracle: the facade header `aether/emulated.h`, compiled and run: the widths and the compensation every wing's record states
/// are the ones the header's consumers store.
#[test]
fn the_emulated_facts_a_record_states_are_the_facade_headers() {
    let cxx = std::env::var("CXX").expect("CXX names the C++ compiler the facade is built with");
    let aether = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let raptor = std::env::var("RAPTOR_IR").unwrap_or_else(|_| format!("{aether}/../raptor"));
    let dir = std::env::temp_dir().join(format!("aether_emulated_facts_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("facts.cpp");
    std::fs::write(
        &source,
        "#include <aether/emulated.h>\n#include <cstdio>\nint main() { std::printf(\"%u %u %d\", \
         aether::emulated::cell_bytes, aether::emulated::partial_bytes, int(aether::emulated::partial_compensated)); }\n",
    )
    .unwrap();
    let exe = dir.join("facts");
    let built = std::process::Command::new(cxx)
        .args(["-std=c++20", "-DAETHER_CPP_MODE"])
        .arg(format!("-I{aether}"))
        .arg(format!("-I{raptor}/rs/core/include"))
        .arg("-o")
        .arg(&exe)
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let ran = std::process::Command::new(&exe).output().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let header = String::from_utf8(ran.stdout).unwrap();
    for wing in [
        writer_host::door::aw_wing_host(),
        writer_device::door::aw_wing_device(),
        writer_c::door::aw_wing_c(),
    ] {
        let (_, text) = facts(wing);
        let record = aether_contract::wing::WingFacts::from_json(&text).expect("a wing record");
        let e = record.emulated;
        assert_eq!(
            header,
            format!(
                "{} {} {}",
                e.cell_bytes,
                e.partial_bytes,
                i32::from(e.partial_compensated)
            ),
            "{text}"
        );
    }
}
