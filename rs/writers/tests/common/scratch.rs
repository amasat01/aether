//! The scratch a host test hands the entry it calls.

/// The main of a host test given a scratch for each call of the host entry: the calls `k_host(params, ...)` of `main` pass the
/// scratch of the unit, a buffer of the bytes the unit states, aligned to 64, that a poisoned fence surrounds and the program
/// checks on its way out (a function that writes past its bytes ends the program with status 7). The definition follows the unit's
/// text, so `hawk_scratch_total` is the constant the unit states.
#[allow(dead_code)]
pub fn with_scratch(main: &str) -> String {
    const FENCE: usize = 64;
    let definition = format!(
        "namespace {{\nstruct HawkTestScratch {{\n    alignas(64) unsigned char bytes[{FENCE} + hawk_scratch_total + {FENCE}];\n    HawkTestScratch() {{ for (auto& b : bytes) b = 0xA5; }}\n    void* get() {{ return bytes + {FENCE}; }}\n    ~HawkTestScratch() {{ for (std::size_t k = 0; k < {FENCE}; ++k) if (bytes[k] != 0xA5 || bytes[{FENCE} + hawk_scratch_total + k] != 0xA5) std::_Exit(7); }}\n}} hawk_test_scratch;\n}}\n"
    );
    if !main.contains("k_host(params,") {
        return main.to_string();
    }
    let mut out = String::new();
    let mut rest = main;
    while let Some(at) = rest.find("k_host(params,") {
        let (head, tail) = rest.split_at(at);
        let end = tail
            .find(");")
            .expect("a call of the host entry ends with `);`");
        out.push_str(head);
        out.push_str(&tail[..end]);
        out.push_str(", hawk_test_scratch.get()");
        rest = &tail[end..];
    }
    out.push_str(rest);
    // the definition goes before the program's own text, which follows the unit
    format!("#include <cstdlib>\n{definition}{out}")
}
